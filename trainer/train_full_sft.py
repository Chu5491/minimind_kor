"""
train_full_sft.py — 지시 미세조정(SFT, supervised fine-tuning): 대화 형식으로 질문에 답하는 법을 배운다.

데이터 흐름: jsonl {"conversations": [...]} → chat template → SFTDataset → input_ids [B, T], labels [B, T]
           → MiniMindForCausalLM → logits [B, T, V] → 한 칸 밀린(shifted) cross-entropy loss
학습 루프는 train_pretrain.py 와 같다. 달라지는 것은 데이터뿐이다:
labels 에서 assistant 답변 구간만 남기고 나머지(system · user · padding)는 -100 으로 가려, 답변만 학습한다.

실행 예: python trainer/train_full_sft.py --help
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import datasets  # noqa: F401  # Windows pyarrow/torch DLL conflict workaround (issue #771)
import argparse
import time
import warnings
import torch
import torch.distributed as dist
from torch import optim, nn
from torch.utils.data import DistributedSampler
from model.model_minimind import MiniMindConfig
from dataset.lm_dataset import SFTDataset
from trainer.trainer_utils import get_lr, Logger, is_main_process, lm_checkpoint, init_distributed_mode, setup_seed, init_model, resolve_dtype, ROOT_DIR, default_device, autocast_context, save_weights
from trainer.trainer_utils import epoch_loader, restore_training_state, wrap_model, init_tracker, log_progress

warnings.filterwarnings('ignore')


def train_epoch(model, loader, optimizer, scaler, autocast_ctx, lm_config, args, epoch, iters, start_step=0, tracker=None):
    # epoch 하나를 학습한다. 필요한 것은 모두 인자로 받는다 (전역 변수 없음)
    start_time = time.time()
    for step, (input_ids, labels) in enumerate(loader, start=start_step + 1):
        input_ids = input_ids.to(args.device)  # [B, T] 토큰 ID (chat template 을 입힌 대화 전체)
        labels = labels.to(args.device)        # [B, T] 정답 토큰 ID (assistant 답변 구간만, 나머지는 -100)
        lr = get_lr(epoch * iters + step, args.epochs * iters, args.learning_rate, args.warmup_ratio)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        with autocast_ctx:
            # ① 순전파 (forward): input_ids [B, T] → logits [B, T, V]
            res = model(input_ids, labels=labels)
            # ② loss: 모델 안에서 logits[:, :-1] 과 labels[:, 1:] 로 한 칸 밀어 계산한 cross-entropy + MoE 보조 loss
            loss = res.loss + res.aux_loss
            loss = loss / args.accumulation_steps  # gradient accumulation: 여러 step 의 gradient 를 평균 내려고 나눈다

        # ③ 역전파 (backward): loss 를 각 파라미터로 미분해 .grad 에 더한다 (scaler 는 float16 일 때만 loss 를 키운다)
        scaler.scale(loss).backward()

        # ④ optimizer step: accumulation_steps 마다 gradient 를 자르고(clip) 파라미터를 갱신한 뒤 .grad 를 비운다
        if step % args.accumulation_steps == 0 or step == iters:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

        # ---- 여기부터는 인프라: 로그 · 저장 ----
        if step % args.log_interval == 0 or step == iters:
            log_progress(epoch, args.epochs, step, iters, start_step, start_time,
                         loss=loss.item() * args.accumulation_steps,
                         aux_loss=res.aux_loss.item() if res.aux_loss is not None else 0.0,
                         lr=optimizer.param_groups[-1]['lr'], tracker=tracker)

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            save_weights(model, lm_config, args.save_dir, args.save_weight)  # 추론용 fp16 가중치 + 토크나이저 사이드카(.json)
            lm_checkpoint(lm_config, weight=args.save_weight, model=model, optimizer=optimizer, 
                         epoch=epoch, step=step, wandb=tracker, scaler=scaler)  # 재개용 전체 상태
            model.train()

        del input_ids, labels, res, loss


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MiniMind Full SFT")
    parser.add_argument("--save_dir", type=str, default=os.path.join(ROOT_DIR, "out"), help="모델 가중치 저장 폴더")
    parser.add_argument('--save_weight', default='full_sft', type=str, help="저장할 가중치 파일 이름의 접두사")
    parser.add_argument("--epochs", type=int, default=2, help="학습 epoch 수")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="초기 learning rate")
    parser.add_argument("--warmup_ratio", type=float, default=0.0, help="선형 warmup 이 전체 step 에서 차지하는 비율 (0 이면 끔)")
    parser.add_argument("--device", type=str, default=default_device(), help="학습 device (기본값: cuda → mps → cpu 순서로 자동 선택)")
    parser.add_argument("--dtype", type=str, default="bfloat16", help="혼합 정밀도 dtype (bfloat16 / float16)")
    parser.add_argument("--num_workers", type=int, default=0 if os.name == 'nt' else 8, help="데이터 로딩 worker 수")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="gradient accumulation step 수")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="gradient clipping 임계값")
    parser.add_argument("--log_interval", type=int, default=100, help="로그 출력 간격 (step)")
    parser.add_argument("--save_interval", type=int, default=1000, help="모델 저장 간격 (step)")
    parser.add_argument('--hidden_size', default=768, type=int, help="hidden size (토큰 벡터 차원 D)")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="트랜스포머 블록(layer) 수")
    parser.add_argument('--max_seq_len', default=768, type=int, help="학습 시 최대 시퀀스 길이 T (sft_ko_en 은 평균 279 token, 768 이면 98.6%% 가 잘리지 않는다)")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="MoE 구조 사용 여부 (0=아니오, 1=예)")
    parser.add_argument('--seed', default=42, type=int, help="랜덤 seed (DDP 에서는 rank 마다 seed+rank, epoch 마다 seed+epoch)")
    parser.add_argument("--data_path", type=str, default=os.path.join(ROOT_DIR, "dataset", "sft_ko_en.jsonl"), help="SFT 학습 데이터 경로 (data_pipeline/build_sft.py 로 만든다)")
    parser.add_argument('--from_weight', default='pretrain', type=str, help="이어서 학습할 가중치 이름 (none 이면 가중치를 불러오지 않음)")
    parser.add_argument('--from_resume', default=0, type=int, choices=[0, 1], help="체크포인트를 자동으로 찾아 학습 재개 (0=아니오, 1=예)")
    parser.add_argument("--use_swanlab", "--use_wandb", dest="use_swanlab", action="store_true", help="swanlab 실험 기록 사용 여부 (--use_wandb 는 이전 이름)")
    parser.add_argument("--swanlab_project", "--wandb_project", dest="swanlab_project", type=str, default="MiniMind-Full-SFT", help="swanlab 프로젝트 이름 (--wandb_project 는 이전 이름)")
    parser.add_argument("--use_compile", default=0, type=int, choices=[0, 1], help="torch.compile 가속 사용 여부 (0=아니오, 1=예)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()

    # ========== 1. 실행 환경(DDP)과 랜덤 seed 초기화 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized(): args.device = f"cuda:{local_rank}"
    setup_seed(args.seed + (dist.get_rank() if dist.is_initialized() else 0))
    
    # ========== 2. 저장 폴더 · 모델 설정 · 재개용 체크포인트 확인 ==========
    os.makedirs(args.save_dir, exist_ok=True)
    lm_config = MiniMindConfig(hidden_size=args.hidden_size, num_hidden_layers=args.num_hidden_layers, use_moe=bool(args.use_moe))
    ckp_data = lm_checkpoint(lm_config, weight=args.save_weight) if args.from_resume==1 else None
    
    # ========== 3. 혼합 정밀도(AMP) 설정 ==========
    args.dtype = resolve_dtype(args.dtype, args.device)
    autocast_ctx = autocast_context(args.device, args.dtype)
    
    # ========== 4. 실험 기록(swanlab) 설정 ==========
    tracker = init_tracker(args, ckp_data, run_name=f"MiniMind-Full-SFT-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}")
    
    # ========== 5. 모델 · 데이터 · optimizer 정의 ==========
    model, tokenizer = init_model(lm_config, args.from_weight, save_dir=args.save_dir, device=args.device)
    train_ds = SFTDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    scaler = torch.amp.GradScaler(torch.device(args.device).type, enabled=(args.dtype == 'float16'))
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    
    # ========== 6. 체크포인트에서 학습 상태 복원 ==========
    start_epoch, start_step = restore_training_state(ckp_data, model, optimizer, scaler)
    
    # ========== 7. torch.compile 과 DDP 래핑 ==========
    model = wrap_model(model, args.use_compile, local_rank)
    
    # ========== 8. 학습 시작 ==========
    for epoch in range(start_epoch, args.epochs):
        skip = start_step if (epoch == start_epoch and start_step > 0) else 0
        loader = epoch_loader(train_ds, train_sampler, args, epoch, skip)
        if skip > 0:
            Logger(f'Epoch [{epoch + 1}/{args.epochs}]: 앞의 {start_step} step 을 건너뛰고 step {start_step + 1} 부터 시작')
        train_epoch(model, loader, optimizer, scaler, autocast_ctx, lm_config, args, epoch, iters=len(loader) + skip, start_step=skip, tracker=tracker)
    
    # ========== 9. 분산 프로세스 정리 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()