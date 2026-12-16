"""
학습 공통 유틸리티 모음: 로깅 · DDP · AMP · 체크포인트 · 보상 계산 보조 함수
"""
import os
import sys
__package__ = "trainer"
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))  # 저장소 루트: 기본 경로(model/, out/, checkpoints/, dataset/)의 기준
sys.path.append(ROOT_DIR)
import ast
import hashlib
import json
import operator
import random
import re
import math
import time
import numpy as np
import torch
import torch.distributed as dist
from contextlib import nullcontext
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import Sampler, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification
from model.model_minimind import MiniMindForCausalLM

# ======== 모델 파라미터 수 (parameters) ========
def get_model_params(model, config):
    total = sum(p.numel() for p in model.parameters()) / 1e6
    n_routed = getattr(config, 'n_routed_experts', getattr(config, 'num_experts', 0))
    n_active = getattr(config, 'num_experts_per_tok', 0)
    n_shared = getattr(config, 'n_shared_experts', 0)
    expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.experts.0.' in n) / 1e6
    shared_expert = sum(p.numel() for n, p in model.named_parameters() if 'mlp.shared_experts.0.' in n) / 1e6
    base = total - (expert * n_routed) - (shared_expert * n_shared)
    active = base + (expert * n_active) + (shared_expert * n_shared)
    if active < total: Logger(f'Model Params: {total:.2f}M-A{active:.2f}M')
    else: Logger(f'Model Params: {total:.2f}M')


# ======== 메인 프로세스 판별 (DDP rank 0) ========
def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


# ======== 로그 출력 (메인 프로세스만) ========
def Logger(content):
    if is_main_process():
        print(content)


# ======== 디바이스 선택 (device) ========
def default_device():
    # 사용 가능한 가속기를 cuda → mps(Apple Silicon) → cpu 순서로 고른다
    if torch.cuda.is_available(): return "cuda:0"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


# ======== 혼합 정밀도 dtype 결정 (mixed precision) ========
def resolve_dtype(dtype, device):
    if torch.device(device).type == "mps" and dtype == "float16":
        # torch 2.6 의 GradScaler 는 MPS 에서 float64 변환으로 실패한다 → loss scaling 이 필요 없는 bfloat16 으로 대신한다
        Logger("MPS 에서는 float16 + GradScaler 가 동작하지 않아 bfloat16 으로 바꿉니다")
        return "bfloat16"
    if dtype != "bfloat16" or not torch.cuda.is_available() or torch.device(device).type != "cuda":
        return dtype
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return dtype
    Logger(f"{torch.cuda.get_device_name(device)} 는 bfloat16 을 기본 지원하지 않아 float16 으로 바꿉니다")
    return "float16"


# ======== AMP (autocast) ========
def autocast_context(device, dtype):
    # cuda · mps: forward 를 bf16/fp16 으로 계산하는 autocast, cpu: fp32 그대로 (스모크 테스트의 기준 경로)
    device_type = torch.device(device).type
    if device_type == "cpu": return nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16 if dtype == "bfloat16" else torch.float16)


# ======== learning rate 스케줄 (선형 warmup + cosine, 최소 0.1배) ========
def get_lr(current_step, total_steps, lr, warmup_ratio=0.0):
    warmup = max(1, int(warmup_ratio * total_steps)) if warmup_ratio > 0 else 0
    # Training loops pass one-based steps; step 0 is before the first update.
    if warmup > 0 and current_step <= warmup:
        return lr * current_step / warmup
    angle = math.pi * (current_step - warmup) / max(1, total_steps - warmup)
    return lr * (0.1 + 0.45 * (1 + math.cos(angle)))


# ======== 분산 학습(DDP) 초기화 ========
def init_distributed_mode():
    if int(os.environ.get("RANK", -1)) == -1:
        return 0  # DDP 가 아닌 단일 프로세스 실행

    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


# ======== 랜덤 seed 고정 ========
def setup_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ======== 체크포인트 저장 · 학습 재개 (resume) ========
def lm_checkpoint(lm_config, weight='full_sft', model=None, optimizer=None, epoch=0, step=0, wandb=None, save_dir=os.path.join(ROOT_DIR, 'checkpoints'), **kwargs):
    os.makedirs(save_dir, exist_ok=True)
    moe_path = '_moe' if lm_config.use_moe else ''
    resume_path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_path}_resume.pth'

    if model is not None:
        raw_model = model.module if isinstance(model, DistributedDataParallel) else model
        raw_model = getattr(raw_model, '_orig_mod', raw_model)
        state_dict = {k: v.cpu() for k, v in raw_model.state_dict().items()}
        wandb_id = None
        if wandb:
            if hasattr(wandb, 'get_run'):
                run = wandb.get_run()
                wandb_id = getattr(run, 'id', None) if run else None
            else:
                wandb_id = getattr(wandb, 'id', None)

        resume_data = {
            'model': state_dict,
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'step': step,
            'world_size': dist.get_world_size() if dist.is_initialized() else 1,
            'wandb_id': wandb_id
        }
        for key, value in kwargs.items():
            if value is not None:
                if hasattr(value, 'state_dict'):
                    raw_value = value.module if isinstance(value, DistributedDataParallel) else value
                    raw_value = getattr(raw_value, '_orig_mod', raw_value)
                    resume_data[key] = raw_value.state_dict()
                else:
                    resume_data[key] = value

        resume_tmp = resume_path + '.tmp'
        torch.save(resume_data, resume_tmp)
        os.replace(resume_tmp, resume_path)
        del state_dict, resume_data
        torch.cuda.empty_cache()
    else:  # 불러오기 모드 (model 을 넘기지 않았을 때)
        if os.path.exists(resume_path):
            ckp_data = torch.load(resume_path, map_location='cpu')
            saved_ws = ckp_data.get('world_size', 1)
            current_ws = dist.get_world_size() if dist.is_initialized() else 1
            if saved_ws != current_ws:
                ckp_data['step'] = ckp_data['step'] * saved_ws // current_ws
                Logger(f'GPU 수가 바뀜({saved_ws}→{current_ws}): step 을 {ckp_data["step"]} 로 자동 환산했습니다')
            return ckp_data
        return None


# ======== 가중치 저장 · 토크나이저 사이드카 ========
def tokenizer_fingerprint(tokenizer_path=os.path.join(ROOT_DIR, 'model')):
    # tokenizer.json(vocab · merges · special token)의 sha256. 토크나이저가 바뀌면 embedding 의 각 행이 가리키는 토큰도 바뀐다
    with open(os.path.join(tokenizer_path, 'tokenizer.json'), 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def save_weights(model, lm_config, save_dir, weight, tokenizer_path=os.path.join(ROOT_DIR, 'model')):
    # 추론용 fp16 가중치 {weight}_{hidden}{_moe}.pth 와, 어떤 토크나이저로 학습했는지 적은 사이드카 .json 을 함께 저장한다
    moe_suffix = '_moe' if lm_config.use_moe else ''
    path = f'{save_dir}/{weight}_{lm_config.hidden_size}{moe_suffix}'
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    raw_model = getattr(raw_model, '_orig_mod', raw_model)
    torch.save({k: v.half().cpu() for k, v in raw_model.state_dict().items()}, f'{path}.pth')
    sidecar = {'tokenizer_sha256': tokenizer_fingerprint(tokenizer_path), 'vocab_size': lm_config.vocab_size,
               'hidden_size': lm_config.hidden_size, 'num_hidden_layers': lm_config.num_hidden_layers, 'use_moe': bool(lm_config.use_moe)}
    with open(f'{path}.json', 'w', encoding='utf-8') as f:
        json.dump(sidecar, f, indent=2)


def check_weight_sidecar(weight_path, tokenizer_path=os.path.join(ROOT_DIR, 'model')):
    # 가중치를 학습한 토크나이저와 지금 토크나이저가 같은지 확인한다.
    # vocab 크기가 같으면 shape 도 같아서 다른 토크나이저의 가중치가 에러 없이 로드되고 출력만 조용히 망가지기 때문이다
    sidecar_path = os.path.splitext(weight_path)[0] + '.json'
    if not os.path.exists(sidecar_path):
        Logger(f'[경고] {sidecar_path} 가 없어 토크나이저 일치 여부를 확인할 수 없습니다')
        return
    with open(sidecar_path, encoding='utf-8') as f:
        recorded = json.load(f)['tokenizer_sha256']
    current = tokenizer_fingerprint(tokenizer_path)
    if recorded != current:
        raise ValueError(f'{weight_path} 는 다른 토크나이저로 학습된 가중치입니다 '
                         f'(사이드카 {recorded[:12]}… ≠ 현재 {current[:12]}…, 토크나이저 폴더: {tokenizer_path})')


# ======== 모델 · 토크나이저 초기화 ========
def init_model(lm_config, from_weight='pretrain', tokenizer_path=os.path.join(ROOT_DIR, 'model'), save_dir=os.path.join(ROOT_DIR, 'out'), device='cuda'):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    model = MiniMindForCausalLM(lm_config)

    if from_weight!= 'none':
        moe_suffix = '_moe' if lm_config.use_moe else ''
        weight_path = f'{save_dir}/{from_weight}_{lm_config.hidden_size}{moe_suffix}.pth'
        check_weight_sidecar(weight_path, tokenizer_path)
        weights = torch.load(weight_path, map_location='cpu')
        model.load_state_dict(weights, strict=True)  # key 가 하나라도 다르면 실패: 조용히 랜덤 가중치로 학습하는 것을 막는다
        del weights

    get_model_params(model, lm_config)
    Logger(f'Trainable Params: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.3f}M')
    return model.to(device), tokenizer


# ======== 앞쪽 batch 를 건너뛰는 sampler (학습 재개용) ========
class SkipBatchSampler(Sampler):
    def __init__(self, sampler, batch_size, skip_batches=0):
        self.sampler = sampler
        self.batch_size = batch_size
        self.skip_batches = skip_batches

    def __iter__(self):
        batch = []
        skipped = 0
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                if skipped < self.skip_batches:
                    skipped += 1
                    batch = []
                    continue
                yield batch
                batch = []
        if len(batch) > 0 and skipped >= self.skip_batches:
            yield batch

    def __len__(self):
        total_batches = (len(self.sampler) + self.batch_size - 1) // self.batch_size
        return max(0, total_batches - self.skip_batches)


# ======== epoch 마다 DataLoader 만들기 ========
def epoch_loader(train_ds, train_sampler, args, epoch, skip):
    # epoch 마다 seed 를 다시 고정해 데이터 순서를 재현 가능하게 섞고, 학습 재개 시 앞쪽 skip 개 batch 를 건너뛴다
    train_sampler and train_sampler.set_epoch(epoch)
    setup_seed(args.seed + epoch); indices = torch.randperm(len(train_ds)).tolist()
    batch_sampler = SkipBatchSampler(train_sampler or indices, args.batch_size, skip)
    return DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=(torch.device(args.device).type == 'cuda'))


# ======== 체크포인트에서 학습 상태 복원 ========
def restore_training_state(ckp_data, model, optimizer, scaler):
    # 재개용 체크포인트가 있으면 model · optimizer · scaler 상태를 되돌리고 (start_epoch, start_step) 을 돌려준다
    if not ckp_data:
        return 0, 0
    model.load_state_dict(ckp_data['model'])
    optimizer.load_state_dict(ckp_data['optimizer'])
    if ckp_data.get('scaler'): scaler.load_state_dict(ckp_data['scaler'])
    return ckp_data['epoch'], ckp_data.get('step', 0)


# ======== torch.compile 과 DDP 래핑 ========
def wrap_model(model, use_compile, local_rank):
    if use_compile == 1:
        model = torch.compile(model)
        Logger('torch.compile enabled')
    if dist.is_initialized():
        model = DistributedDataParallel(model, device_ids=[local_rank])
    return model


# ======== 실험 기록 (swanlab) ========
def init_tracker(args, ckp_data, run_name):
    # --use_swanlab 일 때 메인 프로세스에서만 swanlab run 을 연다. 학습 재개 시에는 체크포인트에 적힌 run id 로 이어 쓴다
    if not (args.use_swanlab and is_main_process()):
        return None
    import swanlab
    run_id = ckp_data.get('wandb_id') if ckp_data else None  # 재개 체크포인트 형식(L2)을 지키려고 key 이름은 그대로 둔다
    swanlab.init(project=args.swanlab_project, name=run_name, id=run_id, resume='must' if run_id else None)
    return swanlab


# ======== 학습 진행 로그 ========
def log_progress(epoch, epochs, step, iters, start_step, start_time, loss, aux_loss, lr, tracker=None):
    # loss 는 gradient accumulation 으로 나누기 전의 값. logits_loss = loss - aux_loss(MoE 보조 loss)
    logits_loss = loss - aux_loss
    eta_min = (time.time() - start_time) / max(step - start_step, 1) * (iters - step) // 60
    Logger(f'Epoch:[{epoch + 1}/{epochs}]({step}/{iters}), loss: {loss:.4f}, logits_loss: {logits_loss:.4f}, aux_loss: {aux_loss:.4f}, lr: {lr:.8f}, epoch_time: {eta_min:.1f}min')
    if tracker: tracker.log({"loss": loss, "logits_loss": logits_loss, "aux_loss": aux_loss, "learning_rate": lr, "epoch_time": eta_min})


# ======== 보상 모델 (reward model) ========
class LMForRewardModel:
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        # 보상 모델에 들어가는 입력이라 아래 중국어 문장은 Phase 5(심화 영역 정리)에서 한/영으로 바꾼다
        message_context = f"{history_text}\n以上是对话历史。我的新问题是：\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== 수식 안전 계산 (tool call 보상 · 도구 실행용) ========
def safe_math_eval(expression):
    """모델이 생성한 수식을 계산한다: + - * / // % ** 연산, math 화이트리스트 함수, pi/e/tau 상수를 지원한다."""
    def pow_guard(base, exp):  # 거듭제곱은 모두 여기를 거친다: 9**9**9 · 10**99999 처럼 프로세스를 멈추게 하는 입력을 막는다
        if abs(exp) > 1e4 or (abs(base) > 1 and abs(exp) * math.log10(abs(base)) > 100): raise ValueError('거듭제곱 결과가 너무 큼')
        return base ** exp
    def resolve(node):  # sqrt(4) 와 math.sqrt(4) 두 표기를 모두 지원한다
        if isinstance(node, ast.Name): return node.id
        if isinstance(node, ast.Attribute) and getattr(node.value, 'id', '') == 'math': return node.attr
    def walk(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float): return node.value
        name = resolve(node)
        if name in consts: return consts[name]
        if isinstance(node, ast.UnaryOp): return unary_ops[type(node.op)](walk(node.operand))
        if isinstance(node, ast.BinOp): return bin_ops[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.Call) and not node.keywords: return funcs[resolve(node.func)](*map(walk, node.args))
        raise ValueError(f'지원하지 않는 수식 문법: {type(node).__name__}')
    consts = {'pi': math.pi, 'e': math.e, 'tau': math.tau}
    funcs = {'pow': pow_guard, **{n: getattr(math, n) for n in 'sqrt exp log log2 log10 sin cos tan asin acos atan atan2 sinh cosh tanh floor ceil trunc fabs fmod hypot gcd degrees radians'.split()}}
    bin_ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: pow_guard}
    unary_ops = {ast.UAdd: operator.pos, ast.USub: operator.neg}
    chars = str.maketrans({'^': '**', '×': '*', '÷': '/', '−': '-', '²': '**2', '³': '**3', '（': '(', '）': ')'})
    expr = str(expression).translate(chars).strip()
    if not expr or len(expr) > 512: raise ValueError('수식이 비어 있거나 너무 김')
    try:
        return walk(ast.parse(expr, mode='eval').body)
    except (KeyError, SyntaxError, TypeError):
        raise ValueError('지원하지 않는 수식 문법') from None


# ======== 반복 패널티 (n-gram 반복 비율, 보상 감점용) ========
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0
