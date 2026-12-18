import os
import time
import argparse
import random
import warnings
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import *
from trainer.trainer_utils import setup_seed, get_model_params, ROOT_DIR, default_device, check_weight_sidecar
warnings.filterwarnings('ignore')

def init_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.load_from)
    if os.path.basename(os.path.normpath(args.load_from)) == 'model':
        model = MiniMindForCausalLM(MiniMindConfig(
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            use_moe=bool(args.use_moe),
            inference_rope_scaling=args.inference_rope_scaling
        ))
        moe_suffix = '_moe' if args.use_moe else ''
        ckp = os.path.join(args.save_dir, f'{args.weight}_{args.hidden_size}{moe_suffix}.pth')
        check_weight_sidecar(ckp, args.load_from)  # 다른 토크나이저로 학습한 가중치면 여기서 멈춘다
        model.load_state_dict(torch.load(ckp, map_location=args.device), strict=True)
        if args.lora_weight != 'None':
            apply_lora(model, rank=args.lora_rank)
            load_lora(model, os.path.join(args.save_dir, f'{args.lora_weight}_{args.hidden_size}{moe_suffix}.pth'))
    else:
        model = AutoModelForCausalLM.from_pretrained(args.load_from, trust_remote_code=True)
    get_model_params(model, model.config)
    if torch.device(args.device).type == 'cuda': model = model.half()
    return model.eval().to(args.device), tokenizer

def main():
    parser = argparse.ArgumentParser(description="MiniMind 모델 추론과 대화")
    parser.add_argument('--load_from', default=os.path.join(ROOT_DIR, 'model'), type=str, help="모델을 불러올 경로 (model 폴더=PyTorch 가중치, 그 밖의 경로=transformers 포맷)")
    parser.add_argument('--save_dir', default=os.path.join(ROOT_DIR, 'out'), type=str, help="모델 가중치 폴더")
    parser.add_argument('--weight', default='full_sft', type=str, help="가중치 이름 접두사 (pretrain, full_sft, rlhf, reason, ppo_actor, grpo, spo)")
    parser.add_argument('--lora_weight', default='None', type=str, help="LoRA 가중치 이름 (None 이면 사용 안 함, 예: lora_identity, lora_medical)")
    parser.add_argument('--lora_rank', default=16, type=int, help="LoRA rank, 학습 때와 같아야 함 (기본값 16)")
    parser.add_argument('--hidden_size', default=768, type=int, help="hidden size (토큰 벡터 차원 D)")
    parser.add_argument('--num_hidden_layers', default=8, type=int, help="트랜스포머 블록(layer) 수")
    parser.add_argument('--use_moe', default=0, type=int, choices=[0, 1], help="MoE 구조 사용 여부 (0=아니오, 1=예)")
    parser.add_argument('--inference_rope_scaling', default=False, action='store_true', help="RoPE 위치 인코딩 외삽(YaRN) 사용 (factor 16: 학습 길이 2048 → 최대 32768, 위치 인코딩 문제만 해결)")
    parser.add_argument('--max_new_tokens', default=8192, type=int, help="최대 생성 토큰 수 (모델의 실제 긴 문맥 능력과는 별개)")
    parser.add_argument('--temperature', default=0.85, type=float, help="생성 temperature: 무작위성 조절 (0-1, 클수록 무작위)")
    parser.add_argument('--top_p', default=0.95, type=float, help="nucleus sampling(top-p) 임계값 (0-1)")
    parser.add_argument('--open_thinking', default=0, type=int, help="적응형 thinking 사용 여부 (0=아니오, 1=예)")
    parser.add_argument('--historys', default=0, type=int, help="함께 넣을 이전 대화 메시지 수 (짝수, 0 이면 이전 대화 없음)")
    parser.add_argument('--show_speed', default=1, type=int, help="decode 속도(tokens/s) 표시")
    parser.add_argument('--device', default=default_device(), type=str, help="실행 device (기본값: cuda → mps → cpu 순서로 자동 선택)")
    args = parser.parse_args()
    
    prompts = [
        '너는 무엇을 잘하니?',
        '하늘은 왜 파란색이야?',
        'Write a Python function that computes the Fibonacci sequence.',
        '"광합성"의 기본 과정을 설명해 줘.',
        'If it rains tomorrow, how should I get ready to go out?',
        '반려동물로서 고양이와 강아지의 장단점을 비교해 줘.',
        'Explain what machine learning is.',
        '한국 음식을 몇 가지 추천해 줘.'
    ]
    
    conversation = []
    model, tokenizer = init_model(args)
    input_mode = int(input('[0] 자동 테스트\n[1] 직접 입력\n'))
    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    
    prompt_iter = prompts if input_mode == 0 else iter(lambda: input('💬: '), '')
    for prompt in prompt_iter:
        setup_seed(random.randint(0, 31415926))
        if input_mode == 0: print(f'💬: {prompt}')
        conversation = conversation[-args.historys:] if args.historys else []
        conversation.append({"role": "user", "content": prompt})
        if 'pretrain' in args.weight:
            inputs = tokenizer.bos_token + prompt
        else:
            inputs = tokenizer.apply_chat_template(conversation, tokenize=False, add_generation_prompt=True, open_thinking=bool(args.open_thinking))
        
        inputs = tokenizer(inputs, return_tensors="pt", truncation=True).to(args.device)

        print('🧠: ', end='')
        st = time.time()
        generated_ids = model.generate(
            inputs=inputs["input_ids"], attention_mask=inputs["attention_mask"],
            max_new_tokens=args.max_new_tokens, do_sample=True, streamer=streamer,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            top_p=args.top_p, temperature=args.temperature, repetition_penalty=1
        )
        response = tokenizer.decode(generated_ids[0][len(inputs["input_ids"][0]):], skip_special_tokens=True)
        conversation.append({"role": "assistant", "content": response})
        gen_tokens = len(generated_ids[0]) - len(inputs["input_ids"][0])
        print(f'\n[Speed]: {gen_tokens / (time.time() - st):.2f} tokens/s\n\n') if args.show_speed else print('\n\n')

if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        print()