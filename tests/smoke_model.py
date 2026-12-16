"""
smoke_model.py — 모델 구조 스모크 테스트 (CPU, fp32)

원본(upstream 7ba28a9)의 model/model_minimind.py 와 현재 작업 트리의 모델을 나란히 만들어 비교한다.
  L0: state_dict 의 key · shape · dtype 이 같은가 (dense, MoE 기본 설정)
  L1: 같은 weights · 같은 input_ids 에서 logits 이 같은가 (atol 1e-5), greedy 생성 토큰이 같은가
현재 모델 자체의 성질도 확인한다.
  flash : F.scaled_dot_product_attention 경로와 직접 쓴 수동 attention 경로의 logits 이 같은가
  cache : KV cache 로 한 토큰씩 이어 계산한 logits 이 전체를 다시 계산한 것과 같은가, greedy 생성 결과가 같은가
  qwen3 : state_dict 가 transformers 의 Qwen3(MoE) 구조에 strict 로 그대로 들어가는가 (scripts/convert_model.py 의 전제)

실행: .venv/bin/python tests/smoke_model.py
"""
import os
import sys
import subprocess
import tempfile
import importlib.util
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM

BASE_REV = '7ba28a9718f71705aa2201ac687aab55a0fa660e'  # upstream 기준선 (tag: upstream-7ba28a9)


def load_baseline_module():
    # git show 로 원본 모델 파일을 꺼내 임시 모듈로 import 한다 (작업 트리는 건드리지 않음)
    src = subprocess.run(['git', '-C', ROOT, 'show', f'{BASE_REV}:model/model_minimind.py'],
                         capture_output=True, text=True, check=True).stdout
    path = os.path.join(tempfile.mkdtemp(), 'baseline_model_minimind.py')
    with open(path, 'w', encoding='utf-8') as f:
        f.write(src)
    spec = importlib.util.spec_from_file_location('baseline_model_minimind', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def key_table(model):
    # (key, shape, dtype) 목록 — 체크포인트(.pth) 호환성은 이 표가 같은지로 결정된다
    return [(k, tuple(v.shape), str(v.dtype)) for k, v in model.state_dict().items()]


def check_l0(base, use_moe):
    cur = MiniMindForCausalLM(MiniMindConfig(use_moe=use_moe))
    ref = base.MiniMindForCausalLM(base.MiniMindConfig(use_moe=use_moe))
    cur_keys, ref_keys = key_table(cur), key_table(ref)
    assert cur_keys == ref_keys, f'state_dict 불일치 (use_moe={use_moe}): {set(cur_keys) ^ set(ref_keys)}'
    print(f'[L0] state_dict 일치 (use_moe={use_moe}): {len(cur_keys)}개 key')


def check_l1(base, use_moe):
    kw = dict(hidden_size=64, num_hidden_layers=2, use_moe=use_moe)  # 초소형 설정으로 빠르게 비교
    torch.manual_seed(0)
    ref = base.MiniMindForCausalLM(base.MiniMindConfig(**kw)).eval()
    cur = MiniMindForCausalLM(MiniMindConfig(**kw)).eval()
    cur.load_state_dict(ref.state_dict(), strict=True)  # 같은 weights 를 그대로 복사

    input_ids = torch.randint(0, ref.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(0))  # [B=2, T=16]
    with torch.no_grad():
        ref_logits, cur_logits = ref(input_ids).logits, cur(input_ids).logits  # [B, T, V]
    diff = (ref_logits - cur_logits).abs().max().item()
    assert diff <= 1e-5, f'logits 차이 {diff} > 1e-5 (use_moe={use_moe})'

    prompt = input_ids[:1, :8]
    ref_gen = ref.generate(prompt, max_new_tokens=8, do_sample=False, eos_token_id=None)  # greedy decoding
    cur_gen = cur.generate(prompt, max_new_tokens=8, do_sample=False, eos_token_id=None)
    assert torch.equal(ref_gen, cur_gen), f'greedy 생성 불일치 (use_moe={use_moe})'

    # 샘플링 경로: temperature · repetition penalty · top-k · top-p 를 켜고 같은 seed 로 뽑는다.
    # 두 번째 설정은 temperature 를 낮춰 분포를 뾰족하게 만든다: 거의 균등한 분포에서는 top-p 경계 토큰 처리가 결과에 드러나지 않는다
    for sample_kw in (dict(temperature=0.7, top_k=20, top_p=0.9, repetition_penalty=1.3),
                      dict(temperature=0.05, top_k=0, top_p=0.5, repetition_penalty=1.0)):
        sample_kw.update(max_new_tokens=8, do_sample=True, eos_token_id=None, num_return_sequences=4)
        torch.manual_seed(3); ref_sample = ref.generate(prompt, **sample_kw)
        torch.manual_seed(3); cur_sample = cur.generate(prompt, **sample_kw)
        assert torch.equal(ref_sample, cur_sample), f'샘플링 생성 불일치 {sample_kw} (use_moe={use_moe})'

    # padding mask 가 있으면 수동 attention 경로를 탄다
    attention_mask = torch.ones_like(input_ids)
    attention_mask[0, :4] = 0
    with torch.no_grad():
        mask_diff = (ref(input_ids, attention_mask=attention_mask).logits - cur(input_ids, attention_mask=attention_mask).logits).abs().max().item()
    assert mask_diff <= 1e-5, f'padding mask logits 차이 {mask_diff} > 1e-5 (use_moe={use_moe})'

    # 학습 모드: loss 와 MoE aux_loss (router load balancing) 까지 같은가
    ref.train(); cur.train()
    ref_out, cur_out = ref(input_ids, labels=input_ids), cur(input_ids, labels=input_ids)
    assert torch.equal(ref_out.loss, cur_out.loss) and torch.equal(ref_out.aux_loss, cur_out.aux_loss), f'학습 모드 loss 불일치 (use_moe={use_moe})'
    print(f'[L1] logits 최대 차이 {diff:.2e}, greedy · 샘플링 생성 {cur_gen.shape[1] - prompt.shape[1]} 토큰 일치, '
          f'padding mask 차이 {mask_diff:.2e}, 학습 loss {cur_out.loss.item():.4f} · aux {cur_out.aux_loss.item():.2e} 일치 (use_moe={use_moe})')


def tiny(use_moe, **kw):
    torch.manual_seed(0)
    return MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=2, use_moe=use_moe, **kw)).eval()


def check_flash(use_moe):
    flash, manual = tiny(use_moe), tiny(use_moe, flash_attn=False)
    manual.load_state_dict(flash.state_dict(), strict=True)
    input_ids = torch.randint(0, flash.config.vocab_size, (2, 16), generator=torch.Generator().manual_seed(1))  # [B, T]
    with torch.no_grad():
        diff = (flash(input_ids).logits - manual(input_ids).logits).abs().max().item()
    assert diff <= 1e-5, f'flash 와 수동 attention 차이 {diff} > 1e-5 (use_moe={use_moe})'
    print(f'[flash] scaled_dot_product_attention vs 수동 계산: logits 최대 차이 {diff:.2e} (use_moe={use_moe})')


def check_cache(use_moe):
    model = tiny(use_moe)
    prompt = torch.randint(0, model.config.vocab_size, (1, 8), generator=torch.Generator().manual_seed(2))  # [1, T]
    next_token = torch.randint(0, model.config.vocab_size, (1, 1), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        past = model(prompt, use_cache=True).past_key_values                                  # 앞 8 토큰의 k/v
        cached = model(next_token, past_key_values=past, use_cache=True).logits[:, -1]          # 새 토큰 1개만 계산
        full = model(torch.cat([prompt, next_token], dim=1)).logits[:, -1]                      # 9 토큰 전체를 다시 계산
    diff = (cached - full).abs().max().item()
    assert diff <= 1e-5, f'KV cache logits 차이 {diff} > 1e-5 (use_moe={use_moe})'
    with_cache = model.generate(prompt, max_new_tokens=8, do_sample=False, eos_token_id=None, use_cache=True)
    no_cache = model.generate(prompt, max_new_tokens=8, do_sample=False, eos_token_id=None, use_cache=False)
    assert torch.equal(with_cache, no_cache), f'KV cache 유무에 따라 greedy 생성이 다름 (use_moe={use_moe})'
    print(f'[cache] 증분 계산 logits 차이 {diff:.2e}, cache 유무 greedy 생성 일치 (use_moe={use_moe})')


def check_qwen3(use_moe):
    from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
    model = tiny(use_moe)
    c = model.config
    common = dict(vocab_size=c.vocab_size, hidden_size=c.hidden_size, intermediate_size=c.intermediate_size,
                  num_hidden_layers=c.num_hidden_layers, num_attention_heads=c.num_attention_heads,
                  num_key_value_heads=c.num_key_value_heads, head_dim=c.hidden_size // c.num_attention_heads,
                  max_position_embeddings=c.max_position_embeddings, rms_norm_eps=c.rms_norm_eps,
                  rope_theta=c.rope_theta, tie_word_embeddings=c.tie_word_embeddings)
    if use_moe:
        qwen = Qwen3MoeForCausalLM(Qwen3MoeConfig(**common, num_experts=c.num_experts, num_experts_per_tok=c.num_experts_per_tok,
                                                  moe_intermediate_size=c.moe_intermediate_size, norm_topk_prob=c.norm_topk_prob))
    else:
        qwen = Qwen3ForCausalLM(Qwen3Config(**common, use_sliding_window=False, sliding_window=None))
    qwen.load_state_dict(model.state_dict(), strict=True)
    print(f'[qwen3] state_dict 가 {type(qwen).__name__} 에 strict 로 로드됨 (use_moe={use_moe})')


if __name__ == '__main__':
    base = load_baseline_module()
    for use_moe in (False, True):
        check_l0(base, use_moe)
        check_l1(base, use_moe)
        check_flash(use_moe)
        check_cache(use_moe)
        check_qwen3(use_moe)
    print('OK')
