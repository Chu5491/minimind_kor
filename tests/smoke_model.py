"""
smoke_model.py — 모델 구조 스모크 테스트 (CPU, fp32)

원본(upstream 7ba28a9)의 model/model_minimind.py 와 현재 작업 트리의 모델을 나란히 만들어 비교한다.
  L0: state_dict 의 key · shape · dtype 이 같은가 (dense, MoE 기본 설정)
  L1: 같은 weights · 같은 input_ids 에서 logits 이 같은가 (atol 1e-5), greedy 생성 토큰이 같은가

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
    print(f'[L1] logits 최대 차이 {diff:.2e}, greedy 생성 {cur_gen.shape[1] - prompt.shape[1]} 토큰 일치 (use_moe={use_moe})')


if __name__ == '__main__':
    base = load_baseline_module()
    for use_moe in (False, True):
        check_l0(base, use_moe)
        check_l1(base, use_moe)
    print('OK')
