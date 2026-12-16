"""
smoke_checkpoint.py — 체크포인트 호환성 스모크 테스트 (CPU, fp32)

  1) weight_guard   save_weights 가 .pth 와 토크나이저 사이드카(.json)를 함께 쓰고, init_model 이
                    (a) 정상 가중치는 불러오고 (b) key 가 하나라도 다르면 실패하고
                    (c) 사이드카에 적힌 토크나이저 해시가 지금 토크나이저와 다르면 실패하는가
  2) resume_compat  원본(upstream 7ba28a9)이 쓴 재개용 체크포인트(*_resume.pth)로 현재 코드가 학습을 이어 가고,
                    현재 코드가 쓴 것으로 원본이 학습을 이어 갈 때, 두 쪽의 step 별 loss 가 같은가 (재개 형식 동결)

실행: .venv/bin/python tests/smoke_checkpoint.py
"""
import os
import sys
import json
import shutil
import tempfile
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))
from smoke_train import export_baseline, export_worktree, run, PRETRAIN_ARGS


def expect_error(error_type, fn):
    try:
        fn()
    except error_type as e:
        return str(e)
    raise AssertionError(f'{error_type.__name__} 가 나야 하는데 그대로 불러왔음')


def weight_guard():
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    from trainer.trainer_utils import save_weights, init_model, tokenizer_fingerprint
    config = MiniMindConfig(hidden_size=64, num_hidden_layers=2)
    with tempfile.TemporaryDirectory() as tmp:
        save_weights(MiniMindForCausalLM(config), config, tmp, 'guard')
        with open(os.path.join(tmp, 'guard_64.json'), encoding='utf-8') as f:
            sidecar = json.load(f)
        expected = {'tokenizer_sha256': tokenizer_fingerprint(), 'vocab_size': 6400, 'hidden_size': 64,
                    'num_hidden_layers': 2, 'use_moe': False}
        assert sidecar == expected, f'사이드카 내용이 다름: {sidecar}'
        init_model(config, 'guard', save_dir=tmp, device='cpu')  # (a) 정상 가중치

        weights = torch.load(os.path.join(tmp, 'guard_64.pth'))
        weights['model.layers.0.self_attn.qn_norm.weight'] = weights.pop('model.layers.0.self_attn.q_norm.weight')
        torch.save(weights, os.path.join(tmp, 'renamed_64.pth'))
        shutil.copy(os.path.join(tmp, 'guard_64.json'), os.path.join(tmp, 'renamed_64.json'))
        expect_error(RuntimeError, lambda: init_model(config, 'renamed', save_dir=tmp, device='cpu'))  # (b) key 이름 변경

        with open(os.path.join(tmp, 'guard_64.json'), 'w', encoding='utf-8') as f:
            json.dump({**sidecar, 'tokenizer_sha256': '0' * 64}, f)
        message = expect_error(ValueError, lambda: init_model(config, 'guard', save_dir=tmp, device='cpu'))  # (c) 다른 토크나이저
    print(f'[weight_guard] 사이드카 기록 확인, key 변경 → RuntimeError, 토크나이저 불일치 → ValueError ({message[:40]}…)')


def resume_compat():
    with tempfile.TemporaryDirectory() as tmp:
        base = export_baseline(os.path.join(tmp, 'baseline'))
        cur = export_worktree(os.path.join(tmp, 'current'))
        resume_file = lambda root: os.path.join(root, 'checkpoints', 'pretrain_64_resume.pth')
        for root in (base, cur):
            run(os.path.join(root, 'trainer'), 'train_pretrain.py', PRETRAIN_ARGS)  # 1 epoch 학습 → 재개용 체크포인트 저장
        base_ckp, cur_ckp = torch.load(resume_file(base)), torch.load(resume_file(cur))
        assert sorted(base_ckp) == sorted(cur_ckp), f'재개 체크포인트 항목이 다름: {sorted(base_ckp)} vs {sorted(cur_ckp)}'
        assert list(base_ckp['model']) == list(cur_ckp['model']), '재개 체크포인트의 model key 가 다름'

        # 서로가 쓴 체크포인트를 맞바꾼 뒤 epoch 2 까지 이어서 학습한다
        swap = os.path.join(tmp, 'swap.pth')
        shutil.copy(resume_file(base), swap)
        shutil.copy(resume_file(cur), resume_file(base))
        shutil.copy(swap, resume_file(cur))
        resume_args = PRETRAIN_ARGS + ['--epochs', '2', '--from_resume', '1']
        base_losses = run(os.path.join(base, 'trainer'), 'train_pretrain.py', resume_args)
        cur_losses = run(os.path.join(cur, 'trainer'), 'train_pretrain.py', resume_args)
        assert base_losses == cur_losses, f'재개 후 loss 불일치\n  baseline: {base_losses}\n  current : {cur_losses}'
    print(f'[resume_compat] 항목 {sorted(cur_ckp)} 동일, 서로의 체크포인트로 재개한 {len(cur_losses)} step loss 일치')


CASES = [weight_guard, resume_compat]

if __name__ == '__main__':
    failed = []
    for case in CASES:
        try:
            case()
        except Exception as e:  # 한 케이스가 실패해도 나머지 케이스 결과를 모두 보여준다
            failed.append(case.__name__)
            print(f'[{case.__name__}] FAIL: {type(e).__name__}: {str(e)[-1500:]}')
    print('OK' if not failed else f'FAIL: {", ".join(failed)}')
    sys.exit(1 if failed else 0)
