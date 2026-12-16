"""
smoke_train.py — 초소형 학습 스모크 테스트 (CPU, fp32)

원본(upstream 7ba28a9)과 현재 작업 트리를 각각 임시 폴더에 꺼낸 뒤, 같은 인자로
trainer/train_pretrain.py → trainer/train_full_sft.py 를 실행하고 step 별 loss 가 완전히 같은지 비교한다.
학습 코드를 리팩토링해도 순전파 → loss → 역전파 → optimizer step 결과가 그대로인지 확인하는 기준선이다.
(임시 폴더 안에서만 실행하므로 저장소의 out/ · checkpoints/ 는 건드리지 않는다)

실행: .venv/bin/python tests/smoke_train.py
"""
import os
import re
import sys
import math
import shutil
import subprocess
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASE_REV = '7ba28a9718f71705aa2201ac687aab55a0fa660e'  # upstream 기준선 (tag: upstream-7ba28a9)
FIXTURES = os.path.join(ROOT, 'tests', 'fixtures')

# 초소형 모델: hidden 64, layer 2 → CPU 에서 수 초 안에 끝난다
COMMON = ['--device', 'cpu', '--num_workers', '0', '--hidden_size', '64', '--num_hidden_layers', '2',
          '--epochs', '1', '--batch_size', '2', '--log_interval', '1']
PRETRAIN_ARGS = COMMON + ['--max_seq_len', '64', '--data_path', os.path.join(FIXTURES, 'pretrain_tiny.jsonl')]
SFT_ARGS = COMMON + ['--max_seq_len', '128', '--data_path', os.path.join(FIXTURES, 'sft_tiny.jsonl'), '--from_weight', 'pretrain']
LOSS_RE = re.compile(r'(?<![\w])loss: ([0-9.]+)')  # 'logits_loss:' · 'aux_loss:' 는 제외하고 전체 loss 만


def export_baseline(dst):
    archive = subprocess.run(['git', '-C', ROOT, 'archive', BASE_REV], capture_output=True, check=True).stdout
    os.makedirs(dst)
    subprocess.run(['tar', '-x', '-C', dst], input=archive, check=True)


def export_worktree(dst):
    # 커밋 여부와 상관없이 지금 작업 트리의 파일(.gitignore 대상 제외)을 복사한다
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard'],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    for rel in files:
        if os.path.isfile(os.path.join(ROOT, rel)):
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, rel), os.path.join(dst, rel))


def run(src_root, script, args):
    proc = subprocess.run([sys.executable, script, *args], cwd=os.path.join(src_root, 'trainer'),
                          capture_output=True, text=True)
    assert proc.returncode == 0, f'{script} 실패 ({src_root}):\n{proc.stderr[-3000:]}'
    losses = [float(m.group(1)) for line in proc.stdout.splitlines() if (m := LOSS_RE.search(line))]
    assert losses and all(math.isfinite(x) for x in losses), f'{script}: loss 로그가 없거나 NaN/inf\n{proc.stdout[-2000:]}'
    return losses


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        roots = {'baseline': os.path.join(tmp, 'baseline'), 'current': os.path.join(tmp, 'current')}
        export_baseline(roots['baseline'])
        export_worktree(roots['current'])

        results = {}
        for name, root in roots.items():
            pretrain = run(root, 'train_pretrain.py', PRETRAIN_ARGS)
            assert os.path.exists(os.path.join(root, 'out', 'pretrain_64.pth')), f'{name}: pretrain 가중치 없음'
            sft = run(root, 'train_full_sft.py', SFT_ARGS)
            assert os.path.exists(os.path.join(root, 'out', 'full_sft_64.pth')), f'{name}: SFT 가중치 없음'
            results[name] = {'pretrain': pretrain, 'sft': sft}

        for stage in ('pretrain', 'sft'):
            base, cur = results['baseline'][stage], results['current'][stage]
            assert base == cur, f'{stage} loss 불일치\n  baseline: {base}\n  current : {cur}'
            print(f'[{stage}] {len(cur)} step loss 일치: 첫 step {cur[0]:.4f} → 마지막 step {cur[-1]:.4f}')
    print('OK')
