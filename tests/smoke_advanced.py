"""
smoke_advanced.py — 심화 트레이너 스모크 테스트 (CPU, fp32, 보상 모델 stub)

  1) loss_equal   Phase 5 를 시작할 때의 master(BASE_REV)와 지금 작업 트리를 임시 폴더에 꺼내, 같은 초소형 가중치 · fixture ·
                  인자로 심화 트레이너 6개(LoRA · DPO · distillation · GRPO · PPO · agent RL)를 몇 step 씩 돌리고
                  step 별 로그 줄(시간 항목 제외)이 완전히 같은지 비교한다. 심화 트레이너는 옮기고 언어만 정리한다(D-3) —
                  학습 로직이 그대로인지 확인하는 기준선이다. 외부 보상 모델은 tests/advanced_runner.py 의 stub 으로 바꿔 끼운다.

실행: .venv/bin/python tests/smoke_advanced.py
"""
import os
import re
import sys
import math
import subprocess
import tempfile
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from smoke_train import export_worktree
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import save_weights

BASE_REV = '81bb2fd782997fc1cac75c9bb51859b334292788'  # Phase 5 를 시작할 때의 master: 심화 트레이너를 옮기기 전
RUNNER = os.path.join(ROOT, 'tests', 'advanced_runner.py')
HIDDEN, LAYERS = 64, 2
TIME_RE = re.compile(r',\s*epoch_time: [0-9.]+min')  # 실행 시간은 매번 다르므로 비교에서 뺀다
NUMBER_RE = re.compile(r'-?\d+\.\d+|nan|inf')


def fixture(name):
    return os.path.join(ROOT, 'tests', 'fixtures', name)


# 학습률은 기본값(DPO 4e-8, RL 3e-7 등)보다 크게 준다: 그래야 2번째 step 부터 로그에 업데이트 결과가 드러나 로직 변화가 보인다
COMMON = ['--device', 'cpu', '--num_workers', '0', '--epochs', '1', '--batch_size', '2', '--learning_rate', '1e-3',
          '--log_interval', '1', '--save_interval', '1000']
MODEL = ['--hidden_size', str(HIDDEN), '--num_hidden_layers', str(LAYERS)]
CASES = {  # 이름: (트레이너 파일, 인자). 가중치는 out/full_sft_64.pth (distillation 의 teacher 는 out/teacher_64.pth)에서 시작한다
    'lora': ('train_lora.py', MODEL + ['--max_seq_len', '128', '--data_path', fixture('sft_tiny.jsonl'), '--lora_name', 'lora_smoke']),
    'dpo': ('train_dpo.py', MODEL + ['--batch_size', '1', '--max_seq_len', '128', '--data_path', fixture('dpo_tiny.jsonl')]),
    'distillation': ('train_distillation.py', ['--student_hidden_size', str(HIDDEN), '--student_num_layers', str(LAYERS),
                                               '--teacher_hidden_size', str(HIDDEN), '--teacher_num_layers', str(LAYERS), '--teacher_use_moe', '0',
                                               '--from_teacher_weight', 'teacher', '--max_seq_len', '128', '--data_path', fixture('sft_tiny.jsonl')]),
    'grpo': ('train_grpo.py', MODEL + ['--max_seq_len', '64', '--max_gen_len', '16', '--num_generations', '2', '--data_path', fixture('rlaif_tiny.jsonl')]),
    'ppo': ('train_ppo.py', MODEL + ['--max_seq_len', '64', '--max_gen_len', '16', '--data_path', fixture('rlaif_tiny.jsonl')]),
    'agent': ('train_agent.py', MODEL + ['--max_seq_len', '256', '--max_gen_len', '16', '--num_generations', '2', '--data_path', fixture('agent_tiny.jsonl')]),
}


def export_rev(dst, rev):
    archive = subprocess.run(['git', '-C', ROOT, 'archive', rev], capture_output=True, check=True).stdout
    os.makedirs(dst)
    subprocess.run(['tar', '-x', '-C', dst], input=archive, check=True)
    return dst


def put_weights(roots):
    # 두 트리에 같은 초소형 랜덤 가중치를 넣는다: full_sft (모든 트레이너의 시작점), teacher (distillation 용, seed 만 다르다)
    config = MiniMindConfig(hidden_size=HIDDEN, num_hidden_layers=LAYERS)
    for weight, seed in (('full_sft', 0), ('teacher', 1)):
        torch.manual_seed(seed)
        model = MiniMindForCausalLM(config)
        for root in roots:
            os.makedirs(os.path.join(root, 'out'), exist_ok=True)
            save_weights(model, config, os.path.join(root, 'out'), weight, tokenizer_path=os.path.join(root, 'model'))


def trainer_path(root, name):
    return os.path.join(root, 'trainer', name)


def run_trainer(root, case):
    name, args = CASES[case]
    # 옮기기 전 트레이너는 cwd 기준 상대 경로('../out', '../checkpoints')를 쓰므로 trainer/ 에서 실행한다
    proc = subprocess.run([sys.executable, RUNNER, root, trainer_path(root, name), *COMMON, *args],
                          cwd=os.path.join(root, 'trainer'), capture_output=True, text=True)
    assert proc.returncode == 0, f'{case} ({root}) 실패:\n{proc.stderr[-3000:]}'
    lines = [TIME_RE.sub('', line) for line in proc.stdout.splitlines() if line.startswith('Epoch:[')]
    numbers = [x for line in lines for x in NUMBER_RE.findall(line)]
    assert lines and all(math.isfinite(float(x)) for x in numbers), f'{case}: 로그가 없거나 NaN/inf\n{proc.stdout[-2000:]}'
    return lines


def loss_equal():
    with tempfile.TemporaryDirectory() as tmp:
        base = export_rev(os.path.join(tmp, 'base'), BASE_REV)
        work = export_worktree(os.path.join(tmp, 'work'))
        put_weights([base, work])
        for case in CASES:
            expected, actual = run_trainer(base, case), run_trainer(work, case)
            assert expected == actual, f'{case}: 로그가 원본과 다름\n원본: {expected}\n현재: {actual}'
            print(f'[loss_equal] {case}: {len(actual)} step 일치 — {actual[-1][:110]}')


if __name__ == '__main__':
    loss_equal()
    print('OK')
