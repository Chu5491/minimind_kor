"""
smoke_train.py — 학습 스모크 테스트 (CPU, fp32)

  1) loss_equal      원본(upstream 7ba28a9)과 현재 작업 트리를 임시 폴더에 꺼내 같은 인자로
                     train_pretrain.py → train_full_sft.py 를 실행하고 step 별 loss 가 완전히 같은지 비교한다.
                     학습 코드를 리팩토링해도 순전파 → loss → 역전파 → optimizer step 결과가 그대로인지 확인하는 기준선이다.
                     토크나이저는 Phase 4 에서 한/영으로 바뀌었으므로 원본 사본에도 지금 토크나이저를 넣어 코드만 비교한다.
  2) any_cwd         저장소 루트에서 `python trainer/train_*.py` 로 실행해도 같은 loss 로, 저장소의 out/ · checkpoints/ 에 저장되는가
  3) custom_save_dir 다른 --save_dir 에 저장한 pretrain 가중치를 SFT 가 같은 --save_dir 에서 불러오는가
  4) eval_any_cwd    eval_llm.py 를 저장소 루트가 아닌 곳에서 실행해도 out/ 의 SFT 가중치로 생성까지 끝나는가
  5) mps_amp         (MPS 가 있을 때만) bf16 autocast, float16 → bfloat16 대체, MPS 에서 초소형 pretrain 의 loss 가 유한한가
  6) no_globals      코어 트레이너의 train_epoch 가 args · model · optimizer 같은 전역 변수를 읽지 않는가 (모두 인자로 받는가)
  7) swanlab_flag    --use_swanlab / --swanlab_project 와 이전 이름 --use_wandb / --wandb_project 가 같은 설정으로 읽히는가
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
import importlib.util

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
    for name in ('tokenizer.json', 'tokenizer_config.json'):  # 원본 코드 + 지금 토크나이저: 학습 코드의 차이만 남긴다
        shutil.copy2(os.path.join(ROOT, 'model', name), os.path.join(dst, 'model', name))
    return dst


def export_worktree(dst):
    # 커밋 여부와 상관없이 지금 작업 트리의 파일(.gitignore 대상 제외)을 복사한다
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard'],
                           capture_output=True, text=True, check=True).stdout.splitlines()
    for rel in files:
        if os.path.isfile(os.path.join(ROOT, rel)):
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copy2(os.path.join(ROOT, rel), os.path.join(dst, rel))
    return dst


def run(cwd, script, args):
    proc = subprocess.run([sys.executable, script, *args], cwd=cwd, capture_output=True, text=True)
    assert proc.returncode == 0, f'{script} 실패 (cwd={cwd}):\n{proc.stderr[-3000:]}'
    losses = [float(m.group(1)) for line in proc.stdout.splitlines() if (m := LOSS_RE.search(line))]
    assert losses and all(math.isfinite(x) for x in losses), f'{script}: loss 로그가 없거나 NaN/inf\n{proc.stdout[-2000:]}'
    return losses


def train_pipeline(root, cwd, extra=()):
    # cwd 에서 root 의 pretrain → SFT 를 차례로 실행하고 두 단계의 loss 목록을 돌려준다
    trainer_dir = os.path.relpath(os.path.join(root, 'trainer'), cwd)
    pretrain = run(cwd, os.path.join(trainer_dir, 'train_pretrain.py'), PRETRAIN_ARGS + list(extra))
    sft = run(cwd, os.path.join(trainer_dir, 'train_full_sft.py'), SFT_ARGS + list(extra))
    return pretrain, sft


def loss_equal():
    with tempfile.TemporaryDirectory() as tmp:
        base = export_baseline(os.path.join(tmp, 'baseline'))
        cur = export_worktree(os.path.join(tmp, 'current'))
        expected = train_pipeline(base, os.path.join(base, 'trainer'))
        got = train_pipeline(cur, os.path.join(cur, 'trainer'))
        for stage, base_losses, cur_losses in zip(('pretrain', 'sft'), expected, got):
            assert base_losses == cur_losses, f'{stage} loss 불일치\n  baseline: {base_losses}\n  current : {cur_losses}'
            print(f'[loss_equal] {stage}: {len(cur_losses)} step loss 일치, 첫 step {cur_losses[0]:.4f} → 마지막 step {cur_losses[-1]:.4f}')


def any_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        ref = export_worktree(os.path.join(tmp, 'from_trainer'))
        cur = export_worktree(os.path.join(tmp, 'from_root'))
        expected = train_pipeline(ref, os.path.join(ref, 'trainer'))
        got = train_pipeline(cur, cur)  # cwd = 저장소 루트
        assert got == expected, f'저장소 루트에서 실행한 loss 가 다름\n  trainer/: {expected}\n  root    : {got}'
        for rel in ('out/pretrain_64.pth', 'out/full_sft_64.pth', 'checkpoints/pretrain_64_resume.pth'):
            assert os.path.exists(os.path.join(cur, rel)), f'저장소 안에 {rel} 가 없음'
        assert not os.path.exists(os.path.join(tmp, 'out')), '저장소 밖(cwd 의 ../out)에 저장됨'
        print('[any_cwd] 저장소 루트에서 실행: loss 동일, out/ · checkpoints/ 저장 위치 동일')


def custom_save_dir():
    with tempfile.TemporaryDirectory() as tmp:
        cur = export_worktree(os.path.join(tmp, 'current'))
        out = os.path.join(tmp, 'custom_out')
        train_pipeline(cur, os.path.join(cur, 'trainer'), extra=['--save_dir', out])
        for name in ('pretrain_64.pth', 'full_sft_64.pth'):
            assert os.path.exists(os.path.join(out, name)), f'--save_dir 에 {name} 가 없음'
        print('[custom_save_dir] SFT 가 --save_dir 의 pretrain 가중치를 불러와 학습')


def eval_any_cwd():
    with tempfile.TemporaryDirectory() as tmp:
        cur = export_worktree(os.path.join(tmp, 'current'))
        train_pipeline(cur, os.path.join(cur, 'trainer'))
        proc = subprocess.run([sys.executable, os.path.join(cur, 'eval_llm.py'), '--weight', 'full_sft', '--hidden_size', '64',
                               '--num_hidden_layers', '2', '--device', 'cpu', '--max_new_tokens', '4'],
                              cwd=os.path.join(cur, 'trainer'), input='0\n', capture_output=True, text=True)
        assert proc.returncode == 0 and '[Speed]' in proc.stdout, f'eval_llm.py 실패:\n{proc.stderr[-3000:]}'
        print(f"[eval_any_cwd] trainer/ 에서 eval_llm.py 실행: 프롬프트 {proc.stdout.count('[Speed]')}개 생성 완료")


def mps_amp():
    import torch
    if not torch.backends.mps.is_available():
        print('[mps_amp] SKIP: MPS 를 쓸 수 없는 환경')
        return
    sys.path.insert(0, ROOT)
    from trainer.trainer_utils import autocast_context, resolve_dtype
    from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
    assert resolve_dtype('float16', 'mps') == 'bfloat16', 'MPS 에서 float16 이 bfloat16 으로 바뀌지 않음'
    model = MiniMindForCausalLM(MiniMindConfig(hidden_size=64, num_hidden_layers=2)).to('mps')
    input_ids = torch.randint(0, model.config.vocab_size, (2, 16), device='mps')  # [B, T]
    with autocast_context('mps', 'bfloat16'):
        logits = model(input_ids).logits  # [B, T, V]
    assert logits.dtype == torch.bfloat16, f'MPS autocast 가 꺼져 있음: logits dtype {logits.dtype}'
    with tempfile.TemporaryDirectory() as tmp:
        cur = export_worktree(os.path.join(tmp, 'current'))
        for dtype in ('bfloat16', 'float16'):
            losses = run(os.path.join(cur, 'trainer'), 'train_pretrain.py', PRETRAIN_ARGS + ['--device', 'mps', '--dtype', dtype])
            print(f'[mps_amp] --device mps --dtype {dtype}: {len(losses)} step, 마지막 loss {losses[-1]:.4f}')


CORE_TRAINERS = ('train_pretrain', 'train_full_sft')


def load_trainer(name):
    # 트레이너 파일을 모듈로 불러온다 (__main__ 블록은 실행되지 않는다)
    spec = importlib.util.spec_from_file_location(name, os.path.join(ROOT, 'trainer', f'{name}.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def no_globals():
    # co_names 에는 함수가 읽는 전역 이름(과 속성 이름)이 들어 있다. 인자로 받은 이름은 co_varnames 쪽에 있다
    banned = {'args', 'model', 'optimizer', 'scaler', 'autocast_ctx', 'lm_config', 'wandb'}
    for name in CORE_TRAINERS:
        used = banned & set(load_trainer(name).train_epoch.__code__.co_names)
        assert not used, f'{name}.train_epoch 가 전역 변수를 읽음: {sorted(used)}'
    print(f'[no_globals] {", ".join(CORE_TRAINERS)}: train_epoch 가 전역 {sorted(banned)} 를 읽지 않음')


def swanlab_flag():
    for name in CORE_TRAINERS:
        parse_args = load_trainer(name).parse_args
        default = parse_args([])
        new = parse_args(['--use_swanlab', '--swanlab_project', 'p'])
        old = parse_args(['--use_wandb', '--wandb_project', 'p'])
        assert default.use_swanlab is False, f'{name}: 기본값이 꺼져 있지 않음'
        assert (new.use_swanlab, new.swanlab_project) == (old.use_swanlab, old.swanlab_project) == (True, 'p'), f'{name}: 플래그 별칭 불일치'
    print(f'[swanlab_flag] {", ".join(CORE_TRAINERS)}: --use_swanlab 과 --use_wandb(이전 이름)가 같은 설정')


CASES = [loss_equal, any_cwd, custom_save_dir, eval_any_cwd, mps_amp, no_globals, swanlab_flag]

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
