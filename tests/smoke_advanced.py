"""
smoke_advanced.py — 심화 트레이너 스모크 테스트 (CPU, fp32, 보상 모델 stub)

  1) loss_equal   Phase 5 를 시작할 때의 master(BASE_REV)와 지금 작업 트리를 임시 폴더에 꺼내, 같은 초소형 가중치 · fixture ·
                  인자로 심화 트레이너 6개(LoRA · DPO · distillation · GRPO · PPO · agent RL)를 몇 step 씩 돌리고
                  step 별 로그 줄(시간 항목 제외)이 완전히 같은지 비교한다. 심화 트레이너는 옮기고 언어만 정리한다(D-3) —
                  학습 로직이 그대로인지 확인하는 기준선이다. 외부 보상 모델은 tests/advanced_runner.py 의 stub 으로 바꿔 끼운다.
                  마지막에 저장한 가중치도 원본과 같아야 하고, 전체 가중치(LoRA 어댑터 제외)에는 토크나이저 사이드카가 있어야 한다.
  2) any_cwd      심화 트레이너 6개와 rollout_engine 이 trainer/advanced/ 에 있고, 저장소 루트에서 실행해도
                  같은 로그로 저장소의 out/ · checkpoints/ 에 저장하는가
  3) rl_split     DPO · RLAIF · agent RL Dataset 은 dataset/rl_dataset.py, 보상 모델 · 반복 패널티는
                  trainer/advanced/rl_utils.py 에만 있고, fixture 를 읽어 기대한 형태를 내는가
  4) infra        코어 트레이너와 같은 인프라: --use_swanlab / --swanlab_project (이전 이름 --use_wandb / --wandb_project 도 동작),
                  torch.cuda.amp 대신 trainer_utils.autocast_context, MPS 가 있으면 MPS 에서 float16 요청(→ bfloat16)으로 학습
  5) inputs_ko_en 학습 중 모델에 들어가는 마지막 중국어가 없어졌는가: trainer/advanced/ 에 한자가 없고, 보상 모델 문맥 문장은 영어,
                  agent RL 도구의 오류 · 날씨 · 번역 모의 데이터는 한국어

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
SAVED = {'lora': 'lora_smoke', 'dpo': 'dpo', 'distillation': 'full_dist', 'grpo': 'grpo', 'ppo': 'ppo_actor', 'agent': 'agent'}  # out/{이름}_64.pth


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
    # Phase 5b 부터 심화 트레이너는 trainer/advanced/ 에 있다. 원본(BASE_REV) 트리에는 trainer/ 에 있다
    moved = os.path.join(root, 'trainer', 'advanced', name)
    return moved if os.path.exists(moved) else os.path.join(root, 'trainer', name)


def run_trainer(root, case, cwd=None, extra=()):
    name, args = CASES[case]
    # 옮기기 전 트레이너는 cwd 기준 상대 경로('../out', '../checkpoints')를 쓰므로 기본으로 trainer/ 에서 실행한다
    proc = subprocess.run([sys.executable, RUNNER, root, trainer_path(root, name), *COMMON, *args, *extra],
                          cwd=cwd or os.path.join(root, 'trainer'), capture_output=True, text=True)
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
            weight = f'{SAVED[case]}_{HIDDEN}'
            base_w, work_w = (torch.load(os.path.join(r, 'out', f'{weight}.pth')) for r in (base, work))
            assert base_w.keys() == work_w.keys() and all(torch.equal(base_w[k], work_w[k]) for k in base_w), f'{case}: 저장한 가중치가 원본과 다름'
            sidecar = os.path.exists(os.path.join(work, 'out', f'{weight}.json'))
            assert sidecar or case == 'lora', f'{case}: out/{weight}.pth 옆에 토크나이저 사이드카(.json)가 없음'
            print(f'[loss_equal] {case}: {len(actual)} step 일치, out/{weight}.pth 동일{" + 사이드카" if sidecar else ""} — {actual[-1][:90]}')


def any_cwd():
    # 옮긴 심화 트레이너는 어디서 실행하든 저장소 루트 기준 out/ · checkpoints/ 에 저장해야 한다 (--save_dir 기본값 · resume 경로)
    moved = ['train_lora.py', 'train_dpo.py', 'train_distillation.py', 'train_grpo.py', 'train_ppo.py', 'train_agent.py', 'rollout_engine.py']
    left = [n for n in moved if os.path.exists(os.path.join(ROOT, 'trainer', n))]
    missing = [n for n in moved if not os.path.exists(os.path.join(ROOT, 'trainer', 'advanced', n))]
    assert not left and not missing, f'trainer/ 에 남은 파일 {left}, trainer/advanced/ 에 없는 파일 {missing}'
    with tempfile.TemporaryDirectory() as tmp:
        work = export_worktree(os.path.join(tmp, 'work'))
        put_weights([work])
        from_trainer_dir = run_trainer(work, 'dpo')
        from_root = run_trainer(work, 'dpo', cwd=work)
        assert from_root == from_trainer_dir, 'cwd 에 따라 DPO 로그가 다름'
        saved = [p for p in ('out/dpo_64.pth', 'checkpoints/dpo_64_resume.pth') if os.path.exists(os.path.join(work, p))]
        assert len(saved) == 2, f'저장소 루트 기준 저장 위치에 파일이 없음: {saved}'
    print(f'[any_cwd] 심화 트레이너 {len(moved) - 1}개 + rollout_engine 이 trainer/advanced/ 에 있음, '
          f'저장소 루트에서 실행해도 같은 로그 · {", ".join(saved)} 에 저장')


def rl_split():
    import dataset.lm_dataset as lm_dataset
    import trainer.trainer_utils as trainer_utils
    from transformers import AutoTokenizer
    from dataset.rl_dataset import DPODataset, RLAIFDataset, AgentRLDataset
    from trainer.advanced.rl_utils import LMForRewardModel, rep_penalty
    left = [n for n in ('DPODataset', 'RLAIFDataset', 'AgentRLDataset') if hasattr(lm_dataset, n)]
    left += [n for n in ('LMForRewardModel', 'rep_penalty') if hasattr(trainer_utils, n)]
    assert not left, f'코어 모듈에 남은 RL 전용 이름: {left}'
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
    dpo = DPODataset(fixture('dpo_tiny.jsonl'), tokenizer, max_length=64)[0]
    assert dpo['x_chosen'].shape == dpo['mask_rejected'].shape == (63,) and dpo['mask_chosen'].sum() > 0, 'DPO 샘플 형태'
    prompt = RLAIFDataset(fixture('rlaif_tiny.jsonl'), tokenizer)[0]['prompt']
    assert '<|im_start|>assistant\n' in prompt, 'RLAIF prompt 가 assistant 생성 위치에서 끝나지 않음'
    agent = AgentRLDataset(fixture('agent_tiny.jsonl'), tokenizer)[0]
    assert agent['tools'][0]['function']['name'] == 'calculate_math' and agent['gt'] == ['84'] and agent['messages'][-1]['role'] == 'user'
    assert rep_penalty('하나 둘 셋 하나 둘 셋 하나 둘 셋') > 0, '반복된 3-gram 에 패널티가 없음'
    assert rep_penalty('서로 다른 단어 네 개') == 0, '반복이 없는데 패널티가 있음'
    print(f"[rl_split] dataset/rl_dataset.py (DPO [63] · RLAIF prompt · agent tools/gt), "
          f"trainer/advanced/rl_utils.py ({LMForRewardModel.__name__} · rep_penalty), 코어 모듈에는 남지 않음")


def infra():
    for name, _ in CASES.values():
        path = trainer_path(ROOT, name)
        help_text = subprocess.run([sys.executable, path, '--help'], capture_output=True, text=True).stdout
        missing = [f for f in ('--use_swanlab', '--use_wandb', '--swanlab_project', '--wandb_project') if f not in help_text]
        assert not missing, f'{name}: --help 에 없는 플래그 {missing}'
        with open(path, encoding='utf-8') as f:
            source = f.read()
        assert 'torch.cuda.amp' not in source and 'autocast_context(' in source, f'{name}: AMP 가 trainer_utils.autocast_context 를 거치지 않음'
    if not torch.backends.mps.is_available():
        print('[infra] 6개 트레이너: swanlab 플래그(+ 이전 이름) · autocast_context 확인, MPS 없음 → MPS 학습은 건너뜀')
        return
    with tempfile.TemporaryDirectory() as tmp:
        work = export_worktree(os.path.join(tmp, 'work'))
        put_weights([work])
        lines = run_trainer(work, 'dpo', extra=['--device', 'mps', '--dtype', 'float16'])
    print(f'[infra] 6개 트레이너: swanlab 플래그(+ 이전 이름) · autocast_context 확인, DPO 가 MPS(float16 → bfloat16)에서 {len(lines)} step 학습')


def inputs_ko_en():
    han = re.compile(f'[{chr(0x4E00)}-{chr(0x9FFF)}]')  # CJK 통합 한자
    for name in sorted(os.listdir(os.path.join(ROOT, 'trainer', 'advanced'))):
        if name.endswith('.py'):
            with open(os.path.join(ROOT, 'trainer', 'advanced', name), encoding='utf-8') as f:
                assert not han.search(f.read()), f'trainer/advanced/{name} 에 한자가 남음'
    from trainer.advanced.rl_utils import LMForRewardModel
    import trainer.advanced.train_agent as agent
    seen = {}

    class FakeRewardBackbone:  # 실제 보상 모델 대신, get_score 가 받은 입력만 기록한다
        def get_score(self, tokenizer, messages):
            seen['context'] = messages[0]['content']
            return 9.0

    reward = LMForRewardModel.__new__(LMForRewardModel)  # __init__ (모델 다운로드)을 건너뛴다
    reward.model, reward.tokenizer = FakeRewardBackbone(), None
    history = [{'role': 'user', 'content': '안녕?'}, {'role': 'assistant', 'content': '안녕하세요.'}, {'role': 'user', 'content': '이름이 뭐야?'}]
    assert reward.get_score(history, '저는 minimind 입니다.') == 3.0, '점수가 [-3, 3] 으로 잘리지 않음'
    assert 'Above is the conversation history. My new question is:' in seen['context'], seen['context']
    assert agent.execute_tool('없는_도구', {}) == {'error': '알 수 없는 도구: 없는_도구'}
    assert agent.execute_tool('get_current_weather', {'location': '서울'})['condition'] == '맑음'
    assert agent.execute_tool('translate_text', {'text': '안녕 세상', 'target_language': 'english'}) == {'translated_text': 'Hello World'}
    assert agent.execute_tool('get_current_time', {}) == {'datetime': '2025-03-07 15:30:00', 'timezone': 'Asia/Seoul'}
    assert agent.execute_tool('get_exchange_rate', {'from_currency': 'USD', 'to_currency': 'KRW'})['rate'] == 1380.0
    print('[inputs_ko_en] trainer/advanced/ 에 한자 없음, 보상 모델 문맥 문장은 영어, agent 도구 오류 · 날씨 · 번역 데이터는 한국어, 기본 시간대는 Asia/Seoul, 환율은 KRW')


if __name__ == '__main__':
    loss_equal()
    any_cwd()
    rl_split()
    infra()
    inputs_ko_en()
    print('OK')
