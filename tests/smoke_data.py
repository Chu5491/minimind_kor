"""
smoke_data.py — 코어 학습 데이터 경로 스모크 테스트 (한/영 말뭉치 · system 프롬프트 · 기본 max_seq_len)

  1) prompts   pre_processing_chat 이 붙이는 system 프롬프트 10개에 한자가 없고 한국어 5개 · 영어 5개인가,
               이미 system 메시지로 시작하는 대화는 그대로 두는가
  2) defaults  코어 트레이너의 기본 --data_path 가 data_pipeline/manifest.json 에 기록된 말뭉치를 가리키는가
  3) corpus    (dataset/*.jsonl 이 있을 때만) 파일 sha256 이 manifest 와 같은가,
               기본 max_seq_len 에서 앞 SAMPLE_LINES 개 샘플의 MIN_FIT 이상이 잘리지 않는가 (PretrainDataset · SFTDataset 그대로 사용)
  4) advanced  심화 트레이너 6개의 기본 --data_path 가 manifest 의 한/영 데이터를 가리키고, (데이터가 있으면) sha256 이 같고
               기본 max_seq_len 에서 ADVANCED 의 비율 이상이 잘리지 않는가 (트레이너가 쓰는 Dataset 으로 잰다)

실행: .venv/bin/python tests/smoke_data.py
"""
import os
import sys
import json
import random
import tempfile

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'data_pipeline'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset.lm_dataset import pre_processing_chat, PretrainDataset, SFTDataset
from build_pretrain import file_sha256
from smoke_train import load_trainer

MANIFEST = os.path.join(ROOT, 'data_pipeline', 'manifest.json')
SAMPLE_LINES = 2000  # 말뭉치는 이미 섞여 있으므로 앞부분이 곧 무작위 표본이다
MIN_FIT = 0.97       # 전체 말뭉치 측정값: pretrain 384 → 98.8%, sft 768 → 98.6% (한 단계 작은 340 · 640 은 96% 대)
ADVANCED = {  # 심화 트레이너: (manifest section, 최소 비율). 전체 데이터 측정값: dpo 1024 → 74.4%, lora 340 → 97.9%,
              # distillation 768 → 98.6%, grpo · ppo 768 → 100%, agent 1024 → 100%
    'train_dpo': ('dpo', 0.70), 'train_lora': ('lora', 0.95), 'train_distillation': ('sft', 0.97),
    'train_grpo': ('rlaif', 0.99), 'train_ppo': ('rlaif', 0.99), 'train_agent': ('agent_rl', 0.99),
}


def has_han(text):
    return any('一' <= ch <= '鿿' for ch in text)


def has_hangul(text):
    return any('가' <= ch <= '힣' for ch in text)


def check_prompts():
    random.seed(0)
    conversation = [{'role': 'user', 'content': '안녕?'}, {'role': 'assistant', 'content': '안녕하세요.'}]
    prompts = {pre_processing_chat(conversation, add_system_ratio=1.0)[0]['content'] for _ in range(500)}
    korean = [p for p in prompts if has_hangul(p)]
    assert len(prompts) == 10, f'system 프롬프트가 10개가 아님: {len(prompts)}'
    assert not any(has_han(p) for p in prompts), f'한자가 남은 프롬프트: {[p for p in prompts if has_han(p)]}'
    assert len(korean) == 5, f'한국어 프롬프트가 5개가 아님: {korean}'
    with_system = [{'role': 'system', 'content': '당신은 친절한 AI 조수입니다.'}] + conversation
    assert pre_processing_chat(with_system, add_system_ratio=1.0) == with_system, 'system 메시지가 있는데 하나 더 붙음'
    print(f'[prompts] system 프롬프트 {len(prompts)}개 (한국어 {len(korean)} · 영어 {len(prompts) - len(korean)}), 한자 없음, 기존 system 메시지는 그대로')


def check_defaults(manifest):
    seq_lens = {}
    for trainer, section in (('train_pretrain', 'pretrain'), ('train_full_sft', 'sft')):
        args = load_trainer(trainer).parse_args([])
        expected = os.path.join(ROOT, manifest[section]['output'])
        assert os.path.abspath(args.data_path) == expected, f'{trainer}: 기본 data_path {args.data_path} != {expected}'
        seq_lens[section] = args.max_seq_len
    print(f"[defaults] train_pretrain → {manifest['pretrain']['output']} (max_seq_len {seq_lens['pretrain']}), "
          f"train_full_sft → {manifest['sft']['output']} (max_seq_len {seq_lens['sft']})")
    return seq_lens


def check_corpus(manifest, seq_lens):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
    random.seed(0)  # SFTDataset 의 system 프롬프트 · 빈 think 제거가 random 을 쓴다
    for section, dataset_cls in (('pretrain', PretrainDataset), ('sft', SFTDataset)):
        rel = manifest[section]['output']
        path = os.path.join(ROOT, rel)
        if not os.path.exists(path):
            print(f'[corpus] {rel} 없음 → 건너뜀 (data_pipeline/build_{section}.py 로 만든다)')
            continue
        assert file_sha256(path) == manifest[section]['sha256'], f'{rel} 이 manifest 에 기록된 파일과 다름'
        with tempfile.TemporaryDirectory() as tmp:
            head = os.path.join(tmp, 'head.jsonl')
            with open(path, encoding='utf-8') as src, open(head, 'w', encoding='utf-8') as dst:
                for _, line in zip(range(SAMPLE_LINES), src):
                    dst.write(line)
            ds = dataset_cls(head, tokenizer, max_length=seq_lens[section])
            # 마지막 자리가 pad 면 샘플이 max_seq_len 안에 다 들어간 것이다 (넘치면 잘려서 pad 가 없다)
            fit = sum(int(ds[i][0][-1] == tokenizer.pad_token_id) for i in range(len(ds))) / len(ds)
        assert fit >= MIN_FIT, f'{section}: max_seq_len {seq_lens[section]} 안에 들어가는 샘플이 {fit:.1%} (< {MIN_FIT:.0%})'
        print(f'[corpus] {section}: sha256 이 manifest 와 같음, 앞 {len(ds)}개 중 {fit:.1%} 가 max_seq_len {seq_lens[section]} 안에 들어감')


def advanced_defaults(name):
    # 심화 트레이너는 parse_args 함수가 없어 소스의 add_argument 기본값을 ast 로 읽는다
    import ast
    with open(os.path.join(ROOT, 'trainer', 'advanced', f'{name}.py'), encoding='utf-8') as f:
        tree = ast.parse(f.read())
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, 'attr', '') == 'add_argument' and node.args and isinstance(node.args[0], ast.Constant):
            default = next((k.value for k in node.keywords if k.arg == 'default'), None)
            if node.args[0].value == '--max_seq_len':
                found['max_seq_len'] = default.value
            elif node.args[0].value == '--data_path':  # os.path.join(ROOT_DIR, "dataset", "<파일>")
                found['data_path'] = '/'.join(arg.value for arg in default.args[1:])
    return found


def advanced_fit(name, path, tokenizer, max_len):
    # 트레이너가 쓰는 Dataset 으로 만든 샘플 중 max_len 안에 다 들어가는 비율
    from dataset.rl_dataset import DPODataset, RLAIFDataset, AgentRLDataset
    pad = tokenizer.pad_token_id
    if name == 'train_dpo':  # chosen · rejected 둘 다 끝이 padding 이면 잘리지 않은 것
        ds = DPODataset(path, tokenizer, max_length=max_len)
        return [ds[i]['y_chosen'][-1] == pad and ds[i]['y_rejected'][-1] == pad for i in range(len(ds))]
    if name in ('train_lora', 'train_distillation'):
        ds = SFTDataset(path, tokenizer, max_length=max_len)
        return [ds[i][0][-1] == pad for i in range(len(ds))]
    if name in ('train_grpo', 'train_ppo'):
        ds = RLAIFDataset(path, tokenizer)
        return [len(tokenizer(ds[i]['prompt']).input_ids) <= max_len for i in range(len(ds))]
    ds = AgentRLDataset(path, tokenizer)
    return [len(tokenizer.apply_chat_template(ds[i]['messages'], tools=ds[i]['tools'], tokenize=True, add_generation_prompt=True)) <= max_len
            for i in range(len(ds))]


def check_advanced(manifest):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
    random.seed(0)
    for name, (section, min_fit) in ADVANCED.items():
        defaults = advanced_defaults(name)
        assert defaults['data_path'] == manifest[section]['output'], f"{name}: 기본 data_path {defaults['data_path']} != {manifest[section]['output']}"
        path = os.path.join(ROOT, manifest[section]['output'])
        if not os.path.exists(path):
            print(f"[advanced] {name}: {manifest[section]['output']} 없음 → 길이 검사 건너뜀")
            continue
        assert file_sha256(path) == manifest[section]['sha256'], f'{path} 가 manifest 에 기록된 파일과 다름'
        with tempfile.TemporaryDirectory() as tmp:
            head = os.path.join(tmp, 'head.jsonl')
            with open(path, encoding='utf-8') as src, open(head, 'w', encoding='utf-8') as dst:
                for _, line in zip(range(SAMPLE_LINES), src):
                    dst.write(line)
            fits = advanced_fit(name, head, tokenizer, defaults['max_seq_len'])
        fit = sum(map(bool, fits)) / len(fits)
        assert fit >= min_fit, f'{name}: max_seq_len {defaults["max_seq_len"]} 안에 들어가는 샘플이 {fit:.1%} (< {min_fit:.0%})'
        print(f"[advanced] {name} → {manifest[section]['output']}: 앞 {len(fits)}개 중 {fit:.1%} 가 max_seq_len {defaults['max_seq_len']} 안에 들어감")


if __name__ == '__main__':
    with open(MANIFEST, encoding='utf-8') as f:
        manifest = json.load(f)
    check_prompts()
    seq_lens = check_defaults(manifest)
    check_corpus(manifest, seq_lens)
    check_advanced(manifest)
    print('OK')
