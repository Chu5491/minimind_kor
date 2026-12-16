"""
smoke_tokenizer.py — 토크나이저 스모크 테스트 + ko/en 압축률(chars/token) 측정

  1) special token id 고정: pad=0 <|endoftext|>, bos=1 <|im_start|>, eos=2 <|im_end|>
     (MiniMindConfig 의 bos/eos 기본값, generate 의 eos_token_id=2 와 맞아야 한다)
  2) vocab 크기 == MiniMindConfig.vocab_size (Embedding · lm_head 의 행 수)
  3) round-trip: decode(encode(text)) == text (ko / en / mixed, chat template 포함)
  4) SFT label masking 이 찾는 '<|im_start|>assistant\\n' 토큰열이 template 인코딩 안에 그대로 나타나는가
  5) 압축률 출력: 언어별 문자 수 / 토큰 수 (값이 클수록 한 토큰이 더 많은 글자를 담는다)

실행: .venv/bin/python tests/smoke_tokenizer.py
"""
import os
import sys
import json
from transformers import AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig

TOKENIZER_DIR = os.path.join(ROOT, 'model')
SAMPLES = os.path.join(ROOT, 'tests', 'fixtures', 'tokenizer_samples.json')


def contains(seq, sub):
    return any(seq[i:i + len(sub)] == sub for i in range(len(seq) - len(sub) + 1))


if __name__ == '__main__':
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR)
    cfg = MiniMindConfig()

    ids = (tok.pad_token_id, tok.bos_token_id, tok.eos_token_id)
    assert ids == (0, 1, 2), f'special token id 가 바뀜: pad/bos/eos = {ids}'
    assert (cfg.bos_token_id, cfg.eos_token_id) == (1, 2)
    assert len(tok) == cfg.vocab_size, f'vocab {len(tok)} != config.vocab_size {cfg.vocab_size}'
    print(f'[id] pad/bos/eos = {ids}, vocab = {len(tok)}')

    with open(SAMPLES, encoding='utf-8') as f:
        samples = json.load(f)
    for lang, texts in samples.items():
        chars, tokens = 0, 0
        for text in texts:
            token_ids = tok.encode(text, add_special_tokens=False)
            assert tok.decode(token_ids) == text, f'round-trip 실패 ({lang}): {text[:30]}'
            chars, tokens = chars + len(text), tokens + len(token_ids)
        print(f'[압축률] {lang:5s}: {chars:4d} chars / {tokens:4d} tokens = {chars / tokens:.2f} chars/token')

    messages = [{'role': 'user', 'content': samples['ko'][0]}, {'role': 'assistant', 'content': samples['en'][0]}]
    prompt = tok.apply_chat_template(messages, tokenize=False)
    prompt_ids = tok(prompt).input_ids
    assert tok.decode(prompt_ids) == prompt, 'chat template round-trip 실패'
    assistant_ids = tok(f'{tok.bos_token}assistant\n', add_special_tokens=False).input_ids  # SFTDataset.bos_id 와 같은 방식
    assert contains(prompt_ids, assistant_ids), 'chat template 안에서 assistant 시작 토큰열을 찾지 못함'
    print(f'[template] round-trip 일치, assistant 시작 토큰열 {assistant_ids} 확인')
    print('OK')
