"""
smoke_pipeline.py — data_pipeline 스모크 테스트 (네트워크 없이, 작은 가짜 데이터로)

  1) clean      normalize_text (NFC · 제어 문자 · 공백) · hangul_ratio · split_chunks (길이 제한, 내용 보존)
  2) pretrain   collect_chunks 가 짧은 문서 · 한글이 적은 문서 · 중복을 거르고 목표 글자 수에서 멈추는가
  3) sft        to_conversation / convert 가 Alpaca 형식을 대화로 바꾸고 빈 항목 · 중복을 거르는가
  4) formats    만든 줄을 dataset/lm_dataset.py 의 PretrainDataset · SFTDataset 이 그대로 읽는가

실행: .venv/bin/python tests/smoke_pipeline.py
"""
import os
import sys
import json
import tempfile
import unicodedata

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'data_pipeline'))
from clean import normalize_text, hangul_ratio, split_chunks, dedup_key
from build_pretrain import collect_chunks, MIN_DOC_CHARS
from build_sft import to_conversation, convert


def check_clean():
    nfd = unicodedata.normalize('NFD', '한국어 문장')
    assert nfd != '한국어 문장' and normalize_text(nfd) == '한국어 문장', 'NFD 한글이 NFC 로 합쳐지지 않음'
    assert normalize_text('a\x07b \t  c\r\nd  \n\n\n\ne ') == 'ab c\nd\n\ne', '제어 문자 · 공백 정리 실패'
    assert hangul_ratio('한국어abc') == 0.5 and hangul_ratio('123 !!') == 0.0
    text = '첫 문단입니다.\n' + '가' * 1300 + '\n둘째 문단.\n셋째 문단.'
    chunks = split_chunks(text, 512)
    assert all(len(c) <= 512 for c in chunks), '조각이 max_chars 를 넘음'
    assert ''.join(c.replace('\n', '') for c in chunks) == text.replace('\n', ''), '조각을 이으면 원문과 달라짐'
    assert not any(c.endswith('\n') or c.startswith('\n') for c in chunks)
    print(f'[clean] NFC · 공백 정리 · hangul_ratio · split_chunks({len(chunks)}조각, 최대 {max(map(len, chunks))}글자) 확인')


def check_pretrain():
    long_ko = '한국어 위키 문서의 문단입니다. ' * 20                      # 약 340 글자
    rows = [{'text': long_ko}, {'text': long_ko},                          # 중복
            {'text': '짧은 글'},                                           # MIN_DOC_CHARS 미만
            {'text': 'English only paragraph about history. ' * 10},       # 한글 비율 0
            {'text': '두 번째 ' + long_ko}]
    seen = set()
    chunks, chars, docs = collect_chunks(rows, budget_chars=10_000, seen=seen, min_hangul=0.5)
    assert len(chunks) == 2 and docs == 3, f'거르기 결과가 다름: chunks={len(chunks)}, docs={docs}'
    assert len('짧은 글') < MIN_DOC_CHARS
    limited, limited_chars, _ = collect_chunks([{'text': long_ko}, {'text': '세 번째 ' + long_ko}], budget_chars=100, seen=set())
    assert len(limited) == 1 and limited_chars >= 100, '목표 글자 수에서 멈추지 않음'
    print(f'[pretrain] 중복 · 짧은 문서 · 비한국어 문서 제거, 목표 글자 수에서 멈춤 확인 (조각 {len(chunks)}개)')


def check_sft():
    conv = to_conversation('번역해 줘', 'hello', '안녕')
    assert conv['conversations'] == [{'role': 'user', 'content': '번역해 줘\n\nhello'}, {'role': 'assistant', 'content': '안녕'}]
    assert to_conversation('질문', '', '   ') is None, '빈 답변이 걸러지지 않음'
    rows = [{'instruction': '질문', 'output': '답'}, {'instruction': '질문', 'output': '답'},
            {'instruction': 'Q', 'input': 'ctx', 'output': 'A'}, {'instruction': '', 'output': '답'}]
    converted = convert(rows, set())
    assert len(converted) == 2, f'중복 · 빈 instruction 이 걸러지지 않음: {len(converted)}개'
    print(f'[sft] Alpaca → 대화 변환, input 붙이기, 빈 항목 · 중복 제거 확인 ({len(converted)}개)')


def check_formats():
    from transformers import AutoTokenizer
    from dataset.lm_dataset import PretrainDataset, SFTDataset
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT, 'model'))
    chunks, _, _ = collect_chunks([{'text': '사전학습 문장입니다. ' * 30}], budget_chars=10_000, seen=set())
    conversations = convert([{'instruction': '하늘은 왜 파래?', 'output': '빛이 산란되기 때문입니다.'}], set())
    with tempfile.TemporaryDirectory() as tmp:
        pretrain_path, sft_path = os.path.join(tmp, 'p.jsonl'), os.path.join(tmp, 's.jsonl')
        with open(pretrain_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps({'text': chunks[0]}, ensure_ascii=False) + '\n')
        with open(sft_path, 'w', encoding='utf-8') as f:
            f.write(json.dumps(conversations[0], ensure_ascii=False) + '\n')
        input_ids, labels = PretrainDataset(pretrain_path, tokenizer, max_length=64)[0]
        assert input_ids.shape == labels.shape == (64,)
        sft_ids, sft_labels = SFTDataset(sft_path, tokenizer, max_length=128)[0]
        assert (sft_labels != -100).sum() > 0, 'SFT label 에 assistant 구간이 없음'
    print(f'[formats] PretrainDataset → [64], SFTDataset → assistant 구간 label {(sft_labels != -100).sum().item()} 토큰')


if __name__ == '__main__':
    check_clean()
    check_pretrain()
    check_sft()
    check_formats()
    print('OK')
