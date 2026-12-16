"""
build_sft.py — 한/영 SFT(지시 따르기) 대화 데이터 만들기 → dataset/sft_ko_en.jsonl
               (한 줄 = {"conversations": [{"role": "user", ...}, {"role": "assistant", ...}]})

출처 (revision 고정, 샘플 수 기준 ko:en = 7:3):
  ko  beomi/KoAlpaca-v1.1a   전부 사용      라이선스: 데이터셋 카드 · README 에 표기 없음 (2026-12-16 확인)
  en  yahma/alpaca-cleaned   섞어서 일부    CC BY 4.0

과정: instruction(+input) → user, output → assistant 로 바꾸기 → 정제(NFC · 제어 문자 · 공백)
      → 빈 대화 · 완전 중복 제거 → 한국어 전부 + 영어는 7:3 이 되도록 → 전체 섞기 → 저장 → manifest 기록
system 메시지는 넣지 않는다: 학습 때 dataset/lm_dataset.py 의 pre_processing_chat 이 일정 확률로 붙인다.

실행: python data_pipeline/build_sft.py
"""
import os
import sys
import json
import random
import argparse
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean import normalize_text, dedup_key
from build_pretrain import ROOT, file_sha256, write_manifest

KO_SHARE = 0.7
SOURCES = {
    'ko': dict(path='beomi/KoAlpaca-v1.1a', revision='03d3122c530b1e47195c08a3d851eeadddad9689',
               license='표기 없음 (데이터셋 카드 · README 에 라이선스가 없음, 2026-12-16 확인)'),
    'en': dict(path='yahma/alpaca-cleaned', revision='12567cabf869d7c92e573c7c783905fc160e9639', license='CC BY 4.0'),
}


def to_conversation(instruction, input_text, output):
    # Alpaca 형식(instruction, input, output) → 대화 한 쌍. input 이 있으면 instruction 아래에 빈 줄을 두고 붙인다
    instruction, input_text, output = normalize_text(instruction), normalize_text(input_text or ''), normalize_text(output)
    if not instruction or not output:
        return None
    user = f'{instruction}\n\n{input_text}' if input_text else instruction
    return {'conversations': [{'role': 'user', 'content': user}, {'role': 'assistant', 'content': output}]}


def convert(rows, seen):
    conversations = []
    for row in rows:
        conversation = to_conversation(row['instruction'], row.get('input', ''), row['output'])
        if conversation is None:
            continue
        user, assistant = (m['content'] for m in conversation['conversations'])
        key = dedup_key(f'{user}\n{assistant}')
        if key in seen:
            continue
        seen.add(key)
        conversations.append(conversation)
    return conversations


def main():
    parser = argparse.ArgumentParser(description="한/영 SFT 대화 데이터 만들기")
    parser.add_argument('--out', type=str, default=os.path.join(ROOT, 'dataset', 'sft_ko_en.jsonl'), help="결과 jsonl 경로")
    parser.add_argument('--manifest', type=str, default=os.path.join(ROOT, 'data_pipeline', 'manifest.json'), help="기록을 남길 manifest 경로")
    parser.add_argument('--seed', type=int, default=42, help="섞기 seed")
    args = parser.parse_args()

    seen, report = set(), {}
    ko_rows = load_dataset(SOURCES['ko']['path'], revision=SOURCES['ko']['revision'], split='train')
    ko = convert(ko_rows, seen)
    en_rows = load_dataset(SOURCES['en']['path'], revision=SOURCES['en']['revision'], split='train').shuffle(seed=args.seed)
    n_en = round(len(ko) * (1 - KO_SHARE) / KO_SHARE)
    en = convert(en_rows, seen)[:n_en]
    for key, rows, kept in (('ko', ko_rows, ko), ('en', en_rows, en)):
        report[key] = SOURCES[key] | {'rows_in': rows.num_rows, 'kept': len(kept)}
        print(f"[{key}] {SOURCES[key]['path']}: {rows.num_rows:,}행 중 {len(kept):,}개 사용")

    conversations = ko + en
    random.Random(args.seed).shuffle(conversations)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for conversation in conversations:
            f.write(json.dumps(conversation, ensure_ascii=False) + '\n')

    entry = {'output': os.path.relpath(os.path.abspath(args.out), ROOT), 'lines': len(conversations),
             'sha256': file_sha256(args.out), 'settings': {'seed': args.seed, 'ko_share': KO_SHARE}, 'sources': report}
    write_manifest(args.manifest, 'sft', entry)
    print(f"저장: {args.out} ({entry['lines']:,}줄, sha256 {entry['sha256'][:12]}…)")


if __name__ == '__main__':
    main()
