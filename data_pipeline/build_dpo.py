"""
build_dpo.py — 한/영 DPO 선호 데이터 만들기 → dataset/dpo_ko_en.jsonl
               (한 줄 = {"chosen": [user, assistant], "rejected": [user, assistant]}: dataset/rl_dataset.py 의 DPODataset 형식)

출처 (revision 고정, 쌍 수 기준 ko:en = 7:3):
  ko  maywell/ko_Ultrafeedback_binarized     전부 사용     라이선스: 데이터셋 카드에 표기 없음 (2026-12-19 확인). UltraFeedback 의 한국어 번역본
  en  HuggingFaceH4/ultrafeedback_binarized  섞어서 일부   MIT. train_prefs split, 두 답의 점수가 같거나 뒤집힌 쌍은 뺀다

과정: (질문, 좋은 답, 나쁜 답) → 정제(NFC · 제어 문자 · 공백) → 빈 항목 · 두 답이 같은 쌍 · 같은 질문 제거
      → 한국어 전부 + 영어는 7:3 이 되도록 → 전체 섞기 → 저장 → manifest 기록

실행: python data_pipeline/build_dpo.py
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
    'ko': dict(path='maywell/ko_Ultrafeedback_binarized', revision='43104873ebd2fce703c797a037b97f0b351c2ed3', split='train',
               license='표기 없음 (데이터셋 카드에 라이선스가 없음, 2026-12-19 확인)'),
    'en': dict(path='HuggingFaceH4/ultrafeedback_binarized', revision='3949bf5f8c17c394422ccfab0c31ea9c20bdeb85', split='train_prefs',
               license='MIT'),
}


def answer_text(value):
    # H4 의 chosen · rejected 는 [user, assistant] 대화이고, maywell 은 답 문자열이다
    if isinstance(value, list):
        return value[-1]['content'] if value and value[-1].get('role') == 'assistant' else ''
    return value


def to_pair(prompt, chosen, rejected):
    prompt, chosen, rejected = normalize_text(prompt), normalize_text(chosen), normalize_text(rejected)
    if not prompt or not chosen or not rejected or chosen == rejected:
        return None
    user = {'role': 'user', 'content': prompt}
    return {'chosen': [user, {'role': 'assistant', 'content': chosen}], 'rejected': [user, {'role': 'assistant', 'content': rejected}]}


def convert(rows, seen):
    # seen: 모든 출처에 걸쳐 같은 질문을 한 번만 쓰기 위한 집합. 돌려주는 값: (쌍 목록, 점수가 같거나 뒤집혀 뺀 수)
    pairs, ties = [], 0
    for row in rows:
        if 'score_chosen' in row and row['score_chosen'] <= row['score_rejected']:
            ties += 1
            continue
        pair = to_pair(row['prompt'], answer_text(row['chosen']), answer_text(row['rejected']))
        if pair is None:
            continue
        key = dedup_key(pair['chosen'][0]['content'])
        if key in seen:
            continue
        seen.add(key)
        pairs.append(pair)
    return pairs, ties


def main():
    parser = argparse.ArgumentParser(description="한/영 DPO 선호 데이터 만들기")
    parser.add_argument('--out', type=str, default=os.path.join(ROOT, 'dataset', 'dpo_ko_en.jsonl'), help="결과 jsonl 경로")
    parser.add_argument('--manifest', type=str, default=os.path.join(ROOT, 'data_pipeline', 'manifest.json'), help="기록을 남길 manifest 경로")
    parser.add_argument('--seed', type=int, default=42, help="섞기 seed")
    args = parser.parse_args()

    seen, report = set(), {}
    ko_rows = load_dataset(SOURCES['ko']['path'], revision=SOURCES['ko']['revision'], split=SOURCES['ko']['split'])
    ko, ko_ties = convert(ko_rows, seen)
    en_rows = load_dataset(SOURCES['en']['path'], revision=SOURCES['en']['revision'], split=SOURCES['en']['split']).shuffle(seed=args.seed)
    en, en_ties = convert(en_rows, seen)
    en = en[:round(len(ko) * (1 - KO_SHARE) / KO_SHARE)]
    for key, rows, kept, ties in (('ko', ko_rows, ko, ko_ties), ('en', en_rows, en, en_ties)):
        report[key] = SOURCES[key] | {'rows_in': rows.num_rows, 'ties_dropped': ties, 'kept': len(kept)}
        print(f"[{key}] {SOURCES[key]['path']}: {rows.num_rows:,}쌍 중 {len(kept):,}쌍 사용 (점수 같음 · 역전 {ties:,}쌍 제외)")

    pairs = ko + en
    random.Random(args.seed).shuffle(pairs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for pair in pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + '\n')

    entry = {'output': os.path.relpath(os.path.abspath(args.out), ROOT), 'lines': len(pairs),
             'sha256': file_sha256(args.out), 'settings': {'seed': args.seed, 'ko_share': KO_SHARE}, 'sources': report}
    write_manifest(args.manifest, 'dpo', entry)
    print(f"저장: {args.out} ({entry['lines']:,}줄, sha256 {entry['sha256'][:12]}…)")


if __name__ == '__main__':
    main()
