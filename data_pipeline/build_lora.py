"""
build_lora.py — LoRA 예제용 한국어 의료 대화 데이터 만들기 → dataset/lora_medical_ko.jsonl
                (한 줄 = {"conversations": [user, assistant]}: SFTDataset 형식, trainer/advanced/train_lora.py 가 읽는다)

출처 (revision 고정): hcw0329/medical-korean-alpaca  15,360행  라이선스 표기: Apache-2.0 (데이터셋 카드)
  의사 국가시험 형식의 객관식 문제다. instruction = 문제와 보기, input = 진료과(내과 · 소아청소년과 · 산부인과 · 응급의학과),
  output = 정답 보기. 원본 minimind 의 lora_medical 에 해당한다.

과정: user = "[진료과] 문제와 보기", assistant = 정답 → 정제(NFC · 제어 문자 · 공백) → 빈 항목 · 완전 중복 제거 → 섞기 → 저장 → manifest 기록

실행: python data_pipeline/build_lora.py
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
from build_sft import to_conversation

SOURCE = dict(path='hcw0329/medical-korean-alpaca', revision='2c921d2557df226976049a0fd13fcbd12701be50', license='Apache-2.0 (데이터셋 카드 표기)')


def convert(rows):
    conversations, seen = [], set()
    for row in rows:
        department = normalize_text(row.get('input') or '')
        question = f"[{department}] {row['instruction']}" if department else row['instruction']
        conversation = to_conversation(question, '', row['output'])
        if conversation is None:
            continue
        key = dedup_key(json.dumps(conversation, ensure_ascii=False))
        if key in seen:
            continue
        seen.add(key)
        conversations.append(conversation)
    return conversations


def main():
    parser = argparse.ArgumentParser(description="LoRA 예제용 한국어 의료 대화 데이터 만들기")
    parser.add_argument('--out', type=str, default=os.path.join(ROOT, 'dataset', 'lora_medical_ko.jsonl'), help="결과 jsonl 경로")
    parser.add_argument('--manifest', type=str, default=os.path.join(ROOT, 'data_pipeline', 'manifest.json'), help="기록을 남길 manifest 경로")
    parser.add_argument('--seed', type=int, default=42, help="섞기 seed")
    args = parser.parse_args()

    rows = load_dataset(SOURCE['path'], revision=SOURCE['revision'], split='train')
    conversations = convert(rows)
    random.Random(args.seed).shuffle(conversations)
    print(f"[ko] {SOURCE['path']}: {rows.num_rows:,}행 중 {len(conversations):,}개 사용")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for conversation in conversations:
            f.write(json.dumps(conversation, ensure_ascii=False) + '\n')

    entry = {'output': os.path.relpath(os.path.abspath(args.out), ROOT), 'lines': len(conversations), 'sha256': file_sha256(args.out),
             'settings': {'seed': args.seed}, 'sources': {'ko': SOURCE | {'rows_in': rows.num_rows, 'kept': len(conversations)}}}
    write_manifest(args.manifest, 'lora', entry)
    print(f"저장: {args.out} ({entry['lines']:,}줄, sha256 {entry['sha256'][:12]}…)")


if __name__ == '__main__':
    main()
