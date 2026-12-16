"""
build_pretrain.py — 한/영 사전학습 말뭉치 만들기 → dataset/pretrain_ko_en.jsonl  (한 줄 = {"text": "..."})

출처 (revision 고정, 정제 후 글자 수 기준 비율):
  ko_wiki      wikimedia/wikipedia 20231101.ko   70%   CC BY-SA 3.0 + GFDL   (parquet 0.78GB 를 내려받는다)
  en_wiki      wikimedia/wikipedia 20231101.en   15%   CC BY-SA 3.0 + GFDL   (스트리밍: 필요한 만큼만 읽는다)
  tinystories  roneneldan/TinyStories           15%   CDLA-Sharing-1.0      (스트리밍)

과정: 출처마다 문서 섞기(seed) → 정제(NFC · 제어 문자 · 공백) → 짧은 문서 · 한글이 적은 한국어 문서 제거
      → 문단 경계에서 CHUNK_CHARS 이하 조각으로 나누기 → 완전 중복 제거 → 목표 글자 수만큼 담기 → 전체 섞기 → 저장
결과 파일의 줄 수 · 글자 수 · sha256 과 출처 revision 을 data_pipeline/manifest.json 에 남긴다 (같은 seed 면 같은 파일이 나와야 한다).

실행: python data_pipeline/build_pretrain.py                         # 기본: 약 1억 글자
      python data_pipeline/build_pretrain.py --total_chars 1000000 --out /tmp/p.jsonl --manifest /tmp/m.json   # 빠른 시험
"""
import os
import sys
import json
import random
import hashlib
import argparse
from datasets import load_dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean import normalize_text, hangul_ratio, split_chunks, dedup_key

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CHUNK_CHARS = 512      # 학습 샘플 한 줄의 최대 글자 수 (문단 경계에서 자른다)
MIN_DOC_CHARS = 200    # 이보다 짧은 문서(위키 토막 글 등)는 버린다
MIN_CHUNK_CHARS = 32   # 이보다 짧은 조각은 버린다
MIN_HANGUL = 0.5       # 한국어 위키 문서는 글자(letter)의 절반 이상이 한글이어야 한다
WIKI_REVISION = 'b04c8d1ceb2f5cd4588862100d08de323dccfbaa'

SOURCES = [
    dict(key='ko_wiki', path='wikimedia/wikipedia', name='20231101.ko', revision=WIKI_REVISION,
         license='CC BY-SA 3.0 + GFDL', share=0.70, streaming=False, min_hangul=MIN_HANGUL),
    dict(key='en_wiki', path='wikimedia/wikipedia', name='20231101.en', revision=WIKI_REVISION,
         license='CC BY-SA 3.0 + GFDL', share=0.15, streaming=True, min_hangul=None),
    dict(key='tinystories', path='roneneldan/TinyStories', name=None, revision='f54c09fd23315a6f9c86f9dc80f725de7d8f9c64',
         license='CDLA-Sharing-1.0', share=0.15, streaming=True, min_hangul=None),
]


def load_rows(source, seed):
    ds = load_dataset(source['path'], source['name'], revision=source['revision'], split='train', streaming=source['streaming'])
    ds = ds.select_columns(['text'])
    # 위키는 문서 ID 순이라 앞쪽만 쓰면 주제가 치우친다 → 섞어서 읽는다 (스트리밍은 buffer 안에서 섞인다)
    return ds.shuffle(seed=seed, buffer_size=10_000) if source['streaming'] else ds.shuffle(seed=seed)


def collect_chunks(rows, budget_chars, seen, min_hangul=None):
    # rows 에서 정제한 조각을 budget_chars 글자까지 모은다. seen 은 모든 출처에 걸친 중복 제거용 집합
    chunks, chars, docs = [], 0, 0
    for row in rows:
        text = normalize_text(row['text'])
        if len(text) < MIN_DOC_CHARS or (min_hangul is not None and hangul_ratio(text) < min_hangul):
            continue
        docs += 1
        for chunk in split_chunks(text, CHUNK_CHARS):
            key = dedup_key(chunk)
            if len(chunk) < MIN_CHUNK_CHARS or key in seen:
                continue
            seen.add(key)
            chunks.append(chunk)
            chars += len(chunk)
            if chars >= budget_chars:
                return chunks, chars, docs
    return chunks, chars, docs


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def write_manifest(path, section, entry):
    # manifest 는 출처 · 설정 · 결과 해시의 기록이다. 다른 section(pretrain / sft)은 그대로 두고 이 section 만 바꾼다
    manifest = {}
    if os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            manifest = json.load(f)
    manifest[section] = entry
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write('\n')


def main():
    parser = argparse.ArgumentParser(description="한/영 사전학습 말뭉치 만들기")
    parser.add_argument('--total_chars', type=int, default=100_000_000, help="정제 후 전체 글자 수 목표 (기본 1억)")
    parser.add_argument('--out', type=str, default=os.path.join(ROOT, 'dataset', 'pretrain_ko_en.jsonl'), help="결과 jsonl 경로")
    parser.add_argument('--manifest', type=str, default=os.path.join(ROOT, 'data_pipeline', 'manifest.json'), help="기록을 남길 manifest 경로")
    parser.add_argument('--seed', type=int, default=42, help="섞기 seed")
    args = parser.parse_args()

    seen, all_chunks, report = set(), [], []
    for source in SOURCES:
        budget = int(args.total_chars * source['share'])
        chunks, chars, docs = collect_chunks(load_rows(source, args.seed), budget, seen, source['min_hangul'])
        print(f"[{source['key']}] 문서 {docs:,}개 → 조각 {len(chunks):,}개, {chars:,} 글자 (목표 {budget:,})")
        all_chunks += chunks
        report.append({k: source[k] for k in ('key', 'path', 'name', 'revision', 'license', 'share')} |
                      {'docs_used': docs, 'chunks': len(chunks), 'chars': chars})

    random.Random(args.seed).shuffle(all_chunks)  # 출처가 섞이도록 전체를 한 번 더 섞는다
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        for chunk in all_chunks:
            f.write(json.dumps({'text': chunk}, ensure_ascii=False) + '\n')

    entry = {'output': os.path.relpath(os.path.abspath(args.out), ROOT), 'lines': len(all_chunks),
             'chars': sum(len(c) for c in all_chunks), 'sha256': file_sha256(args.out),
             'settings': {'total_chars': args.total_chars, 'seed': args.seed, 'chunk_chars': CHUNK_CHARS,
                          'min_doc_chars': MIN_DOC_CHARS, 'min_chunk_chars': MIN_CHUNK_CHARS, 'min_hangul': MIN_HANGUL},
             'sources': report}
    write_manifest(args.manifest, 'pretrain', entry)
    print(f"저장: {args.out} ({entry['lines']:,}줄, {entry['chars']:,} 글자, sha256 {entry['sha256'][:12]}…)")


if __name__ == '__main__':
    main()
    # 목표 글자 수에서 멈춘 스트리밍 parquet 읽기는 arrow IO 스레드에서 미리 읽기(pre-buffer)가 계속 진행 중일 수 있고,
    # 그러면 인터프리터 종료가 그 스레드를 끝없이 기다린다 (datasets 3.6 · pyarrow 25 · macOS 에서 1억 글자 실행 시 재현).
    # 결과 파일과 manifest 는 main() 안에서 이미 닫혔으므로 출력만 비우고 프로세스를 바로 끝낸다.
    sys.stdout.flush()
    os._exit(0)
