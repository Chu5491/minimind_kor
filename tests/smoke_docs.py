"""
smoke_docs.py — 문서가 코드와 어긋나지 않았는지 확인 (docs/*.md, README.md, README_en.md)

  1) links    마크다운 링크 · 이미지 [..](경로) 의 상대 경로가 모두 있는가
  2) paths    docs/ 의 `백틱` 안에 적은 저장소 경로(파일 · 폴더, * 패턴 포함)가 모두 있는가
              (학습 · 실행 결과로 생기는 out/ · checkpoints/ · minimind-3/ · dataset/*.jsonl 과 {이름} 같은 틀은 제외)
  3) symbols  docs/ 의 `Class.method` · `function()` 표기가 저장소 코드에 정의되어 있는가
  4) images   images/ 의 모든 파일을 문서(docs/ · README) 중 하나 이상이 참조하는가 (아무도 쓰지 않는 이미지는 지운다)
  5) yarn     --inference_rope_scaling 도움말(eval_llm.py · scripts/serve_openai_api.py)과 docs/shape_map.md 의 YaRN 배율 ·
              학습 길이가 MiniMindConfig 의 실제 설정(rope_scaling)과 같은가 (원본 도움말은 "4배", 코드는 16 이었다)

실행: .venv/bin/python tests/smoke_docs.py
"""
import os
import re
import ast
import glob
import builtins
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
DOCS = sorted(glob.glob(os.path.join(ROOT, 'docs', '*.md')))
PAGES = DOCS + [os.path.join(ROOT, 'README.md'), os.path.join(ROOT, 'README_en.md')]
LINK_RE = re.compile(r'\]\(([^)\s]+)\)')
CODE_RE = re.compile(r'`([^`\n]+)`')
PATH_RE = re.compile(r'^[\w.*/-]+(\.(py|json|jsonl|md|txt|jpg|png)|/)$')
GENERATED = ('out/', 'checkpoints/', 'minimind-3', 'dataset/pretrain_ko_en.jsonl', 'dataset/sft_ko_en.jsonl')


def read(path):
    with open(path, encoding='utf-8') as f:
        return f.read()


def links():
    count = 0
    for page in PAGES:
        for target in LINK_RE.findall(read(page)):
            if target.startswith(('http://', 'https://', '#', 'mailto:')):
                continue
            path = os.path.normpath(os.path.join(os.path.dirname(page), target.split('#')[0]))
            assert os.path.exists(path), f'{os.path.relpath(page, ROOT)}: 링크 대상이 없음 {target}'
            count += 1
    print(f'[links] 문서 {len(PAGES)}개의 상대 링크 · 이미지 {count}개가 모두 있음')


def paths():
    count = 0
    for page in DOCS:
        for code in CODE_RE.findall(read(page)):
            token = code.strip()
            if not PATH_RE.match(token) or '/' not in token or token.startswith(GENERATED):
                continue
            assert glob.glob(os.path.join(ROOT, token)), f'{os.path.relpath(page, ROOT)}: 경로가 없음 `{token}`'
            count += 1
    print(f'[paths] docs/ 의 저장소 경로 표기 {count}개가 모두 있음')


def defined_symbols():
    # 저장소 .py 의 최상위 함수 · 클래스와 클래스의 메서드
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '*.py'], capture_output=True, text=True, check=True).stdout.split()
    functions, methods = set(), set()
    for rel in files:
        for node in ast.parse(read(os.path.join(ROOT, rel))).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                functions.add(node.name)
            if isinstance(node, ast.ClassDef):
                methods |= {f'{node.name}.{item.name}' for item in node.body if isinstance(item, ast.FunctionDef)}
    return functions, methods


def symbols():
    functions, methods = defined_symbols()
    count = 0
    for page in DOCS:
        for code in CODE_RE.findall(read(page)):
            token = code.strip()
            if re.fullmatch(r'[A-Z]\w*\.\w+', token):
                assert token in methods, f'{os.path.relpath(page, ROOT)}: 메서드가 없음 `{token}`'
            elif re.fullmatch(r'\w+\(\)', token):
                assert token[:-2] in functions, f'{os.path.relpath(page, ROOT)}: 함수가 없음 `{token}`'
            elif re.fullmatch(r'[A-Z]\w*[a-z]\w*', token) and token not in dir(builtins):  # CamelCase 클래스 이름 (OK · KV 같은 대문자 낱말 제외)
                assert token in functions, f'{os.path.relpath(page, ROOT)}: 클래스가 없음 `{token}`'
            else:
                continue
            count += 1
    print(f'[symbols] docs/ 의 클래스 · 메서드 · 함수 표기 {count}개가 모두 코드에 정의되어 있음')


def images():
    text = ''.join(read(page) for page in PAGES)
    names = sorted(os.listdir(os.path.join(ROOT, 'images')))
    unused = [n for n in names if f'images/{n}' not in text]
    assert not unused, f'어느 문서도 참조하지 않는 이미지: {unused}'
    print(f'[images] images/ 의 {len(names)}개({", ".join(names)})를 모두 문서가 참조함')


def yarn():
    import sys
    sys.path.insert(0, ROOT)
    from model.model_minimind import MiniMindConfig
    scaling = MiniMindConfig(inference_rope_scaling=True).rope_scaling
    factor, original = int(scaling['factor']), int(scaling['original_max_position_embeddings'])
    expected = f'factor {factor}: 학습 길이 {original} → 최대 {original * factor}'
    for rel in ('eval_llm.py', 'scripts/serve_openai_api.py'):
        help_text = re.search(r"'--inference_rope_scaling'.*?help=\"([^\"]*)\"", read(os.path.join(ROOT, rel))).group(1)
        assert expected in help_text, f'{rel}: --inference_rope_scaling 도움말 "{help_text}" 에 "{expected}" 가 없음'
    shape_map = read(os.path.join(ROOT, 'docs', 'shape_map.md'))
    assert f'1/{factor}' in shape_map and f'학습 길이({original})' in shape_map, 'docs/shape_map.md 의 YaRN 설명이 설정과 다름'
    print(f'[yarn] 도움말 2곳과 docs/shape_map.md 가 설정(factor {factor}, 학습 길이 {original})과 같음')


if __name__ == '__main__':
    links()
    paths()
    symbols()
    images()
    yarn()
    print('OK')
