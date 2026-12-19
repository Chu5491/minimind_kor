"""
smoke_requirements.py — requirements 분리(D-10) 확인 (설치 없이 정적 검사)

  1) layout    requirements.txt 는 requirements/core · advanced · serving 을 -r 로 모두 불러오고,
               advanced · serving 은 core 를 불러오며, 모든 패키지가 버전(== 또는 범위)으로 고정되어 있는가
  2) coverage  저장소 .py (git 이 무시하는 파일 제외, 아직 커밋하지 않은 파일 포함)의 외부 import 가 모두 알맞은 파일에 있는가
               (scripts/ → serving, trainer/advanced/ → advanced, 그 밖 → core. core 에 있으면 어디서나 충분하다)
  3) unused    requirements 의 패키지는 모두 어딘가에서 import 되거나, 간접적으로 필요한 이유가 INDIRECT 에 있는가

실행: .venv/bin/python tests/smoke_requirements.py
"""
import os
import re
import ast
import sys
import subprocess

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REQ_DIR = os.path.join(ROOT, 'requirements')
GROUPS = ('core', 'advanced', 'serving')
INDIRECT = {  # 직접 import 하지 않지만 필요한 패키지: 이유
    'pyarrow': 'datasets 가 쓴다. numpy 1.x 와 맞는 버전 범위로 고정',
    'jinja2': 'transformers 의 apply_chat_template 이 쓴다',
}
REQ_RE = re.compile(r'^([A-Za-z0-9_.\-]+)\s*(==|>=|<=|~=)')


def normalize(name):
    return name.lower().replace('-', '_')


def read_requirements(path, seen=None):
    # {패키지 이름: 버전 지정} 과 -r 로 불러온 파일 목록을 돌려준다
    packages, includes = {}, []
    with open(path, encoding='utf-8') as f:
        for raw in f:
            line = raw.split('#')[0].strip()
            if not line:
                continue
            if line.startswith('-r '):
                included = os.path.normpath(os.path.join(os.path.dirname(path), line[3:].strip()))
                includes.append(os.path.relpath(included, ROOT))
                packages.update(read_requirements(included)[0])
                continue
            match = REQ_RE.match(line)
            assert match, f'{os.path.relpath(path, ROOT)}: 버전이 고정되지 않은 줄 {line!r}'
            packages[normalize(match.group(1))] = line[len(match.group(1)):].strip()
    return packages, includes


def group_of(rel):
    if rel.startswith('scripts/'):
        return 'serving'
    if rel.startswith('trainer/advanced/'):
        return 'advanced'
    return 'core'


def scan_imports():
    # {외부 모듈 이름: 그 모듈을 import 하는 파일들}. 표준 라이브러리와 저장소 안의 모듈은 뺀다
    # 아직 커밋하지 않은 새 파일도 포함한다 (.gitignore 대상 제외): 작업 중에 만든 모듈을 외부 패키지로 오인하지 않도록
    files = subprocess.run(['git', '-C', ROOT, 'ls-files', '-co', '--exclude-standard', '*.py'], capture_output=True, text=True, check=True).stdout.split()
    # 저장소 안의 모듈: 최상위 폴더(model, trainer, ...)와 .py 파일 이름 (테스트가 sys.path 로 data_pipeline/ 등을 불러오는 경우 포함)
    local = {rel.split('/')[0] for rel in files} | {os.path.splitext(os.path.basename(rel))[0] for rel in files}
    found = {}
    for rel in files:
        with open(os.path.join(ROOT, rel), encoding='utf-8') as f:
            tree = ast.parse(f.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                top = name.split('.')[0]
                if top not in sys.stdlib_module_names and top not in local:
                    found.setdefault(normalize(top), set()).add(rel)
    return found


def layout():
    _, root_includes = read_requirements(os.path.join(ROOT, 'requirements.txt'))
    assert sorted(root_includes) == sorted(f'requirements/{g}.txt' for g in GROUPS), f'requirements.txt 가 불러오는 파일: {root_includes}'
    groups = {}
    for g in GROUPS:
        packages, includes = read_requirements(os.path.join(REQ_DIR, f'{g}.txt'))
        assert g == 'core' or includes == ['requirements/core.txt'], f'{g}.txt 가 core.txt 를 불러오지 않음: {includes}'
        groups[g] = packages
    print('[layout] ' + ', '.join(f'{g}.txt {len(p)}개' for g, p in groups.items()) + ' (advanced · serving 은 core 포함), requirements.txt 는 셋 모두 -r')
    return groups


def coverage(groups, imports):
    for module, users in sorted(imports.items()):
        for rel in users:
            g = group_of(rel)
            assert module in groups['core'] or module in groups[g], f'{rel} 의 import {module} 이 requirements/{g}.txt 에 없음'
    print(f'[coverage] 외부 import {len(imports)}개({", ".join(sorted(imports))})가 모두 해당 requirements 에 있음')


def unused(groups, imports):
    listed = set().union(*(set(p) for p in groups.values()))
    extra = sorted(p for p in listed if p not in imports and p not in INDIRECT)
    assert not extra, f'아무 데서도 import 하지 않는 패키지: {extra} (간접 의존이면 INDIRECT 에 이유를 적는다)'
    print(f'[unused] requirements 의 {len(listed)}개 모두 import 되거나 간접 의존({", ".join(sorted(INDIRECT))})')


if __name__ == '__main__':
    groups = layout()
    imports = scan_imports()
    coverage(groups, imports)
    unused(groups, imports)
    print('OK')
