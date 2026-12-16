"""
clean.py — 사전학습 · SFT 데이터가 함께 쓰는 정제 함수 (build_pretrain.py, build_sft.py 에서 import)

  normalize_text  유니코드 NFC 정규화 · 제어 문자 제거 · 공백 정리
  hangul_ratio    글자(letter) 중 한글 음절의 비율 → 한국어 문서인지 거르는 데 쓴다
  split_chunks    긴 문서를 문단 경계에서 max_chars 이하 조각으로 나눈다 (한 조각 = 학습 샘플 한 줄)
  dedup_key       완전히 같은 텍스트를 찾기 위한 해시
"""
import hashlib
import re
import unicodedata

CONTROL_CHARS = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')  # \t(\x09) · \n(\x0a) · \r(\x0d) 은 남긴다
HANGUL_SYLLABLE = re.compile(r'[가-힣]')                 # 완성형 한글 음절 '가' ~ '힣'


def normalize_text(text):
    # NFC: 자모로 쪼개진 한글(NFD, 예: macOS 파일 이름)을 완성형으로 합친다. 같은 글자가 다른 토큰열로 학습되는 것을 막는다
    text = unicodedata.normalize('NFC', text).replace('\r\n', '\n').replace('\r', '\n')
    text = CONTROL_CHARS.sub('', text)
    text = re.sub(r'[ \t]+', ' ', text)        # 연속된 공백 · 탭은 공백 하나로
    text = re.sub(r' ?\n ?', '\n', text)        # 줄 끝 · 줄 앞 공백 제거
    text = re.sub(r'\n{3,}', '\n\n', text)      # 빈 줄은 최대 한 줄
    return text.strip()


def hangul_ratio(text):
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if HANGUL_SYLLABLE.match(c)) / len(letters)


def split_chunks(text, max_chars):
    # 문단(\n) 단위로 이어 붙이다가 max_chars 를 넘기기 직전에 끊는다. 한 문단이 max_chars 보다 길면 그 문단만 강제로 자른다
    chunks, buffer = [], ''
    for paragraph in text.split('\n'):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        while len(paragraph) > max_chars:
            if buffer:
                chunks.append(buffer)
                buffer = ''
            chunks.append(paragraph[:max_chars])
            paragraph = paragraph[max_chars:]
        if not paragraph:
            continue
        if buffer and len(buffer) + 1 + len(paragraph) > max_chars:
            chunks.append(buffer)
            buffer = paragraph
        else:
            buffer = f'{buffer}\n{paragraph}' if buffer else paragraph
    if buffer:
        chunks.append(buffer)
    return chunks


def dedup_key(text):
    return hashlib.sha1(text.encode('utf-8')).hexdigest()
