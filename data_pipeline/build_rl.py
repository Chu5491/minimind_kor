"""
build_rl.py — 강화학습용 질문 데이터 만들기 (답은 학습 중에 모델이 만든다)

  1) rlaif   dataset/sft_ko_en.jsonl 의 user 질문 → dataset/rlaif_ko_en.jsonl  (PPO · GRPO 가 읽는다)
             한 줄 = {"conversations": [user, {"role": "assistant", "content": ""}]}  (RLAIFDataset 은 마지막 assistant 를 떼고 쓴다)
  2) agent   trainer/advanced/train_agent.py 의 도구 6개에 맞는 한/영 질문을 틀로 합성 → dataset/agent_rl_ko_en.jsonl
             한 줄 = {"conversations": [system(+tools), user, assistant ""], "gt": [정답 값]}  (AgentRLDataset 형식)
             질문 하나에 도구 하나, 도구는 고르게 뽑는다. 정답(gt)은 같은 파일의 모의 실행(MOCK_RESULTS)으로 계산하므로 도구 결과와 항상 맞는다.
             system 의 도구 목록에는 정답 도구와 함께 다른 도구 2개를 섞어 넣는다(도구 고르기를 배우도록).
             온도 변환(섭씨 ↔ 화씨)은 뺀다: 모의 실행이 곱셈만 해서(+32 없음) 틀린 값을 정답으로 가르치게 된다.

실행: python data_pipeline/build_rl.py     (dataset/sft_ko_en.jsonl 이 먼저 있어야 한다: build_sft.py)
"""
import os
import re
import sys
import json
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clean import dedup_key
from build_pretrain import ROOT, file_sha256, write_manifest

sys.path.insert(0, ROOT)
from trainer.advanced.train_agent import (TOOLS, UNIT_DATA, WEATHER_DATA, TIME_DATA, EXCHANGE_DATA, TRANSLATE_DATA,
                                          MOCK_RESULTS, validate_gt_in_text)

KO_SHARE = 0.7
SYSTEM = {'ko': '당신은 도구를 쓸 수 있는 AI 조수입니다.', 'en': 'You are an AI assistant that can call tools.'}
UNIT_NAMES = {'km': '킬로미터', 'miles': '마일', 'kg': '킬로그램', 'pounds': '파운드', 'meters': '미터', 'feet': '피트'}
LANGUAGE_NAMES = {'english': ('영어', 'English'), 'korean': ('한국어', 'Korean')}
OPERATORS = {'+': ('더하기', 'plus'), '-': ('빼기', 'minus'), '*': ('곱하기', 'times')}
TOOL_BY_NAME = {tool['function']['name']: tool for tool in TOOLS}


def rlaif_prompts(sft_path):
    # SFT 대화의 첫 user 질문만 남긴다 (같은 질문은 한 번)
    prompts, seen = [], set()
    with open(sft_path, encoding='utf-8') as f:
        for line in f:
            question = next(m['content'] for m in json.loads(line)['conversations'] if m['role'] == 'user')
            if dedup_key(question) not in seen:
                seen.add(dedup_key(question))
                prompts.append({'conversations': [{'role': 'user', 'content': question}, {'role': 'assistant', 'content': ''}]})
    return prompts


def has_final_consonant(word):
    return (ord(word[-1]) - 0xAC00) % 28 != 0  # 한글 음절의 받침 유무


def topic(word):
    # 보조사: 마일 → 마일은, 미터 → 미터는
    return word + ('은' if has_final_consonant(word) else '는')


def copula(word):
    # 서술격 조사(반말 의문): 마일 → 마일이야, 미터 → 미터야
    return word + ('이야' if has_final_consonant(word) else '야')


def make_question(rng, tool, lang):
    # 도구 하나에 대한 (질문, 도구 인자). lang 은 'ko' 또는 'en'.
    # 숫자 · 따옴표 문장 바로 뒤에는 조사를 붙이지 않는 틀을 쓴다 (36는 / '안녕 세상'를 같은 오류를 피한다)
    ko = lang == 'ko'
    if tool == 'calculate_math':
        a, b, op = rng.randint(2, 999), rng.randint(2, 99), rng.choice(sorted(OPERATORS))
        word = OPERATORS[op][0 if ko else 1]
        question = rng.choice([f'{a} {word} {b}의 값은 얼마야?', f'다음을 계산해 줘: {a} {word} {b}']) if ko else rng.choice([f'What is {a} {word} {b}?', f'Calculate {a} {word} {b}.'])
        return question, {'expression': f'{a} {op} {b}'}
    if tool == 'unit_converter':
        source, target = rng.choice([k for k in sorted(UNIT_DATA) if 'celsius' not in k]).split('_')
        value = rng.randint(1, 500)
        question = f'{value} {topic(UNIT_NAMES[source])} 몇 {copula(UNIT_NAMES[target])}?' if ko else f'How many {target} are in {value} {source}?'
        return question, {'value': value, 'from_unit': source, 'to_unit': target}
    if tool == 'get_current_weather':
        has_hangul = lambda s: re.search('[가-힣]', s) is not None
        city = rng.choice([c for c in sorted(WEATHER_DATA) if has_hangul(c) == ko])  # 한국어 질문엔 한글 도시, 영어 질문엔 영문 도시
        question = rng.choice([f'{city} 날씨 어때?', f'오늘 {city} 날씨를 알려 줘']) if ko else rng.choice([f'What is the weather like in {city}?', f"How's the weather in {city} today?"])
        return question, {'location': city}
    if tool == 'get_current_time':
        zone = rng.choice(sorted(TIME_DATA))
        return (f'{zone} 시간대의 지금 시각을 알려 줘' if ko else f'What time is it in the {zone} time zone?'), {'timezone': zone}
    if tool == 'get_exchange_rate':
        source, target = rng.choice(sorted(EXCHANGE_DATA))
        return (f'1 {source}는 몇 {target}야?' if ko else f'What is the exchange rate from {source} to {target}?'), {'from_currency': source, 'to_currency': target}
    text, language = rng.choice(sorted(TRANSLATE_DATA))
    question = f"다음 문장을 {LANGUAGE_NAMES[language][0]}로 번역해 줘: '{text}'" if ko else f"Translate '{text}' into {LANGUAGE_NAMES[language][1]}."
    return question, {'text': text, 'target_language': language}


def expected_answer(tool, result):
    # 모의 실행 결과에서 최종 답에 나와야 할 값 (validate_gt_in_text 가 숫자는 값으로, 글자는 포함 여부로 맞춰 본다)
    key = {'calculate_math': 'result', 'unit_converter': 'result', 'get_current_weather': 'temperature',
           'get_current_time': 'datetime', 'get_exchange_rate': 'rate', 'translate_text': 'translated_text'}[tool]
    return str(result[key])


def agent_samples(num_samples, seed):
    # 도구를 고르게 뽑는다. 모의 데이터가 작은 도구(날씨 · 시간 · 환율 · 번역)는 같은 질문이 되풀이되지만,
    # 중복을 빼면 계산 · 단위 변환만 남아 도구 고르기를 고르게 연습할 수 없다 (RL 은 같은 질문에도 매번 새로 답을 만든다)
    rng, samples = random.Random(seed), []
    for _ in range(num_samples):
        lang = 'ko' if rng.random() < KO_SHARE else 'en'
        tool = rng.choice(sorted(TOOL_BY_NAME))
        question, arguments = make_question(rng, tool, lang)
        answer = expected_answer(tool, MOCK_RESULTS[tool](arguments))
        assert validate_gt_in_text(f'{answer}', [answer]) == {answer}, f'{tool}: 정답 {answer!r} 을 보상 함수가 확인하지 못함'
        tools = [TOOL_BY_NAME[tool]] + rng.sample([t for name, t in sorted(TOOL_BY_NAME.items()) if name != tool], 2)
        rng.shuffle(tools)
        samples.append({'conversations': [{'role': 'system', 'content': SYSTEM[lang], 'tools': json.dumps(tools, ensure_ascii=False)},
                                          {'role': 'user', 'content': question}, {'role': 'assistant', 'content': ''}],
                        'gt': [answer], 'tool': tool, 'lang': lang})
    return samples


def save(path, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {'output': os.path.relpath(os.path.abspath(path), ROOT), 'lines': len(rows), 'sha256': file_sha256(path)}


def main():
    parser = argparse.ArgumentParser(description="강화학습용 질문 데이터 만들기 (RLAIF · agent RL)")
    parser.add_argument('--sft', type=str, default=os.path.join(ROOT, 'dataset', 'sft_ko_en.jsonl'), help="RLAIF 질문을 가져올 SFT 데이터")
    parser.add_argument('--rlaif_out', type=str, default=os.path.join(ROOT, 'dataset', 'rlaif_ko_en.jsonl'), help="RLAIF 결과 jsonl 경로")
    parser.add_argument('--agent_out', type=str, default=os.path.join(ROOT, 'dataset', 'agent_rl_ko_en.jsonl'), help="agent RL 결과 jsonl 경로")
    parser.add_argument('--agent_samples', type=int, default=2000, help="합성할 agent RL 질문 수")
    parser.add_argument('--manifest', type=str, default=os.path.join(ROOT, 'data_pipeline', 'manifest.json'), help="기록을 남길 manifest 경로")
    parser.add_argument('--seed', type=int, default=42, help="섞기 · 합성 seed")
    args = parser.parse_args()

    prompts = rlaif_prompts(args.sft)
    random.Random(args.seed).shuffle(prompts)
    entry = save(args.rlaif_out, prompts) | {'settings': {'seed': args.seed},
                                            'sources': {'sft': {'path': os.path.relpath(os.path.abspath(args.sft), ROOT), 'sha256': file_sha256(args.sft)}}}
    write_manifest(args.manifest, 'rlaif', entry)
    print(f"[rlaif] {args.sft} 의 user 질문 {entry['lines']:,}개 → {args.rlaif_out} (sha256 {entry['sha256'][:12]}…)")

    samples = agent_samples(args.agent_samples, args.seed)
    counts = {key: {v: sum(s[key] == v for s in samples) for v in sorted({s[key] for s in samples})} for key in ('tool', 'lang')}
    counts['unique_questions'] = len({s['conversations'][1]['content'] for s in samples})
    entry = save(args.agent_out, [{k: s[k] for k in ('conversations', 'gt')} for s in samples]) | {
        'settings': {'seed': args.seed, 'samples': args.agent_samples, 'ko_share': KO_SHARE}, 'counts': counts,
        'sources': {'tools': 'trainer/advanced/train_agent.py 의 TOOLS · MOCK_RESULTS 로 합성'}}
    write_manifest(args.manifest, 'agent_rl', entry)
    print(f"[agent] 합성 질문 {entry['lines']:,}개 {counts} → {args.agent_out} (sha256 {entry['sha256'][:12]}…)")


if __name__ == '__main__':
    main()
