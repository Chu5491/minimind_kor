"""
train_tokenizer.py — 한/영 byte-level BPE 토크나이저 학습 → model/tokenizer.json, model/tokenizer_config.json

  입력: data_pipeline/build_pretrain.py 가 만든 dataset/pretrain_ko_en.jsonl (ko:en = 7:3)
  vocab 6400 = byte 256 + special token 36 + BPE merge. special token 의 목록 · 순서와 chat template 은 원본 그대로라서
  id(pad 0, bos 1, eos 2)와 대화 형식이 바뀌지 않는다. 원본 중국어 토크나이저는 model/tokenizer_zh_original/ 에 있다.
  토크나이저가 바뀌면 embedding 각 행이 가리키는 토큰도 바뀌므로, 다른 토크나이저로 학습한 가중치는 쓸 수 없다
  (trainer_utils.check_weight_sidecar 가 막는다).

실행: python data_pipeline/train_tokenizer.py            # 학습 후 model/ 에 저장하고 평가 결과를 출력
"""
import os
import json
import argparse
from tokenizers import decoders, models, pre_tokenizers, trainers, Tokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
SPECIAL_TOKENS_NUM = 36

def get_texts(data_path, max_lines=0):
    """BPE 학습에 쓸 텍스트를 한 줄씩 내보낸다. 메인 데이터의 두 형식을 모두 지원한다.

    pretrain_t2t(_mini).jsonl 은 {"text": ...},
    sft_t2t(_mini).jsonl 은 {"conversations": [{"role":..., "content":...}, ...]} 형식이다.
    예전에는 conversations 만 파싱해서, 입력을 사전학습 말뭉치로 지정하면 텍스트를 하나도 얻지 못했고
    BPE 가 initial_alphabet 만으로 학습되어 merge 가 하나도 없는 vocab 이 에러 없이 만들어졌다.
    """
    used = 0
    with open(data_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if max_lines and used >= max_lines:
                break
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'text' in data:
                text = str(data['text'])
            else:
                contents = [item.get('content') for item in data.get('conversations', []) if item.get('content')]
                text = "\n".join(contents) if contents else ''
            if text.strip():
                used += 1
                yield text
    if used == 0:
        raise ValueError(
            f'{data_path} 에 쓸 수 있는 텍스트가 없습니다: 각 줄은 {{"text": ...}} 또는 '
            f'{{"conversations": [{{"role":..., "content":...}}, ...]}} 형식이어야 합니다. '
            f'이대로 학습하면 빈 vocab 만 만들어집니다.'
        )

def train_tokenizer(data_path, tokenizer_dir, vocab_size, special_tokens_num=SPECIAL_TOKENS_NUM, max_lines=0):
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    
    special_tokens_list = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>", 
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>", "<|quad_start|>", "<|quad_end|>", 
        "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>", 
        "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>", "<tts_pad>", "<tts_text_bos>", "<tts_text_eod>", "<tts_text_bos_single>"
    ]
    
    additional_tokens_list = [
        "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>",
        "<think>", "</think>"
    ]
    num_buffer = special_tokens_num - len(special_tokens_list + additional_tokens_list)
    buffer_tokens = [f"<|buffer{i}|>" for i in range(1, num_buffer + 1)] # 일정 개수의 token 자리를 미리 예약해 둔다
    all_special_tokens = special_tokens_list + additional_tokens_list + buffer_tokens
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        show_progress=True,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=all_special_tokens
    )
    texts = get_texts(data_path, max_lines)
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special_tokens_list)

    os.makedirs(tokenizer_dir, exist_ok=True)
    tokenizer.save(os.path.join(tokenizer_dir, "tokenizer.json"))  # vocab · merges 까지 이 파일 하나에 들어 있다
    tokenizer_json_path = os.path.join(tokenizer_dir, "tokenizer.json")
    with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
        tokenizer_data = json.load(f)
    for token_info in tokenizer_data.get('added_tokens', []):
        if token_info['content'] not in special_tokens_list:
            token_info['special'] = False
    with open(tokenizer_json_path, 'w', encoding='utf-8') as f:
        json.dump(tokenizer_data, f, ensure_ascii=False, indent=2)
    
    added_tokens_decoder = {}
    for i, token in enumerate(all_special_tokens):
        idx = tokenizer.token_to_id(token)
        added_tokens_decoder[str(idx)] = {
            "content": token,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True if token in special_tokens_list else False
        }

    config = {
        "add_bos_token": False,
        "add_eos_token": False,
        "add_prefix_space": False,
        "added_tokens_decoder": added_tokens_decoder,
        "additional_special_tokens": [t for t in special_tokens_list if t not in ["<|endoftext|>"]],
        "bos_token": "<|im_start|>",
        "clean_up_tokenization_spaces": False,
        "eos_token": "<|im_end|>",
        "legacy": True,
        "model_max_length": 131072,
        "pad_token": "<|endoftext|>",
        "sp_model_kwargs": {},
        "spaces_between_special_tokens": False,
        "unk_token": "<|endoftext|>",
        "image_token": "<|image_pad|>",
        "audio_token": "<|audio_pad|>",
        "video_token": "<|video_pad|>",
        "vision_bos_token": "<|vision_start|>",
        "vision_eos_token": "<|vision_end|>",
        "audio_bos_token": "<|audio_start|>",
        "audio_eos_token": "<|audio_end|>",
        "chat_template": "{%- if tools %}\n    {{- '<|im_start|>system\\n' }}\n    {%- if messages[0].role == 'system' %}\n        {{- messages[0].content + '\\n\\n' }}\n    {%- endif %}\n    {{- \"# Tools\\n\\nYou may call one or more functions to assist with the user query.\\n\\nYou are provided with function signatures within <tools></tools> XML tags:\\n<tools>\" }}\n    {%- for tool in tools %}\n        {{- \"\\n\" }}\n        {{- tool | tojson }}\n    {%- endfor %}\n    {{- \"\\n</tools>\\n\\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\\n<tool_call>\\n{\\\"name\\\": <function-name>, \\\"arguments\\\": <args-json-object>}\\n</tool_call><|im_end|>\\n\" }}\n{%- else %}\n    {%- if messages[0].role == 'system' %}\n        {{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}\n    {%- endif %}\n{%- endif %}\n{%- set ns = namespace(multi_step_tool=true, last_query_index=messages|length - 1) %}\n{%- for message in messages[::-1] %}\n    {%- set index = (messages|length - 1) - loop.index0 %}\n    {%- if ns.multi_step_tool and message.role == \"user\" and message.content is string and not(message.content.startswith('<tool_response>') and message.content.endswith('</tool_response>')) %}\n        {%- set ns.multi_step_tool = false %}\n        {%- set ns.last_query_index = index %}\n    {%- endif %}\n{%- endfor %}\n{%- for message in messages %}\n    {%- if message.content is string %}\n        {%- set content = message.content %}\n    {%- else %}\n        {%- set content = '' %}\n    {%- endif %}\n    {%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}\n        {{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}\n    {%- elif message.role == \"assistant\" %}\n        {%- set reasoning_content = '' %}\n        {%- if message.reasoning_content is string %}\n            {%- set reasoning_content = message.reasoning_content %}\n        {%- else %}\n            {%- if '</think>' in content %}\n                {%- set reasoning_content = content.split('</think>')[0].rstrip('\\n').split('<think>')[-1].lstrip('\\n') %}\n                {%- set content = content.split('</think>')[-1].lstrip('\\n') %}\n            {%- endif %}\n        {%- endif %}\n        {%- if true %}\n            {{- '<|im_start|>' + message.role + '\\n<think>\\n' + reasoning_content.strip('\\n') + '\\n</think>\\n\\n' + content.lstrip('\\n') }}\n        {%- endif %}\n        {%- if message.tool_calls %}\n            {%- for tool_call in message.tool_calls %}\n                {%- if (loop.first and content) or (not loop.first) %}\n                    {{- '\\n' }}\n                {%- endif %}\n                {%- if tool_call.function %}\n                    {%- set tool_call = tool_call.function %}\n                {%- endif %}\n                {{- '<tool_call>\\n{\"name\": \"' }}\n                {{- tool_call.name }}\n                {{- '\", \"arguments\": ' }}\n                {%- if tool_call.arguments is string %}\n                    {{- tool_call.arguments }}\n                {%- else %}\n                    {{- tool_call.arguments | tojson }}\n                {%- endif %}\n                {{- '}\\n</tool_call>' }}\n            {%- endfor %}\n        {%- endif %}\n        {{- '<|im_end|>\\n' }}\n    {%- elif message.role == \"tool\" %}\n        {%- if loop.first or (messages[loop.index0 - 1].role != \"tool\") %}\n            {{- '<|im_start|>user' }}\n        {%- endif %}\n        {{- '\\n<tool_response>\\n' }}\n        {{- content }}\n        {{- '\\n</tool_response>' }}\n        {%- if loop.last or (messages[loop.index0 + 1].role != \"tool\") %}\n            {{- '<|im_end|>\\n' }}\n        {%- endif %}\n    {%- endif %}\n{%- endfor %}\n{%- if add_generation_prompt %}\n    {{- '<|im_start|>assistant\\n' }}\n    {%- if open_thinking is defined and open_thinking is true %}\n        {{- '<think>\\n' }}\n    {%- else %}\n        {{- '<think>\\n\\n</think>\\n\\n' }}\n    {%- endif %}\n{%- endif %}",
        "tokenizer_class": "PreTrainedTokenizerFast"
    }

    with open(os.path.join(tokenizer_dir, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=4)
    print("Tokenizer training completed.")

def eval_tokenizer(tokenizer_dir):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    messages = [
        {"role": "system", "content": "당신은 늘 올바르게 답하는 훌륭한 챗봇입니다!"},
        {"role": "user", "content": '너는 어디에서 왔니?'},
        {"role": "assistant", "content": '나는 달에서 왔어'},
        {"role": "user", "content": '정말로 어디에서 왔니?'},
        {"role": "assistant", "content": '나는 지구에서 왔어'}
    ]
    new_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False
    )
    print('-'*100)
    print(new_prompt)
    print('-'*100)
    print('tokenizer vocab 크기:', len(tokenizer))
    model_inputs = tokenizer(new_prompt)
    print('encode 결과 길이:', len(model_inputs['input_ids']))
    response = tokenizer.decode(model_inputs['input_ids'], skip_special_tokens=False)
    print('decode 결과 일치 여부:', response == new_prompt, "\n")
    print('-'*100)
    print('압축률 테스트 (Chars/Tokens):')
    test_texts = [
        # 한국어 샘플 (약 200자)
        "인공지능은 컴퓨터 과학의 한 분야로, 지능의 본질을 이해하고 인간의 지능과 비슷한 방식으로 반응하는 새로운 지능형 기계를 만드는 것을 목표로 한다. 이 분야의 연구에는 로봇, 음성 인식, 이미지 인식, 자연어 처리, 전문가 시스템 등이 포함된다. 인공지능이 탄생한 이후 이론과 기술은 점점 성숙해졌고 응용 분야도 계속 넓어지고 있다. 앞으로 인공지능이 가져올 과학기술 제품은 인간 지혜의 '그릇'이 될 것이다. 인공지능은 사람의 의식과 사고의 정보 처리 과정을 흉내 낼 수 있다. 인공지능은 사람의 지능이 아니지만 사람처럼 생각할 수 있고, 사람의 지능을 넘어설 수도 있다.",
        "성간 항행은 은하 안이나 은하 사이의 공간을 항행하는 것을 말한다. 우주 공간은 매우 넓어서 기존의 화학 로켓 추진력으로는 별 사이를 이동하기에 역부족이다. 과학자들은 이온 추진기, 핵열 로켓, 심지어 반물질을 에너지원으로 쓰는 구상까지 여러 방안을 내놓았다. 워프 드라이브와 웜홀 여행 같은 공상과학 개념도 이론물리학 연구에서 거듭 논의되고 있다. 지금까지 인류의 발자취는 달에 머물러 있지만, 핵융합 기술과 재료 과학이 발전하면 화성과 그보다 먼 태양계 끝까지 가는 일도 가능해질 것이다.",
        # 영어 샘플 (약 200 단어/글자)
        "Large language models (LLMs) are a type of artificial intelligence (AI) trained on vast amounts of text data to understand and generate human-like language. These models use deep learning techniques, specifically transformers, to process and predict the next word in a sequence. LLMs like GPT-4, Llama, and Claude have demonstrated remarkable capabilities in coding, translation, and creative writing. However, they also face challenges such as hallucinations, where the model generates factually incorrect information, and the need for significant computational resources.",
        "The development of sustainable energy is crucial for the future of our planet. As climate change continues to impact global weather patterns, transitioning from fossil fuels to renewable sources like solar, wind, and hydroelectric power has become an urgent priority. Innovations in battery storage technology and smart grid management are essential to ensure a reliable energy supply. International cooperation and policy frameworks are also necessary to drive the global shift towards a greener economy and reduce carbon emissions.",
        # 한/영 혼합 샘플
        "Python 은 간결한 문법과 강력한 생태계로 잘 알려진 고급 프로그래밍 언어이다. It is widely used in data science, machine learning, and web development. 개발자는 NumPy, Pandas, and PyTorch 같은 라이브러리로 복잡한 애플리케이션을 빠르게 만들 수 있다. 코드가 영어처럼 읽혀서 Python 을 배우는 과정은 즐겁다. Whether you are a beginner or an expert, Python offers something for everyone.",
    ]
    
    total_compression = 0
    for i, text in enumerate(test_texts):
        encoded = tokenizer.encode(text)
        token_count = len(encoded)
        char_count = len(text)
        compression_ratio = char_count / token_count
        total_compression += compression_ratio
        print(f"샘플 {i+1} | 글자 수: {char_count:4} | Tokens: {token_count:3} | 압축률: {compression_ratio:.2f}")
    
    print(f"평균 압축률: {total_compression / len(test_texts):.2f}")
    print('-'*100)
    print('스트리밍 디코딩 (바이트 버퍼) 테스트:')
    input_ids = model_inputs['input_ids']
    token_cache = []
    for tid in input_ids:
        token_cache.append(tid)
        current_decode = tokenizer.decode(token_cache)
        if current_decode and '\ufffd' not in current_decode:
            display_ids = token_cache[0] if len(token_cache) == 1 else token_cache
            raw_tokens = [tokenizer.convert_ids_to_tokens(int(t)) for t in (token_cache if isinstance(token_cache, list) else [token_cache])]
            print(f'Token ID: {str(display_ids):15} -> Raw: {str(raw_tokens):20} -> Decode Str: {current_decode}')
            token_cache = []

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="한/영 BPE 토크나이저 학습")
    parser.add_argument('--data_path', type=str, default=os.path.join(ROOT, 'dataset', 'pretrain_ko_en.jsonl'), help="학습 텍스트 jsonl ({\"text\"} 또는 {\"conversations\"})")
    parser.add_argument('--out_dir', type=str, default=os.path.join(ROOT, 'model'), help="tokenizer.json · tokenizer_config.json 을 저장할 폴더")
    parser.add_argument('--vocab_size', type=int, default=6400, help="vocab 크기 (MiniMindConfig.vocab_size 와 같아야 한다)")
    parser.add_argument('--max_lines', type=int, default=0, help="0 이면 전부, 양수면 앞의 N 줄만 사용 (빠른 시험 실행)")
    args = parser.parse_args()
    train_tokenizer(args.data_path, args.out_dir, args.vocab_size, max_lines=args.max_lines)
    eval_tokenizer(args.out_dir)
