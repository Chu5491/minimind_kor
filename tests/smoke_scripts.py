"""
smoke_scripts.py — scripts/ 스모크 테스트 (CPU, 초소형 가중치)

  1) convert      convert_model.convert_torch2transformers 로 바꾼 Qwen3 모델이 원래 MiniMind 와 같은 logits 를 내는가,
                  토크나이저를 저장소의 model/ 에서 가져오는가, 사이드카가 다른 토크나이저를 가리키면 변환 전에 멈추는가
  2) toolcall     eval_toolcall.init_model 이 사이드카를 확인하고 가중치를 불러와 도구 호출 평가 한 건을 끝까지 실행하는가,
                  데모 질문이 한국 기준(서울 · 원화)인가
  3) serve        serve_openai_api 의 /v1/chat/completions 처리 함수가 (HTTP 없이 직접 호출) OpenAI 형식 응답을 내는가
  4) defaults     scripts/*.py 에 cwd 기준 상대 경로('../')가 없고, device 기본값이 cuda → mps → cpu 인가

실행: .venv/bin/python tests/smoke_scripts.py   (serving 패키지 fastapi · uvicorn · pydantic · openai 필요)
"""
import os
import sys
import json
import hashlib
import argparse
import tempfile
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, ROOT)
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from trainer.trainer_utils import save_weights

HIDDEN, LAYERS = 64, 2
MODEL_DIR = os.path.join(ROOT, 'model')


def put_weight(save_dir):
    # 초소형 랜덤 가중치를 full_sft_64.pth + 사이드카(.json)로 저장한다
    torch.manual_seed(0)
    config = MiniMindConfig(hidden_size=HIDDEN, num_hidden_layers=LAYERS)
    save_weights(MiniMindForCausalLM(config), config, save_dir, 'full_sft')
    return config, os.path.join(save_dir, f'full_sft_{HIDDEN}.pth')


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.sha256(f.read()).hexdigest()


def convert():
    import scripts.convert_model as convert_model
    from transformers import Qwen3ForCausalLM
    with tempfile.TemporaryDirectory() as tmp:
        config, weight = put_weight(tmp)
        convert_model.lm_config = config  # 원래는 __main__ 에서 정하는 전역 설정을 테스트용 초소형으로 둔다
        out = os.path.join(tmp, 'minimind-hf')
        convert_model.convert_torch2transformers(weight, out)
        qwen = Qwen3ForCausalLM.from_pretrained(out, torch_dtype=torch.float32).eval()
        mini = MiniMindForCausalLM(config)
        mini.load_state_dict(torch.load(weight), strict=True)
        input_ids = torch.tensor([[1, 300, 1200, 4000, 77, 2]])  # [B=1, T=6]
        with torch.no_grad():
            diff = (qwen(input_ids).logits - mini.eval()(input_ids).logits).abs().max().item()  # [1, 6, V]
        assert diff < 1e-4, f'변환한 Qwen3 와 MiniMind 의 logits 차이 {diff}'
        assert sha256(os.path.join(out, 'tokenizer.json')) == sha256(os.path.join(MODEL_DIR, 'tokenizer.json')), '저장소 model/ 의 토크나이저가 아님'
        with open(weight[:-4] + '.json', 'w', encoding='utf-8') as f:
            json.dump({'tokenizer_sha256': '0' * 64}, f)
        try:
            convert_model.convert_torch2transformers(weight, os.path.join(tmp, 'refused'))
            raise AssertionError('다른 토크나이저의 사이드카인데 변환이 진행됨')
        except ValueError:
            pass
    print(f'[convert] Qwen3 변환 logits 최대 차이 {diff:.1e}, 토크나이저는 model/ 것, 사이드카 불일치 → ValueError')


def toolcall():
    import scripts.eval_toolcall as eval_toolcall
    prompts = [case['prompt'] for case in eval_toolcall.TEST_CASES]
    assert '오늘 서울 날씨 어때?' in prompts and not any(w in p for p in prompts for w in ('베이징', '위안화')), prompts
    with tempfile.TemporaryDirectory() as tmp:
        put_weight(tmp)
        args = argparse.Namespace(backend='local', load_from=MODEL_DIR, save_dir=tmp, weight='full_sft', hidden_size=HIDDEN,
                                  num_hidden_layers=LAYERS, use_moe=0, max_new_tokens=8, temperature=0.9, top_p=0.9, show_speed=0, device='cpu')
        model, tokenizer = eval_toolcall.init_model(args)
        case = eval_toolcall.TEST_CASES[0]
        eval_toolcall.run_case(case['prompt'], eval_toolcall.get_tools(case['tools']), args, model=model, tokenizer=tokenizer)
    print(f'[toolcall] 가중치 로드(사이드카 확인) → "{case["prompt"]}" 평가 1건 실행, 데모 질문 {len(prompts)}개는 한국 기준')


def serve():
    import scripts.serve_openai_api as server
    with tempfile.TemporaryDirectory() as tmp:
        put_weight(tmp)
        args = argparse.Namespace(load_from=MODEL_DIR, save_dir=tmp, weight='full_sft', lora_weight='None', lora_rank=16, hidden_size=HIDDEN,
                                  num_hidden_layers=LAYERS, max_seq_len=512, use_moe=0, inference_rope_scaling=False)
        server.device = 'cpu'  # 원래는 __main__ 에서 정하는 전역 값들
        server.model, server.tokenizer = server.init_model(args)
        request = server.ChatRequest(model='minimind', messages=[{'role': 'user', 'content': '안녕?'}], max_tokens=8, stream=False)
        response = server.chat_completions(request)
    message = response['choices'][0]['message']
    assert response['object'] == 'chat.completion' and message['role'] == 'assistant' and isinstance(message['content'], str), response
    print(f"[serve] /v1/chat/completions (stream=False) → assistant 응답, finish_reason={response['choices'][0]['finish_reason']}")


def defaults():
    names = sorted(n for n in os.listdir(os.path.join(ROOT, 'scripts')) if n.endswith('.py'))
    for name in names:
        with open(os.path.join(ROOT, 'scripts', name), encoding='utf-8') as f:
            source = f.read()
        assert '../' not in source, f'scripts/{name} 에 cwd 기준 상대 경로가 남음'
        # 실행 device 의 기본값 (--device 인자, web_demo 의 전역 device). convert_model 의 map_location 은 변환용이라 해당 없음
        old = ("parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'",
               'device = "cuda" if torch.cuda.is_available() else "cpu"')
        assert not any(o in source for o in old), f'scripts/{name}: device 기본값이 cuda/cpu 둘뿐'
        if "'--device'" in source or name == 'web_demo.py':
            assert 'default_device()' in source, f'scripts/{name}: default_device() 를 쓰지 않음'
    print(f'[defaults] scripts/ {len(names)}개: 상대 경로 없음, 실행 device 기본값은 default_device() (cuda → mps → cpu)')


if __name__ == '__main__':
    convert()
    toolcall()
    serve()
    defaults()
    print('OK')
