"""
rl_utils.py — [심화] 강화학습(PPO · GRPO · agent RL) 보상 계산에만 쓰는 도구: 외부 보상 모델 래퍼 · 반복 패널티
수식 안전 계산(safe_math_eval)은 scripts/ 의 도구 호출 데모도 쓰므로 trainer/trainer_utils.py 에 있다.
"""
import re
import torch
from transformers import AutoTokenizer, AutoModel


# ======== 보상 모델 (reward model) ========
class LMForRewardModel:
    def __init__(self, model_path, device="cuda", dtype=torch.float16):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(model_path, torch_dtype=dtype, trust_remote_code=True)
        self.model = self.model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def get_score(self, messages, response):
        history_text = "\n".join([f"{m['role']}: {m['content']}" for m in messages[:-1]])
        last_query = messages[-1]['content'] if messages else ""
        # internlm2 보상 모델은 중국어 · 영어로 학습되어, 대화 기록을 알리는 안내 문장은 영어로 둔다
        message_context = f"{history_text}\nAbove is the conversation history. My new question is:\n{last_query}" if history_text else last_query
        eval_messages = [
            {"role": "user", "content": message_context},
            {"role": "assistant", "content": response}
        ]
        score = self.model.get_score(self.tokenizer, eval_messages)
        return max(min(score, 3.0), -3.0)


# ======== 반복 패널티 (n-gram 반복 비율, 보상 감점용) ========
def rep_penalty(text, n=3, cap=0.5):
    cjk = ("\u3007\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
           "\U00020000-\U0002ee5f\U0002f800-\U0002fa1f\U00030000-\U0003347f")
    toks = re.findall(rf"[{cjk}]|[^\W{cjk}]+|[^\w\s]", text.lower())
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return min(cap, (len(grams) - len(set(grams))) * cap * 2 / len(grams)) if grams else 0.0
