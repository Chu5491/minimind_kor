import os
import sys
import json

__package__ = "scripts"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import torch
import transformers
import warnings
from transformers import AutoTokenizer, AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from model.model_minimind import MiniMindConfig, MiniMindForCausalLM
from model.model_lora import apply_lora, merge_lora
from trainer.trainer_utils import ROOT_DIR, check_weight_sidecar

warnings.filterwarnings('ignore', category=UserWarning)

def convert_torch2transformers_minimind(torch_path, transformers_path, dtype=torch.float16):
    MiniMindConfig.register_for_auto_class()
    MiniMindForCausalLM.register_for_auto_class("AutoModelForCausalLM")
    lm_model = MiniMindForCausalLM(lm_config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check_weight_sidecar(torch_path)  # 다른 토크나이저로 학습한 가중치면 여기서 멈춘다
    state_dict = torch.load(torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    lm_model = lm_model.to(dtype)  # 모델 가중치 정밀도(dtype) 변환
    model_params = sum(p.numel() for p in lm_model.parameters() if p.requires_grad)
    print(f'모델 파라미터 수: {model_params / 1e6} 백만 = {model_params / 1e9} B (Billion)')
    lm_model.save_pretrained(transformers_path, safe_serialization=False)
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT_DIR, 'model'))
    tokenizer.save_pretrained(transformers_path)
    # ======= transformers 5.0 이상에서도 이전 버전 형식으로 저장하는 호환 처리 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"모델을 Transformers-MiniMind 포맷으로 저장했습니다: {transformers_path}")


# QwenForCausalLM/LlamaForCausalLM 구조로 변환해 생태계 도구와 호환되게 한다
def convert_torch2transformers(torch_path, transformers_path, dtype=torch.float16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    check_weight_sidecar(torch_path)  # 다른 토크나이저로 학습한 가중치면 여기서 멈춘다
    state_dict = torch.load(torch_path, map_location=device)
    common_config = {
        "vocab_size": lm_config.vocab_size,
        "hidden_size": lm_config.hidden_size,
        "intermediate_size": lm_config.intermediate_size,
        "num_hidden_layers": lm_config.num_hidden_layers,
        "num_attention_heads": lm_config.num_attention_heads,
        "num_key_value_heads": lm_config.num_key_value_heads,
        "head_dim": lm_config.hidden_size // lm_config.num_attention_heads,
        "max_position_embeddings": lm_config.max_position_embeddings,
        "rms_norm_eps": lm_config.rms_norm_eps,
        "rope_theta": lm_config.rope_theta,
        "tie_word_embeddings": lm_config.tie_word_embeddings
    }
    if not lm_config.use_moe:
        qwen_config = Qwen3Config(
            **common_config, 
            use_sliding_window=False, 
            sliding_window=None
        )
        qwen_model = Qwen3ForCausalLM(qwen_config)
    else:
        qwen_config = Qwen3MoeConfig(
            **common_config,
            num_experts=lm_config.num_experts,
            num_experts_per_tok=lm_config.num_experts_per_tok,
            moe_intermediate_size=lm_config.moe_intermediate_size,
            norm_topk_prob=lm_config.norm_topk_prob
        )
        qwen_model = Qwen3MoeForCausalLM(qwen_config)
        # ======= transformers 5.0 이상에서도 이전 버전 형식으로 저장하는 호환 처리 =======
        if int(transformers.__version__.split('.')[0]) >= 5:
            new_sd = {k: v for k, v in state_dict.items() if 'experts.' not in k or 'gate.weight' in k}
            for l in range(lm_config.num_hidden_layers):
                p = f'model.layers.{l}.mlp.experts'
                new_sd[f'{p}.gate_up_proj'] = torch.cat([torch.stack([state_dict[f'{p}.{e}.gate_proj.weight'] for e in range(lm_config.num_experts)]), torch.stack([state_dict[f'{p}.{e}.up_proj.weight'] for e in range(lm_config.num_experts)])], dim=1)
                new_sd[f'{p}.down_proj'] = torch.stack([state_dict[f'{p}.{e}.down_proj.weight'] for e in range(lm_config.num_experts)])
            state_dict = new_sd

    qwen_model.load_state_dict(state_dict, strict=True)
    qwen_model = qwen_model.to(dtype)  # 모델 가중치 정밀도(dtype) 변환
    qwen_model.save_pretrained(transformers_path)
    model_params = sum(p.numel() for p in qwen_model.parameters() if p.requires_grad)
    print(f'모델 파라미터 수: {model_params / 1e6} 백만 = {model_params / 1e9} B (Billion)')
    tokenizer = AutoTokenizer.from_pretrained(os.path.join(ROOT_DIR, 'model'))
    tokenizer.save_pretrained(transformers_path)

    # ======= transformers 5.0 이상에서도 이전 버전 형식으로 저장하는 호환 처리 =======
    if int(transformers.__version__.split('.')[0]) >= 5:
        tokenizer_config_path, config_path = os.path.join(transformers_path, "tokenizer_config.json"), os.path.join(transformers_path, "config.json")
        json.dump({**json.load(open(tokenizer_config_path, 'r', encoding='utf-8')), "tokenizer_class": "PreTrainedTokenizerFast", "extra_special_tokens": {}}, open(tokenizer_config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
        config = json.load(open(config_path, 'r', encoding='utf-8'))
        config['rope_theta'] = lm_config.rope_theta; config['rope_scaling'] = None; del config['rope_parameters']
        json.dump(config, open(config_path, 'w', encoding='utf-8'), indent=2, ensure_ascii=False)
    print(f"모델을 Transformers 포맷으로 저장했습니다: {transformers_path}")


def convert_transformers2torch(transformers_path, torch_path):
    model = AutoModelForCausalLM.from_pretrained(transformers_path, trust_remote_code=True)
    torch.save({k: v.cpu().half() for k, v in model.state_dict().items()}, torch_path)
    print(f"모델을 PyTorch 포맷으로 저장했습니다: {torch_path}")


def convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path, lora_rank=16):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    lm_model = MiniMindForCausalLM(lm_config).to(device)
    check_weight_sidecar(base_torch_path)  # 다른 토크나이저로 학습한 가중치면 여기서 멈춘다
    state_dict = torch.load(base_torch_path, map_location=device)
    lm_model.load_state_dict(state_dict, strict=False)
    apply_lora(lm_model, rank=lora_rank)
    merge_lora(lm_model, lora_path, merged_torch_path)
    print(f"LoRA 를 병합해 기반 모델 구조의 PyTorch 포맷으로 저장했습니다: {merged_torch_path}")


def convert_jinja_to_json(jinja_path):
    with open(jinja_path, 'r') as f: template = f.read()
    escaped = json.dumps(template)
    print(f'"chat_template": {escaped}')


def convert_json_to_jinja(json_file_path, output_path):
    with open(json_file_path, 'r') as f: config = json.load(f)
    template = config['chat_template']
    with open(output_path, 'w') as f: f.write(template)
    print(f"템플릿을 jinja 파일로 저장했습니다: {output_path}")


if __name__ == '__main__':
    lm_config = MiniMindConfig(hidden_size=768, num_hidden_layers=8, max_seq_len=8192, use_moe=False)

    # convert torch to transformers
    torch_path = os.path.join(ROOT_DIR, 'out', f"full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth")
    transformers_path = os.path.join(ROOT_DIR, 'minimind-3')
    convert_torch2transformers(torch_path, transformers_path)

    # # merge lora
    # base_torch_path = os.path.join(ROOT_DIR, 'out', f"full_sft_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth")
    # lora_path = os.path.join(ROOT_DIR, 'out', f"lora_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth")
    # merged_torch_path = os.path.join(ROOT_DIR, 'out', f"merge_identity_{lm_config.hidden_size}{'_moe' if lm_config.use_moe else ''}.pth")
    # convert_merge_base_lora(base_torch_path, lora_path, merged_torch_path)

    # convert_transformers2torch(transformers_path, torch_path)
    # convert_json_to_jinja(os.path.join(ROOT_DIR, 'model', 'tokenizer_config.json'), os.path.join(ROOT_DIR, 'model', 'chat_template.jinja'))
    # convert_jinja_to_json(os.path.join(ROOT_DIR, 'model', 'chat_template.jinja'))
