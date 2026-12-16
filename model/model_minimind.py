"""
model_minimind.py — MiniMind 모델 전체: 설정(Config) · 블록 · 언어 모델(CausalLM) · 생성(generate)

텐서 흐름 (B=batch, T=sequence length, D=hidden_size, H=query head 수, KV=key/value head 수, hd=head_dim, I=FFN 중간 차원, V=vocab_size)
  input_ids [B, T]
    → embed_tokens                                    → hidden [B, T, D]
    → MiniMindBlock × num_hidden_layers               → hidden [B, T, D]
         RMSNorm → Attention (GQA + RoPE, q [B, H, T, hd], k/v [B, KV, T, hd]) → + residual
         RMSNorm → FeedForward (SwiGLU, [B, T, I]) 또는 MOEFeedForward     → + residual
    → RMSNorm → lm_head                               → logits [B, T, V]

주의: 모듈 · 파라미터 이름(embed_tokens, layers.N.self_attn.q_proj, mlp.experts.N.gate_proj, lm_head …)은
state_dict 의 key 라서 바꾸지 않는다. 체크포인트 호환, Qwen3 변환(scripts/convert_model.py), LoRA 대상 선택이 이 이름에 의존한다.
파일도 하나로 둔다: transformers 포맷으로 내보낼 때(register_for_auto_class) 이 파일이 그대로 복사된다.
"""
import math, torch, torch.nn.functional as F
from torch import nn
from transformers.activations import ACT2FN
from transformers import PreTrainedModel, GenerationMixin, PretrainedConfig
from transformers.modeling_outputs import MoeCausalLMOutputWithPast

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Config
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class MiniMindConfig(PretrainedConfig):
    model_type = "minimind"
    def __init__(self, hidden_size=768, num_hidden_layers=8, use_moe=False, **kwargs):
        super().__init__(**kwargs)
        self.hidden_size = hidden_size                                    # D: 토큰 하나를 나타내는 벡터 차원
        self.num_hidden_layers = num_hidden_layers                        # 트랜스포머 블록 수
        self.use_moe = use_moe                                            # True 면 FFN 대신 MoE(여러 expert 중 일부만 사용)
        self.dropout = kwargs.get("dropout", 0.0)                         # dropout 비율 (기본 0: 끔)
        self.vocab_size = kwargs.get("vocab_size", 6400)                  # V: vocab 크기 = embedding 행 수 = logits 마지막 차원
        self.bos_token_id = kwargs.get("bos_token_id", 1)                 # <|im_start|>
        self.eos_token_id = kwargs.get("eos_token_id", 2)                 # <|im_end|>
        self.flash_attn = kwargs.get("flash_attn", True)                  # 가능하면 F.scaled_dot_product_attention 사용
        self.num_attention_heads = kwargs.get("num_attention_heads", 8)   # H: query head 수
        self.num_key_value_heads = kwargs.get("num_key_value_heads", 4)   # KV: key/value head 수 (H 보다 작으면 GQA)
        self.head_dim = kwargs.get("head_dim", self.hidden_size // self.num_attention_heads)  # hd = D / H
        self.hidden_act = kwargs.get("hidden_act", 'silu')                # SwiGLU 의 gate 쪽 활성화 함수
        self.intermediate_size = kwargs.get("intermediate_size", math.ceil(hidden_size * math.pi / 64) * 64)  # I ≈ D·π 를 64 배수로 올림 (768 → 2432)
        self.max_position_embeddings = kwargs.get("max_position_embeddings", 32768)  # RoPE 각도표를 미리 만들어 둘 최대 위치 수
        self.rms_norm_eps = kwargs.get("rms_norm_eps", 1e-6)
        self.rope_theta = kwargs.get("rope_theta", 1e6)                   # RoPE base: 클수록 천천히 회전해 긴 문맥에 유리
        self.tie_word_embeddings = kwargs.get("tie_word_embeddings", True)  # embed_tokens 와 lm_head 가 같은 [V, D] 가중치를 공유
        self.inference_rope_scaling = kwargs.get("inference_rope_scaling", False)  # True 면 추론 때 YaRN 으로 RoPE 를 늘린다
        self.rope_scaling = {
            "beta_fast": 32,
            "beta_slow": 1,
            "factor": 16,
            "original_max_position_embeddings": 2048,
            "attention_factor": 1.0,
            "type": "yarn"
        } if self.inference_rope_scaling else None
        ### MoE specific configs (ignored if use_moe = False)
        self.num_experts = kwargs.get("num_experts", 4)                   # E: expert(FFN) 개수
        self.num_experts_per_tok = kwargs.get("num_experts_per_tok", 1)   # k: token 하나가 쓰는 expert 수 (top-k)
        self.moe_intermediate_size = kwargs.get("moe_intermediate_size", self.intermediate_size)
        self.norm_topk_prob = kwargs.get("norm_topk_prob", True)          # 고른 k 개 expert 가중치를 합이 1 이 되게 정규화
        self.router_aux_loss_coef = kwargs.get("router_aux_loss_coef", 5e-4)  # expert 쏠림을 막는 load balancing loss 계수

# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
#                                     MiniMind Model
# 🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏🌎🌍🌏
class RMSNorm(torch.nn.Module):
    # y = x / sqrt(mean(x²) + eps) · weight   (LayerNorm 과 달리 평균을 빼지 않고 크기만 맞춘다)
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))  # [dim] 학습되는 채널별 배율

    def norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)  # 마지막 차원 기준으로 정규화, shape 그대로

    def forward(self, x):
        return (self.weight * self.norm(x.float())).type_as(x)  # 정규화는 fp32 로 계산하고 원래 dtype 으로 되돌린다

def precompute_freqs_cis(dim: int, end: int = int(32 * 1024), rope_base: float = 1e6, rope_scaling: dict = None):
    # RoPE 각도표를 미리 계산한다. 위치 t, 차원 쌍 i 의 회전 각도 = t · freq_i,  freq_i = 1 / base^(2i / dim)
    freqs, attn_factor = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)), 1.0  # [dim/2]: 앞쪽 차원일수록 빨리 회전
    if rope_scaling is not None: # YaRN: f'(i) = f(i)((1-γ) + γ/s), where γ∈[0,1] is linear ramp
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048), rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0), rope_scaling.get("beta_slow", 1.0), rope_scaling.get("attention_factor", 1.0)
        )
        if end / orig_max > 1.0:
            # inv_dim(b): 학습 길이(orig_max) 동안 정확히 b 바퀴 도는 차원 번호.
            # 그보다 빨리 도는 고주파 차원(< low)은 그대로 두고, 느리게 도는 저주파 차원(> high)은 1/factor 로 늦춘다
            inv_dim = lambda b: (dim * math.log(orig_max / (b * 2 * math.pi))) / (2 * math.log(rope_base))
            low, high = max(math.floor(inv_dim(beta_fast)), 0), min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1)
            ramp = torch.clamp((torch.arange(dim // 2, device=freqs.device).float() - low) / max(high - low, 0.001), 0, 1)  # [dim/2], 0 → 1
            freqs = freqs * (1 - ramp + ramp / factor)
    t = torch.arange(end, device=freqs.device)  # [end]: 위치 0 … end-1
    freqs = torch.outer(t, freqs).float()       # [end, dim/2]: 각도 = 위치 × 주파수
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor  # [end, dim]: rotate_half 의 (앞 절반, 뒤 절반) 짝에 맞춰 두 번 이어 붙인다
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor  # [end, dim]
    return freqs_cos, freqs_sin

def rotate_half(x):
    # 마지막 차원을 반으로 나눠 (x1, x2) → (-x2, x1): 차원 쌍 (x1_i, x2_i) 를 90° 돌린 것
    return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    # q [B, T, H, hd], k [B, T, KV, hd], cos/sin [T, hd] → unsqueeze → [T, 1, hd] 로 head 축에 broadcast
    # 회전: x·cosθ + rotate_half(x)·sinθ. 이렇게 돌리면 q·k 내적이 두 토큰의 상대 위치(거리)에만 의존한다
    q_embed = ((q * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(q) * sin.unsqueeze(unsqueeze_dim))).to(q.dtype)
    k_embed = ((k * cos.unsqueeze(unsqueeze_dim)) + (rotate_half(k) * sin.unsqueeze(unsqueeze_dim))).to(k.dtype)
    return q_embed, k_embed

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    # GQA: k/v head 를 n_rep 번씩 복제해 query head 수에 맞춘다. [B, T, KV, hd] → [B, T, KV·n_rep = H, hd]
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1: return x
    return (x[:, :, :, None, :].expand(bs, slen, num_key_value_heads, n_rep, head_dim).reshape(bs, slen, num_key_value_heads * n_rep, head_dim))

class Attention(nn.Module):
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.num_key_value_heads = config.num_attention_heads if config.num_key_value_heads is None else config.num_key_value_heads
        self.n_local_heads = config.num_attention_heads   # H
        self.n_local_kv_heads = self.num_key_value_heads  # KV
        self.n_rep = self.n_local_heads // self.n_local_kv_heads  # k/v head 하나를 query head 몇 개가 같이 쓰는지
        self.head_dim = config.head_dim                   # hd
        self.is_causal = True                             # 언어 모델이라 뒤쪽 토큰은 보지 못한다
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=False)  # D → H·hd
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)   # D → KV·hd
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)   # D → KV·hd
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)  # H·hd → D
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)  # QK-Norm: head 마다 q 를 정규화
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention') and config.flash_attn

    def forward(self, x, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        bsz, seq_len, _ = x.shape  # x: [B, T, D]
        # 1) Q · K · V 투영 후 head 로 나누기: [B, T, D] → q [B, T, H, hd], k · v [B, T, KV, hd]
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.n_local_kv_heads, self.head_dim)
        # 2) QK-Norm: q · k 를 head 마다 RMSNorm 해서 attention score 의 크기를 안정시킨다
        xq, xk = self.q_norm(xq), self.k_norm(xk)
        # 3) RoPE: 위치마다 다른 각도로 q · k 를 회전시켜 위치 정보를 넣는다 (v 는 돌리지 않는다)
        cos, sin = position_embeddings  # 각각 [T, hd]
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        # 4) KV cache: 이전 step 에서 계산해 둔 k · v 뒤에 이번 토큰의 k · v 를 붙인다 → [B, T_past + T, KV, hd]
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None
        # 5) GQA 로 k · v head 를 H 개로 늘리고 head 축을 앞으로: q [B, H, T, hd], k · v [B, H, T_total, hd]
        xq, xk, xv = (xq.transpose(1, 2), repeat_kv(xk, self.n_rep).transpose(1, 2), repeat_kv(xv, self.n_rep).transpose(1, 2))
        # 6) attention = softmax(q · kᵀ / √hd + mask) · v → [B, H, T, hd]
        #    flash 경로(PyTorch fused kernel)와 아래 수동 경로는 같은 계산이다 (tests/smoke_model.py 의 [flash] 확인).
        #    KV cache 로 이어 계산하거나 padding mask 가 있으면 mask 를 직접 다뤄야 해서 수동 경로를 쓴다.
        use_flash = self.flash and (seq_len > 1) and (not self.is_causal or past_key_value is None) and (attention_mask is None or torch.all(attention_mask == 1))
        if use_flash:
            output = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=self.dropout if self.training else 0.0, is_causal=self.is_causal)
        else:
            scores = (xq @ xk.transpose(-2, -1)).float() / math.sqrt(self.head_dim)  # [B, H, T, T_total]
            if self.is_causal:
                # causal mask [T, T]: 대각선 위쪽(미래 위치)을 -inf 로. cache 된 과거 key 는 앞쪽 열이라 모두 보인다
                causal_mask = torch.full((seq_len, seq_len), float("-inf"), device=scores.device).triu(1)
                scores[:, :, :, -seq_len:] += causal_mask
            if attention_mask is not None:
                # padding mask: attention_mask [B, T_total] 에서 0 인 자리(padding)에 큰 음수를 더해 softmax 결과가 0 이 되게 한다
                scores += (1.0 - attention_mask.to(scores.dtype).unsqueeze(1).unsqueeze(2)) * -1e9  # [B, 1, 1, T_total] 로 broadcast
            probs = F.softmax(scores, dim=-1).type_as(xq)  # [B, H, T, T_total]: 각 query 가 key 들에 나눠 주는 가중치 (합 = 1)
            output = self.attn_dropout(probs) @ xv          # [B, H, T, hd]: v 의 가중 평균
        # 7) head 를 다시 이어 붙이고 출력 투영: [B, H, T, hd] → [B, T, H·hd] → [B, T, D]
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv

class FeedForward(nn.Module):
    # SwiGLU FFN: down( act(gate(x)) * up(x) ),  [B, T, D] → [B, T, I] → [B, T, D]
    def __init__(self, config: MiniMindConfig, intermediate_size: int = None):
        super().__init__()
        intermediate_size = intermediate_size or config.intermediate_size
        self.gate_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)  # D → I, 활성화를 거쳐 문(gate) 역할
        self.down_proj = nn.Linear(intermediate_size, config.hidden_size, bias=False)  # I → D
        self.up_proj = nn.Linear(config.hidden_size, intermediate_size, bias=False)    # D → I, 값 쪽
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class MOEFeedForward(nn.Module):
    # Mixture of Experts: router(gate)가 token 마다 E 개 expert(FeedForward) 중 k 개를 골라, 그 출력의 가중합을 쓴다
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)  # router: D → E
        self.experts = nn.ModuleList([FeedForward(config, intermediate_size=config.moe_intermediate_size) for _ in range(config.num_experts)])
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        batch_size, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)  # [B·T, D]: token 단위로 expert 를 고른다
        scores = F.softmax(self.gate(x_flat), dim=-1)  # [B·T, E]: router 확률
        topk_weight, topk_idx = torch.topk(scores, k=self.config.num_experts_per_tok, dim=-1, sorted=False)  # [B·T, k]
        if self.config.norm_topk_prob:
            if self.config.num_experts_per_tok > 1: 
                topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)  # 고른 k 개 가중치의 합을 1 로
            else:
                top1 = torch.topk(F.softmax(self.gate(x_flat.detach()), dim=-1), k=1, dim=-1, sorted=False)[0]
                topk_weight = top1 - top1.detach() + 1.0 # k=1: 1.0 forward on purpose, gradient via straight-through
        y = torch.zeros_like(x_flat)  # [B·T, D]
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)  # [B·T, k]: expert i 를 고른 자리
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()  # expert i 로 보낼 token 번호들
                weight = topk_weight[mask].view(-1, 1)            # 그 token 들의 router 가중치 [n, 1]
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))  # expert 출력 × 가중치를 제자리에 더한다
            elif self.training:
                # 이번 batch 에서 아무 token 도 못 받은 expert 도 계산 그래프에 넣는다 (값은 0). 빠지면 DDP 가 unused parameter 에러를 낸다
                y[0, 0] += 0 * sum(p.sum() for p in expert.parameters())
        if self.training and self.config.router_aux_loss_coef > 0:
            # load balancing loss: expert 별 (배정된 token 비율 × 평균 router 확률) 의 합. 한 expert 로 몰릴수록 커진다
            load = F.one_hot(topk_idx, self.config.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.config.num_experts * self.config.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(1).squeeze()
        return y.view(batch_size, seq_len, hidden_dim)  # [B, T, D]

class MiniMindBlock(nn.Module):
    # Pre-Norm 트랜스포머 블록: h = h + Attention(RMSNorm(h)),  h = h + FFN(RMSNorm(h))   (shape 은 계속 [B, T, D])
    def __init__(self, layer_id: int, config: MiniMindConfig):
        super().__init__()
        self.self_attn = Attention(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = FeedForward(config) if not config.use_moe else MOEFeedForward(config)

    def forward(self, hidden_states, position_embeddings, past_key_value=None, use_cache=False, attention_mask=None):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states), position_embeddings,
            past_key_value, use_cache, attention_mask
        )
        hidden_states += residual  # residual 연결 1: attention 출력에 입력을 더한다
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))  # residual 연결 2: FFN
        return hidden_states, present_key_value

class MiniMindModel(nn.Module):
    # embedding → 블록 N 개 → 마지막 RMSNorm.  input_ids [B, T] → hidden [B, T, D]
    def __init__(self, config: MiniMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = config.vocab_size, config.num_hidden_layers
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)  # [V, D] 표에서 토큰 ID 행을 꺼낸다
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList([MiniMindBlock(l, config) for l in range(self.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        freqs_cos, freqs_sin = precompute_freqs_cis(dim=config.head_dim, end=config.max_position_embeddings, rope_base=config.rope_theta, rope_scaling=config.rope_scaling)
        # persistent=False: 언제든 다시 계산할 수 있는 표라서 state_dict(체크포인트)에는 넣지 않는다
        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, **kwargs):
        batch_size, seq_length = input_ids.shape  # [B, T]
        if hasattr(past_key_values, 'layers'): past_key_values = None  # transformers 의 Cache 객체가 들어오면 버리고 자체 (k, v) list 를 쓴다
        past_key_values = past_key_values or [None] * len(self.layers)
        start_pos = past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0  # KV cache 로 이어 계산하면 위치는 cache 길이부터
        hidden_states = self.dropout(self.embed_tokens(input_ids))  # [B, T] → [B, T, D]
        # Recompute RoPE buffers lost during meta-device init (transformers>=5.x)
        if self.freqs_cos[0, 0] == 0:
            freqs_cos, freqs_sin = precompute_freqs_cis(dim=self.config.head_dim, end=self.config.max_position_embeddings, rope_base=self.config.rope_theta, rope_scaling=self.config.rope_scaling)
            self.freqs_cos, self.freqs_sin = freqs_cos.to(hidden_states.device), freqs_sin.to(hidden_states.device)
        position_embeddings = (self.freqs_cos[start_pos:start_pos + seq_length], self.freqs_sin[start_pos:start_pos + seq_length])  # 이번 위치들의 (cos, sin), 각각 [T, hd]
        presents = []  # 레이어마다 갱신된 (k, v) cache
        for layer, past_key_value in zip(self.layers, past_key_values):
            hidden_states, present = layer(
                hidden_states,
                position_embeddings,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask
            )
            presents.append(present)
        hidden_states = self.norm(hidden_states)  # [B, T, D]
        aux_loss = sum([l.mlp.aux_loss for l in self.layers if isinstance(l.mlp, MOEFeedForward)], hidden_states.new_zeros(1).squeeze())  # MoE 레이어 load balancing loss 의 합 (dense 면 0)
        return hidden_states, presents, aux_loss

class MiniMindForCausalLM(PreTrainedModel, GenerationMixin):
    # 언어 모델: MiniMindModel 위에 lm_head 를 얹어 다음 토큰 확률(logits)을 낸다.  hidden [B, T, D] → logits [B, T, V]
    config_class = MiniMindConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    def __init__(self, config: MiniMindConfig = None):
        self.config = config or MiniMindConfig()
        super().__init__(self.config)
        self.model = MiniMindModel(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)  # D → V
        if self.config.tie_word_embeddings: self.model.embed_tokens.weight = self.lm_head.weight  # 입력 embedding 과 같은 [V, D] 행렬을 공유
        self.post_init()

    def forward(self, input_ids, attention_mask=None, past_key_values=None, use_cache=False, logits_to_keep=0, labels=None, **kwargs):
        hidden_states, past_key_values, aux_loss = self.model(input_ids, attention_mask, past_key_values, use_cache, **kwargs)
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep  # 0 이면 전체 위치, n 이면 마지막 n 위치만
        logits = self.lm_head(hidden_states[:, slice_indices, :])  # [B, T, V]
        loss = None
        if labels is not None:
            # next-token prediction: 위치 t 의 logits 로 t+1 번째 토큰을 맞힌다 → logits 는 마지막, labels 는 첫 위치를 버려 한 칸 어긋나게 맞춘다
            x, y = logits[..., :-1, :].contiguous(), labels[..., 1:].contiguous()  # [B, T-1, V], [B, T-1]
            loss = F.cross_entropy(x.view(-1, x.size(-1)), y.view(-1), ignore_index=-100)  # label 이 -100 인 자리(padding · 학습하지 않을 구간)는 뺀다
        return MoeCausalLMOutputWithPast(loss=loss, aux_loss=aux_loss, logits=logits, past_key_values=past_key_values, hidden_states=hidden_states)
    
    # https://github.com/jingyaogong/minimind/discussions/611
    # transformers 의 generate 대신 직접 쓴 단순한 생성 루프: 한 step 에 한 토큰씩 뽑아 input_ids 뒤에 붙인다
    @torch.inference_mode()
    def generate(self, inputs=None, attention_mask=None, max_new_tokens=8192, temperature=0.85, top_p=0.85, top_k=50, eos_token_id=2, streamer=None, use_cache=True, num_return_sequences=1, do_sample=True, repetition_penalty=1.0, **kwargs):
        if do_sample and not 0 < temperature < math.inf: raise ValueError("Sampling temperature must be finite and positive")
        input_ids = kwargs.pop("input_ids", inputs).repeat(num_return_sequences, 1)  # [B, T]
        attention_mask = attention_mask.repeat(num_return_sequences, 1) if attention_mask is not None else None
        past_key_values = kwargs.pop("past_key_values", None)
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)  # [B]: eos 를 낸 문장 표시
        if streamer: streamer.put(input_ids.cpu())
        for _ in range(max_new_tokens):
            # 1) 순전파: KV cache 가 있으면 아직 계산하지 않은 뒤쪽 토큰만 넣는다
            past_len = past_key_values[0][0].shape[1] if past_key_values else 0
            outputs = self.forward(input_ids[:, past_len:], attention_mask, past_key_values, use_cache=use_cache, **kwargs)
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones(attention_mask.shape[0], 1)], -1) if attention_mask is not None else None
            # 2) 마지막 위치의 logits [B, V] 만 쓴다. temperature 로 나누면 분포가 날카로워지거나(<1) 평평해진다(>1)
            logits = outputs.logits[:, -1] / temperature if do_sample else outputs.logits[:, -1]
            # 3) repetition penalty: 이미 나온 토큰의 logit 을 깎는다 (양수는 나누고 음수는 곱한다)
            if repetition_penalty != 1.0:
                for i in range(input_ids.shape[0]):
                    seen = torch.unique(input_ids[i])
                    score = logits[i, seen]
                    logits[i, seen] = torch.where(score > 0, score / repetition_penalty, score * repetition_penalty)
            # 4) top-k: k 번째로 큰 logit 보다 작은 토큰은 후보에서 뺀다
            if do_sample and top_k > 0:
                kth_largest = torch.topk(logits, top_k)[0][..., -1, None]  # [B, 1]
                logits[logits < kth_largest] = -float('inf')
            # 5) top-p (nucleus): 확률이 큰 순서로 더해 top_p 에 이를 때까지의 토큰만 남긴다
            if do_sample and top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                mask = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p  # 정렬 순서 기준, 누적 확률이 top_p 를 넘은 자리
                shifted = F.pad(mask[..., :-1], (1, 0))  # 한 칸 밀어 top_p 를 처음 넘긴 토큰까지는 남긴다
                logits[mask.scatter(1, sorted_indices, shifted)] = -float('inf')  # 정렬 순서를 원래 vocab 순서로 되돌려 지운다
            # 6) 다음 토큰 고르기: 샘플링이면 확률에 따라 뽑고, 아니면 가장 큰 것(greedy)
            if do_sample:
                next_token = torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1)  # [B, 1]
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)  # [B, 1]
            if eos_token_id is not None: next_token = torch.where(finished.unsqueeze(-1), next_token.new_full((next_token.shape[0], 1), eos_token_id), next_token)  # 끝난 문장은 계속 eos
            input_ids = torch.cat([input_ids, next_token], dim=-1)  # [B, T+1]
            past_key_values = outputs.past_key_values if use_cache else None
            if streamer: streamer.put(next_token.cpu())
            if eos_token_id is not None:
                finished |= next_token.squeeze(-1).eq(eos_token_id)
                if finished.all(): break
        if streamer: streamer.end()
        if kwargs.get("return_kv"): return {'generated_ids': input_ids, 'past_kv': past_key_values}
        return input_ids