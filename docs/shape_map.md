# shape 지도: 텍스트에서 loss 까지

기본 설정(`MiniMindConfig()`: hidden 768, 블록 8개, dense) 기준으로 텐서 shape 이 어떻게 바뀌는지 따라갑니다. 코드의 shape 주석(`model/model_minimind.py`)과 같은 기호를 씁니다.

| 기호 | 뜻 | 기본값 |
|---|---|---|
| B | batch 크기 | `--batch_size` |
| T | 시퀀스 길이 (이번에 넣는 토큰 수) | 학습: `--max_seq_len` (pretrain 384, SFT 768) |
| D | hidden size (토큰 벡터 차원) | 768 |
| N | 트랜스포머 블록 수 | 8 |
| H | query head 수 | 8 |
| KV | key/value head 수 (H 보다 작으면 GQA) | 4 |
| hd | head 차원 = D / H | 96 |
| I | FFN 중간 차원 ≈ D·π 를 64 배수로 올림 | 2432 |
| V | vocab 크기 | 6400 |
| E, k | MoE expert 수, token 당 고르는 expert 수 | 4, 1 |

기본 dense 모델의 파라미터 수는 63.912M 입니다(embedding 과 lm_head 가 같은 [V, D] 행렬을 공유).

## 1. 데이터 → 입력

| 단계 | 코드 | shape |
|---|---|---|
| 텍스트 → 토큰 ID | tokenizer | 길이 L 의 list |
| pretrain 샘플 | `PretrainDataset.__getitem__` | input_ids [T], labels [T] (padding 자리는 -100) |
| SFT 샘플 | `SFTDataset.__getitem__` | input_ids [T], labels [T] (assistant 답변 구간 밖은 -100) |
| batch | DataLoader | input_ids [B, T], labels [B, T] |

## 2. 모델 안에서

```
input_ids [B, T]
  │ embed_tokens: [V, D] 표에서 행을 꺼낸다
hidden [B, T, D]
  │ × N 블록 (MiniMindBlock, Pre-Norm)
  │   ├─ RMSNorm                                   [B, T, D]
  │   ├─ Attention
  │   │    q_proj / k_proj / v_proj                q [B, T, H, hd], k · v [B, T, KV, hd]
  │   │    q_norm / k_norm (QK-Norm, head 마다)      shape 그대로
  │   │    RoPE (cos, sin 각각 [T, hd])             shape 그대로, q · k 만 회전
  │   │    KV cache 를 앞에 붙임                     k · v [B, T_past + T, KV, hd]
  │   │    repeat_kv + transpose                   q [B, H, T, hd], k · v [B, H, T_total, hd]
  │   │    scores = q · kᵀ / √hd (+ causal mask)    [B, H, T, T_total]
  │   │    softmax · v                             [B, H, T, hd]
  │   │    head 이어 붙이기 + o_proj                 [B, T, D]
  │   ├─ residual 더하기                            [B, T, D]
  │   ├─ RMSNorm                                   [B, T, D]
  │   ├─ FFN (SwiGLU): gate · up → [B, T, I], down → [B, T, D]
  │   │    (MoE 면 MOEFeedForward: token 별로 [B·T, D] 로 펴서 router [B·T, E], top-k [B·T, k])
  │   └─ residual 더하기                            [B, T, D]
  │ 마지막 RMSNorm                                  [B, T, D]
  │ lm_head: D → V (embed_tokens 와 같은 가중치)
logits [B, T, V]
```

- 선형층 가중치: q_proj [H·hd, D] = [768, 768], k_proj · v_proj [KV·hd, D] = [384, 768], o_proj [768, 768], gate_proj · up_proj [I, D] = [2432, 768], down_proj [768, 2432]. `nn.Linear` 의 weight 는 [출력, 입력] 순서입니다.
- KV cache 덕분에 생성할 때는 T = 1 로 새 토큰 하나만 넣고, 과거 k · v 는 cache 에서 가져옵니다(`MiniMindForCausalLM.generate`).

## 3. loss

```
logits [B, T, V] → 앞 T-1 위치   x [B, T-1, V]
labels [B, T]    → 뒤 T-1 위치   y [B, T-1]
cross_entropy(x.view(-1, V), y.view(-1), ignore_index=-100)  → 스칼라
```

위치 t 의 logits 가 t+1 번째 토큰을 맞히도록 한 칸 어긋나게 맞춥니다(`MiniMindForCausalLM.forward`). MoE 를 쓰면 load balancing 용 aux_loss 가 더해집니다.

## 4. RoPE 와 YaRN

`precompute_freqs_cis()` 는 위치 0 … 32767 의 회전 각도표(cos, sin 각각 [32768, hd])를 미리 만들어 두고, `MiniMindModel.forward` 가 이번 위치들의 [T, hd] 만 잘라 씁니다. 각도표는 언제든 다시 계산할 수 있어 state_dict 에 넣지 않습니다(`persistent=False`).

추론 때 `inference_rope_scaling=True`(`eval_llm.py` 의 `--inference_rope_scaling`)를 주면 YaRN 으로 저주파 차원의 회전을 1/16 로 늦춰, 학습 길이(2048)보다 긴 문맥에서 위치 정보가 덜 망가지게 합니다.

![RoPE 길이 외삽과 perplexity](../images/rope_ppl.png)

위 그림은 원본 프로젝트가 원본 모델(중국어 토크나이저)로 잰 결과입니다. 이 저장소의 한/영 모델로 다시 잰 값이 아니므로, 경향(YaRN 을 켜면 긴 문맥에서 perplexity 가 덜 오른다)만 참고하세요.

## 5. 확인

- `tests/smoke_model.py`: state_dict key · shape(L0), 같은 가중치에서의 logits · 생성 · loss(L1), flash 경로와 수동 attention 경로가 같은지, KV cache 유무가 같은 결과를 내는지.
- 직접 보고 싶다면 `Attention.forward` 안에 `print(xq.shape, xk.shape)` 를 넣고 README 의 초소형 학습 명령을 돌려 보세요.
