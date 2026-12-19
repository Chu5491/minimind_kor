# 스터디 로드맵

이 저장소를 **어떤 순서로, 어느 파일의 어느 함수부터** 읽으면 좋은지 정리한 문서입니다. 코어 경로(토크나이저 → pretrain → SFT → 추론)를 먼저 끝까지 따라간 뒤 심화 영역으로 넘어갑니다.
텐서 shape 은 [shape_map.md](shape_map.md), 가중치 · 체크포인트 형식은 [checkpoint_compat.md](checkpoint_compat.md) 를 함께 보세요.

## 0. 준비

```bash
for t in model tokenizer train checkpoint pipeline data; do .venv/bin/python tests/smoke_$t.py || break; done
```

스모크 테스트가 모두 `OK` 로 끝나면 환경이 준비된 것입니다. 각 테스트의 docstring 은 "이 코드에서 무엇이 중요한가" 의 목록이기도 합니다.
코드를 바꿔 보며 공부할 때는 바꾸기 전후로 같은 테스트를 돌려, 어떤 숫자가 왜 달라졌는지 확인하는 방식을 권합니다.

## 1. 코어 경로

| 단계 | 주제 | 읽을 곳 | 직접 확인 |
|---|---|---|---|
| 1 | 토크나이저: byte-level BPE, special token, chat template | `data_pipeline/train_tokenizer.py` 의 `train_tokenizer()`, `model/tokenizer_config.json` 의 `chat_template` | `tests/smoke_tokenizer.py` (id 0/1/2, round-trip, 압축률) |
| 2 | 데이터 → 텐서, label masking | `dataset/lm_dataset.py` 의 `PretrainDataset`, `SFTDataset.generate_labels`, `pre_processing_chat()` | `tests/smoke_pipeline.py` 의 formats, `tests/smoke_data.py` |
| 3 | embedding, RMSNorm, RoPE | `model/model_minimind.py` 의 `RMSNorm`, `precompute_freqs_cis()`, `rotate_half()`, `apply_rotary_pos_emb()` | [shape_map.md](shape_map.md) 의 RoPE 절 |
| 4 | Attention: GQA, QK-Norm, causal mask, KV cache | `Attention.forward`, `repeat_kv()` | `tests/smoke_model.py` 의 flash · cache 확인 |
| 5 | FFN(SwiGLU), 블록, residual | `FeedForward`, `MiniMindBlock`, `MiniMindModel.forward` | |
| 6 | logits 와 loss (next-token prediction) | `MiniMindForCausalLM.forward` | |
| 7 | 학습 루프: forward → loss → backward → optimizer step | `trainer/train_pretrain.py` 의 `train_epoch()`, `trainer/trainer_utils.py` 의 `get_lr()` | `tests/smoke_train.py` 의 loss_equal |
| 8 | SFT: pretrain 과 무엇이 다른가 (데이터 · label · 시작 가중치) | `trainer/train_full_sft.py` 의 `train_epoch()` | README 의 "초소형 학습과 추론 해 보기" |
| 9 | 추론: 샘플링(temperature · top-p), KV cache | `MiniMindForCausalLM.generate`, `eval_llm.py` | `tests/smoke_model.py` 의 L1 생성 비교 |
| 10 | 인프라: AMP, DDP, 재개, 가중치 저장 | `trainer/trainer_utils.py` 의 `autocast_context()`, `wrap_model()`, `lm_checkpoint()`, `save_weights()`, `init_model()` | `tests/smoke_checkpoint.py` |

단계별로 던져 볼 질문:

- 1: vocab 이 6400 인데 special token 36개와 byte 256개는 어디서 왔고, 원본 중국어 토크나이저와 한국어 압축률이 왜 이렇게 다른가?
- 2: SFT 에서 assistant 답변만 loss 를 받게 하려면 label 의 어느 자리를 -100 으로 두는가?
- 4: query head 8개가 key/value head 4개를 나눠 쓸 때 메모리는 얼마나 줄어드는가? KV cache 가 있으면 왜 수동 attention 경로를 쓰는가?
- 6: logits 와 labels 를 한 칸 어긋나게 맞추는 이유는?
- 7: gradient accumulation 에서 loss 를 `accumulation_steps` 로 나누는 이유는?

## 2. 심화 영역

심화 코드는 `trainer/advanced/` 와 `dataset/rl_dataset.py` 에 있고, 학습 로직은 원본(Phase 5 시작 시점)과 같습니다(`tests/smoke_advanced.py`).

| 순서 | 주제 | 읽을 곳 |
|---|---|---|
| 1 | MoE: router, top-k, load balancing loss | `model/model_minimind.py` 의 `MOEFeedForward` |
| 2 | LoRA: 저차원 행렬만 학습하기 | `model/model_lora.py` 의 `LoRA`, `apply_lora()`, `merge_lora()`, `trainer/advanced/train_lora.py` |
| 3 | 지식 증류(distillation): teacher 확률 분포 따라 하기 | `trainer/advanced/train_distillation.py` 의 `distillation_loss()` |
| 4 | DPO: 선호 쌍(chosen / rejected)으로 정책 직접 최적화 | `trainer/advanced/train_dpo.py` 의 `dpo_loss()`, `dataset/rl_dataset.py` 의 `DPODataset` |
| 5 | PPO / GRPO: rollout → 보상 → advantage → 정책 업데이트 | `trainer/advanced/train_ppo.py` 의 `ppo_train_epoch()`, `trainer/advanced/train_grpo.py` 의 `grpo_train_epoch()`, `trainer/advanced/rollout_engine.py` |
| 6 | agent RL: 도구 호출이 섞인 멀티턴 rollout | `trainer/advanced/train_agent.py` 의 `rollout_single()`, `calculate_rewards()` |
| 7 | 모델 변환 · 서빙 | `scripts/convert_model.py`, `scripts/serve_openai_api.py`, `scripts/eval_toolcall.py` |

강화학습 트레이너의 구조는 아래 그림과 같습니다(원본 프로젝트의 그림). 학습 쪽(왼쪽)은 PyTorch 로, rollout 쪽(오른쪽)은 `trainer/advanced/rollout_engine.py` 의 `TorchRolloutEngine`(같은 프로세스) 또는 `SGLangRolloutEngine`(HTTP 서버)으로 구현되어 있습니다. 점선으로 표시된 Megatron · DeepSpeed · VLLM 은 이 저장소에 구현되어 있지 않습니다.

![RL 학습 구조](../images/rl-structure.jpg)

- 보상은 외부 보상 모델(`trainer/advanced/rl_utils.py` 의 `LMForRewardModel`, 기본 internlm2-1_8b-reward)과 규칙 기반 점수(반복 패널티 `rep_penalty()`, agent RL 의 정답 확인)를 합친 값입니다.
- 심화 트레이너의 기본 데이터는 `data_pipeline/build_dpo.py`(DPO), `data_pipeline/build_lora.py`(LoRA 의료), `data_pipeline/build_rl.py`(PPO · GRPO 질문, agent RL 합성 질문)로 만듭니다(README 의 "한/영 학습 데이터 만들기"). 아주 작은 형식 예시는 `tests/fixtures/` 의 `dpo_tiny.jsonl`, `rlaif_tiny.jsonl`, `agent_tiny.jsonl` 에 있습니다.

## 3. 직접 해 볼 것

1. README 의 "초소형 학습과 추론 해 보기" 명령으로 pretrain → SFT → 추론을 몇 분 안에 끝까지 돌려 본다.
2. `model/model_minimind.py` 의 한 줄(예: RMSNorm 의 eps, RoPE base)을 바꾸고 `tests/smoke_model.py` 가 어느 숫자에서 실패하는지 본다.
3. `--hidden_size` · `--num_hidden_layers` 를 바꿔 파라미터 수와 loss 곡선이 어떻게 달라지는지 비교한다(가중치 파일 이름에 hidden size 가 들어가므로 서로 덮어쓰지 않는다).
