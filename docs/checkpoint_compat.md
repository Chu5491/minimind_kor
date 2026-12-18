# 체크포인트 호환

가중치 파일이 언제 서로 호환되고 언제 깨지는지, 그리고 이 저장소가 그것을 어떻게 지키는지 정리합니다(설계 결정 D-2).

## 1. 파일 세 종류

| 파일 | 만드는 곳 | 내용 |
|---|---|---|
| `out/{이름}_{hidden}[_moe].pth` | `trainer/trainer_utils.py` 의 `save_weights()` | 추론용 state_dict (fp16) |
| `out/{이름}_{hidden}[_moe].json` | `save_weights()` | 토크나이저 사이드카: `tokenizer_sha256`, `vocab_size`, `hidden_size`, `num_hidden_layers`, `use_moe` |
| `checkpoints/{이름}_{hidden}[_moe]_resume.pth` | `lm_checkpoint()` | 학습 재개용: model, optimizer, epoch, step, world_size, wandb_id (+ 트레이너에 따라 scaler, scheduler, PPO 의 critic) |

LoRA 는 어댑터 가중치만 `model/model_lora.py` 의 `save_lora()` 로 저장하므로 사이드카가 없습니다.

## 2. 무엇을 고정하는가

| 단계 | 고정하는 것 | 확인하는 테스트 |
|---|---|---|
| L0 | state_dict 의 key · shape · dtype (dense 91개, MoE 171개) | `tests/smoke_model.py` |
| L1 | 같은 가중치 · 같은 입력에서 logits, 생성 결과, 학습 loss | `tests/smoke_model.py`, `tests/smoke_train.py`, `tests/smoke_advanced.py` |
| L2 | 재개용 체크포인트의 항목과, 서로의 체크포인트로 이어 학습했을 때의 loss | `tests/smoke_checkpoint.py` |

- L0 이 깨지는 변경: 모듈 이름 바꾸기(`q_proj` → `query` 등), `hidden_size` · `num_hidden_layers` · `use_moe` 바꾸기. key 이름은 Qwen3 변환(`scripts/convert_model.py`)과 LoRA 대상 선택도 쓰므로 Phase 3 의 가독성 작업에서도 바꾸지 않았습니다.
- `freqs_cos` · `freqs_sin`(RoPE 각도표)은 다시 계산할 수 있어 state_dict 에 들어가지 않습니다.
- `lm_head.weight` 와 `model.embed_tokens.weight` 는 같은 행렬을 공유합니다(`tie_word_embeddings`).
- L2: GPU 수(world_size)가 바뀌면 `lm_checkpoint()` 가 step 을 자동으로 환산합니다.

## 3. 토크나이저 사이드카

vocab 크기가 같으면 다른 토크나이저로 학습한 가중치도 shape 이 같아 **에러 없이 로드되고, 출력만 조용히 망가집니다**. 그래서 가중치를 저장할 때 토크나이저 파일(`model/tokenizer.json`)의 sha256 을 옆에 적어 두고, 불러올 때 지금 토크나이저와 비교합니다.

| 상황 | 동작 |
|---|---|
| 사이드카의 sha256 = 지금 토크나이저 | 로드 |
| 다름 | `ValueError` 로 멈춤 (`check_weight_sidecar()`) |
| 사이드카 없음 | 경고만 출력하고 로드 (예전에 만든 가중치) |
| state_dict key 가 하나라도 다름 | `init_model()` 의 `strict=True` 로드에서 `RuntimeError` |

사이드카를 확인하는 곳: `trainer/trainer_utils.py` 의 `init_model()`(모든 트레이너), `eval_llm.py`, `scripts/convert_model.py`, `scripts/eval_toolcall.py`, `scripts/serve_openai_api.py`.
예외: `scripts/convert_model.py` 의 MiniMind 형식 변환과 LoRA 병합은 원본처럼 `strict=False` 로 로드합니다.

## 4. 토크나이저 교체(Phase 4)가 바꾼 것

- 원본 중국어 토크나이저로 학습한 원본 공개 가중치는 이 저장소의 한/영 토크나이저와 **호환되지 않습니다**. vocab 크기(6400)와 special token id(pad 0, bos 1, eos 2)는 같아서 shape 은 맞지만, 각 id 가 가리키는 글자가 다릅니다. 사이드카 검사가 이것을 막습니다.
- 원본 토크나이저는 `model/tokenizer_zh_original/` 에 그대로 있어 비교 실험에 쓸 수 있습니다.
- 원본 코드와 결과를 비교하는 테스트(`tests/smoke_train.py`, `tests/smoke_checkpoint.py`)는 원본 코드 사본에도 지금 토크나이저를 넣어, 학습 코드의 차이만 비교합니다.

## 5. 원본과의 관계

- 비교 기준: 태그 `upstream-7ba28a9` (원본 저장소의 커밋). 구조만 바꾼 Phase 1~3 은 이 기준과 L0 · L1 · L2 가 같음을 확인했습니다.
- 심화 트레이너(Phase 5)는 Phase 5 시작 시점의 코드(`81bb2fd`)와 step 별 로그 · 저장한 가중치가 같음을 확인합니다(`tests/smoke_advanced.py`).
- 학습한 가중치를 Hugging Face 생태계에서 쓰려면 `scripts/convert_model.py` 로 Qwen3 형식으로 바꿉니다. 변환 전후 logits 가 같은지는 `tests/smoke_scripts.py` 가 확인합니다.
