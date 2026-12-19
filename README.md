# MiniMind-KOR

한국어 | [English](./README_en.md)

**트랜스포머와 LLM 학습 파이프라인 전체를 코드 레벨에서 직접 읽고 돌려 보기 위한 한/영 스터디 프로젝트입니다.**

[jingyaogong/minimind](https://github.com/jingyaogong/minimind)(Apache-2.0)를 fork해서 다음 세 가지를 목표로 다시 정리하고 있습니다.

- 중국어 중심의 데이터, 토크나이저, 주석, 문서를 **한국어·영어 기준**으로 바꿉니다.
- 학습 루프가 인프라 코드(DDP, AMP, 로깅, 체크포인트)에 가려지지 않게 **구조를 나눕니다**.
- 입문 핵심 경로와 심화 기능을 구분하되, **원본 기능은 하나도 삭제하지 않습니다**.

> ✅ **마이그레이션 계획(Phase 0~6)을 모두 마쳤습니다(아래 [로드맵](#-마이그레이션-로드맵) 참고).**
> Phase 1~3에서 실행 경로, AMP, MPS, 가중치 로딩 보호, 코어 트레이너 구조, 모델 코드의 주석과 가독성을 바꿨습니다. Phase 4에서 토크나이저와 학습 데이터를 한/영으로 바꿨고, Phase 5에서 심화 트레이너를 `trainer/advanced/`로 정리했고, Phase 6에서 `scripts/` 정리, requirements 분리, `docs/` 스터디 문서를 더했습니다. 구조만 바꾼 단계마다 학습 결과(step별 loss)와 모델 출력이 바꾸기 전과 같은지 스모크 테스트로 확인합니다.
> 코드의 주석, 로그, 도움말, 에러 메시지, 평가·데모 프롬프트, 학습 중 모델에 입력되는 문자열까지 모두 한국어·영어로 바꿨습니다. 보상 모델에 넣는 안내 문장만 일부러 영어로 두었습니다. 보상 모델(internlm2-1_8b-reward)이 중국어·영어로 학습된 모델이기 때문입니다.

---

## 📌 설계 원칙

1. **투명성 우선.** 디자인 패턴, 깊은 상속, 설정 프레임워크를 들이지 않습니다. 순수 PyTorch 연산과 텐서 흐름이 코드에서 바로 읽혀야 합니다.
2. **이중 계층 분리.**
   - ML 로직과 인프라를 나눕니다. 순전파 → loss → 역전파 → optimizer step이 DDP, AMP, 로깅, 체크포인트 I/O 코드에 묻히지 않게 합니다.
   - 코어와 심화를 나눕니다. 입문 경로(토크나이저 → Pretrain → SFT → Eval)와 심화 영역(MoE, LoRA, DPO, RL)을 구분합니다.
3. **데이터 흐름 중심.** 디렉터리만 따라가도 `텍스트 → 토큰 ID → 벡터 → 트랜스포머 블록 → 확률 분포`의 흐름이 보이게 합니다. 주석은 한국어로 쓰고, ML 용어와 텐서 shape(`[B, T, D]`)는 영어로 함께 적습니다.
4. **재현성과 호환성.**
   - 데이터 수집과 토크나이저 학습을 누구나 다시 돌릴 수 있는 스크립트로 둡니다.
   - 리팩토링 중에도 체크포인트(`state_dict`)의 키를 바꾸지 않습니다.
5. **단계별 경량 검증.** 모든 변경은 CPU fp32 스모크 테스트로 원본과의 동등성을 확인한 뒤 들어갑니다.

## 🧠 모델 한눈에 보기

기본 설정은 `model/model_minimind.py`의 `MiniMindConfig` 기본값입니다.

| 항목 | 값 |
|---|---|
| 파라미터 수 | **63.9M** (dense, 실측) |
| hidden size `D` / layers | 768 / 8 |
| attention | GQA: query head 8, key/value head 4, `head_dim` 96, q/k RMSNorm |
| FFN | SwiGLU, intermediate 2432 |
| 위치 인코딩 | RoPE (`rope_theta` 1e6), 추론 시 YaRN 확장 옵션 |
| vocab `V` | 6400 (embedding과 `lm_head` 가중치 공유) |
| MoE 옵션 | `--use_moe 1`: expert 4개 중 top-1 |

데이터 흐름과 텐서 shape는 다음과 같습니다(`B`=batch, `T`=sequence length).

```
텍스트 ──tokenizer──▶ input_ids [B, T]
      ──embed_tokens──▶ hidden [B, T, D]
      ──MiniMindBlock × 8──▶ [B, T, D]
           RMSNorm → Attention(GQA + RoPE) → residual
           RMSNorm → FeedForward(SwiGLU)   → residual
      ──RMSNorm → lm_head──▶ logits [B, T, V]
      ──softmax──▶ 다음 토큰 확률 분포
```

![MiniMind Dense](./images/LLM-structure.jpg)
![MiniMind MoE](./images/LLM-structure-moe.jpg)

## 🗂️ 디렉터리 구조

```
minimind_kor/
├── model/
│   ├── model_minimind.py   # Config · RMSNorm · RoPE · Attention · FFN · MoE · CausalLM · generate
│   ├── model_lora.py       # [심화] LoRA
│   ├── tokenizer*.json     # 한/영 byte-level BPE (vocab 6400, data_pipeline/train_tokenizer.py 로 학습)
│   └── tokenizer_zh_original/  # 원본 중국어 중심 토크나이저 (비교용)
├── dataset/
│   ├── lm_dataset.py       # [코어] jsonl → (input_ids, labels): Pretrain · SFT Dataset, 대화 전처리
│   └── rl_dataset.py       # [심화] DPO · RLAIF(PPO/GRPO) · agent RL Dataset
├── trainer/
│   ├── train_pretrain.py   # [코어] 사전학습
│   ├── train_full_sft.py   # [코어] 지시 미세조정
│   ├── trainer_utils.py    # [인프라] DDP · AMP · seed · 체크포인트
│   └── advanced/           # [심화] train_lora / dpo / distillation / ppo / grpo / agent.py, rollout_engine.py, rl_utils.py(보상 모델 · 반복 패널티)
├── eval_llm.py             # 대화형 추론
├── scripts/                # 모델 변환(Qwen3/HF 포맷) · OpenAI 호환 서버 · 웹 데모
├── tests/                  # CPU fp32 스모크 테스트 + 초소형 fixtures
├── data_pipeline/          # 한/영 학습 데이터와 토크나이저: build_pretrain.py · build_sft.py · clean.py · train_tokenizer.py · manifest.json, 심화용 build_dpo.py · build_lora.py · build_rl.py
└── docs/                   # 스터디 문서: study_roadmap.md · shape_map.md · checkpoint_compat.md
```

## 🚀 빠른 시작

### 1. 환경 구성 (Python 3.12 + uv)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/core.txt      # 코어: 모델 · pretrain/SFT · 데이터 · 평가 · 스모크 테스트
uv pip install --python .venv/bin/python -r requirements/serving.txt   # (선택) scripts/ 서버 · 데모, tests/smoke_scripts.py
uv pip install --python .venv/bin/python -r requirements/advanced.txt  # (선택) trainer/advanced/
```

- `requirements.txt`는 세 파일을 모두 설치합니다. 각 파일에는 코드가 실제로 import하는 패키지와 간접적으로 필요한 패키지(이유를 주석으로 적음)만 있습니다.
- pyarrow 26 이상은 numpy 2 이상을 요구해서 범위를 고정했습니다.
- CUDA 버전에 맞는 torch가 필요하면 torch를 먼저 따로 설치하세요.

### 2. 스모크 테스트 (CPU, fp32)

```bash
for t in model tokenizer train checkpoint pipeline data advanced scripts requirements docs; do .venv/bin/python tests/smoke_$t.py || break; done
```

| 스크립트 | 확인하는 것 |
|---|---|
| `tests/smoke_model.py` | 원본 `7ba28a9` 대비 `state_dict` 키·shape·dtype(L0). 같은 가중치에서의 logits, greedy·샘플링 생성, padding mask 경로, 학습 loss·MoE aux loss(L1). flash와 수동 attention 경로가 같은지, KV cache 결과가 같은지, Qwen3 구조로 그대로 로드되는지 |
| `tests/smoke_tokenizer.py` | special token id(pad 0 · bos 1 · eos 2), vocab 크기, round-trip, chat template, 언어별 압축률 |
| `tests/smoke_train.py` | 원본과 현재 코드로 초소형 pretrain → SFT를 돌려 step별 loss가 완전히 같은지. 실행 위치와 무관한지, `--save_dir`가 반영되는지, `eval_llm.py`가 동작하는지, MPS에서 학습되는지 |
| `tests/smoke_checkpoint.py` | 가중치를 저장할 때 토크나이저 해시 사이드카(`.json`)가 함께 기록되는지, key가 다르거나 토크나이저가 다른 가중치를 불러오면 실패하는지, 원본과 현재 코드가 서로의 재개용 체크포인트로 학습을 이어 갔을 때 loss가 같은지 |
| `tests/smoke_pipeline.py` | (네트워크 없이) 데이터 정제(NFC, 공백, 한글 비율, 문단 단위 자르기), 중복·짧은 문서 제거, Alpaca → 대화 변환. 심화 데이터의 DPO 선호 쌍 변환(점수가 같은 쌍 제외), LoRA 변환, RLAIF 질문 추출, agent RL 합성(도구 6종, seed 재현, 보상 함수가 정답을 확인). 만든 줄을 `PretrainDataset`·`SFTDataset`·`DPODataset`·`RLAIFDataset`·`AgentRLDataset`이 그대로 읽는지 |
| `tests/smoke_data.py` | SFT 시스템 프롬프트에 한자가 없는지(한국어 5 · 영어 5), 코어 트레이너와 심화 트레이너 6개의 기본 데이터 경로가 `manifest.json`의 데이터를 가리키는지. 데이터가 있으면 sha256이 manifest와 같은지, 기본 `max_seq_len`에서 잘리지 않는 샘플이 기준 비율 이상인지(코어 97%, 심화는 트레이너별) |
| `tests/smoke_advanced.py` | 심화 트레이너 6개(LoRA, DPO, distillation, GRPO, PPO, agent RL)를 Phase 5 시작 시점(`81bb2fd`)과 현재 코드로 초소형 가중치·fixture에서 몇 step씩 돌려 step별 로그가 완전히 같은지. 외부 보상 모델은 `tests/advanced_runner.py`의 결정적 stub으로 바꿔 끼움 |
| `tests/smoke_scripts.py` | (serving 패키지 필요) `scripts/`: 초소형 가중치를 Qwen3 형식으로 변환해 logits가 같은지, 도구 호출 평가와 OpenAI 호환 API 처리 함수가 끝까지 도는지, 사이드카가 다른 가중치는 거부하는지, 상대 경로·device 기본값 |
| `tests/smoke_requirements.py` | (설치 없이) `requirements.txt`가 `requirements/core·advanced·serving.txt`를 모두 불러오는지, 코드의 외부 import가 모두 알맞은 파일에 있는지, 아무도 쓰지 않는 패키지가 없는지 |
| `tests/smoke_docs.py` | `docs/`와 README의 상대 링크·이미지가 있는지, `docs/`에 적은 저장소 경로와 클래스·함수 이름이 실제 코드에 있는지 |

### 3. 초소형 학습과 추론 해 보기

실제 데이터를 받지 않아도 `tests/fixtures/`의 초소형 데이터로 학습 루프 전체를 돌려 볼 수 있습니다.

```bash
.venv/bin/python trainer/train_pretrain.py --device cpu --num_workers 0 --hidden_size 64 --num_hidden_layers 2 \
  --epochs 1 --batch_size 2 --max_seq_len 64 --log_interval 10 --data_path tests/fixtures/pretrain_tiny.jsonl
.venv/bin/python trainer/train_full_sft.py --device cpu --num_workers 0 --hidden_size 64 --num_hidden_layers 2 \
  --epochs 1 --batch_size 2 --max_seq_len 128 --log_interval 2 --data_path tests/fixtures/sft_tiny.jsonl
echo 0 | .venv/bin/python eval_llm.py --weight full_sft --hidden_size 64 --num_hidden_layers 2 --device cpu --max_new_tokens 16
```

- 어느 위치에서 실행하든 가중치는 저장소의 `out/`에, 재개용 체크포인트는 `checkpoints/`에 저장됩니다. 두 폴더 모두 git에서 무시됩니다.
- 이 정도 학습량의 모델은 의미 있는 문장을 만들지 못합니다. 목적은 파이프라인이 끝까지 돌아가는지 확인하는 것입니다.
- `--device`를 생략하면 cuda → mps → cpu 순서로 고릅니다.
- Apple Silicon(MPS)에서는 bf16 autocast로 학습합니다. `--dtype float16`을 주면 bfloat16으로 바뀝니다. torch 2.6의 GradScaler가 MPS에서 동작하지 않기 때문입니다.

### 4. 한/영 학습 데이터 만들기 (`data_pipeline/`)

HF `datasets`로 출처를 revision까지 고정해 받고, 같은 seed면 같은 파일이 나옵니다. 결과의 줄 수, 글자 수, sha256과 출처는 `data_pipeline/manifest.json`에 기록됩니다. 데이터 파일 자체는 git에 올리지 않습니다.

```bash
.venv/bin/python data_pipeline/build_pretrain.py   # → dataset/pretrain_ko_en.jsonl (정제 후 약 1억 글자, ko:en = 7:3)
.venv/bin/python data_pipeline/build_sft.py        # → dataset/sft_ko_en.jsonl (한/영 지시-응답 대화, 샘플 수 기준 7:3)
# (심화 트레이너용, 선택)
.venv/bin/python data_pipeline/build_dpo.py        # → dataset/dpo_ko_en.jsonl (DPO 선호 쌍, ko:en = 7:3)
.venv/bin/python data_pipeline/build_lora.py       # → dataset/lora_medical_ko.jsonl (LoRA 예제: 한국어 의료 객관식)
.venv/bin/python data_pipeline/build_rl.py         # → dataset/rlaif_ko_en.jsonl (PPO·GRPO 질문), dataset/agent_rl_ko_en.jsonl (agent RL 합성 질문)
```

| 용도 | 출처 | 비율 | 라이선스 |
|---|---|---|---|
| 사전학습 | `wikimedia/wikipedia` 20231101.ko | 70% | CC BY-SA 3.0 + GFDL |
| 사전학습 | `wikimedia/wikipedia` 20231101.en (스트리밍, 필요한 만큼만) | 15% | CC BY-SA 3.0 + GFDL |
| 사전학습 | `roneneldan/TinyStories` (스트리밍) | 15% | CDLA-Sharing-1.0 |
| SFT | `beomi/KoAlpaca-v1.1a` (전부) | 70% | **표기 없음** (데이터셋 카드·README에 라이선스가 없음) |
| SFT | `yahma/alpaca-cleaned` | 30% | CC BY 4.0 |
| DPO | `maywell/ko_Ultrafeedback_binarized` (UltraFeedback 한국어 번역, 전부) | 70% | **표기 없음** (데이터셋 카드에 라이선스가 없음) |
| DPO | `HuggingFaceH4/ultrafeedback_binarized` (점수가 같은 쌍 제외) | 30% | MIT |
| LoRA | `hcw0329/medical-korean-alpaca` (의사 국가시험 형식 객관식) | 전부 | Apache-2.0 (데이터셋 카드 표기) |
| PPO·GRPO | `dataset/sft_ko_en.jsonl`의 사용자 질문 | - | SFT 출처를 따름 |
| agent RL | `trainer/advanced/train_agent.py`의 도구 6개·모의 데이터로 합성 (`build_rl.py`) | - | - |

정제 단계: NFC 정규화(자모로 분리된 한글 합치기) → 제어 문자·공백 정리 → 짧은 문서와 한글 비율이 낮은 한국어 문서 제거 → 문단 경계에서 512자 이하로 자르기 → 완전 중복 제거.

토크나이저는 이렇게 만든 사전학습 말뭉치로 학습합니다. 같은 말뭉치로 학습하면 같은 파일이 나옵니다.

```bash
.venv/bin/python data_pipeline/train_tokenizer.py  # → model/tokenizer.json · model/tokenizer_config.json
```

- vocab 6400, special token 36개의 목록·순서·id(pad 0 · bos 1 · eos 2), chat template은 원본과 같습니다. 바뀌는 것은 BPE vocab과 merge뿐입니다.
- 압축률은 chars/token이며, 클수록 한 토큰이 더 많은 글자를 담습니다. 1보다 작으면 글자 하나가 여러 토큰(byte)으로 쪼개진다는 뜻입니다. 아래 값은 `tests/smoke_tokenizer.py`의 샘플로 잰 것입니다.

| 텍스트 | 한/영 토크나이저 | 원본 중국어 토크나이저 (`model/tokenizer_zh_original/`) |
|---|---|---|
| 한국어 | 1.68 | 0.48 |
| 영어 | 3.17 | 3.19 |
| 한/영 혼합 | 1.90 | 1.47 |

- 토크나이저가 바뀌면 embedding의 각 행이 가리키는 토큰도 바뀝니다. 그래서 다른 토크나이저로 학습한 가중치는 불러오지 않습니다(사이드카의 토크나이저 해시로 확인).

### 5. 한/영 데이터로 학습하기

코어 트레이너의 기본값은 위에서 만든 말뭉치를 가리킵니다.

```bash
.venv/bin/python trainer/train_pretrain.py   # dataset/pretrain_ko_en.jsonl, max_seq_len 384 → out/pretrain_768.pth
.venv/bin/python trainer/train_full_sft.py   # dataset/sft_ko_en.jsonl, max_seq_len 768, out/pretrain_768.pth 에서 시작 → out/full_sft_768.pth
.venv/bin/python eval_llm.py --weight full_sft
```

- 기본 `max_seq_len`은 새 토크나이저로 말뭉치 전체를 재서 정했습니다. pretrain은 평균 201 token이고 384에서 98.8%가 잘리지 않습니다. SFT는 평균 279 token이고 768에서 98.6%가 잘리지 않습니다.
- 모든 샘플을 `max_seq_len`까지 padding하므로, 이 값을 키우면 step당 연산도 그만큼 늘어납니다.
- 메모리 16GB Mac(MPS)에서는 SFT 기본값(batch 16 × 768 token)이 통합 메모리를 넘어 스왑이 생기고, 1 epoch 예상 시간이 약 1,000분까지 늘어납니다. `--batch_size 8 --accumulation_steps 2`로 나누면 유효 batch는 16 그대로이고, MPS 메모리는 약 8.4GiB, 1 epoch는 약 110분입니다(M2 Pro 16GB에서 측정). 토큰당 계산 시간은 pretrain과 SFT가 같고(약 0.25ms), 느려지는 원인은 메모리뿐입니다. pretrain 기본값(32 × 384)도 약 11.5GiB를 씁니다.
- 심화 트레이너(`trainer/advanced/`)의 기본 데이터도 §4에서 만든 한/영 파일을 가리킵니다. 각 `--max_seq_len` 도움말에 새 데이터로 잰 비율이 있습니다. DPO는 1024에서 74.4%가 잘리지 않고, 지식 증류는 SFT와 같은 768로 맞췄습니다.

## 🧭 마이그레이션 로드맵

| Phase | 내용 | 상태 |
|---|---|---|
| 0 | 실행 환경, 원본 기준선 태그(`upstream-7ba28a9`), CPU 스모크 테스트 | ✅ 완료 |
| 1 | 경로를 cwd와 무관하게, `torch.amp` API로 교체, MPS 지원 (코어 4개 파일) | ✅ 완료 |
| 2 | 코어 트레이너 리팩토링: 전역 변수 제거, ML 로직과 인프라 분리, `--use_swanlab`(이전 이름 `--use_wandb`도 동작), 가중치 로딩 보호(strict 로딩 + 토크나이저 해시 사이드카) | ✅ 완료 |
| 3 | 모델 코드 가독화: shape 주석, 한 줄 연산 분리. **`state_dict` 키는 동결** | ✅ 완료 |
| 4 | `data_pipeline/`: 한/영 데이터와 토크나이저(vocab 6400, ko:en = 7:3), SFT 시스템 프롬프트, 코어 트레이너 기본값 | ✅ 완료 |
| 5 | 심화 영역 정리: `trainer/advanced/`, `rl_dataset.py` · `rl_utils.py`, 경로·AMP·MPS·가중치 사이드카, 언어 정리(로직 불변) | ✅ 완료 |
| 6 | 추론·데모 문자열, requirements 분리, `docs/` 스터디 문서, 쓰지 않는 이미지 정리 | ✅ 완료 |

Phase 1~3은 원본 토크나이저를 그대로 둔 채 진행해서, 원본과 결과가 같은지 테스트로 증명했습니다. 언어 전환은 그다음 Phase 4에서 했습니다. 지금 테스트는 원본 코드에도 새 토크나이저를 넣어 학습 코드만 비교합니다.

### 확정된 설계 결정

아래 결정은 모두 위 로드맵의 해당 Phase에서 적용했습니다.

| 주제 | 결정 |
|---|---|
| 체크포인트 호환 | 키·shape(L0), 수치(L1), 재개 포맷(L2) 동결. 가중치 로딩 시 키가 맞지 않으면 실패. 토크나이저 해시는 사이드카 파일로 기록 |
| 토크나이저 | vocab 6400 유지, 학습 데이터 ko:en = 7:3. 원본 토크나이저는 `model/tokenizer_zh_original/`에 보존해 비교 실험에 사용 |
| 학습 데이터 | 사전학습: 한/영 위키백과 + TinyStories. SFT: KoAlpaca-v1.1a + alpaca-cleaned. HF `datasets` 기반의 단순한 스크립트로 재현 |
| 주석·로그 언어 | 한국어. ML 용어와 텐서 shape는 영어 병기 |
| 심화 트레이너 | 위치 이동(`trainer/advanced/`), 언어 정리, import·경로·AMP·MPS·실험 기록 플래그·가중치 사이드카를 코어와 맞춤. 학습 로직은 바꾸지 않음(`tests/smoke_advanced.py`로 확인) |
| upstream | 독립 분기. 원본 중국어 README는 git 이력(`upstream-7ba28a9` 태그)에서 볼 수 있음 |

## 📖 스터디 순서 (요약)

자세한 내용은 [docs/study_roadmap.md](docs/study_roadmap.md)(읽는 순서와 질문거리), [docs/shape_map.md](docs/shape_map.md)(텐서 shape 흐름), [docs/checkpoint_compat.md](docs/checkpoint_compat.md)(체크포인트 호환)에 있습니다. 요약하면 다음 순서를 권합니다.

| Step | 주제 | 읽을 곳 |
|---|---|---|
| 1 | 토크나이저: BPE, special token, chat template | `data_pipeline/train_tokenizer.py`, `model/tokenizer_config.json` |
| 2 | 데이터 → 텐서, label masking | `dataset/lm_dataset.py`의 `PretrainDataset`, `SFTDataset.generate_labels` |
| 3 | 임베딩, RMSNorm, RoPE | `model_minimind.py`의 `RMSNorm`, `precompute_freqs_cis`, `apply_rotary_pos_emb` |
| 4 | Attention (GQA, causal mask) | `Attention.forward`, `repeat_kv` |
| 5 | FFN (SwiGLU), 블록, residual | `FeedForward`, `MiniMindBlock` |
| 6 | logits와 loss | `MiniMindForCausalLM.forward` |
| 7 | 학습 루프 | `trainer/train_pretrain.py`, `trainer_utils.get_lr` |
| 8 | SFT | `trainer/train_full_sft.py` (pretrain과의 차이) |
| 9 | 추론: KV cache, 샘플링 | `MiniMindForCausalLM.generate`, `eval_llm.py` |
| 10 | 인프라: AMP, DDP, 체크포인트 | `trainer/trainer_utils.py` |
| 심화 | MoE → LoRA → 지식 증류 → DPO → PPO/GRPO/Agent RL → 모델 변환·서빙 | `MOEFeedForward`, `model_lora.py`, `trainer/advanced/train_*.py`, `scripts/` |

## 🙏 출처와 라이선스

- 원본 프로젝트: [jingyaogong/minimind](https://github.com/jingyaogong/minimind). 모델 구조, 학습 코드, 구조도 이미지(`images/LLM-structure*.jpg`)의 출처입니다.
- 원본 모델의 학습 결과, 벤치마크, 공개 가중치는 원본 저장소를 참고하세요. 이 저장소는 토크나이저를 바꾸므로 원본 공개 가중치와는 호환되지 않습니다.
- 라이선스: [Apache-2.0](./LICENSE) (원본과 같음).
