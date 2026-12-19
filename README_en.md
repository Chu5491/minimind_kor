# MiniMind-KOR

[한국어](./README.md) | English

**A Korean/English study project for reading and running a whole transformer and LLM training pipeline at the code level.**

This is a fork of [jingyaogong/minimind](https://github.com/jingyaogong/minimind) (Apache-2.0), reorganized with three goals:

- Switch the Chinese-centric data, tokenizer, comments and docs to **Korean and English**.
- **Restructure the code** so the training loop is not buried under infrastructure (DDP, AMP, logging, checkpoints).
- Separate the beginner path from the advanced features, **without removing any original feature**.

> ✅ **All planned migration phases (0–6) are done (see the [roadmap](#-migration-roadmap)).**
> Phases 1–3 changed paths, AMP, MPS, weight-loading guards, the core trainer structure and the model code's comments and readability. Phase 4 switched the tokenizer and the training data to Korean/English, Phase 5 reorganized the advanced trainers under `trainer/advanced/`, and Phase 6 cleaned up `scripts/`, split the requirements and added the `docs/` study material. For every structure-only step, the smoke tests check that per-step training losses and model outputs match the code before that step.
> Comments, logs, help, error messages, eval/demo prompts and the strings the model reads during training are all Korean or English now. Only the guide sentence fed to the reward model is English on purpose, because the reward model (internlm2-1_8b-reward) was trained on Chinese and English.

---

## 📌 Design principles

1. **Transparency first.** No design patterns, deep inheritance or config frameworks. Plain PyTorch operations and tensor flow should be readable directly from the code.
2. **Two separations.**
   - ML logic vs. infrastructure: forward → loss → backward → optimizer step must not be buried under DDP, AMP, logging and checkpoint I/O.
   - Core vs. advanced: the beginner path (tokenizer → pretrain → SFT → eval) is kept apart from the advanced areas (MoE, LoRA, DPO, RL).
3. **Follow the data.** The directory layout alone should show `text → token ids → vectors → transformer blocks → probability distribution`. Comments are in Korean, with ML terms and tensor shapes (`[B, T, D]`) kept in English.
4. **Reproducible and compatible.**
   - Data collection and tokenizer training are scripts that anyone can rerun.
   - Refactoring never changes checkpoint (`state_dict`) keys.
5. **Light checks at every step.** Every change lands only after CPU fp32 smoke tests show it is equivalent to the original.

## 🧠 The model at a glance

These are the defaults of `MiniMindConfig` in `model/model_minimind.py`.

| Item | Value |
|---|---|
| Parameters | **63.9M** (dense, measured) |
| hidden size `D` / layers | 768 / 8 |
| Attention | GQA: 8 query heads, 4 key/value heads, `head_dim` 96, q/k RMSNorm |
| FFN | SwiGLU, intermediate 2432 |
| Positions | RoPE (`rope_theta` 1e6), optional YaRN scaling at inference |
| vocab `V` | 6400 (embedding and `lm_head` weights are tied) |
| MoE option | `--use_moe 1`: top-1 of 4 experts |

Data flow and tensor shapes (`B` = batch, `T` = sequence length):

```
text ──tokenizer──▶ input_ids [B, T]
     ──embed_tokens──▶ hidden [B, T, D]
     ──MiniMindBlock × 8──▶ [B, T, D]
          RMSNorm → Attention(GQA + RoPE) → residual
          RMSNorm → FeedForward(SwiGLU)   → residual
     ──RMSNorm → lm_head──▶ logits [B, T, V]
     ──softmax──▶ next-token distribution
```

![MiniMind Dense](./images/LLM-structure.jpg)
![MiniMind MoE](./images/LLM-structure-moe.jpg)

## 🗂️ Layout

```
minimind_kor/
├── model/
│   ├── model_minimind.py   # Config · RMSNorm · RoPE · Attention · FFN · MoE · CausalLM · generate
│   ├── model_lora.py       # [advanced] LoRA
│   ├── tokenizer*.json     # Korean/English byte-level BPE (vocab 6400, trained by data_pipeline/train_tokenizer.py)
│   └── tokenizer_zh_original/  # the original Chinese-centric tokenizer (for comparison)
├── dataset/
│   ├── lm_dataset.py       # [core] jsonl → (input_ids, labels): pretrain and SFT datasets, chat preprocessing
│   └── rl_dataset.py       # [advanced] DPO · RLAIF (PPO/GRPO) · agent RL datasets
├── trainer/
│   ├── train_pretrain.py   # [core] pretraining
│   ├── train_full_sft.py   # [core] supervised fine-tuning
│   ├── trainer_utils.py    # [infra] DDP · AMP · seed · checkpoints
│   └── advanced/           # [advanced] train_lora / dpo / distillation / ppo / grpo / agent.py, rollout_engine.py, rl_utils.py (reward model · repetition penalty)
├── eval_llm.py             # interactive inference
├── scripts/                # model conversion (Qwen3/HF formats) · OpenAI-compatible server · web demo
├── tests/                  # CPU fp32 smoke tests + tiny fixtures
├── data_pipeline/          # Korean/English training data and tokenizer: build_pretrain.py · build_sft.py · clean.py · train_tokenizer.py · manifest.json, and for the advanced trainers build_dpo.py · build_lora.py · build_rl.py
└── docs/                   # study material: study_roadmap.md · shape_map.md · checkpoint_compat.md (Korean)
```

## 🚀 Quick start

### 1. Environment (Python 3.12 + uv)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements/core.txt      # core: model · pretrain/SFT · data · eval · smoke tests
uv pip install --python .venv/bin/python -r requirements/serving.txt   # (optional) scripts/ servers and demos, tests/smoke_scripts.py
uv pip install --python .venv/bin/python -r requirements/advanced.txt  # (optional) trainer/advanced/
```

- `requirements.txt` installs all three. Each file lists only the packages the code imports, plus indirect needs with the reason in a comment.
- pyarrow 26 and later require numpy 2 or later, so the range is pinned.
- If you need a torch build for a specific CUDA version, install torch first.

### 2. Smoke tests (CPU, fp32)

```bash
for t in model tokenizer train checkpoint pipeline data advanced scripts requirements docs; do .venv/bin/python tests/smoke_$t.py || break; done
```

| Script | What it checks |
|---|---|
| `tests/smoke_model.py` | `state_dict` keys, shapes and dtypes against upstream `7ba28a9` (L0); with the same weights: logits, greedy and sampled generation, the padding-mask path, training loss and MoE aux loss (L1); flash vs. manual attention, KV cache consistency, and strict loading into the Qwen3 architecture |
| `tests/smoke_tokenizer.py` | special token ids (pad 0, bos 1, eos 2), vocab size, round-trip, chat template, chars per token by language |
| `tests/smoke_train.py` | runs a tiny pretrain → SFT with the original and the current code and requires identical per-step losses; also checks that runs work from any directory, `--save_dir` is honoured, `eval_llm.py` works, and training runs on MPS |
| `tests/smoke_checkpoint.py` | saving weights also writes a tokenizer-hash sidecar (`.json`); loading fails on mismatched keys or a different tokenizer; the original and the current code resume from each other's resume checkpoints with identical losses |
| `tests/smoke_pipeline.py` | (offline) data cleaning (NFC, whitespace, Hangul ratio, paragraph-boundary chunking), duplicate and short-document removal, Alpaca → conversation conversion. For the advanced data: DPO preference pairs (tied scores dropped), LoRA conversion, RLAIF prompt extraction, agent RL synthesis (all 6 tools, reproducible with a seed, answers the reward function can verify). And that `PretrainDataset` / `SFTDataset` / `DPODataset` / `RLAIFDataset` / `AgentRLDataset` read the produced lines as they are |
| `tests/smoke_data.py` | no Chinese characters in the SFT system prompts (5 Korean, 5 English), and the default data paths of the core trainers and the 6 advanced trainers point at the data in `manifest.json`. When the data exists: its sha256 matches the manifest, and the share of samples that fit in the default `max_seq_len` meets the threshold (97% for the core, per trainer for the advanced ones) |
| `tests/smoke_advanced.py` | runs the 6 advanced trainers (LoRA, DPO, distillation, GRPO, PPO, agent RL) for a few steps on tiny weights and fixtures, with the code from the start of Phase 5 (`81bb2fd`) and with the current code, and checks that every step's log line is identical. The external reward model is replaced by the deterministic stub in `tests/advanced_runner.py` |
| `tests/smoke_scripts.py` | (needs the serving packages) `scripts/`: converting tiny weights to the Qwen3 format keeps the logits, the tool-call eval and the OpenAI-compatible API handler run end to end, weights with a mismatched sidecar are refused, no relative paths, device defaults |
| `tests/smoke_requirements.py` | (no install) `requirements.txt` pulls in `requirements/core·advanced·serving.txt`, every third-party import in the code is in the right file, and no listed package goes unused |
| `tests/smoke_docs.py` | relative links and images in `docs/` and the READMEs exist, and the repository paths and class/function names written in `docs/` exist in the code |

### 3. Try a tiny training run and inference

Without downloading any real data, the tiny data in `tests/fixtures/` runs the whole training loop end to end.

```bash
.venv/bin/python trainer/train_pretrain.py --device cpu --num_workers 0 --hidden_size 64 --num_hidden_layers 2 \
  --epochs 1 --batch_size 2 --max_seq_len 64 --log_interval 10 --data_path tests/fixtures/pretrain_tiny.jsonl
.venv/bin/python trainer/train_full_sft.py --device cpu --num_workers 0 --hidden_size 64 --num_hidden_layers 2 \
  --epochs 1 --batch_size 2 --max_seq_len 128 --log_interval 2 --data_path tests/fixtures/sft_tiny.jsonl
echo 0 | .venv/bin/python eval_llm.py --weight full_sft --hidden_size 64 --num_hidden_layers 2 --device cpu --max_new_tokens 16
```

- Wherever you run them from, weights go to the repository's `out/` and resume checkpoints to `checkpoints/`. Git ignores both folders.
- A model trained this little cannot produce meaningful text. The point is to see the pipeline run end to end.
- Without `--device`, the device is chosen in the order cuda → mps → cpu.
- On Apple Silicon (MPS), training uses bf16 autocast. `--dtype float16` is switched to bfloat16, because torch 2.6's GradScaler does not work on MPS.

### 4. Build the Korean/English training data (`data_pipeline/`)

The scripts use plain Hugging Face `datasets` with every source pinned to a revision, so the same seed produces the same file. Line counts, character counts, sha256 and sources are recorded in `data_pipeline/manifest.json`. The data files themselves are not committed.

```bash
.venv/bin/python data_pipeline/build_pretrain.py   # → dataset/pretrain_ko_en.jsonl (~100M cleaned characters, ko:en = 7:3)
.venv/bin/python data_pipeline/build_sft.py        # → dataset/sft_ko_en.jsonl (Korean/English instruction conversations, 7:3 by sample count)
# (optional, for the advanced trainers)
.venv/bin/python data_pipeline/build_dpo.py        # → dataset/dpo_ko_en.jsonl (DPO preference pairs, ko:en = 7:3)
.venv/bin/python data_pipeline/build_lora.py       # → dataset/lora_medical_ko.jsonl (LoRA example: Korean medical multiple choice)
.venv/bin/python data_pipeline/build_rl.py         # → dataset/rlaif_ko_en.jsonl (PPO/GRPO prompts), dataset/agent_rl_ko_en.jsonl (synthesized agent RL questions)
```

| Use | Source | Share | License |
|---|---|---|---|
| Pretraining | `wikimedia/wikipedia` 20231101.ko | 70% | CC BY-SA 3.0 + GFDL |
| Pretraining | `wikimedia/wikipedia` 20231101.en (streamed, only what is needed) | 15% | CC BY-SA 3.0 + GFDL |
| Pretraining | `roneneldan/TinyStories` (streamed) | 15% | CDLA-Sharing-1.0 |
| SFT | `beomi/KoAlpaca-v1.1a` (all of it) | 70% | **not stated** (no license on the dataset card or README) |
| SFT | `yahma/alpaca-cleaned` | 30% | CC BY 4.0 |
| DPO | `maywell/ko_Ultrafeedback_binarized` (Korean translation of UltraFeedback, all of it) | 70% | **not stated** (no license on the dataset card) |
| DPO | `HuggingFaceH4/ultrafeedback_binarized` (tied scores dropped) | 30% | MIT |
| LoRA | `hcw0329/medical-korean-alpaca` (medical licensing exam style multiple choice) | all | Apache-2.0 (as stated on the dataset card) |
| PPO/GRPO | user questions from `dataset/sft_ko_en.jsonl` | - | follows the SFT sources |
| agent RL | synthesized from the 6 tools and mock data in `trainer/advanced/train_agent.py` (`build_rl.py`) | - | - |

Cleaning: NFC normalization (recombines decomposed Hangul) → control-character and whitespace cleanup → drop short documents and Korean documents with a low Hangul ratio → split at paragraph boundaries into chunks of at most 512 characters → exact-duplicate removal.

The tokenizer is trained on that pretraining corpus. The same corpus gives the same files.

```bash
.venv/bin/python data_pipeline/train_tokenizer.py  # → model/tokenizer.json · model/tokenizer_config.json
```

- vocab 6400, the list, order and ids of the 36 special tokens (pad 0 · bos 1 · eos 2) and the chat template are the same as the original. Only the BPE vocab and merges change.
- Compression is chars/token: higher means each token holds more characters, and below 1 means one character is split into several (byte) tokens. Measured on the samples in `tests/smoke_tokenizer.py`:

| Text | Korean/English tokenizer | Original Chinese tokenizer (`model/tokenizer_zh_original/`) |
|---|---|---|
| Korean | 1.68 | 0.48 |
| English | 3.17 | 3.19 |
| Mixed | 1.90 | 1.47 |

- A new tokenizer changes which token each embedding row stands for, so weights trained with a different tokenizer are refused (checked through the tokenizer hash in the sidecar).

### 5. Train on the Korean/English data

The core trainers default to the corpora built above.

```bash
.venv/bin/python trainer/train_pretrain.py   # dataset/pretrain_ko_en.jsonl, max_seq_len 384 → out/pretrain_768.pth
.venv/bin/python trainer/train_full_sft.py   # dataset/sft_ko_en.jsonl, max_seq_len 768, starts from out/pretrain_768.pth → out/full_sft_768.pth
.venv/bin/python eval_llm.py --weight full_sft
```

- The default `max_seq_len` values were measured on the whole corpora with the new tokenizer. Pretraining averages 201 tokens and 98.8% of samples fit in 384. SFT averages 279 tokens and 98.6% fit in 768.
- Every sample is padded to `max_seq_len`, so a larger value costs proportionally more compute per step.
- On a 16 GB Mac (MPS), the SFT default (batch 16 × 768 tokens) exceeds unified memory and swaps, and one epoch is estimated at about 1,000 minutes. Splitting it with `--batch_size 8 --accumulation_steps 2` keeps the effective batch at 16, uses about 8.4 GiB of MPS memory and takes about 110 minutes per epoch (measured on an M2 Pro with 16 GB). Per-token compute is the same for pretraining and SFT (about 0.25 ms); memory is the only cause. The pretraining default (32 × 384) uses about 11.5 GiB.
- The advanced trainers (`trainer/advanced/`) also default to the Korean/English files built in §4. Each `--max_seq_len` help gives the share measured on that data; DPO keeps 74.4% of pairs whole at 1024, and distillation now uses 768 like SFT.

## 🧭 Migration roadmap

| Phase | Work | Status |
|---|---|---|
| 0 | Environment, upstream baseline tag (`upstream-7ba28a9`), CPU smoke tests | ✅ done |
| 1 | Paths independent of the working directory, `torch.amp` API, MPS support (4 core files) | ✅ done |
| 2 | Core trainer refactor: no globals, ML logic separated from infra, `--use_swanlab` (the old `--use_wandb` still works), weight-loading guards (strict loading + tokenizer-hash sidecar) | ✅ done |
| 3 | Readable model code: shape comments, one-liners split. **`state_dict` keys frozen** | ✅ done |
| 4 | `data_pipeline/`: Korean/English data and tokenizer (vocab 6400, ko:en = 7:3), SFT system prompts, core trainer defaults | ✅ done |
| 5 | Advanced area: `trainer/advanced/`, `rl_dataset.py` · `rl_utils.py`, paths · AMP · MPS · weight sidecars, language cleanup (logic unchanged) | ✅ done |
| 6 | Inference and demo strings, requirements split, `docs/` study material, unused images removed | ✅ done |

Phases 1–3 kept the original tokenizer, so tests proved the results still matched upstream. The language switch came after that, in Phase 4. The tests now put the new tokenizer into the upstream copy too and compare the training code only.

### Confirmed design decisions

Each decision was applied in its phase of the roadmap above.

| Topic | Decision |
|---|---|
| Checkpoint compatibility | Keys and shapes (L0), numerics (L1) and the resume format (L2) are frozen. Weight loading fails on mismatched keys. The tokenizer hash is recorded in a sidecar file |
| Tokenizer | vocab stays 6400; training data ko:en = 7:3. The original tokenizer is kept in `model/tokenizer_zh_original/` for comparison |
| Training data | Pretraining: Korean and English Wikipedia + TinyStories. SFT: KoAlpaca-v1.1a + alpaca-cleaned. Rebuilt with simple Hugging Face `datasets` scripts |
| Comment and log language | Korean, with ML terms and tensor shapes in English |
| Advanced trainers | Moved (`trainer/advanced/`), language cleaned up, imports, paths, AMP, MPS, tracking flags and weight sidecars brought in line with the core trainers; training logic unchanged (checked by `tests/smoke_advanced.py`) |
| Upstream | Independent fork. The original Chinese README is in git history (tag `upstream-7ba28a9`) |

## 📖 Study order (summary)

The details are in [docs/study_roadmap.md](docs/study_roadmap.md) (reading order and questions), [docs/shape_map.md](docs/shape_map.md) (tensor shapes) and [docs/checkpoint_compat.md](docs/checkpoint_compat.md) (checkpoint compatibility), written in Korean. In short, this order is recommended:

| Step | Topic | Where to read |
|---|---|---|
| 1 | Tokenizer: BPE, special tokens, chat template | `data_pipeline/train_tokenizer.py`, `model/tokenizer_config.json` |
| 2 | Data → tensors, label masking | `PretrainDataset` and `SFTDataset.generate_labels` in `dataset/lm_dataset.py` |
| 3 | Embedding, RMSNorm, RoPE | `RMSNorm`, `precompute_freqs_cis`, `apply_rotary_pos_emb` in `model_minimind.py` |
| 4 | Attention (GQA, causal mask) | `Attention.forward`, `repeat_kv` |
| 5 | FFN (SwiGLU), block, residual | `FeedForward`, `MiniMindBlock` |
| 6 | Logits and loss | `MiniMindForCausalLM.forward` |
| 7 | Training loop | `trainer/train_pretrain.py`, `trainer_utils.get_lr` |
| 8 | SFT | `trainer/train_full_sft.py` (the diff against pretraining) |
| 9 | Inference: KV cache, sampling | `MiniMindForCausalLM.generate`, `eval_llm.py` |
| 10 | Infrastructure: AMP, DDP, checkpoints | `trainer/trainer_utils.py` |
| Advanced | MoE → LoRA → distillation → DPO → PPO/GRPO/agent RL → conversion and serving | `MOEFeedForward`, `model_lora.py`, `trainer/advanced/train_*.py`, `scripts/` |

## 🙏 Credits and license

- Original project: [jingyaogong/minimind](https://github.com/jingyaogong/minimind). It is the source of the model architecture, the training code and the architecture diagrams (`images/LLM-structure*.jpg`).
- For the original models' training results, benchmarks and released weights, see the original repository. This repository replaces the tokenizer, so it is not compatible with the original released weights.
- License: [Apache-2.0](./LICENSE), same as the original.
