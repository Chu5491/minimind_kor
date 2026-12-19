# MiniMind Datasets

학습 데이터(`*.jsonl`)는 `data_pipeline/` 스크립트로 이 폴더에 만듭니다 (git 에는 올리지 않습니다).
`python data_pipeline/build_pretrain.py` → `pretrain_ko_en.jsonl`, `python data_pipeline/build_sft.py` → `sft_ko_en.jsonl`
심화 트레이너용(선택): `build_dpo.py` → `dpo_ko_en.jsonl`, `build_lora.py` → `lora_medical_ko.jsonl`, `build_rl.py` → `rlaif_ko_en.jsonl` · `agent_rl_ko_en.jsonl`

Training data (`*.jsonl`) is generated here by the `data_pipeline/` scripts and is not committed to git.