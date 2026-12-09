# Training runs

Every training run, smoke tests included (CLAUDE.md rule 7). Rows come from the last cell of
`notebooks/train_quasar.ipynb`. Smoke runs use the 52-conversation smoke set (`data: smoke`) and say nothing about
model quality.

| date | model | data | commit | steps | train loss | val loss | runtime | GPU | notes |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-09 | unsloth/Qwen3.5-0.8B | smoke | 3e581f4 | 10 | 0.6067 | 0.3214 | 2.7 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local; seq 2048, peak 2.10 GB; GGUF Q4_K_M 547 MB, Q8_0 834 MB; notebook built from uncommitted code on top of 3e581f4 |
| 2026-12-09 | unsloth/Qwen3.5-0.8B | smoke | 3e581f4 | 10 | 0.5693 | 0.2814 | 3.1 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, CONTRACTS v1.1 data (54 conv.); seq 3072 (examples ≤ 1,480 tokens); peak 1.96 GB alloc / 2.14 GB reserved; sanity: sky_now used the location line and today's date; "no location" still guessed coordinates (needs ask-for-location examples in sft_v1); uncommitted code on top of 3e581f4 |
| 2026-12-09 | unsloth/Qwen3.5-0.8B | memory probe | 3e581f4 | 3 | 0.9148 | – | 2.3 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **local probe-code test only** (the max_seq_len decision needs the 2B on a T4); seq 3072, 16 full-length sequences; peak 2.15 GB alloc / 2.37 GB reserved, headroom 1.92 GB of 4.29 GB; first step 53.9 s (compile), then 41.4 s/step; uncommitted code on top of 3e581f4 |
| 2026-12-10 | unsloth/Qwen3.5-0.8B | smoke | 7d8d96f | 10 | 0.5681 | 0.2808 | 2.9 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, after the GCP changes (setup-cell rewrite, requirements-train.txt); seq 3072; peak 1.96 GB alloc / 2.14 GB reserved; exports OK; uncommitted code on top of 7d8d96f |
| 2026-12-10 | unsloth/Qwen3.5-0.8B | smoke | e9cec22 | 10 | 0.5687 | 0.2805 | 2.5 min | NVIDIA GeForce RTX 3050 4GB Laptop GPU (bf16) | **smoke**, local, after the uv changes; seq 3072; peak 1.96 GB alloc / 2.14 GB reserved; exports OK |
