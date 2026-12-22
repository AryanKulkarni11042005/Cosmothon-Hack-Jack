#!/usr/bin/env bash
set -euo pipefail

# End-to-end Quasar pipeline for AWS g5.xlarge (Linux x86_64 + NVIDIA A10G 24 GB VRAM, native bf16).
# Run this INSIDE your AWS Ubuntu GPU instance (NOT on Windows/MINGW64).
# Usage:
#   export HF_REPO="TearCake/quasar-artifacts"
#   bash aws/run_g5_pipeline.sh

if [ "$(uname -s)" != "Linux" ]; then
  echo "ERROR: aws/run_g5_pipeline.sh must run on an AWS Linux GPU instance (detected $(uname -s))." >&2
  exit 1
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "ERROR: nvidia-smi not found. Launch this on a GPU instance (e.g. AWS g5.xlarge)." >&2
  exit 1
fi

unset PYTHONPATH PYTHONHOME
export UV_LINK_MODE=copy

HF_REPO="${HF_REPO:-TearCake/quasar-artifacts}"
SFT_HF_REPO="${SFT_HF_REPO:-AryanKulkarni1104/quasar-sft}"
SFT_HF_SUBPATH="${SFT_HF_SUBPATH:-v1}"
TEACHER_MODEL="${TEACHER_MODEL:-Qwen/Qwen3.5-9B}"
SFT_TOTAL="${SFT_TOTAL:-6000}"

echo "=== 1. Create Linux venv & install quasar + AWS extras (unsloth + vllm) ==="
uv venv --python 3.12 --clear .venv
uv pip install -e . -r aws/requirements-aws.txt
uv run --no-sync python -c "import torch, transformers, sentence_transformers, vllm, unsloth; print('ENV OK:', torch.__file__, torch.__version__)"

if [ ! -f "astro-data/data/v1/data/corpus_clean.jsonl" ]; then
  echo "Pulling v1 data from private HF repo..."
  uv run --no-sync python -m quasar.sync_hf pull --kind data_aws --repo "${HF_REPO}" || \
    uv run --no-sync python -m quasar.sync_hf pull --kind data_v1 --repo "${HF_REPO}"
fi

if [ "${REBUILD_RAG:-0}" != "1" ] && [ ! -f "data/rag/index.faiss" ]; then
  uv run --no-sync python -m quasar.sync_hf pull --kind rag --repo "${HF_REPO}" || true
fi

if [ "${REBUILD_RAG:-0}" = "1" ] || [ ! -f "data/rag/index.faiss" ] || [ ! -f "data/rag/chunks.jsonl" ]; then
  echo "=== 2. Build ~140k-chunk float16 FAISS RAG index on GPU ==="
  uv run --no-sync python -m quasar.rag.build_index --max-chunks 140000 --batch-size 256
  uv run --no-sync python -m quasar.rag.eval_recall --k 5 | tee data/rag/recall_at_5.json
  uv run --no-sync python -m quasar.sync_hf push --kind rag --repo "${HF_REPO}"
else
  echo "=== 2. Reusing existing RAG index in data/rag (set REBUILD_RAG=1 to rebuild) ==="
fi

if [ -n "${SFT_HF_REPO}" ]; then
  echo "=== 3. Pull pre-built sft_v1 (${SFT_HF_REPO}/${SFT_HF_SUBPATH}) ==="
  uv run --no-sync python -m quasar.sync_hf pull --kind sft --repo "${SFT_HF_REPO}" --subpath "${SFT_HF_SUBPATH}"
else
  echo "=== 3. Start vLLM teacher (${TEACHER_MODEL}) & generate ${SFT_TOTAL} SFT rows ==="
  uv run --no-sync vllm serve "${TEACHER_MODEL}" --dtype bfloat16 --port 8000 --max-model-len 4096 --gpu-memory-utilization 0.90 &
  VLLM_PID=$!
  trap 'kill ${VLLM_PID} 2>/dev/null || true' EXIT

  READY=0
  for _ in $(seq 1 180); do
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM server exited unexpectedly." >&2
      exit 1
    fi
    if curl -sf http://127.0.0.1:8000/v1/models >/dev/null; then
      READY=1
      break
    fi
    sleep 5
  done
  if [ "${READY}" -ne 1 ]; then
    echo "ERROR: vLLM server did not become ready within 15 minutes." >&2
    exit 1
  fi

  uv run --no-sync python -m quasar.sft.generate --teacher-url http://127.0.0.1:8000/v1 --teacher-model "${TEACHER_MODEL}" --total "${SFT_TOTAL}" --workers 16
  uv run --no-sync python -m quasar.sft.quality --raw data/sft/sft_raw.jsonl --out-dir data/sft/sft_v1
  uv run --no-sync python -m quasar.sync_hf push --kind sft --repo "${HF_REPO}"

  kill "${VLLM_PID}" && wait "${VLLM_PID}" 2>/dev/null || true
fi

echo "=== 4. Fine-tune Qwen/Qwen3.5-2B (bf16 LoRA) & export GGUF (Q8_0, Q4_K_M) ==="
if [ "${RETRAIN_LORA:-0}" != "1" ] && [ ! -f "data/models/quasar-2b-lora/final_adapter/adapter_model.safetensors" ]; then
  uv run --no-sync python -m quasar.sync_hf pull --kind lora --repo "${HF_REPO}" || true
fi
if [ "${RETRAIN_LORA:-0}" = "1" ] || [ ! -f "data/models/quasar-2b-lora/final_adapter/adapter_model.safetensors" ]; then
  uv run --no-sync python -m quasar.train.train_sft --sft-dir data/sft/sft_v1 --output-dir data/models/quasar-2b-lora --batch-size 4 --grad-accum 4
  uv run --no-sync python -m quasar.sync_hf push --kind lora --repo "${HF_REPO}"
else
  echo "=== 4a. Reusing existing LoRA adapter in data/models/quasar-2b-lora/final_adapter (set RETRAIN_LORA=1 to retrain) ==="
fi
uv run --no-sync python -m quasar.export.to_gguf --adapter-dir data/models/quasar-2b-lora/final_adapter --out-dir data/models/gguf
uv run --no-sync python -m quasar.sync_hf push --kind model --repo "${HF_REPO}"

echo "=== 5. Next: evaluation (on eval-authorized machine) ==="
echo "Start llama-server on :8080 against data/models/gguf/quasar-2b-Q4_K_M.gguf, then run:"
echo "  uv run --no-sync python -m quasar.eval.run_eval --mode ft_rag_tools --base-url http://127.0.0.1:8080/v1"
echo "  uv run --no-sync python -m quasar.export.benchmark_speed --base-url http://127.0.0.1:8080/v1"
