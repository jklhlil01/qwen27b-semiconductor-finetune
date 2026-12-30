#!/usr/bin/env bash
# ==============================================================================
# Production vLLM Launch Script (Round 3 Optimized Configuration)
# Single NVIDIA A100-80GB: 46.83 tok/s (c=1, 3.73x vs BF16), 18.3 ms TPOT (4.20x)
# Model: jklhlil/semi-rag-qwen38-27b-w4a16 (25.00 GiB, 48 linear_attn layers in BF16)
# ==============================================================================
set -euo pipefail

MODEL_ID="${MODEL_ID:-jklhlil/semi-rag-qwen38-27b-w4a16}"
SERVED_NAME="${SERVED_NAME:-semi-rag-qwen38-27b-w4a16}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.90}"

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"

exec vllm serve "${MODEL_ID}" \
  --served-model-name "${SERVED_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max-model-len "${MAX_MODEL_LEN}" \
  --gpu-memory-utilization "${GPU_MEM_UTIL}" \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}'
