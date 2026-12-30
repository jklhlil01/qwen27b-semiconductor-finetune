#!/usr/bin/env bash
# ==============================================================================
# Colab G4 (RTX PRO 6000 Blackwell 96GB) 双虚拟环境物理隔离极速安装脚本
# - /content/venv_train : ms-swift + liger-kernel + peft + bitsandbytes + tensorboard
# - /content/venv_infer : vllm + llmcompressor + compressed-tensors + openai + aiohttp
# 用法:
#   bash scripts/setup_venvs.sh train   # 仅安装训练环境
#   bash scripts/setup_venvs.sh infer   # 仅安装推理与量化环境
#   bash scripts/setup_venvs.sh both    # 一次性安装两个隔离环境（推荐，仅 ~2-4 分钟）
# ==============================================================================
set -euo pipefail

MODE="${1:-both}"
WORK_ROOT="${WORK_ROOT:-/content/semi_work}"
mkdir -p "${WORK_ROOT}/logs" "${WORK_ROOT}/telemetry"

# 1. 安装 uv（比 pip 快 5-10 倍，省 G4 开机 CU）
if ! command -v uv >/dev/null 2>&1; then
  echo "[setup] Installing uv..."
  pip install -q -U uv
fi

# 2. 启用 HF Xet 高速传输
export HF_XET_HIGH_PERFORMANCE=1

# 探测当前系统 Python 与 CUDA 版本
PY_BIN="$(which python3)"
echo "[setup] Base Python: ${PY_BIN} ($("${PY_BIN}" --version))"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true

install_train_venv() {
  local VENV="/content/venv_train"
  if [[ -f "${VENV}/.ready" ]]; then
    echo "[setup] ${VENV} already ready, skipping."
    return 0
  fi
  echo "[setup] Building CLEAN isolated TRAIN venv at ${VENV} (no system-site-packages leak)..."
  uv venv "${VENV}"
  uv pip install --python "${VENV}/bin/python" --upgrade \
    "torch" \
    "torchvision" \
    "ms-swift>=3.3.0" \
    "peft>=0.14.0" \
    "accelerate>=1.3.0" \
    "datasets>=3.2.0" \
    "trl>=0.15.0" \
    "bitsandbytes>=0.45.0" \
    "liger-kernel>=0.5.4" \
    "huggingface_hub>=0.28.0" \
    "tensorboard" \
    "qwen-vl-utils" \
    "psutil" \
    "pyyaml"

  # 单独安装纯 Triton 的 flash-linear-attention（免编译，给 75% 的 Gated DeltaNet 线性注意力层提速 2-3 倍！）
  echo "[setup] Installing pure-Triton flash-linear-attention for Gated DeltaNet speedup..."
  uv pip install --python "${VENV}/bin/python" flash-linear-attention || \
    echo "[setup] Optional flash-linear-attention unavailable; falling back to PyTorch."

  # 兼容 PyTorch 2.16+ 移除 torch.jit.script 导致 ms-swift 导入 zigzag_ring_attn 失败的问题
  "${VENV}/bin/python" - <<'PYEOF'
import pathlib, swift, torch
if not hasattr(torch.jit, "script"):
    root = pathlib.Path(swift.__file__).parent
    patched = []
    for p in root.rglob("*.py"):
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if "@torch.jit.script" in txt:
            p.write_text(txt.replace("@torch.jit.script", "# @torch.jit.script (compat PyTorch>=2.16)"), encoding="utf-8")
            patched.append(str(p.relative_to(root)))
    print("[setup] Patched @torch.jit.script for PyTorch>=2.16 in:", patched)
PYEOF

  "${VENV}/bin/python" -c "import torch, torchvision, swift, peft, liger_kernel; from swift.pipelines.train import sft_main, rlhf_main; from swift.pipelines.export import export_main; print('TRAIN VENV OK:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'swift:', swift.__version__)"
  touch "${VENV}/.ready"
}

install_infer_venv() {
  local VENV="/content/venv_infer"
  if [[ -f "${VENV}/.ready" ]]; then
    echo "[setup] ${VENV} already ready, skipping."
    return 0
  fi
  echo "[setup] Building CLEAN isolated INFER/QUANT venv at ${VENV} (no system-site-packages leak)..."
  uv venv "${VENV}"
  uv pip install --python "${VENV}/bin/python" --upgrade \
    "vllm>=0.8.4" \
    "llmcompressor>=0.5.1" \
    "compressed-tensors>=0.9.2" \
    "peft>=0.14.0" \
    "huggingface_hub>=0.28.0" \
    "openai>=1.60.0" \
    "aiohttp>=3.11.0" \
    "psutil" \
    "numpy" \
    "tqdm" \
    "ninja"

  # 尝试安装 Blackwell NVFP4/FlashInfer 预编译内核（wheel-only，绝不慢编译，不中断安装）
  echo "[setup] Trying optional flashinfer-python / flashinfer-cubin wheels for Blackwell NVFP4..."
  uv pip install --python "${VENV}/bin/python" --only-binary=:all: flashinfer-python flashinfer-cubin || \
    echo "[setup] Optional flashinfer wheels unavailable; vLLM will use built-in CUTLASS/Triton kernels."

  # 零风险补装纯 Triton flash-linear-attention（128 条校准提速 2-3 倍；用 --no-deps 严禁触碰 vllm 的 torch/triton/transformers 版本）
  echo "[setup] Installing pure-Triton fla-core + flash-linear-attention (--no-deps, preserving vLLM torch/triton/transformers)..."
  if uv pip install --python "${VENV}/bin/python" --no-deps einops && \
     uv pip install --python "${VENV}/bin/python" --no-deps fla-core flash-linear-attention && \
     "${VENV}/bin/python" -c "import vllm, llmcompressor, fla; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; print('[setup] INFER FLA OK:', getattr(fla, '__version__', 'loaded'))"; then
    echo "[setup] flash-linear-attention verified in ${VENV}."
  else
    echo "[setup] Optional flash-linear-attention verification failed; rolling back fla packages and continuing safely."
    uv pip uninstall --python "${VENV}/bin/python" flash-linear-attention fla-core || true
  fi

  "${VENV}/bin/python" -c "import torch, vllm, llmcompressor; print('INFER VENV OK:', torch.__version__, 'vLLM:', vllm.__version__, 'llmcompressor:', llmcompressor.__version__)"
  touch "${VENV}/.ready"
}

case "${MODE}" in
  train) install_train_venv ;;
  infer) install_infer_venv ;;
  both)
    install_infer_venv
    install_train_venv
    ;;
  *)
    echo "Usage: bash scripts/setup_venvs.sh [train|infer|both]"
    exit 1
    ;;
esac

echo "[setup] Done! Active venvs ready."
