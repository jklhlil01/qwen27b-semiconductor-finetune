#!/usr/bin/env bash
# ==============================================================================
# Step 5: On-Policy DPO 续训 (ms-swift, 运行在 /content/venv_train)
# 核心防坑设计:
#   1. 基座是本地合并好的 27B-SFT-BF16（绝不是原始 Base），再新挂干净的 DPO-LoRA
#   2. 不传 --ref_model（LoRA 共享冻结 SFT 基座，单卡 96GB 零额外参考模型显存）
#   3. 轻力精修模式（适配 1,000+ 对四路高纯 DPO 集 + 97.5% SFT 基座，关 rsLoRA）：--lora_rank 16 --lora_alpha 32 --beta 0.15 --rpo_alpha 0.25 --learning_rate 3e-6 --num_train_epochs 1.0 --eval_steps 15
# 用法:
#   bash scripts/step5_dpo_train.sh smoke
#   bash scripts/step5_dpo_train.sh full
# ==============================================================================
set -euo pipefail

MODE="${1:-smoke}"
VENV="/content/venv_train"
SWIFT="${VENV}/bin/swift"
PY="${VENV}/bin/python"

WORK_ROOT="${WORK_ROOT:-/content/semi_work}"
SFT_MERGED="${SFT_MERGED:-${WORK_ROOT}/merged/sft_bf16}"
DPO_TRAIN="${WORK_ROOT}/datasets/dpo_onpolicy_1200_swift_train.jsonl"
DPO_VAL="${WORK_ROOT}/datasets/dpo_onpolicy_1200_swift_val.jsonl"
CUTOFF_LEN="${DPO_CUTOFF_LEN:-${CUTOFF_LEN:-6144}}"
if [[ -z "${DPO_CUTOFF_LEN:-}" ]]; then
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 96000)"
  if [[ "${VRAM_MIB}" -lt 90000 ]]; then
    CUTOFF_LEN="5120"
    echo "[step5_dpo] Detected ${VRAM_MIB} MiB (<90GB, e.g. A100 80GB) -> auto-setting DPO CUTOFF_LEN=5120 (0 truncation on DPO pool, extra VRAM safety!)."
  fi
fi

if [[ ! -d "${SFT_MERGED}" ]]; then
  echo "[ERROR] Merged SFT BF16 model not found at ${SFT_MERGED}! Run merge step first."
  exit 1
fi

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export HF_XET_HIGH_PERFORMANCE=1
export MPLBACKEND=Agg
unset HF_HUB_ENABLE_HF_TRANSFER || true

# 直接用 Python 检查 ms-swift RLHFArguments 真实字段（100% 准确），并强制 --use_hf true 复用 HF 缓存！
eval "$("${PY}" - <<'PYEOF'
import dataclasses
from swift.arguments import RLHFArguments
fields = {f.name for f in dataclasses.fields(RLHFArguments)}
print(f"TUNER_FLAG={'--tuner_type' if 'tuner_type' in fields else '--train_type'}")
extra = []
if 'use_hf' in fields: extra += ['--use_hf', 'true']
if 'use_liger_kernel' in fields: extra += ['--use_liger_kernel', 'true']
elif 'use_liger' in fields: extra += ['--use_liger', 'true']
if 'freeze_vit' in fields: extra += ['--freeze_vit', 'true']
if 'freeze_aligner' in fields: extra += ['--freeze_aligner', 'true']
# DPO 刻意关闭 use_rslora（r=16, alpha=32 下 rsLoRA 会把有效学习率放大 4 倍至 1.2e-5，标准 LoRA scaling=2.0 更稳）
if 'enable_thinking' in fields: extra += ['--enable_thinking', 'false']
if 'rpo_alpha' in fields: extra += ['--rpo_alpha', '0.25']
print("EXTRA_ARGS=(" + " ".join(f'"{x}"' for x in extra) + ")")
PYEOF
)"

echo "[step5_dpo] Mode=${MODE} | SFT_Base=${SFT_MERGED} | Cutoff=${CUTOFF_LEN}"
echo "[step5_dpo] Detected: TUNER_FLAG=${TUNER_FLAG} | EXTRA_ARGS=${EXTRA_ARGS[*]}"

if [[ "${MODE}" == "smoke" ]]; then
  SMOKE_TRAIN="${WORK_ROOT}/tmp_dpo_smoke_32.jsonl"
  SMOKE_VAL="${WORK_ROOT}/tmp_dpo_smoke_val_8.jsonl"
  head -n 32 "${DPO_TRAIN}" > "${SMOKE_TRAIN}"
  head -n 8 "${DPO_VAL}" > "${SMOKE_VAL}"
  OUT_DIR="${WORK_ROOT}/outputs/dpo_smoke"
  rm -rf "${OUT_DIR}"

  "${SWIFT}" rlhf \
    --rlhf_type dpo \
    --model "${SFT_MERGED}" \
    "${TUNER_FLAG}" lora \
    --dataset "${SMOKE_TRAIN}" \
    --val_dataset "${SMOKE_VAL}" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --beta 0.15 \
    --max_length "${CUTOFF_LEN}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 3e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --max_steps 10 \
    --eval_steps 5 \
    --save_steps 10 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --tf32 true \
    --seed 42 \
    --report_to tensorboard \
    --output_dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"

  echo "[step5_dpo] DPO SMOKE TEST PASSED! Check rewards/margins, rewards/accuracies, logps/chosen."

elif [[ "${MODE}" == "full" ]]; then
  OUT_DIR="${WORK_ROOT}/outputs/dpo_v1_run"
  mkdir -p "${OUT_DIR}"

  # 轻力精修模式（适配 1,000+ 对四路零杂质 DPO 集 + 97.5% SFT 基座，关 rsLoRA）：rank=16, alpha=32, beta=0.15, rpo_alpha=0.25, lr=3e-6, 1.0 Epoch
  # ~960~1000 train pairs / eff_bs=16 = ~60~62 steps/epoch -> eval_steps=15 (每 0.25 Epoch 存 1 档，共 4 档可回溯择优，全长约 ~30 分钟)
  "${SWIFT}" rlhf \
    --rlhf_type dpo \
    --model "${SFT_MERGED}" \
    "${TUNER_FLAG}" lora \
    --dataset "${DPO_TRAIN}" \
    --val_dataset "${DPO_VAL}" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 16 \
    --lora_alpha 32 \
    --lora_dropout 0.05 \
    --beta 0.15 \
    --max_length "${CUTOFF_LEN}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 16 \
    --learning_rate 3e-6 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.08 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --num_train_epochs 1.0 \
    --eval_strategy steps \
    --eval_steps 15 \
    --save_strategy steps \
    --save_steps 15 \
    --save_total_limit 4 \
    --load_best_model_at_end true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --logging_steps 2 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --tf32 true \
    --seed 42 \
    --dataloader_num_workers 2 \
    --report_to tensorboard \
    --output_dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"

  "${PY}" - "${OUT_DIR}" "${WORK_ROOT}/outputs/dpo_v1_lora" <<'PYEOF'
import json, shutil, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])

subdirs = sorted([p for p in run_dir.glob("v*") if p.is_dir()], key=lambda p: p.stat().st_mtime)
base = subdirs[-1] if subdirs else run_dir

best_ckpt = None
for st in sorted(base.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime):
    data = json.loads(st.read_text(encoding="utf-8"))
    if data.get("best_model_checkpoint") and Path(data["best_model_checkpoint"]).exists():
        best_ckpt = Path(data["best_model_checkpoint"])

if best_ckpt is None:
    ckpts = sorted([p for p in base.glob("checkpoint-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    best_ckpt = ckpts[-1] if ckpts else base

print(f"[step5_dpo] Selected best DPO LoRA checkpoint: {best_ckpt}")
if dst_dir.exists():
    shutil.rmtree(dst_dir)
shutil.copytree(best_ckpt, dst_dir, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt", "global_step*"))
tb_dst = dst_dir / "tb_logs"
for tb in base.rglob("events.out.tfevents.*"):
    tb_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tb, tb_dst / tb.name)
tel_dir = dst_dir.parent.parent / "telemetry"
tel_dir.mkdir(parents=True, exist_ok=True)
for lf in sorted(base.rglob("logging.jsonl"), key=lambda p: p.stat().st_mtime):
    shutil.copy2(lf, dst_dir / "logging.jsonl")
    shutil.copy2(lf, tel_dir / "dpo_train_logging.jsonl")
for img in base.rglob("*.png"):
    shutil.copy2(img, tel_dir / f"dpo_{img.name}")
(dst_dir / "selected_checkpoint_info.json").write_text(
    json.dumps({"selected_from": str(best_ckpt), "run_base": str(base)}, indent=2), encoding="utf-8"
)
shutil.copy2(dst_dir / "selected_checkpoint_info.json", tel_dir / "dpo_selected_checkpoint.json")
print(f"[step5_dpo] Exported clean DPO LoRA -> {dst_dir} (+ logging.jsonl & curves -> {tel_dir})")
PYEOF

else
  echo "Usage: bash scripts/step5_dpo_train.sh [smoke|full]"
  exit 1
fi
