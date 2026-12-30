#!/usr/bin/env bash
# ==============================================================================
# Step 2: Qwen3.8-27B BF16 LoRA SFT (ms-swift, 运行在 /content/venv_train)
# 用法:
#   bash scripts/step2_sft_train.sh smoke   # 3分钟 12步冒烟测试（必先跑！）
#   bash scripts/step2_sft_train.sh full    # 全量 4,500 训练 + 200 验证（2.5 Epoch）
# ==============================================================================
set -euo pipefail

MODE="${1:-smoke}"
VENV="/content/venv_train"
SWIFT="${VENV}/bin/swift"
PY="${VENV}/bin/python"

WORK_ROOT="${WORK_ROOT:-/content/semi_work}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
TRAIN_DATA="${WORK_ROOT}/datasets/sft_train_4500.jsonl"
VAL_DATA="${WORK_ROOT}/datasets/sft_val_200.jsonl"
CUTOFF_LEN="${CUTOFF_LEN:-6144}"

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export HF_XET_HIGH_PERFORMANCE=1
export MPLBACKEND=Agg
unset HF_HUB_ENABLE_HF_TRANSFER || true

# 直接用 Python 检查 ms-swift SftArguments 真实字段（100% 准确），并强制 --use_hf true 复用 HF 缓存！
eval "$("${PY}" - <<'PYEOF'
import dataclasses
from swift.arguments import SftArguments
fields = {f.name for f in dataclasses.fields(SftArguments)}
print(f"TUNER_FLAG={'--tuner_type' if 'tuner_type' in fields else '--train_type'}")
extra = []
if 'use_hf' in fields: extra += ['--use_hf', 'true']
if 'use_liger_kernel' in fields: extra += ['--use_liger_kernel', 'true']
elif 'use_liger' in fields: extra += ['--use_liger', 'true']
if 'freeze_vit' in fields: extra += ['--freeze_vit', 'true']
if 'freeze_aligner' in fields: extra += ['--freeze_aligner', 'true']
if 'use_rslora' in fields: extra += ['--use_rslora', 'true']
if 'enable_thinking' in fields: extra += ['--enable_thinking', 'false']
print("EXTRA_ARGS=(" + " ".join(f'"{x}"' for x in extra) + ")")
PYEOF
)"

echo "[step2_sft] Mode=${MODE} | Model=${MODEL_ID} | Cutoff=${CUTOFF_LEN}"
echo "[step2_sft] Detected: TUNER_FLAG=${TUNER_FLAG} | EXTRA_ARGS=${EXTRA_ARGS[*]}"

if [[ "${MODE}" == "smoke" ]]; then
  SMOKE_TRAIN="${WORK_ROOT}/tmp_sft_smoke_64.jsonl"
  SMOKE_VAL="${WORK_ROOT}/tmp_sft_smoke_val_16.jsonl"
  head -n 64 "${TRAIN_DATA}" > "${SMOKE_TRAIN}"
  head -n 16 "${VAL_DATA}" > "${SMOKE_VAL}"
  OUT_DIR="${WORK_ROOT}/outputs/sft_smoke"
  rm -rf "${OUT_DIR}"

  "${SWIFT}" sft \
    --model "${MODEL_ID}" \
    "${TUNER_FLAG}" lora \
    --dataset "${SMOKE_TRAIN}" \
    --val_dataset "${SMOKE_VAL}" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --max_length "${CUTOFF_LEN}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 8 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.1 \
    --max_steps 12 \
    --eval_steps 6 \
    --save_steps 12 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --seed 42 \
    --dataloader_num_workers 2 \
    --report_to tensorboard \
    --output_dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"

  echo "[step2_sft] SMOKE TEST PASSED! Check loss/grad_norm/VRAM above before running full."

elif [[ "${MODE}" == "full" ]]; then
  OUT_DIR="${WORK_ROOT}/outputs/sft_v1_run"
  mkdir -p "${OUT_DIR}"

  # 4500 / (2 * 8) = ~281 steps/epoch -> 2.0 Epoch = 562 steps, eval_steps=140 (每 0.5 Epoch 评估一次并存盘)
  # 零报错提速组合: bs=2+grad_acc=8(等效16) + lazy_tokenize=false + group_by_length=true + tf32=true
  "${SWIFT}" sft \
    --model "${MODEL_ID}" \
    "${TUNER_FLAG}" lora \
    --dataset "${TRAIN_DATA}" \
    --val_dataset "${VAL_DATA}" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --max_length "${CUTOFF_LEN}" \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 4e-5 \
    --lr_scheduler_type cosine \
    --warmup_ratio 0.05 \
    --weight_decay 0.01 \
    --max_grad_norm 1.0 \
    --num_train_epochs 2.0 \
    --eval_strategy steps \
    --eval_steps 140 \
    --save_strategy steps \
    --save_steps 140 \
    --save_total_limit 4 \
    --load_best_model_at_end true \
    --metric_for_best_model eval_loss \
    --greater_is_better false \
    --logging_steps 5 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --lazy_tokenize false \
    --dataset_num_proc 4 \
    --group_by_length true \
    --tf32 true \
    --seed 42 \
    --dataloader_num_workers 2 \
    --report_to tensorboard \
    --output_dir "${OUT_DIR}" \
    "${EXTRA_ARGS[@]}"

  # 自动定位最优/最终 LoRA checkpoint 并复制到固定路径 sft_v1_lora
  "${PY}" - "${OUT_DIR}" "${WORK_ROOT}/outputs/sft_v1_lora" <<'PYEOF'
import json, shutil, sys
from pathlib import Path

run_dir = Path(sys.argv[1])
dst_dir = Path(sys.argv[2])

# 找到最新的 v*-* 子目录（ms-swift 会自动建版本子目录）
subdirs = sorted([p for p in run_dir.glob("v*") if p.is_dir()], key=lambda p: p.stat().st_mtime)
base = subdirs[-1] if subdirs else run_dir

# 读取 trainer_state.json 中的 best_model_checkpoint
best_ckpt = None
for st in sorted(base.rglob("trainer_state.json"), key=lambda p: p.stat().st_mtime):
    data = json.loads(st.read_text(encoding="utf-8"))
    if data.get("best_model_checkpoint") and Path(data["best_model_checkpoint"]).exists():
        best_ckpt = Path(data["best_model_checkpoint"])

if best_ckpt is None:
    ckpts = sorted([p for p in base.glob("checkpoint-*") if p.is_dir()], key=lambda p: int(p.name.split("-")[-1]))
    best_ckpt = ckpts[-1] if ckpts else base

print(f"[step2_sft] Selected best SFT LoRA checkpoint: {best_ckpt}")
if dst_dir.exists():
    shutil.rmtree(dst_dir)
shutil.copytree(best_ckpt, dst_dir, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt", "global_step*"))
# 附带复制训练曲线日志 + 每步 logging.jsonl + 曲线图 到 sft_v1_lora 与 telemetry/
tb_dst = dst_dir / "tb_logs"
for tb in base.rglob("events.out.tfevents.*"):
    tb_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tb, tb_dst / tb.name)
tel_dir = dst_dir.parent.parent / "telemetry"
tel_dir.mkdir(parents=True, exist_ok=True)
for lf in sorted(base.rglob("logging.jsonl"), key=lambda p: p.stat().st_mtime):
    shutil.copy2(lf, dst_dir / "logging.jsonl")
    shutil.copy2(lf, tel_dir / "sft_train_logging.jsonl")
for img in base.rglob("*.png"):
    shutil.copy2(img, tel_dir / f"sft_{img.name}")
(dst_dir / "selected_checkpoint_info.json").write_text(
    json.dumps({"selected_from": str(best_ckpt), "run_base": str(base)}, indent=2), encoding="utf-8"
)
shutil.copy2(dst_dir / "selected_checkpoint_info.json", tel_dir / "sft_selected_checkpoint.json")
print(f"[step2_sft] Exported clean SFT LoRA -> {dst_dir} (+ logging.jsonl & curves -> {tel_dir})")
PYEOF

else
  echo "Usage: bash scripts/step2_sft_train.sh [smoke|full]"
  exit 1
fi
