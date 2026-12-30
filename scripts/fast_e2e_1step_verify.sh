#!/usr/bin/env bash
# ==============================================================================
# 正式版 G4 Part A：极速「最少条数 × 最坏极限样本」全流程 8 关验通脚本（~12-16 分钟）
# 覆盖正式生产 Step 1 ~ Step 6 的每一个真实脚本与真实接口，测完自动清空临时盘：
#   1. base_2q               : 冻结考卷最长 1 条(14,196字)+1条拒答 -> 验 Base vLLM 8192 & 0 <think>
#   2. sft_1step             : SFT 最长 1 条(13,571字/~5059tok) 跑 1 步 -> 验 96GB SFT 极限显存
#   3. merge_and_dpo_sample  : 真实合并 sft_lora -> sft_bf16 + 3 条极限挖掘题(含最长/拒答/N=6) 跑体检+采样
#   4. dpo_curate_smoke      : 用真实 Colab Secrets SiliconFlow Key 线上跑完 4 步 DPO 洗纯与 ms-swift 导出
#   5. dpo_1step             : 挂真实合并的 sft_bf16，喂最长 2 对(13,571字)+真洗出对跑 1 步 DPO -> 验 96GB DPO 极限显存，随后删 sft_bf16 腾盘
#   6. quant_and_bench_smoke : 最长 2 条校准(10,093字) 量化 NVFP4 + 2 题最长加载 0 乱码 + 最长 2 条跑 vllm serve 压测(c=1,4) & /metrics
#   7. cleanup               : 清空 fast_e2e_smoke 临时目录（保留 Base HF 缓存供 Part B 零等待复用）
# ==============================================================================
set -euo pipefail

STEP="${1:-base_2q}"
VENV_TR="/content/venv_train"
VENV_IN="/content/venv_infer"
SWIFT="${VENV_TR}/bin/swift"
PY_TR="${VENV_TR}/bin/python"
PY_IN="${VENV_IN}/bin/python"

WORK_ROOT="${WORK_ROOT:-/content/semi_work}"
MODEL_ID="${MODEL_ID:-Qwen/Qwen3.8-27B}"
SMOKE_ROOT="${WORK_ROOT}/fast_e2e_smoke"
CUTOFF_LEN="${CUTOFF_LEN:-6144}"

mkdir -p "${SMOKE_ROOT}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export HF_XET_HIGH_PERFORMANCE=1
export MPLBACKEND=Agg
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/content/venv_infer/bin:/content/venv_train/bin:${PATH}"
unset HF_HUB_ENABLE_HF_TRANSFER || true

if [[ "${STEP}" == "base_2q" ]]; then
  echo "[fast_e2e 1/7] Selecting 2 EXTREME eval questions (1 longest 14k-char + 1 short/refusal)..."
  "${PY_TR}" - "${WORK_ROOT}/datasets/eval_frozen_500_rag_inputs.jsonl" "${SMOKE_ROOT}/eval_extreme_2.jsonl" <<'PYEOF'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
by_len = sorted(rows, key=lambda r: sum(len(m["content"]) for m in r["messages"]), reverse=True)
longest = by_len[0]
shortest = by_len[-1]
picked = [longest, shortest]
Path(sys.argv[2]).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in picked) + "\n", encoding="utf-8")
print(f"[fast_e2e] Picked longest={longest['id']} ({sum(len(m['content']) for m in longest['messages'])} chars) + shortest={shortest['id']} ({sum(len(m['content']) for m in shortest['messages'])} chars)")
PYEOF

  "${PY_IN}" scripts/step1_eval_generate.py \
    --model "${MODEL_ID}" \
    --stage partA_base_extreme_2q \
    --inputs "${SMOKE_ROOT}/eval_extreme_2.jsonl" \
    --output "${SMOKE_ROOT}/base_extreme_2q.jsonl" \
    --max-model-len 8192 \
    --max-tokens 256
  echo "[fast_e2e 1/7] BASE EXTREME 2Q (max_model_len=8192) PASSED!"

elif [[ "${STEP}" == "sft_1step" ]]; then
  echo "[fast_e2e 2/7] Preparing 1 LONGEST SFT train sample + 1 LONGEST val sample (worst-case 96GB SFT VRAM test)..."
  "${PY_TR}" - "${WORK_ROOT}/datasets/sft_train_4500.jsonl" "${WORK_ROOT}/datasets/sft_val_200.jsonl" "${SMOKE_ROOT}" <<'PYEOF'
import json, sys
from pathlib import Path
tr = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
va = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
longest_tr = max(tr, key=lambda r: sum(len(m["content"]) for m in r["messages"]))
longest_va = max(va, key=lambda r: sum(len(m["content"]) for m in r["messages"]))
out = Path(sys.argv[3])
(out / "sft_1.jsonl").write_text(json.dumps(longest_tr, ensure_ascii=False) + "\n", encoding="utf-8")
(out / "sft_val_1.jsonl").write_text(json.dumps(longest_va, ensure_ascii=False) + "\n", encoding="utf-8")
print(
    f"[fast_e2e] Selected longest SFT train chars={sum(len(m['content']) for m in longest_tr['messages'])} "
    f"| longest val chars={sum(len(m['content']) for m in longest_va['messages'])}"
)
PYEOF

  eval "$("${PY_TR}" - <<'PYEOF'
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

  rm -rf "${SMOKE_ROOT}/sft_run" "${SMOKE_ROOT}/sft_lora"
  "${SWIFT}" sft \
    --model "${MODEL_ID}" \
    "${TUNER_FLAG}" lora \
    --dataset "${SMOKE_ROOT}/sft_1.jsonl" \
    --val_dataset "${SMOKE_ROOT}/sft_val_1.jsonl" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --max_length "${CUTOFF_LEN}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 4e-5 \
    --max_steps 1 \
    --eval_steps 1 \
    --save_steps 1 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --seed 42 \
    --output_dir "${SMOKE_ROOT}/sft_run" \
    "${EXTRA_ARGS[@]}"

  "${PY_TR}" - "${SMOKE_ROOT}/sft_run" "${SMOKE_ROOT}/sft_lora" <<'PYEOF'
import shutil, sys
from pathlib import Path
run_dir, dst = Path(sys.argv[1]), Path(sys.argv[2])
ckpts = sorted([p for p in run_dir.rglob("checkpoint-*") if p.is_dir()], key=lambda p: p.stat().st_mtime)
assert ckpts, "No checkpoint found after 1-step SFT!"
shutil.copytree(ckpts[-1], dst, ignore=shutil.ignore_patterns("optimizer.pt", "scheduler.pt", "rng_state.pth", "scaler.pt"))
print(f"[fast_e2e] 1-step SFT LoRA exported -> {dst}")
PYEOF
  echo "[fast_e2e 2/7] SFT 1-STEP WORST-CASE PASSED!"

elif [[ "${STEP}" == "merge_and_dpo_sample" ]]; then
  echo "[fast_e2e 3/7] Merging 1-step SFT LoRA -> real 27B sft_bf16 & sampling 3 EXTREME DPO items..."
  rm -rf "${SMOKE_ROOT}/sft_bf16" "${SMOKE_ROOT}/dpo_cloud_work"
  "${PY_TR}" scripts/merge_lora.py \
    --base-model "${MODEL_ID}" \
    --lora-path "${SMOKE_ROOT}/sft_lora" \
    --output-dir "${SMOKE_ROOT}/sft_bf16"

  "${PY_TR}" - "${WORK_ROOT}/datasets/dpo_mining_inputs.jsonl" "${SMOKE_ROOT}/dpo_inputs_3.jsonl" <<'PYEOF'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
# 挑 3 条最具代表性的极限题：最长可答题(N=4) + 1 条应拒答题(N=4) + 1 条防误拒钓鱼题(N=6)
ans_rows = [r for r in rows if not r.get("should_refuse") and int(r.get("sample_n", 4)) == 4]
ref_rows = [r for r in rows if r.get("should_refuse")]
n6_rows = [r for r in rows if int(r.get("sample_n", 4)) == 6]
picked = []
if ans_rows:
    picked.append(max(ans_rows, key=lambda r: sum(len(m["content"]) for m in r["messages"])))
if ref_rows:
    picked.append(max(ref_rows, key=lambda r: sum(len(m["content"]) for m in r["messages"])))
if n6_rows:
    picked.append(max(n6_rows, key=lambda r: sum(len(m["content"]) for m in r["messages"])))
# 强制置为 is_diagnostic_300=True，确保 step3_dpo_sample.py 的体检分支与采样分支双双实测
for r in picked:
    r = dict(r)
    r["is_diagnostic_300"] = True
picked = [dict(r, is_diagnostic_300=True) for r in picked]
Path(sys.argv[2]).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in picked) + "\n", encoding="utf-8")
for r in picked:
    print(f"[fast_e2e] DPO sample item: id={r['id']} cat={r.get('category')} refuse={r.get('should_refuse')} N={r.get('sample_n')} chars={sum(len(m['content']) for m in r['messages'])}")
PYEOF

  "${PY_IN}" scripts/step3_dpo_sample.py \
    --model "${SMOKE_ROOT}/sft_bf16" \
    --inputs "${SMOKE_ROOT}/dpo_inputs_3.jsonl" \
    --work-dir "${SMOKE_ROOT}/dpo_cloud_work" \
    --max-model-len 8192 \
    --max-tokens 256 \
    --target-pairs 3
  echo "[fast_e2e 3/7] MERGE LORA + DPO DIAGNOSTIC + N=4/6 SAMPLING PASSED!"

elif [[ "${STEP}" == "dpo_curate_smoke" ]]; then
  echo "[fast_e2e 4/7] Running REAL online 4-step DPO curation (L1 triage + API rescue + L2 judge + ms-swift export) on 3 extreme items..."
  rm -rf "${SMOKE_ROOT}/dpo_curated"
  "${PY_TR}" scripts/step4_local_eval_and_dpo.py curate_dpo \
    --inputs "${SMOKE_ROOT}/dpo_inputs_3.jsonl" \
    --work-dir "${SMOKE_ROOT}/dpo_cloud_work" \
    --out-dir "${SMOKE_ROOT}/dpo_curated" \
    --target-pairs 3 \
    --workers 3
  if [[ -f "${SMOKE_ROOT}/dpo_curated/dpo_onpolicy_1500_audit.md" ]]; then
    mkdir -p "${WORK_ROOT}/telemetry"
    cp "${SMOKE_ROOT}/dpo_curated/dpo_onpolicy_1500_audit.md" "${WORK_ROOT}/telemetry/partA_dpo_curate_audit.md"
  fi
  echo "[fast_e2e 4/7] ONLINE DPO CURATION (SiliconFlow 3-Key API + ms-swift export) PASSED!"

elif [[ "${STEP}" == "dpo_1step" ]]; then
  DPO_BASE="${SMOKE_ROOT}/sft_bf16"
  if [[ ! -d "${DPO_BASE}" ]]; then
    DPO_BASE="${MODEL_ID}"
  fi
  echo "[fast_e2e 5/7] Preparing 2 LONGEST DPO pairs (+ real curated pair if any) on base=${DPO_BASE} (worst-case 96GB DPO VRAM test)..."
  "${PY_TR}" - "${WORK_ROOT}/datasets/sft_train_4500.jsonl" "${SMOKE_ROOT}" <<'PYEOF'
import json, sys
from pathlib import Path
rows = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
rows_by_len = sorted(rows, key=lambda r: sum(len(m["content"]) for m in r["messages"]), reverse=True)[:2]
dpo_rows = []
for r in rows_by_len:
    dpo_rows.append({
        "messages": r["messages"],
        "rejected_response": "当前资料信息不足，猜测可能是供电电压偏高导致报警，建议直接重启机台 [9]。" * 4,
    })
out = Path(sys.argv[2])
real_curated = out / "dpo_curated" / "dpo_onpolicy_1200_swift_train.jsonl"
if real_curated.exists():
    cur_lines = [json.loads(l) for l in real_curated.read_text(encoding="utf-8").splitlines() if l.strip()]
    if cur_lines:
        dpo_rows.append(cur_lines[0])
        print(f"[fast_e2e] Also mixed 1 REAL curated ms-swift DPO pair from Step 4 smoke!")
(out / "dpo_2.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + "\n", encoding="utf-8")
print(f"[fast_e2e] Wrote {len(dpo_rows)} worst-case DPO smoke pairs (max chars={sum(len(m['content']) for m in rows_by_len[0]['messages'])}).")
PYEOF

  eval "$("${PY_TR}" - <<'PYEOF'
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
if 'use_rslora' in fields: extra += ['--use_rslora', 'true']
if 'enable_thinking' in fields: extra += ['--enable_thinking', 'false']
if 'rpo_alpha' in fields: extra += ['--rpo_alpha', '0.1']
print("EXTRA_ARGS=(" + " ".join(f'"{x}"' for x in extra) + ")")
PYEOF
)"

  DPO_CUTOFF="${DPO_CUTOFF_LEN:-${CUTOFF_LEN}}"
  VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || echo 96000)"
  if [[ -z "${DPO_CUTOFF_LEN:-}" && "${VRAM_MIB}" -lt 90000 ]]; then
    DPO_CUTOFF="5120"
    echo "[fast_e2e 5/7] Detected ${VRAM_MIB} MiB (<90GB) -> auto-setting DPO_CUTOFF=5120 for 80GB safety!"
  fi
  rm -rf "${SMOKE_ROOT}/dpo_run"
  "${SWIFT}" rlhf \
    --rlhf_type dpo \
    --model "${DPO_BASE}" \
    "${TUNER_FLAG}" lora \
    --dataset "${SMOKE_ROOT}/dpo_2.jsonl" \
    --val_dataset "${SMOKE_ROOT}/dpo_2.jsonl" \
    --torch_dtype bfloat16 \
    --target_modules all-linear \
    --lora_rank 32 \
    --lora_alpha 64 \
    --lora_dropout 0.05 \
    --beta 0.1 \
    --max_length "${DPO_CUTOFF}" \
    --per_device_train_batch_size 1 \
    --per_device_eval_batch_size 1 \
    --gradient_accumulation_steps 1 \
    --learning_rate 5e-6 \
    --max_steps 1 \
    --eval_steps 1 \
    --save_steps 1 \
    --logging_steps 1 \
    --gradient_checkpointing true \
    --optim adamw_bnb_8bit \
    --attn_impl sdpa \
    --seed 42 \
    --output_dir "${SMOKE_ROOT}/dpo_run" \
    "${EXTRA_ARGS[@]}"

  # 立刻释放 55GB 临时合并权重，为下一步量化腾出充裕磁盘
  rm -rf "${SMOKE_ROOT}/sft_bf16"
  echo "[fast_e2e 5/7] DPO 1-STEP WORST-CASE PASSED (freed temp sft_bf16)!"

elif [[ "${STEP}" == "quant_and_bench_smoke" || "${STEP}" == "quant_smoke" ]]; then
  echo "[fast_e2e 6/7] Running 2-LONGEST-sample NVFP4 quantization + vLLM extreme 2Q load + 2-LONGEST-prompt vllm serve bench..."
  "${PY_TR}" - "${WORK_ROOT}/datasets/calib_128.jsonl" "${SMOKE_ROOT}/calib_longest_2.jsonl" \
    "${WORK_ROOT}/datasets/vllm_bench_200.jsonl" "${SMOKE_ROOT}/bench_longest_2.jsonl" \
    "${WORK_ROOT}/datasets/eval_frozen_500_rag_inputs.jsonl" "${SMOKE_ROOT}/eval_extreme_2.jsonl" <<'PYEOF'
import json, sys
from pathlib import Path
calib = sorted([json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()],
               key=lambda r: sum(len(m["content"]) for m in r["messages"]), reverse=True)[:2]
Path(sys.argv[2]).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in calib) + "\n", encoding="utf-8")
bench = sorted([json.loads(l) for l in open(sys.argv[3], encoding="utf-8") if l.strip()],
               key=lambda r: sum(len(m["content"]) for m in r["messages"]), reverse=True)[:2]
Path(sys.argv[4]).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in bench) + "\n", encoding="utf-8")
if not Path(sys.argv[6]).exists():
    ev = sorted([json.loads(l) for l in open(sys.argv[5], encoding="utf-8") if l.strip()],
                key=lambda r: sum(len(m["content"]) for m in r["messages"]), reverse=True)
    Path(sys.argv[6]).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in [ev[0], ev[-1]]) + "\n", encoding="utf-8")
print(f"[fast_e2e] Calib longest chars={sum(len(m['content']) for m in calib[0]['messages'])} | Bench longest chars={sum(len(m['content']) for m in bench[0]['messages'])}")
PYEOF

  rm -rf "${SMOKE_ROOT}/nvfp4_smoke"
  "${PY_IN}" scripts/step6_quantize_and_bench.py quant \
    --model "${MODEL_ID}" \
    --output-dir "${SMOKE_ROOT}/nvfp4_smoke" \
    --scheme AUTO_4BIT \
    --calib-file "${SMOKE_ROOT}/calib_longest_2.jsonl" \
    --max-seq-length 8192

  "${PY_IN}" scripts/step1_eval_generate.py \
    --model "${SMOKE_ROOT}/nvfp4_smoke" \
    --stage partA_nvfp4_extreme_2q \
    --inputs "${SMOKE_ROOT}/eval_extreme_2.jsonl" \
    --output "${SMOKE_ROOT}/smoke_nvfp4_2.jsonl" \
    --max-model-len 8192 \
    --max-tokens 256

  # 顺手真跑 1 轮极速 vllm serve 压测（2 条最长 Prompt × 并发 1,4 + /metrics 抓取），彻底排光 Round 1/2/3 启动与指标雷！
  "${PY_IN}" scripts/step6_quantize_and_bench.py bench \
    --model "${SMOKE_ROOT}/nvfp4_smoke" \
    --round-name partA_nvfp4_bench_smoke \
    --engine-mode optimized \
    --kv-cache-dtype auto \
    --bench-file "${SMOKE_ROOT}/bench_longest_2.jsonl" \
    --concurrencies "1,4" \
    --warmup 1 \
    --max-model-len 8192 \
    --output "${SMOKE_ROOT}/partA_bench_smoke.json"

  rm -rf "${SMOKE_ROOT}/nvfp4_smoke"
  echo "[fast_e2e 6/7] NVFP4 2-LONGEST QUANT + vLLM EXTREME LOAD + SERVE BENCH (/metrics) PASSED!"

elif [[ "${STEP}" == "cleanup" ]]; then
  rm -rf "${SMOKE_ROOT}"
  echo "[fast_e2e 7/7] Cleaned up ${SMOKE_ROOT}! Disk status (Base HF cache kept for Part B):"
  df -h /content
else
  echo "Usage: bash scripts/fast_e2e_1step_verify.sh [base_2q|sft_1step|merge_and_dpo_sample|dpo_curate_smoke|dpo_1step|quant_and_bench_smoke|cleanup]"
  exit 1
fi
