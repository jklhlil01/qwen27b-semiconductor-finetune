#!/usr/bin/env python3
"""
Step 7 (本机 0 CU): 终局全阶段消融评分 + 三轮 vLLM 压测汇总 + 全项目 CU 成本账本
=================================================================================
用法:
  python scripts/step7_final_report.py --pull   # 先从 HF 拉回全部 Block #1/#2 产物再生成三大总报告
  python scripts/step7_final_report.py          # 直接基于 local_work 生成三大总报告
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "configs" / "project_config.json"
REPORTS_DIR = ROOT / "reports"
DEFAULT_ENV = ROOT.parent / "rag_pipeline" / "dataset_builder" / ".env"


def pull_all(work_dir: Path):
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    ws_repo = cfg["hf_repos"]["workspace_dataset"]
    hf_sync = ROOT / "scripts" / "hf_sync.py"
    subprocess.check_call(
        [
            sys.executable,
            str(hf_sync),
            "download",
            "--repo",
            ws_repo,
            "--repo-type",
            "dataset",
            "--local-dir",
            str(work_dir),
            "--allow",
            "outputs/eval/*",
            "outputs/bench/*",
            "telemetry/*",
        ]
    )


def build_benchmark_report(work_dir: Path):
    bench_dir = work_dir / "outputs" / "bench"
    rounds = [
        ("Round 1 (DPO-BF16 裸跑基线)", bench_dir / "round1_dpo_bf16_baseline.json"),
        ("Round 2 (DPO-NVFP4 默认)", bench_dir / "round2_nvfp4_default.json"),
        ("Round 3 (DPO-NVFP4 + vLLM 引擎满血)", bench_dir / "round3_nvfp4_engine_opt.json"),
        ("Round 4 (DPO-NVFP4 + 满血 + MTP 投机解码)", bench_dir / "round4_nvfp4_mtp_opt.json"),
        ("Round 2 (DPO-W4A16 Marlin 默认)", bench_dir / "round2_w4a16_default.json"),
        ("Round 3 (DPO-W4A16 Marlin + vLLM 引擎满血)", bench_dir / "round3_w4a16_engine_opt.json"),
        ("Round 4 (DPO-W4A16 Marlin + 满血 + MTP 投机解码)", bench_dir / "round4_w4a16_mtp_opt.json"),
    ]
    loaded = []
    for label, p in rounds:
        if p.exists():
            loaded.append((label, json.loads(p.read_text(encoding="utf-8"))))

    lines = [
        f"# vLLM 三轮解耦并发压测总报告（{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}）",
        "",
        "| 压测轮次 | 并发 | Output 吞吐 (tok/s) | Total 吞吐 (tok/s) | TTFT P50 / P99 (s) | TPOT P50 (ms) | ITL P99 (ms) | VRAM 峰值 (MB) | KV Cache 峰值 (%) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    r1_map = {}
    for idx, (label, data) in enumerate(loaded):
        for row in data.get("results", []):
            c = row["concurrency"]
            if idx == 0:
                r1_map[c] = row
            out_tps = row["output_throughput_tok_s"]
            speedup = ""
            if idx > 0 and c in r1_map and r1_map[c]["output_throughput_tok_s"] > 0:
                speedup = f" ({out_tps / r1_map[c]['output_throughput_tok_s']:.2f}x)"
            kv_p = row.get("kv_cache_peak_pct")
            lines.append(
                f"| {label} | {c} | **{out_tps}**{speedup} | {row['total_throughput_tok_s']} | "
                f"{row['ttft_s']['p50']} / {row['ttft_s']['p99']} | "
                f"{row['tpot_s']['p50']*1000:.2f} | {row['itl_s']['p99']*1000:.2f} | {row['vram_peak_mb']} | "
                f"{kv_p if kv_p is not None else 'N/A'} |"
            )

    out_path = REPORTS_DIR / "final_3round_vllm_benchmark_report.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[step7] Saved benchmark report -> {out_path}")


def build_telemetry_ledger(work_dir: Path, real_cu_total: float | None = None):
    tel_dir = work_dir / "telemetry"
    summaries = sorted(tel_dir.glob("*_summary.json")) if tel_dir.exists() else []
    sessions = sorted(tel_dir.glob("session_*_wallclock.json")) if tel_dir.exists() else []

    tot_compute_min = 0.0
    tot_compute_cu = 0.0
    has_rate = False
    lines = [
        f"# 全流程硬件监控与真实 CU 成本账本（{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}）",
        "",
        "## 一、分阶段纯计算明细（不含装环境与格间空转）",
        "",
        "| 阶段 Phase | 退出码 | 纯计算耗时 (min) | 阶段估算纯算 CU | VRAM 峰值 (MB) | GPU 利用率均值 (%) | 峰值功耗 (W) | 剩余磁盘最低 (GB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sp in summaries:
        d = json.loads(sp.read_text(encoding="utf-8"))
        tot_compute_min += float(d.get("elapsed_min") or 0)
        cu_val = d.get("estimated_compute_only_cu")
        if cu_val is None:
            cu_val = d.get("estimated_cu")
        if cu_val is not None:
            tot_compute_cu += float(cu_val)
            has_rate = True
        lines.append(
            f"| `{d['phase']}` | {d['exit_code']} | {d['elapsed_min']} | {cu_val if cu_val is not None else '按整机实扣反算'} | "
            f"{d.get('vram_peak_mb')} | {d.get('gpu_util_mean_pct')} | {d.get('power_peak_w')} | {d.get('disk_min_free_gb')} |"
        )

    lines += ["", "## 二、整机开机真实时长与账单对账（含装环境与格间间隔，绝不漏算空转）", ""]
    tot_vm_min = 0.0
    tot_real_cu_from_sessions = 0.0
    has_real_session_cu = False
    if sessions:
        lines += [
            "| 开机块 | 开机起止时间 | Cell0~结束墙钟 (min) | 宿主机总在线 `/proc/uptime` (min) | 填写的实时费率 (CU/h) | 真实余额扣减 CU |",
            "| :--- | :--- | :---: | :---: | :---: | :---: |",
        ]
        for sf in sessions:
            s = json.loads(sf.read_text(encoding="utf-8"))
            vm_m = float(s.get("vm_total_uptime_min") or s.get("session_wall_elapsed_min") or 0)
            tot_vm_min += vm_m
            rcu = s.get("real_cu_consumed")
            if rcu is not None:
                tot_real_cu_from_sessions += float(rcu)
                has_real_session_cu = True
            lines.append(
                f"| `{s.get('block')}` | {s.get('session_start_time')} → {s.get('session_end_time')} | "
                f"{s.get('session_wall_elapsed_min')} | {s.get('vm_total_uptime_min')} | "
                f"{s.get('colab_cu_rate_per_hour') or 'N/A'} | "
                f"{rcu if rcu is not None else (s.get('estimated_wall_cu_from_live_rate') or '待核对余额差')} |"
            )

    lines += [
        "",
        f"- **纯计算总时长：** `{tot_compute_min:.1f}` 分钟（`{tot_compute_min/60:.2f}` 小时）",
    ]
    if tot_vm_min > 0:
        idle_min = max(0.0, tot_vm_min - tot_compute_min)
        lines.append(
            f"- **整机实际在线总时长：** `{tot_vm_min:.1f}` 分钟（`{tot_vm_min/60:.2f}` 小时，其中装环境/上传/空转占 `{idle_min:.1f}` 分钟）"
        )
    if real_cu_total is not None and real_cu_total > 0:
        eff_rate = real_cu_total / max(1e-4, (tot_vm_min or tot_compute_min) / 60.0)
        lines.append(f"- **Colab 账户真实实扣总 CU（金标准）：** **`{real_cu_total:.2f}` CU**（反算整机有效费率 `{eff_rate:.2f} CU/h`）")
    elif has_real_session_cu:
        lines.append(f"- **Colab 账户真实实扣总 CU（来自各开机块余额差）：** **`{tot_real_cu_from_sessions:.2f}` CU**")
    elif has_rate:
        lines.append(f"- **纯计算估算 CU（仅供参考，真实请以 Colab 余额差为准）：** `{tot_compute_cu:.2f}` CU")
    out_path = REPORTS_DIR / "final_cost_and_telemetry_ledger.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[step7] Saved telemetry ledger -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(ROOT / "local_work"))
    ap.add_argument("--pull", action="store_true")
    ap.add_argument("--no-llm-judge", action="store_true")
    ap.add_argument("--real-cu-total", type=float, default=None, help="Colab 实际扣减总 CU（开机前余额 - 关机后余额）")
    ap.add_argument("--env", default=str(DEFAULT_ENV))
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.pull:
        pull_all(work_dir)

    # 1. 全阶段 500 题消融评分（复用 step4_local_eval_and_dpo.py）
    step4_py = ROOT / "scripts" / "step4_local_eval_and_dpo.py"
    cmd = [
        sys.executable,
        str(step4_py),
        "score_eval",
        "--work-dir",
        str(work_dir),
        "--stages",
        "stage1_base_bf16",
        "stage1b_base_w4a16",
        "stage2_sft_bf16",
        "stage3_dpo_bf16",
        "stage4a_dpo_fp8",
        "stage4b_dpo_w4a16",
        "stage4b_dpo_nvfp4",
        "--workers",
        "30",
        "--env",
        str(args.env),
        "--out-md",
        str(REPORTS_DIR / "final_ablation_report.md"),
    ]
    if args.no_llm_judge:
        cmd.append("--no-llm-judge")
    subprocess.check_call(cmd)

    # 2. 三轮压测报告
    build_benchmark_report(work_dir)

    # 3. 硬件监控与真实 CU 成本账本
    build_telemetry_ledger(work_dir, real_cu_total=args.real_cu_total)


if __name__ == "__main__":
    main()
