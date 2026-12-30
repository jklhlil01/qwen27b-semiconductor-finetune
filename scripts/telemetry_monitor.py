#!/usr/bin/env python3
"""
零显存开销秒级硬件与算力成本（CU）监控守护器
=================================================
支持两种用法：
1) 作为命令行包装器（推荐，零入侵包裹任意训练/推理/量化命令）：
   python scripts/telemetry_monitor.py wrap \
     --phase block1_step1_base_eval \
     --out-dir /content/semi_work/telemetry \
     --cu-rate 7.5 \
     -- /content/venv_infer/bin/python scripts/step1_eval_generate.py ...

2) 生成整机环境与驱动版本指纹：
   python scripts/telemetry_monitor.py fingerprint \
     --out /content/semi_work/telemetry/env_fingerprint.json
"""

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


def now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def query_nvidia_smi() -> dict | None:
    cmd = [
        "nvidia-smi",
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,utilization.memory,power.draw,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, text=True, timeout=3).strip()
        if not out:
            return None
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "gpu_name": parts[0],
            "vram_used_mb": float(parts[1]),
            "vram_total_mb": float(parts[2]),
            "gpu_util_pct": float(parts[3]),
            "mem_bw_util_pct": float(parts[4]),
            "power_w": float(parts[5]) if parts[5] not in ("N/A", "[N/A]", "") else None,
            "temp_c": float(parts[6]) if parts[6] not in ("N/A", "[N/A]", "") else None,
        }
    except Exception:
        return None


def query_host_stats(disk_path: str = "/content") -> dict:
    res = {}
    if psutil is not None:
        vm = psutil.virtual_memory()
        res["cpu_ram_used_gb"] = round(vm.used / (1024**3), 2)
        res["cpu_ram_total_gb"] = round(vm.total / (1024**3), 2)
        res["cpu_util_pct"] = psutil.cpu_percent(interval=None)
    p = disk_path if os.path.exists(disk_path) else "."
    du = shutil.disk_usage(p)
    res["disk_free_gb"] = round(du.free / (1024**3), 2)
    res["disk_used_gb"] = round(du.used / (1024**3), 2)
    res["disk_total_gb"] = round(du.total / (1024**3), 2)
    return res


def cmd_fingerprint(args):
    info = {
        "timestamp": now_iso(),
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "gpu": query_nvidia_smi(),
        "host": query_host_stats(args.disk_path),
        "packages": {},
    }
    for label, pybin in [
        ("system", sys.executable),
        ("venv_train", "/content/venv_train/bin/python"),
        ("venv_infer", "/content/venv_infer/bin/python"),
    ]:
        if not os.path.exists(pybin):
            continue
        code = (
            "import json, importlib.metadata as m\n"
            "pkgs = ['torch','transformers','peft','ms-swift','trl','liger-kernel','bitsandbytes',"
            "'vllm','llmcompressor','compressed-tensors','huggingface-hub','flash-attn','flash-linear-attention']\n"
            "out = {}\n"
            "for p in pkgs:\n"
            "  try: out[p] = m.version(p)\n"
            "  except Exception: pass\n"
            "try:\n"
            "  import torch; out['cuda_version'] = torch.version.cuda\n"
            "except Exception: pass\n"
            "print(json.dumps(out))\n"
        )
        try:
            raw = subprocess.check_output([pybin, "-c", code], text=True, timeout=15).strip()
            info["packages"][label] = json.loads(raw)
        except Exception as e:
            info["packages"][label] = {"error": str(e)}

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[telemetry] Saved env fingerprint -> {out_path}")


def read_linux_uptime_sec() -> float | None:
    try:
        return round(float(Path("/proc/uptime").read_text().split()[0]), 2)
    except Exception:
        return None


def cmd_session_start(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / f"session_{args.block}_wallclock.json"
    data = {
        "block": args.block,
        "session_start_time": now_iso(),
        "session_start_epoch": round(time.time(), 2),
        "vm_uptime_at_start_sec": read_linux_uptime_sec(),
        "colab_cu_rate_per_hour": args.cu_rate if args.cu_rate > 0 else None,
        "cu_balance_start": args.cu_balance_start if args.cu_balance_start > 0 else None,
        "cu_balance_end": None,
        "session_end_time": None,
        "session_wall_elapsed_min": None,
        "vm_total_uptime_min": None,
    }
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[telemetry] Recorded session START for {args.block} -> {p}")


def cmd_session_end(args):
    out_dir = Path(args.out_dir)
    p = out_dir / f"session_{args.block}_wallclock.json"
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
    else:
        data = {"block": args.block, "session_start_epoch": time.time()}
    now_ep = time.time()
    wall_sec = max(0.0, now_ep - float(data.get("session_start_epoch", now_ep)))
    vm_up = read_linux_uptime_sec()
    data["session_end_time"] = now_iso()
    data["session_end_epoch"] = round(now_ep, 2)
    data["session_wall_elapsed_min"] = round(wall_sec / 60.0, 2)
    data["vm_total_uptime_min"] = round(vm_up / 60.0, 2) if vm_up is not None else None
    if args.cu_balance_end > 0:
        data["cu_balance_end"] = args.cu_balance_end
    if data.get("cu_balance_start") and data.get("cu_balance_end"):
        real_cu = round(float(data["cu_balance_start"]) - float(data["cu_balance_end"]), 3)
        data["real_cu_consumed"] = real_cu
        hours = max(1e-4, (vm_up or wall_sec) / 3600.0)
        data["real_effective_cu_per_hour"] = round(real_cu / hours, 2)
    elif data.get("colab_cu_rate_per_hour"):
        hours = (vm_up or wall_sec) / 3600.0
        data["estimated_wall_cu_from_live_rate"] = round(hours * float(data["colab_cu_rate_per_hour"]), 3)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[telemetry] Recorded session END for {args.block}: wall={data['session_wall_elapsed_min']}m, vm_uptime={data['vm_total_uptime_min']}m -> {p}")


def cmd_wrap(args):
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        raise SystemExit("No command provided after --")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_path = out_dir / f"{args.phase}_timeseries.jsonl"
    log_path = out_dir / f"{args.phase}.log"
    summary_path = out_dir / f"{args.phase}_summary.json"

    stop_evt = threading.Event()
    samples = []

    def sampler():
        t0 = time.time()
        with open(ts_path, "w", encoding="utf-8") as f:
            while not stop_evt.is_set():
                rec = {
                    "t_sec": round(time.time() - t0, 2),
                    "ts": now_iso(),
                    "gpu": query_nvidia_smi(),
                    "host": query_host_stats(args.disk_path),
                }
                samples.append(rec)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                stop_evt.wait(args.interval)

    start_iso = now_iso()
    t_start = time.time()
    th = threading.Thread(target=sampler, daemon=True)
    th.start()

    print(f"[telemetry] START phase={args.phase} | log={log_path} | cmd={' '.join(cmd)}", flush=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        lf.write(f"[telemetry] START {start_iso} | cmd={' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
        lf.write(f"\n[telemetry] END exit_code={rc}\n")
        lf.flush()

    elapsed_sec = time.time() - t_start
    end_iso = now_iso()

    stop_evt.set()
    th.join(timeout=3)

    vrams = [s["gpu"]["vram_used_mb"] for s in samples if s.get("gpu")]
    utils = [s["gpu"]["gpu_util_pct"] for s in samples if s.get("gpu")]
    bw_utils = [s["gpu"]["mem_bw_util_pct"] for s in samples if s.get("gpu")]
    powers = [s["gpu"]["power_w"] for s in samples if s.get("gpu") and s["gpu"].get("power_w") is not None]
    temps = [s["gpu"]["temp_c"] for s in samples if s.get("gpu") and s["gpu"].get("temp_c") is not None]
    rams = [s["host"]["cpu_ram_used_gb"] for s in samples if "cpu_ram_used_gb" in s.get("host", {})]
    disks = [s["host"]["disk_free_gb"] for s in samples if "disk_free_gb" in s.get("host", {})]

    effective_rate = args.cu_rate
    if effective_rate <= 0:
        env_r = os.environ.get("COLAB_CU_RATE_PER_HOUR", "0")
        try:
            effective_rate = float(env_r)
        except Exception:
            effective_rate = 0.0

    summary = {
        "phase": args.phase,
        "command": cmd,
        "exit_code": rc,
        "start_time": start_iso,
        "end_time": end_iso,
        "elapsed_sec": round(elapsed_sec, 2),
        "elapsed_min": round(elapsed_sec / 60.0, 2),
        "cu_rate_per_hour": effective_rate if effective_rate > 0 else None,
        "estimated_compute_only_cu": round((elapsed_sec / 3600.0) * effective_rate, 3) if effective_rate > 0 else None,
        "cu_note": "Pure phase compute time only; true billed CU = Colab VM total uptime (see session_*_wallclock.json)",
        "vm_uptime_at_end_min": round((read_linux_uptime_sec() or 0.0) / 60.0, 2),
        "sample_count": len(samples),
        "gpu_name": samples[0]["gpu"]["gpu_name"] if samples and samples[0].get("gpu") else None,
        "vram_peak_mb": round(max(vrams), 1) if vrams else None,
        "vram_mean_mb": round(statistics.mean(vrams), 1) if vrams else None,
        "gpu_util_mean_pct": round(statistics.mean(utils), 1) if utils else None,
        "mem_bw_util_mean_pct": round(statistics.mean(bw_utils), 1) if bw_utils else None,
        "power_mean_w": round(statistics.mean(powers), 1) if powers else None,
        "power_peak_w": round(max(powers), 1) if powers else None,
        "temp_peak_c": round(max(temps), 1) if temps else None,
        "cpu_ram_peak_gb": round(max(rams), 2) if rams else None,
        "disk_min_free_gb": round(min(disks), 2) if disks else None,
        "timeseries_file": str(ts_path.name),
        "log_file": str(log_path.name),
        "log_size_kb": round(log_path.stat().st_size / 1024.0, 2) if log_path.exists() else 0.0,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[telemetry] END phase={args.phase} rc={rc} elapsed={summary['elapsed_min']}m "
        f"vm_uptime={summary['vm_uptime_at_end_min']}m compute_CU={summary['estimated_compute_only_cu']} "
        f"vram_peak={summary['vram_peak_mb']}MB gpu_util_avg={summary['gpu_util_mean_pct']}% -> {summary_path}",
        flush=True,
    )

    # 无论成功还是报错，自动把完整 .log 与 summary 秒传至 HF 私有库，方便本地免复制直接诊断
    if args.auto_upload_repo and os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            for fp in (log_path, summary_path):
                if fp.exists():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"telemetry/{fp.name}",
                        repo_id=args.auto_upload_repo,
                        repo_type="dataset",
                        commit_message=f"Auto-upload telemetry {fp.name} (rc={rc})",
                    )
            print(f"[telemetry] Auto-uploaded {log_path.name} & {summary_path.name} -> {args.auto_upload_repo}", flush=True)
        except Exception as e:
            print(f"[telemetry] Auto-upload skipped/failed: {e}", flush=True)

    sys.exit(rc)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fingerprint")
    pf.add_argument("--out", required=True)
    pf.add_argument("--disk-path", default="/content")

    ps = sub.add_parser("session-start")
    ps.add_argument("--block", required=True)
    ps.add_argument("--out-dir", required=True)
    ps.add_argument("--cu-rate", type=float, default=0.0)
    ps.add_argument("--cu-balance-start", type=float, default=0.0)

    pe = sub.add_parser("session-end")
    pe.add_argument("--block", required=True)
    pe.add_argument("--out-dir", required=True)
    pe.add_argument("--cu-balance-end", type=float, default=0.0)

    pw = sub.add_parser("wrap")
    pw.add_argument("--phase", required=True)
    pw.add_argument("--out-dir", required=True)
    pw.add_argument("--cu-rate", type=float, default=0.0)
    pw.add_argument("--interval", type=float, default=2.0)
    pw.add_argument("--disk-path", default="/content")
    pw.add_argument("--auto-upload-repo", default=os.environ.get("TELEMETRY_AUTO_UPLOAD_REPO", ""))
    pw.add_argument("command", nargs=argparse.REMAINDER)

    args = ap.parse_args()
    if args.cmd == "fingerprint":
        cmd_fingerprint(args)
    elif args.cmd == "session-start":
        cmd_session_start(args)
    elif args.cmd == "session-end":
        cmd_session_end(args)
    elif args.cmd == "wrap":
        cmd_wrap(args)


if __name__ == "__main__":
    main()
