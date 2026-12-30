#!/usr/bin/env python3
"""
无损合并 BF16 基座 + LoRA 适配器（用于 SFT-BF16 与 DPO-BF16 本地还原）
=======================================================================
优先调用 ms-swift 原生 `swift export --merge_lora true`（对 Qwen3.8 原生多模态架构支持最稳），
合并成功后可选择自动删除中间基座目录以释放 Colab G4 磁盘空间。
"""

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path


def dir_size_gb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024**3), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True, help="HF model id or local BF16 model dir")
    ap.add_argument("--lora-path", required=True, help="Local LoRA checkpoint dir")
    ap.add_argument("--output-dir", required=True, help="Merged BF16 output dir")
    ap.add_argument("--swift-bin", default="/content/venv_train/bin/swift")
    ap.add_argument("--delete-base-after", action="store_true", help="Delete local --base-model dir after successful merge (ONLY for local temp dirs)")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    if out_dir.exists() and any(out_dir.glob("*.safetensors")):
        print(f"[merge_lora] Already merged at {out_dir} ({dir_size_gb(out_dir)} GB). Skipping.", flush=True)
        return

    if out_dir.exists():
        shutil.rmtree(out_dir)

    t0 = time.time()
    cmd = [
        args.swift_bin,
        "export",
        "--model",
        args.base_model,
        "--adapters",
        args.lora_path,
        "--merge_lora",
        "true",
        "--use_hf",
        "true",
        "--torch_dtype",
        "bfloat16",
        "--output_dir",
        str(out_dir),
    ]
    print(f"[merge_lora] Running: {' '.join(cmd)}", flush=True)
    rc = subprocess.call(cmd)
    if rc != 0:
        raise RuntimeError(f"swift export merge failed with exit code {rc}")

    # 确保 tokenizer 文件齐全
    if not any(out_dir.glob("*.safetensors")):
        raise RuntimeError(f"No safetensors found in merged output {out_dir}")

    merged_gb = dir_size_gb(out_dir)
    elapsed_s = round(time.time() - t0, 2)
    print(f"[merge_lora] Merged OK -> {out_dir} ({merged_gb} GB) in {elapsed_s}s", flush=True)
    # 写入结构化产物磁盘体积记录到 telemetry/artifact_sizes.jsonl
    import json, os
    tel_dir = Path(os.environ.get("WORK_ROOT", "/content/semi_work")) / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    with open(tel_dir / "artifact_sizes.jsonl", "a", encoding="utf-8") as af:
        af.write(json.dumps({
            "artifact": out_dir.name,
            "base_model": args.base_model,
            "lora_path": args.lora_path,
            "lora_size_gb": dir_size_gb(Path(args.lora_path)) if Path(args.lora_path).is_dir() else None,
            "merged_size_gb": merged_gb,
            "merge_sec": elapsed_s,
        }, ensure_ascii=False) + "\n")

    if args.delete_base_after:
        bp = Path(args.base_model)
        if bp.exists() and bp.is_dir() and "/content/semi_work/merged/" in str(bp.resolve()).replace("\\", "/"):
            print(f"[merge_lora] Reclaiming disk: removing intermediate {bp}...", flush=True)
            shutil.rmtree(bp)


if __name__ == "__main__":
    main()
