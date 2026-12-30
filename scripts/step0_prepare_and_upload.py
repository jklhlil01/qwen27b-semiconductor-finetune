#!/usr/bin/env python3
"""
Step 0 (本机 0 CU): 分层切分 SFT 验证集 + 洁净数据全量核验 + 一键推送上 HF 私有库
===================================================================================
用法:
  1. 仅本地切分与核验（不需要 HF_TOKEN）:
     python scripts/step0_prepare_and_upload.py --split-only
  2. 本地核验 + 创建 4 个 HF 私有库 + 上传脚本/配置/洁净数据集（约 105 MB）:
     set HF_TOKEN=hf_xxx   (PowerShell: $env:HF_TOKEN="hf_xxx")
     python scripts/step0_prepare_and_upload.py --upload
"""

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "datasets"
CFG_PATH = ROOT / "configs" / "project_config.json"
ORIG_BUILDER = ROOT.parent / "rag_pipeline" / "dataset_builder"


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def sync_dependency_scripts():
    """复制已有 common.py 与 cloud_dpo_onpolicy_pipeline.py 到 llm/scripts/，实现 100% 自包含"""
    for fname in ("common.py", "cloud_dpo_onpolicy_pipeline.py"):
        src = ORIG_BUILDER / fname
        dst = ROOT / "scripts" / fname
        if src.exists():
            shutil.copy2(src, dst)
            print(f"[step0] Synced self-contained script -> {dst.name}")


def split_sft_val(cfg: dict):
    src = DS_DIR / "sft_train_merged_4700.jsonl"
    rows = load_jsonl(src)
    assert len(rows) == 4700, f"Expected 4700 rows in {src}, got {len(rows)}"

    domain_rows = [r for r in rows if "晶圆厂" in r["messages"][0]["content"]]
    general_rows = [r for r in rows if "晶圆厂" not in r["messages"][0]["content"]]
    assert len(domain_rows) == 4000 and len(general_rows) == 700, (
        f"Unexpected domain/general counts: {len(domain_rows)}/{len(general_rows)}"
    )

    seed = int(cfg["sft"]["seed"])
    n_val_dom = int(cfg["sft"]["val_domain_count"])
    n_val_gen = int(cfg["sft"]["val_general_count"])

    rng = random.Random(seed)
    rng.shuffle(domain_rows)
    rng.shuffle(general_rows)

    val_rows = domain_rows[:n_val_dom] + general_rows[:n_val_gen]
    train_rows = domain_rows[n_val_dom:] + general_rows[n_val_gen:]

    rng.shuffle(val_rows)
    rng.shuffle(train_rows)

    train_out = DS_DIR / "sft_train_4500.jsonl"
    val_out = DS_DIR / "sft_val_200.jsonl"
    save_jsonl(train_out, train_rows)
    save_jsonl(val_out, val_rows)
    print(
        f"[step0] Stratified SFT split (seed={seed}): "
        f"train={len(train_rows)} (domain={len(domain_rows)-n_val_dom}, general={len(general_rows)-n_val_gen}), "
        f"val={len(val_rows)} (domain={n_val_dom}, general={n_val_gen})"
    )


def verify_all_datasets():
    expected = {
        "sft_train_merged_4700.jsonl": 4700,
        "sft_train_4500.jsonl": 4500,
        "sft_val_200.jsonl": 200,
        "sft_domain_rag_4000.jsonl": 4000,
        "sft_general_replay_700.jsonl": 700,
        "dpo_mining_inputs.jsonl": 2251,
        "eval_frozen_500.jsonl": 500,
        "eval_frozen_500_rag_inputs.jsonl": 500,
        "calib_128.jsonl": 128,
        "vllm_bench_200.jsonl": 200,
    }
    total_mb = 0.0
    for fname, exp_n in expected.items():
        p = DS_DIR / fname
        assert p.exists(), f"Missing clean dataset: {p}"
        rows = load_jsonl(p)
        assert len(rows) == exp_n, f"{fname}: expected {exp_n}, got {len(rows)}"
        if "messages" in rows[0]:
            for i, r in enumerate(rows):
                assert isinstance(r["messages"], list) and len(r["messages"]) >= 2, f"Bad messages at {fname}:{i}"
        mb = p.stat().st_size / (1024**2)
        total_mb += mb
        print(f"[step0] OK {fname:35s} | rows={len(rows):5d} | {mb:6.2f} MB")
    print(f"[step0] All 10 clean JSONL files verified! Total size = {total_mb:.2f} MB")


def upload_to_hf(cfg: dict):
    hf_sync = ROOT / "scripts" / "hf_sync.py"
    ws_repo = cfg["hf_repos"]["workspace_dataset"]

    # 1. 创建全部 4 个私有库
    subprocess.check_call([sys.executable, str(hf_sync), "ensure-repos", "--config", str(CFG_PATH)])

    # 2. 上传 scripts/, configs/, datasets/（不含 eval_frozen_500.jsonl 金标上云以严守物理隔离？保留仅上传云端所需子集）
    for sub in ("scripts", "configs"):
        subprocess.check_call(
            [
                sys.executable,
                str(hf_sync),
                "upload",
                "--repo",
                ws_repo,
                "--repo-type",
                "dataset",
                "--local-path",
                str(ROOT / sub),
                "--remote-path",
                sub,
                "--message",
                f"Sync {sub}",
            ]
        )

    # 上传洁净数据集（排除金标 eval_frozen_500.jsonl 与冗余完整存档，保持云端精简 ~75 MB）
    subprocess.check_call(
        [
            sys.executable,
            str(hf_sync),
            "upload",
            "--repo",
            ws_repo,
            "--repo-type",
            "dataset",
            "--local-path",
            str(DS_DIR),
            "--remote-path",
            "datasets",
            "--ignore",
            "eval_frozen_500.jsonl",
            "sft_domain_rag_4000.jsonl",
            "sft_general_replay_700.jsonl",
            "sft_train_merged_4700.jsonl",
            "--message",
            "Upload clean cloud datasets (train/val/dpo_pool/eval_inputs/calib_128/bench_200)",
        ]
    )
    print(f"[step0] Workspace uploaded cleanly to https://huggingface.co/datasets/{ws_repo}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-only", action="store_true", help="Only sync local scripts, split sft_val_200, and verify")
    ap.add_argument("--upload", action="store_true", help="Also ensure HF private repos and upload workspace")
    args = ap.parse_args()

    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    sync_dependency_scripts()
    split_sft_val(cfg)
    verify_all_datasets()

    if args.upload and not args.split_only:
        upload_to_hf(cfg)
    else:
        print("[step0] Local prep done! Run with --upload (after setting HF_TOKEN) to push to Hugging Face.")


if __name__ == "__main__":
    main()
