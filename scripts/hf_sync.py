#!/usr/bin/env python3
"""
Hugging Face 私有仓库统一同步器（支持数据集/代码/LoRA/日志/成品模型）
===================================================================
- 自动创建私有仓库（private=True）
- 支持断点跳过检查（exists）
- 记录真实上传耗时、体积与平均带宽，写入 telemetry
- 绝不在代码中硬编码 Token，统一读取环境变量 HF_TOKEN
"""

import argparse
import json
import os
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def get_api() -> HfApi:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN environment variable not set! Set it in Colab Secrets or local env.")
    return HfApi(token=token)


def dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def cmd_ensure_repos(args):
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    api = get_api()
    repos = [
        (cfg["hf_repos"]["workspace_dataset"], "dataset"),
        (cfg["hf_repos"]["adapters_model"], "model"),
        (cfg["hf_repos"]["nvfp4_model"], "model"),
        (cfg["hf_repos"]["fp8_model"], "model"),
    ]
    for repo_id, repo_type in repos:
        api.create_repo(repo_id=repo_id, repo_type=repo_type, private=True, exist_ok=True)
        print(f"[hf_sync] Ensured private {repo_type} repo: {repo_id}")


def cmd_upload(args):
    api = get_api()
    api.create_repo(repo_id=args.repo, repo_type=args.repo_type, private=True, exist_ok=True)
    local = Path(args.local_path)
    if not local.exists():
        raise FileNotFoundError(f"Local path not found: {local}")

    size_b = dir_size_bytes(local)
    size_mb = size_b / (1024**2)
    t0 = time.time()
    print(f"[hf_sync] Uploading {local} ({size_mb:.2f} MB) -> {args.repo_type}:{args.repo}/{args.remote_path or ''}", flush=True)

    if local.is_file():
        api.upload_file(
            path_or_fileobj=str(local),
            path_in_repo=args.remote_path or local.name,
            repo_id=args.repo,
            repo_type=args.repo_type,
            commit_message=args.message or f"Upload {local.name}",
        )
    else:
        ignore = list(args.ignore or ["**/__pycache__/**", "**/*.pyc", "**/.DS_Store"])
        # 防坑：peft / ms-swift 自动生成的 README.md 里常把 base_model 写成本地路径 (/root/... 或 /content/...)，
        # 会触发 HF 服务端 400 Invalid metadata in README.md；自动过滤这类非法 README.md
        readme_p = local / "README.md"
        if readme_p.exists():
            rtxt = readme_p.read_text(encoding="utf-8", errors="ignore")
            if ("base_model:" in rtxt) and ("/root/" in rtxt or "/content/" in rtxt):
                print("[hf_sync] Ignoring auto-generated README.md with local base_model path to pass HF YAML validation.", flush=True)
                ignore.append("README.md")
        api.upload_folder(
            folder_path=str(local),
            path_in_repo=args.remote_path or "",
            repo_id=args.repo,
            repo_type=args.repo_type,
            ignore_patterns=ignore,
            commit_message=args.message or f"Upload folder {local.name}",
        )

    dt = max(0.01, time.time() - t0)
    mbps = size_mb / dt
    record = {
        "action": "upload",
        "repo": args.repo,
        "repo_type": args.repo_type,
        "local_path": str(local),
        "remote_path": args.remote_path or "",
        "size_mb": round(size_mb, 2),
        "elapsed_sec": round(dt, 2),
        "avg_speed_mb_s": round(mbps, 2),
    }
    print(f"[hf_sync] DONE in {dt:.1f}s ({mbps:.1f} MB/s)", flush=True)
    if args.log_json:
        lp = Path(args.log_json)
        lp.parent.mkdir(parents=True, exist_ok=True)
        with open(lp, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def cmd_download(args):
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[hf_sync] Downloading {args.repo_type}:{args.repo} (allow={args.allow}) -> {local_dir}", flush=True)
    if args.file:
        out = hf_hub_download(
            repo_id=args.repo,
            repo_type=args.repo_type,
            filename=args.file,
            local_dir=str(local_dir),
            token=token,
        )
        print(f"[hf_sync] Downloaded file -> {out} in {time.time()-t0:.1f}s")
    else:
        out = snapshot_download(
            repo_id=args.repo,
            repo_type=args.repo_type,
            local_dir=str(local_dir),
            allow_patterns=args.allow or None,
            token=token,
        )
        print(f"[hf_sync] Downloaded snapshot -> {out} in {time.time()-t0:.1f}s")


def cmd_exists(args):
    api = get_api()
    try:
        files = set(api.list_repo_files(repo_id=args.repo, repo_type=args.repo_type))
    except Exception:
        print("MISSING")
        raise SystemExit(1)
    target = args.remote_path.strip("/")
    found = (target in files) or any(f.startswith(target + "/") for f in files)
    print("EXISTS" if found else "MISSING")
    raise SystemExit(0 if found else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("ensure-repos")
    p0.add_argument("--config", required=True)

    p1 = sub.add_parser("upload")
    p1.add_argument("--repo", required=True)
    p1.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    p1.add_argument("--local-path", required=True)
    p1.add_argument("--remote-path", default="")
    p1.add_argument("--ignore", nargs="*", default=None)
    p1.add_argument("--message", default="")
    p1.add_argument("--log-json", default="")

    p2 = sub.add_parser("download")
    p2.add_argument("--repo", required=True)
    p2.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    p2.add_argument("--local-dir", required=True)
    p2.add_argument("--file", default="")
    p2.add_argument("--allow", nargs="*", default=None)

    p3 = sub.add_parser("exists")
    p3.add_argument("--repo", required=True)
    p3.add_argument("--repo-type", default="dataset", choices=["dataset", "model"])
    p3.add_argument("--remote-path", required=True)

    args = ap.parse_args()
    if args.cmd == "ensure-repos":
        cmd_ensure_repos(args)
    elif args.cmd == "upload":
        cmd_upload(args)
    elif args.cmd == "download":
        cmd_download(args)
    elif args.cmd == "exists":
        cmd_exists(args)


if __name__ == "__main__":
    main()
