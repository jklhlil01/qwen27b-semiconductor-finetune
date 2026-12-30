import hashlib
import json
import os
import re
import shutil
import subprocess
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
TEXT_OUT = BASE_DIR / "04_semiconductor_text_corpus"
HF_RAW = BASE_DIR / "04_sft_and_eval_datasets"
HEADERS = {"User-Agent": "SemiconductorFabRAGBuilder/1.0"}

# Distinct, non-overlapping HuggingFace datasets (SemiKong already downloaded!)
HF_REPOS = [
    ("sitloboi2012/semiconductor_scirepeval_v1", "scirepeval_semiconductor_papers", 250 * 1024 * 1024),
    ("mkychsu/semiconductor_small", "semiconductor_plasma_etch_lit", 80 * 1024 * 1024),
    ("code5312/etch-ai-automation-data", "etch_ai_automation", 80 * 1024 * 1024),
    ("disham993/ElectricalElectronicsIR", "electrical_electronics_ir", 250 * 1024 * 1024),
]


def norm_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8", "ignore")).hexdigest()


def curl_download(url: str, dest: Path, timeout: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl.exe", "-sS", "-L", "--max-redirs", "10",
        "--connect-timeout", "15", "--max-time", str(timeout),
        "-A", "SemiconductorFabRAGBuilder/1.0",
        "-w", "\n%{http_code}",
        "-o", str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        if proc.returncode != 0:
            dest.unlink(missing_ok=True)
            return False
        code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
        if not code.startswith("2") or not dest.exists() or dest.stat().st_size < 50:
            dest.unlink(missing_ok=True)
            return False
        return True
    except Exception:
        dest.unlink(missing_ok=True)
        return False


def export_semikong_to_md_and_txt(seen_hashes: set):
    """Deduplicate SemiKong parquet and export cleanly into .md Q&A shards, then remove duplicate parquet."""
    print("=== [1/4] Deduplicating & Exporting SemiKong -> Clean .md Shards ===")
    pq = HF_RAW / "sitloboi2012__SemiKong-Training-Dataset" / "data" / "train-00000-of-00001.parquet"
    out_dir = TEXT_OUT / "semikong_qa_md"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not pq.exists():
        print("  SemiKong parquet already converted or missing; checking existing shards...")
        existing = list(out_dir.glob("*.md"))
        print(f"  Existing shards: {len(existing)}")
        return

    df = pd.read_parquet(pq)
    unique_records = []
    for row in df.itertuples(index=False):
        inst = str(getattr(row, "instruction", "") or "").strip()
        inp = str(getattr(row, "input", "") or "").strip()
        out = str(getattr(row, "output", "") or "").strip()
        if not inst and not out:
            continue
        key = f"{inst}\n{inp}\n{out}"
        h = norm_hash(key)
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        unique_records.append((inst, inp, out))

    # Write in clean ~500-record Markdown shards (easy for any RAG chunker!)
    shard_size = 500
    total_bytes = 0
    for idx in range(0, len(unique_records), shard_size):
        chunk = unique_records[idx:idx + shard_size]
        shard_num = idx // shard_size + 1
        lines = [
            f"---\n"
            f"source: \"SemiKong-Training-Dataset (deduplicated)\"\n"
            f"shard: {shard_num}\n"
            f"records: {len(chunk)}\n"
            f"format: \"markdown\"\n"
            f"---\n\n"
            f"# Semiconductor Domain Knowledge & Q&A — Shard {shard_num:02d}\n"
        ]
        for j, (inst, inp, out) in enumerate(chunk, 1):
            lines.append(f"\n## Q{idx + j}: {inst}\n")
            if inp and inp.lower() != "none":
                lines.append(f"**Context:** {inp}\n")
            lines.append(f"\n{out}\n")
        dest = out_dir / f"semikong_qa_shard_{shard_num:02d}.md"
        content = "\n".join(lines)
        dest.write_text(content, encoding="utf-8")
        total_bytes += dest.stat().st_size

    # Delete original parquet folder so ZERO duplicate content remains on disk!
    shutil.rmtree(HF_RAW / "sitloboi2012__SemiKong-Training-Dataset", ignore_errors=True)
    print(f"  [OK] Exported {len(unique_records)} unique records -> {len(range(0, len(unique_records), shard_size))} .md shards ({total_bytes/1048576:.2f} MB); removed raw parquet to avoid duplication.")


def download_and_convert_hf_repo(repo: str, out_name: str, max_bytes: int, seen_hashes: set):
    print(f"\n=== Fetching HF Dataset: {repo} ===")
    tmp_dir = BASE_DIR / "_tmp_hf" / out_name
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir = TEXT_OUT / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    r = requests.get(api_url, headers=HEADERS, timeout=30)
    if r.status_code in (401, 403):
        print(f"  [LOGIN_REQUIRED] {repo} HTTP {r.status_code}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"repo": repo, "status": "login_required", "bytes": 0}
    if r.status_code != 200:
        print(f"  [FAIL] {repo} HTTP {r.status_code}")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return {"repo": repo, "status": f"http_{r.status_code}", "bytes": 0}

    entries = r.json()
    dl_bytes = 0
    local_files = []
    for e in entries:
        if e.get("type") != "file":
            continue
        p = e.get("path", "")
        sz = e.get("size", 0) or 0
        if not p.lower().endswith((".parquet", ".jsonl", ".json", ".csv", ".txt", ".md")):
            continue
        if p.lower().startswith(".") or "gitattributes" in p.lower():
            continue
        if sz > 180 * 1024 * 1024 or dl_bytes + sz > max_bytes:
            continue
        dest = tmp_dir / p
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
        if curl_download(url, dest, timeout=180):
            dl_bytes += dest.stat().st_size
            local_files.append(dest)
            print(f"  Downloaded {p} ({dest.stat().st_size/1048576:.2f} MB)")

    # Convert all tabular/parquet/jsonl files cleanly into deduplicated .txt shards
    records = []
    for lf in local_files:
        suf = lf.suffix.lower()
        try:
            if suf == ".parquet":
                df = pd.read_parquet(lf)
                for row in df.to_dict(orient="records"):
                    parts = []
                    for k, v in row.items():
                        if v is None:
                            continue
                        sv = str(v).strip()
                        if sv and sv.lower() != "none" and len(sv) > 2:
                            parts.append(f"{k}: {sv}")
                    txt = "\n".join(parts)
                    if len(txt) < 80:
                        continue
                    h = norm_hash(txt)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        records.append(txt)
            elif suf == ".jsonl":
                with open(lf, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            obj = json.loads(line)
                            txt = "\n".join(f"{k}: {v}" for k, v in obj.items() if v)
                        except Exception:
                            txt = line
                        if len(txt) < 80:
                            continue
                        h = norm_hash(txt)
                        if h not in seen_hashes:
                            seen_hashes.add(h)
                            records.append(txt)
            elif suf == ".csv":
                df = pd.read_csv(lf, on_bad_lines="skip")
                for row in df.to_dict(orient="records"):
                    txt = "\n".join(f"{k}: {v}" for k, v in row.items() if pd.notna(v))
                    if len(txt) < 60:
                        continue
                    h = norm_hash(txt)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        records.append(txt)
            elif suf in (".txt", ".md"):
                txt = lf.read_text(encoding="utf-8", errors="ignore")
                if len(txt.strip()) >= 100:
                    h = norm_hash(txt)
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        records.append(txt)
        except Exception as ex:
            print(f"  [WARN] parse {lf.name}: {ex}")

    # Write clean ~5 MB .txt shards
    written_bytes = 0
    shard_idx = 1
    buf = []
    buf_bytes = 0
    target_shard_bytes = 5 * 1024 * 1024
    for rec in records:
        block = f"\n{'='*72}\n{rec}\n"
        b = len(block.encode("utf-8", "ignore"))
        if buf and buf_bytes + b > target_shard_bytes:
            out_file = out_dir / f"{out_name}_part_{shard_idx:03d}.txt"
            out_file.write_text("".join(buf), encoding="utf-8")
            written_bytes += out_file.stat().st_size
            shard_idx += 1
            buf = []
            buf_bytes = 0
        buf.append(block)
        buf_bytes += b
    if buf:
        out_file = out_dir / f"{out_name}_part_{shard_idx:03d}.txt"
        out_file.write_text("".join(buf), encoding="utf-8")
        written_bytes += out_file.stat().st_size

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  [OK] {repo}: {len(records)} unique records -> {shard_idx} .txt shards ({written_bytes/1048576:.2f} MB)")
    return {"repo": repo, "status": "ok", "unique_records": len(records), "bytes": written_bytes}


def download_semikong_github_docs():
    print("\n=== Fetching aitomatic/semikong GitHub Docs -> .md ===")
    out_dir = BASE_DIR / "05_fab_wikis_markdown" / "aitomatic_semikong_github"
    out_dir.mkdir(parents=True, exist_ok=True)
    r = requests.get("https://api.github.com/repos/aitomatic/semikong/git/trees/main?recursive=1", headers=HEADERS, timeout=20)
    if r.status_code != 200:
        print(f"  [WARN] GitHub tree HTTP {r.status_code}")
        return
    saved = 0
    for item in r.json().get("tree", []):
        p = item.get("path", "")
        if item.get("type") == "blob" and p.lower().endswith((".md", ".txt", ".json", ".yaml", ".yml")):
            url = f"https://raw.githubusercontent.com/aitomatic/semikong/main/{urllib.parse.quote(p)}"
            dest = out_dir / p.replace("/", "__")
            if curl_download(url, dest, timeout=30):
                saved += 1
    print(f"  [OK] aitomatic/semikong docs saved: {saved} files")


def main():
    TEXT_OUT.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    export_semikong_to_md_and_txt(seen_hashes)

    results = []
    for repo, out_name, max_b in HF_REPOS:
        results.append(download_and_convert_hf_repo(repo, out_name, max_b, seen_hashes))

    download_semikong_github_docs()
    shutil.rmtree(BASE_DIR / "_tmp_hf", ignore_errors=True)
    shutil.rmtree(HF_RAW / "aitomatic_semikong_docs", ignore_errors=True)

    (TEXT_OUT / "_text_corpus_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    tot_mb = sum(f.stat().st_size for f in TEXT_OUT.rglob("*") if f.is_file()) / 1048576
    print(f"\n=== DONE TEXT CORPORA: total {tot_mb:.2f} MB in {TEXT_OUT} ===")


if __name__ == "__main__":
    main()
