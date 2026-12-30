import hashlib
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    try:
        if path.stat().st_size < 10240:
            return False
        with open(path, "rb") as f:
            return b"%PDF-" in f.read(1024)
    except Exception:
        return False


def main():
    # 1. Remove temporary/empty scratch dirs & partial files
    for tmp_name in ("_tmp_patents", "_tmp_hf"):
        p = BASE_DIR / tmp_name
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            print(f"[CLEAN] Removed temp dir: {p}")

    # Remove empty 0-byte or tiny junk dirs like empty code5312 shard
    for part in list(BASE_DIR.rglob("*.part")):
        part.unlink(missing_ok=True)
        print(f"[CLEAN] Removed partial file: {part}")

    # Remove any leftover raw .parquet files so we never double-count raw vs exported
    for pq in list(BASE_DIR.rglob("*.parquet")):
        pq.unlink(missing_ok=True)
        print(f"[CLEAN] Removed temp parquet: {pq}")

    # Remove tiny/empty report or junk files in etch_ai_automation if < 500 bytes
    etch_dir = BASE_DIR / "04_semiconductor_text_corpus" / "etch_ai_automation"
    if etch_dir.exists():
        tot = sum(f.stat().st_size for f in etch_dir.rglob("*") if f.is_file())
        if tot < 2048:
            shutil.rmtree(etch_dir, ignore_errors=True)
            print(f"[CLEAN] Removed near-empty dir: {etch_dir}")

    # Remove empty directories
    for d in sorted([x for x in BASE_DIR.rglob("*") if x.is_dir()], key=lambda x: len(str(x)), reverse=True):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except Exception:
            pass

    # 2. Global SHA-256 deduplication & PDF header verification
    seen_sha = {}
    dup_files = []
    corrupt_pdfs = []
    manifest_entries = []

    all_files = sorted([f for f in BASE_DIR.rglob("*") if f.is_file()])
    for f in all_files:
        # Skip internal report JSONs and manifest itself from RAG doc audit
        if f.name.startswith("_") or f.name in ("manifest.json", "README_DATA_CATALOG.md", ".gitattributes"):
            continue
        sz = f.stat().st_size
        if sz == 0:
            f.unlink(missing_ok=True)
            continue
        if f.suffix.lower() == ".pdf" and not is_valid_pdf(f):
            corrupt_pdfs.append(str(f))
            f.unlink(missing_ok=True)
            continue
        h = sha256_file(f)
        if h in seen_sha:
            dup_files.append((str(f), seen_sha[h]))
            f.unlink(missing_ok=True)
            continue
        seen_sha[h] = str(f)
        rel = f.relative_to(BASE_DIR).as_posix()
        top_cat = rel.split("/")[0]
        sub_cat = rel.split("/")[1] if len(rel.split("/")) > 2 else ""
        manifest_entries.append({
            "rel_path": rel,
            "top_category": top_cat,
            "sub_category": sub_cat,
            "ext": f.suffix.lower(),
            "size_bytes": sz,
            "sha256": h,
        })

    # 3. Aggregate stats
    by_ext = defaultdict(lambda: {"count": 0, "bytes": 0})
    by_top = defaultdict(lambda: {"count": 0, "bytes": 0, "exts": defaultdict(int)})
    by_sub = defaultdict(lambda: {"count": 0, "bytes": 0})

    for e in manifest_entries:
        ext = e["ext"] or "(no_ext)"
        by_ext[ext]["count"] += 1
        by_ext[ext]["bytes"] += e["size_bytes"]
        by_top[e["top_category"]]["count"] += 1
        by_top[e["top_category"]]["bytes"] += e["size_bytes"]
        by_top[e["top_category"]]["exts"][ext] += 1
        key = f"{e['top_category']}/{e['sub_category']}" if e["sub_category"] else e["top_category"]
        by_sub[key]["count"] += 1
        by_sub[key]["bytes"] += e["size_bytes"]

    total_bytes = sum(e["size_bytes"] for e in manifest_entries)
    rag_core_bytes = sum(e["size_bytes"] for e in manifest_entries if e["ext"] in (".pdf", ".txt", ".md"))
    rag_core_count = sum(1 for e in manifest_entries if e["ext"] in (".pdf", ".txt", ".md"))

    summary = {
        "total_unique_files": len(manifest_entries),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 2),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "rag_core_pdf_txt_md_files": rag_core_count,
        "rag_core_pdf_txt_md_mb": round(rag_core_bytes / 1048576, 2),
        "rag_core_pdf_txt_md_gb": round(rag_core_bytes / (1024 ** 3), 3),
        "duplicates_removed": len(dup_files),
        "corrupt_pdfs_removed": len(corrupt_pdfs),
        "by_extension": {k: {"count": v["count"], "mb": round(v["bytes"] / 1048576, 2)} for k, v in sorted(by_ext.items(), key=lambda x: -x[1]["bytes"])},
        "by_top_category": {k: {"count": v["count"], "mb": round(v["bytes"] / 1048576, 2), "exts": dict(v["exts"])} for k, v in sorted(by_top.items())},
        "by_sub_category": {k: {"count": v["count"], "mb": round(v["bytes"] / 1048576, 2)} for k, v in sorted(by_sub.items())},
    }

    (BASE_DIR / "manifest.json").write_text(
        json.dumps({"summary": summary, "files": manifest_entries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n================ GLOBAL AUDIT & DEDUP REPORT ================")
    print(f"Total unique files       : {summary['total_unique_files']}")
    print(f"Total unique size        : {summary['total_mb']:.2f} MB ({summary['total_gb']:.3f} GB)")
    print(f"Core PDF+TXT+MD files    : {summary['rag_core_pdf_txt_md_files']} ({summary['rag_core_pdf_txt_md_mb']:.2f} MB / {summary['rag_core_pdf_txt_md_gb']:.3f} GB)")
    print(f"Exact duplicates removed : {summary['duplicates_removed']}")
    print(f"Corrupt PDFs removed     : {summary['corrupt_pdfs_removed']}")
    print("\n--- By Extension ---")
    for k, v in summary["by_extension"].items():
        print(f"  {k:<8} : {v['count']:>5} files | {v['mb']:>8.2f} MB")
    print("\n--- By Category ---")
    for k, v in summary["by_top_category"].items():
        print(f"  {k:<32} : {v['count']:>5} files | {v['mb']:>8.2f} MB | {v['exts']}")
    print("\n--- By Sub-Category ---")
    for k, v in summary["by_sub_category"].items():
        print(f"  {k:<62} : {v['count']:>4} files | {v['mb']:>7.2f} MB")


if __name__ == "__main__":
    main()
