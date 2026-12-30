#!/usr/bin/env python3
"""
Agent M: Download open-access semiconductor WAT, CP, Probe Card, Burn-In,
2.5D/3D TSV Packaging, Wafer Bonding & Dicing PDFs via OpenAlex API.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

OUT_DIR = Path(r"./data\03_domain_textbooks_papers\14_packaging_wat_cp_test")
REPORT_PATH = OUT_DIR / "_agentM_report.json"

OPENALEX_API = "https://api.openalex.org/works"
QUERIES = [
    "wafer acceptance test parametric test circuit probe semiconductor yield",
    "through silicon via TSV 3D IC hybrid wafer bonding semiconductor",
    "wafer dicing laser grooving plasma dicing silicon die strength",
    "probe card wafer probing burn-in test semiconductor manufacturing",
]

PRIMARY_PAGES = [1, 2, 3]
FALLBACK_PAGES = [4, 5, 6, 7, 8]
PER_PAGE = 50
MAX_WORKERS = 8
MIN_PDF_BYTES = 25 * 1024          # 25 KB
TARGET_BYTES = 250 * 1024 * 1024   # ~250 MB

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


def sanitize_filename(text: str, max_len: int = 72) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text or "paper")
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    if not cleaned:
        cleaned = "paper"
    return cleaned[:max_len]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> tuple[bool, int, str]:
    try:
        size = path.stat().st_size
    except OSError:
        return False, 0, "stat_failed"
    if size < MIN_PDF_BYTES:
        return False, size, "too_small"
    try:
        with path.open("rb") as f:
            head = f.read(5)
    except OSError:
        return False, size, "read_failed"
    if head != b"%PDF-":
        return False, size, "not_pdf_header"
    return True, size, "ok"


def fetch_openalex_page(query: str, page: int, per_page: int = PER_PAGE) -> tuple[dict[str, Any], bool]:
    params = urllib.parse.urlencode({
        "search": query,
        "filter": "is_oa:true,has_fulltext:true",
        "per-page": str(per_page),
        "page": str(page),
        "mailto": "research-corpus@example.org",
    })
    url = f"{OPENALEX_API}?{params}"
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--http1.1",
        "--connect-timeout", "20",
        "--max-time", "45",
        "-A", "SemiResearchCorpusBot/1.0 (mailto:research-corpus@example.org)",
        url,
    ]
    last_err = ""
    for attempt in range(5):
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=55)
            if res.returncode == 0 and res.stdout.strip():
                data = json.loads(res.stdout)
                if isinstance(data, dict) and "results" in data:
                    return data, True
                last_err = f"unexpected_json: {res.stdout[:200]}"
            else:
                last_err = f"rc={res.returncode} stderr={res.stderr[:200]}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5 * (attempt + 1))
    print(f"[WARN] OpenAlex fetch failed for query={query!r} page={page}: {last_err}", flush=True)
    return {"results": []}, False


def normalize_candidate_url(url: str) -> list[str]:
    if not url or not isinstance(url, str):
        return []
    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return []
    out = [url]
    # Convert arXiv abstract URL to PDF URL if needed
    m = re.match(r"^https?://arxiv\.org/abs/([^\s?#]+)", url)
    if m:
        out.insert(0, f"https://arxiv.org/pdf/{m.group(1)}.pdf")
    # MDPI article page -> /pdf
    if "mdpi.com/" in url and not url.rstrip("/").endswith("/pdf") and "/pdf?" not in url:
        out.append(url.rstrip("/") + "/pdf")
    return out


def extract_pdf_urls(work: dict[str, Any]) -> list[str]:
    raw_urls: list[str] = []

    best_oa = work.get("best_oa_location") or {}
    if isinstance(best_oa, dict):
        if best_oa.get("pdf_url"):
            raw_urls.append(best_oa["pdf_url"])

    primary = work.get("primary_location") or {}
    if isinstance(primary, dict):
        if primary.get("pdf_url"):
            raw_urls.append(primary["pdf_url"])

    for loc in work.get("locations") or []:
        if isinstance(loc, dict) and loc.get("pdf_url"):
            raw_urls.append(loc["pdf_url"])

    oa_info = work.get("open_access") or {}
    if isinstance(oa_info, dict) and oa_info.get("oa_url"):
        raw_urls.append(oa_info["oa_url"])

    if isinstance(best_oa, dict) and best_oa.get("landing_page_url"):
        raw_urls.append(best_oa["landing_page_url"])

    seen: set[str] = set()
    candidates: list[str] = []
    for u in raw_urls:
        for norm in normalize_candidate_url(u):
            if norm not in seen:
                seen.add(norm)
                candidates.append(norm)

    # Prefer URLs that explicitly look like PDFs first
    def priority(u: str) -> int:
        ul = u.lower()
        if ul.endswith(".pdf") or "/pdf" in ul or "pdf=" in ul or "download" in ul:
            return 0
        return 1

    candidates.sort(key=priority)
    return candidates


def build_candidates_for_pages(
    pages: list[int],
    seen_work_ids: set[str],
    query_stats: dict[str, dict[str, int]],
    active_queries: list[str] | None = None,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    queries_to_run = active_queries if active_queries is not None else QUERIES
    for query in queries_to_run:
        qstat = query_stats.setdefault(query, {"pages_fetched": 0, "works_returned": 0, "unique_works_with_urls": 0})
        for page in pages:
            data, ok = fetch_openalex_page(query, page, PER_PAGE)
            results = data.get("results") or []
            qstat["pages_fetched"] += 1
            qstat["works_returned"] += len(results)
            if ok and not results:
                break
            if not ok:
                continue
            for work in results:
                wid = work.get("id") or ""
                if not wid or wid in seen_work_ids:
                    continue
                urls = extract_pdf_urls(work)
                if not urls:
                    continue
                seen_work_ids.add(wid)
                qstat["unique_works_with_urls"] += 1
                short_id = wid.rstrip("/").split("/")[-1]
                candidates.append({
                    "openalex_id": wid,
                    "short_id": short_id,
                    "title": work.get("title") or work.get("display_name") or short_id,
                    "publication_year": work.get("publication_year"),
                    "doi": work.get("doi"),
                    "query": query,
                    "page": page,
                    "urls": urls,
                })
            time.sleep(0.2)
    return candidates


def download_url_curl(url: str, dest: Path) -> tuple[bool, str]:
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--fail",
        "--max-redirs", "10",
        "--connect-timeout", "15",
        "--max-time", "75",
        "-A", USER_AGENT,
        "-H", "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.5",
        "-o", str(dest),
        url,
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=85)
        if res.returncode != 0:
            return False, f"curl_rc_{res.returncode}"
        return True, "ok"
    except subprocess.TimeoutExpired:
        return False, "timeout"
    except Exception as exc:
        return False, f"exc:{exc}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download open-access WAT/CP/Packaging PDFs via OpenAlex.")
    parser.add_argument("--only-query-index", type=int, default=None, help="Run only one query by 0-based index.")
    parser.add_argument("--target-mb", type=float, default=TARGET_BYTES / (1024 * 1024), help="Target total MB.")
    args = parser.parse_args()

    target_bytes = int(args.target_mb * 1024 * 1024)
    if args.only_query_index is not None:
        active_queries = [QUERIES[args.only_query_index]]
    else:
        active_queries = list(QUERIES)

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clean up any stale temporary files
    for tmp in OUT_DIR.glob("_tmp_*.pdf"):
        try:
            tmp.unlink()
        except OSError:
            pass

    prev_report: dict[str, Any] = {}
    prev_records_by_hash: dict[str, dict[str, Any]] = {}
    if REPORT_PATH.exists():
        try:
            prev_report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            for rec in prev_report.get("downloaded_records") or []:
                if isinstance(rec, dict) and rec.get("sha256"):
                    prev_records_by_hash[rec["sha256"]] = rec
        except Exception:
            prev_report = {}

    lock = threading.Lock()
    stop_event = threading.Event()
    seen_hashes: set[str] = set()
    existing_records: list[dict[str, Any]] = []
    downloaded_records: list[dict[str, Any]] = []
    total_bytes = 0
    stats = {
        "attempted_works": 0,
        "downloaded_new": 0,
        "skipped_duplicate_hash": 0,
        "failed_works": 0,
        "discarded_after_target": 0,
        "existing_valid_pdfs": 0,
    }

    seen_work_ids: set[str] = set()

    # Index any existing valid PDFs in OUT_DIR so we don't duplicate
    for existing in sorted(OUT_DIR.glob("*.pdf")):
        if existing.name.startswith("_tmp_"):
            continue
        ok, size, _ = is_valid_pdf(existing)
        if ok:
            h = sha256_file(existing)
            if h not in seen_hashes:
                seen_hashes.add(h)
                total_bytes += size
                stats["existing_valid_pdfs"] += 1
                if h in prev_records_by_hash:
                    rec = prev_records_by_hash[h]
                    downloaded_records.append(rec)
                    if rec.get("openalex_id"):
                        seen_work_ids.add(rec["openalex_id"])
                else:
                    existing_records.append({
                        "filename": existing.name,
                        "bytes": size,
                        "sha256": h,
                        "source": "preexisting",
                    })
        else:
            try:
                existing.unlink()
            except OSError:
                pass

    if total_bytes >= target_bytes:
        stop_event.set()

    query_stats: dict[str, dict[str, int]] = dict(prev_report.get("query_stats") or {})
    if args.only_query_index is not None:
        query_stats[active_queries[0]] = {"pages_fetched": 0, "works_returned": 0, "unique_works_with_urls": 0}
    t_start = time.time()

    def process_candidate(cand: dict[str, Any]) -> None:
        nonlocal total_bytes
        if stop_event.is_set():
            return

        with lock:
            if stop_event.is_set():
                return
            stats["attempted_works"] += 1

        tid = threading.get_ident()
        tmp_path = OUT_DIR / f"_tmp_{cand['short_id']}_{tid}.pdf"
        last_reason = "no_urls"

        for url in cand["urls"][:4]:
            if stop_event.is_set():
                break
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass

            ok_dl, dl_reason = download_url_curl(url, tmp_path)
            if not ok_dl:
                last_reason = dl_reason
                continue

            valid, size, val_reason = is_valid_pdf(tmp_path)
            if not valid:
                last_reason = val_reason
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
                continue

            file_hash = sha256_file(tmp_path)
            slug = sanitize_filename(cand["title"], max_len=64)
            year = cand.get("publication_year") or "nd"
            final_name = f"{cand['short_id']}_{year}_{slug}.pdf"
            final_path = OUT_DIR / final_name

            with lock:
                if stop_event.is_set() and total_bytes >= target_bytes:
                    stats["discarded_after_target"] += 1
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    return

                if file_hash in seen_hashes:
                    stats["skipped_duplicate_hash"] += 1
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    return

                if final_path.exists():
                    final_name = f"{cand['short_id']}_{year}_{file_hash[:8]}_{slug[:48]}.pdf"
                    final_path = OUT_DIR / final_name

                try:
                    os.replace(tmp_path, final_path)
                except OSError as exc:
                    last_reason = f"rename_err:{exc}"
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    continue

                seen_hashes.add(file_hash)
                total_bytes += size
                stats["downloaded_new"] += 1
                downloaded_records.append({
                    "filename": final_name,
                    "bytes": size,
                    "sha256": file_hash,
                    "openalex_id": cand["openalex_id"],
                    "title": cand["title"],
                    "publication_year": cand["publication_year"],
                    "doi": cand["doi"],
                    "query": cand["query"],
                    "page": cand["page"],
                    "url": url,
                })
                if stats["downloaded_new"] % 5 == 0 or total_bytes >= target_bytes:
                    mb = total_bytes / (1024 * 1024)
                    print(
                        f"[PROGRESS] files={len(seen_hashes)} total_mb={mb:.2f} MB "
                        f"(attempted={stats['attempted_works']} failed={stats['failed_works']} dup={stats['skipped_duplicate_hash']})",
                        flush=True,
                    )
                if total_bytes >= target_bytes:
                    stop_event.set()
                return

        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        with lock:
            stats["failed_works"] += 1

    # Phase 1: Query pages 1-3 across active queries
    print(f"[INFO] Querying OpenAlex (pages 1-3, per-page=50) across {len(active_queries)} query(ies)...", flush=True)
    candidates_p1 = build_candidates_for_pages(PRIMARY_PAGES, seen_work_ids, query_stats, active_queries)
    print(f"[INFO] Collected {len(candidates_p1)} unique candidate works from pages 1-3.", flush=True)

    # Interleave candidates across queries for balanced topical coverage
    by_query: dict[str, list[dict[str, Any]]] = {q: [] for q in active_queries}
    for c in candidates_p1:
        by_query[c["query"]].append(c)
    interleaved_p1: list[dict[str, Any]] = []
    max_len = max((len(v) for v in by_query.values()), default=0)
    for i in range(max_len):
        for q in active_queries:
            if i < len(by_query[q]):
                interleaved_p1.append(by_query[q][i])

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(process_candidate, c) for c in interleaved_p1]
        concurrent.futures.wait(futures)

    # Phase 2 (only if target MB not yet reached): fetch pages 4-8
    if total_bytes < target_bytes:
        print(
            f"[INFO] After pages 1-3: {total_bytes / (1024 * 1024):.2f} MB < {args.target_mb:.2f} MB. "
            f"Querying additional pages {FALLBACK_PAGES}...",
            flush=True,
        )
        for p in FALLBACK_PAGES:
            if total_bytes >= target_bytes:
                break
            more = build_candidates_for_pages([p], seen_work_ids, query_stats, active_queries)
            if not more:
                continue
            print(f"[INFO] Page {p}: collected {len(more)} additional candidate works.", flush=True)
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futures = [ex.submit(process_candidate, c) for c in more]
                concurrent.futures.wait(futures)

    # Final cleanup of any stray tmp files
    for tmp in OUT_DIR.glob("_tmp_*.pdf"):
        try:
            tmp.unlink()
        except OSError:
            pass

    # Final ground-truth verification of directory
    verified_files = []
    verified_hashes = set()
    verified_bytes = 0
    for pdf in sorted(OUT_DIR.glob("*.pdf")):
        ok, size, _ = is_valid_pdf(pdf)
        if not ok:
            try:
                pdf.unlink()
            except OSError:
                pass
            continue
        h = sha256_file(pdf)
        if h in verified_hashes:
            try:
                pdf.unlink()
            except OSError:
                pass
            continue
        verified_hashes.add(h)
        verified_bytes += size
        verified_files.append({"filename": pdf.name, "bytes": size, "sha256": h})

    elapsed = round(time.time() - t_start, 2)
    report = {
        "agent": "agentM_wat_cp_packaging",
        "output_dir": str(OUT_DIR),
        "target_mb": round(target_bytes / (1024 * 1024), 2),
        "verified_pdf_count": len(verified_files),
        "verified_total_bytes": verified_bytes,
        "verified_total_mb": round(verified_bytes / (1024 * 1024), 2),
        "elapsed_seconds": elapsed,
        "queries": QUERIES,
        "query_stats": query_stats,
        "download_stats": stats,
        "downloaded_records": downloaded_records,
        "existing_records": existing_records,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] Verified PDFs: {len(verified_files)} | Total: {report['verified_total_mb']:.2f} MB "
        f"| Elapsed: {elapsed}s | Report: {REPORT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
