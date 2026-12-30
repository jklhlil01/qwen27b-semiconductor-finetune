#!/usr/bin/env python3
"""
Agent J: Download open-access semiconductor Wafer Wet Cleaning (RCA/SC1/SC2/DHF/Megasonic),
Particle Contamination, AMC (Airborne Molecular Contamination), Cleanroom Filtration & UPW
PDFs via OpenAlex API (with automatic fallback to public OA APIs when OpenAlex anonymous
daily budget returns HTTP 429).
"""

from __future__ import annotations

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
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

OUT_DIR = Path(r"./data\03_domain_textbooks_papers\11_wet_clean_contamination_amc")
REPORT_PATH = OUT_DIR / "_agentJ_report.json"

OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_FILTER = "is_oa:true,has_fulltext:true"
OPENALEX_PER_PAGE = 50
OPENALEX_PAGES = (1, 2, 3)

PRIMARY_QUERIES = [
    "silicon wafer wet cleaning RCA megasonic particle removal",
    "airborne molecular contamination AMC semiconductor cleanroom wafer",
    "cleanroom airflow filtration particle contamination semiconductor fab",
    "ultrapure water UPW hydrofluoric acid silicon wafer surface cleaning",
]

# Focused domain queries for public OA repository fallback if OpenAlex is rate-limited
EUROPEPMC_QUERIES = [
    '("silicon wafer" AND ("wet cleaning" OR "RCA cleaning" OR "megasonic" OR "SC-1" OR "SC1" OR "hydrofluoric acid")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
    '("airborne molecular contamination" OR ("cleanroom" AND "molecular contamination") OR ("FOUP" AND "contamination")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
    '("cleanroom" AND ("airflow" OR "ULPA" OR "HEPA" OR "filtration") AND ("particle" OR "semiconductor" OR "wafer")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
    '("ultrapure water" AND ("semiconductor" OR "silicon wafer" OR "wafer cleaning" OR "microelectronics")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
    '("megasonic" AND ("cleaning" OR "particle removal") AND ("wafer" OR "silicon" OR "semiconductor")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
    '("hydrofluoric acid" AND "silicon wafer" AND ("surface" OR "cleaning" OR "native oxide" OR "etching")) AND OPEN_ACCESS:Y AND HAS_PDF:Y',
]

HAL_QUERIES = [
    "silicon wafer wet cleaning RCA megasonic particle",
    "airborne molecular contamination AMC cleanroom FOUP wafer",
    "cleanroom filtration airflow particle contamination semiconductor",
    "ultrapure water UPW hydrofluoric acid silicon wafer cleaning",
    "SC1 SC2 SPM wafer cleaning semiconductor contamination",
]

OSTI_QUERIES = [
    "silicon wafer wet cleaning RCA megasonic particle",
    "airborne molecular contamination cleanroom semiconductor wafer",
    "cleanroom airflow filtration particle contamination semiconductor",
    "ultrapure water hydrofluoric acid silicon wafer cleaning",
]

ARXIV_QUERIES = [
    'all:"silicon wafer" AND (all:cleaning OR all:megasonic OR all:contamination)',
    'all:cleanroom AND (all:airflow OR all:filtration OR all:particle OR all:contamination)',
    'all:"ultrapure water" AND (all:wafer OR all:semiconductor OR all:silicon)',
    'all:"hydrofluoric acid" AND all:"silicon wafer"',
]

TARGET_BYTES = 250 * 1024 * 1024  # 250 MB
MIN_PDF_BYTES = 25 * 1024         # 25 KB
MAX_PDF_BYTES = 25 * 1024 * 1024  # 25 MB cap per file for broad topic coverage
MAX_WORKERS = 8

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)


def curl_get_text(url: str, timeout: int = 25, accept: str = "application/json") -> tuple[int, str]:
    """Perform HTTP GET using curl.exe -4 -sS -L and return (http_status, body_text)."""
    cmd = [
        "curl.exe",
        "-4",
        "-sS",
        "-L",
        "--http1.1",
        "--ssl-no-revoke",
        "--max-time",
        str(timeout),
        "--connect-timeout",
        "10",
        "-A",
        USER_AGENT,
        "-H",
        f"Accept: {accept}",
        "-w",
        "\n__HTTP_STATUS__:%{http_code}",
        url,
    ]
    for attempt in range(2):
        run_cmd = list(cmd)
        if attempt == 1:
            run_cmd.insert(5, "--tlsv1.2")
        try:
            proc = subprocess.run(run_cmd, capture_output=True, timeout=timeout + 5)
        except Exception:
            continue
        if proc.returncode == 0 and proc.stdout:
            text = proc.stdout.decode("utf-8", errors="replace")
            marker = "\n__HTTP_STATUS__:"
            if marker in text:
                body, status_s = text.rsplit(marker, 1)
                try:
                    return int(status_s.strip()), body
                except ValueError:
                    return 0, body
            return 200, text
        if proc.returncode in (35, 56, 52) and attempt == 0:
            time.sleep(0.5)
            continue
        return 0, proc.stderr.decode("utf-8", errors="replace")
    return 0, "curl_failed"


def sanitize_slug(text: str, max_len: int = 75) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text or "").strip("_")
    return (slug[:max_len].rstrip("_")) or "paper"


def make_filename(source_prefix: str, doc_id: str, year: Any, title: str) -> str:
    yr = str(year) if year and str(year).isdigit() else "0000"
    clean_id = re.sub(r"[^A-Za-z0-9_-]", "", str(doc_id or "id"))[:28] or "id"
    slug = sanitize_slug(title)
    return f"{yr}_{source_prefix}_{clean_id}_{slug}.pdf"


def extract_openalex_urls(work: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add(u: str | None) -> None:
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not (u.startswith("http://") or u.startswith("https://")):
            return
        m_ax = re.match(r"^https?://arxiv\.org/abs/([^\s?#]+)", u)
        if m_ax:
            p = f"https://arxiv.org/pdf/{m_ax.group(1)}.pdf"
            if p not in seen:
                seen.add(p)
                urls.append(p)
        if u not in seen:
            seen.add(u)
            urls.append(u)

    ids = work.get("ids") or {}
    if isinstance(ids.get("pmcid"), str):
        m_pmc = re.search(r"PMC(\d+)", ids["pmcid"])
        if m_pmc:
            add(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid=PMC{m_pmc.group(1)}&blobtype=pdf")

    best_oa = work.get("best_oa_location") or {}
    primary = work.get("primary_location") or {}
    oa = work.get("open_access") or {}

    add(best_oa.get("pdf_url"))
    add(primary.get("pdf_url"))
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            add(loc.get("pdf_url"))
    add(oa.get("oa_url"))
    return urls


def fetch_openalex_candidates(
    seen_keys: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    meta: dict[str, Any] = {
        "status": "ok",
        "api_key_present": bool(api_key),
        "queries_attempted": 0,
        "candidates_found": 0,
        "rate_limit_detail": None,
    }

    for q in PRIMARY_QUERIES:
        for page in OPENALEX_PAGES:
            params: dict[str, str] = {
                "search": q,
                "filter": OPENALEX_FILTER,
                "per-page": str(OPENALEX_PER_PAGE),
                "page": str(page),
                "select": "id,doi,ids,title,display_name,publication_year,open_access,primary_location,best_oa_location,locations",
            }
            if api_key:
                params["api_key"] = api_key
            url = f"{OPENALEX_API}?{urllib.parse.urlencode(params)}"
            meta["queries_attempted"] += 1
            status, body = curl_get_text(url, timeout=20)
            if status == 429:
                meta["status"] = "rate_limited_429"
                try:
                    err_json = json.loads(body)
                    meta["rate_limit_detail"] = {
                        "reason": err_json.get("reason"),
                        "message": err_json.get("message"),
                        "retryAfter": err_json.get("retryAfter"),
                        "creditsRemaining": err_json.get("creditsRemaining"),
                    }
                except Exception:
                    meta["rate_limit_detail"] = body[:300]
                print(
                    f"[OPENALEX] HTTP 429 ({meta['rate_limit_detail']}) — stopping OpenAlex queries cleanly.",
                    flush=True,
                )
                return candidates, meta
            if status != 200:
                print(f"[OPENALEX] HTTP {status} on page={page} q={q[:40]!r}", flush=True)
                continue
            try:
                data = json.loads(body)
            except Exception:
                continue
            results = data.get("results") or []
            if not results:
                break
            for w in results:
                wid = (w.get("id") or "").rstrip("/").split("/")[-1]
                doi = (w.get("doi") or "").lower().strip()
                key = doi or wid
                if not key or key in seen_keys:
                    continue
                urls = extract_openalex_urls(w)
                if not urls:
                    continue
                seen_keys.add(key)
                if wid:
                    seen_keys.add(wid)
                title = w.get("title") or w.get("display_name") or ""
                year = w.get("publication_year")
                candidates.append(
                    {
                        "source": "openalex",
                        "doc_id": wid,
                        "doi": doi,
                        "title": title,
                        "year": year,
                        "query": q,
                        "urls": urls,
                        "filename": make_filename("OA", wid, year, title),
                    }
                )
            time.sleep(0.2)

    meta["candidates_found"] = len(candidates)
    return candidates, meta


def fetch_europepmc_candidates(seen_keys: set[str], max_pages_per_query: int = 3) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for q in EUROPEPMC_QUERIES:
        cursor = "*"
        for page in range(1, max_pages_per_query + 1):
            params = urllib.parse.urlencode(
                {
                    "query": q,
                    "format": "json",
                    "resultType": "lite",
                    "pageSize": "100",
                    "cursorMark": cursor,
                }
            )
            url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
            status, body = curl_get_text(url, timeout=25)
            if status != 200:
                print(f"[EUROPEPMC] HTTP {status} on page={page}", flush=True)
                break
            try:
                data = json.loads(body)
            except Exception:
                break
            results = (data.get("resultList") or {}).get("result") or []
            if not results:
                break
            added = 0
            for r in results:
                pmcid = (r.get("pmcid") or "").strip()
                if not pmcid.startswith("PMC"):
                    continue
                doi = (r.get("doi") or "").lower().strip()
                key = doi or pmcid
                if key in seen_keys or pmcid in seen_keys:
                    continue
                seen_keys.add(key)
                seen_keys.add(pmcid)
                title = r.get("title") or ""
                year = r.get("pubYear")
                pdf_url = f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf"
                candidates.append(
                    {
                        "source": "europepmc",
                        "doc_id": pmcid,
                        "doi": doi,
                        "title": title,
                        "year": int(year) if str(year).isdigit() else None,
                        "query": q[:80],
                        "urls": [pdf_url],
                        "filename": make_filename("EPMC", pmcid, year, title),
                    }
                )
                added += 1
            next_cursor = data.get("nextCursorMark")
            print(f"[EUROPEPMC] q={q[:55]!r} page={page} -> {added} new PDFs", flush=True)
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(0.15)
    return candidates


def fetch_hal_candidates(seen_keys: set[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for q in HAL_QUERIES:
        params = urllib.parse.urlencode(
            {
                "q": q,
                "fq": "submitType_s:file",
                "wt": "json",
                "rows": "100",
                "fl": "docid,halId_s,title_s,producedDateY_i,fileMain_s,doiId_s",
            }
        )
        url = f"https://api.archives-ouvertes.fr/search/?{params}"
        status, body = curl_get_text(url, timeout=25)
        if status != 200:
            print(f"[HAL] HTTP {status} for q={q[:40]!r}", flush=True)
            continue
        try:
            data = json.loads(body)
        except Exception:
            continue
        docs = (data.get("response") or {}).get("docs") or []
        added = 0
        for d in docs:
            file_url = d.get("fileMain_s")
            if not file_url or not isinstance(file_url, str):
                continue
            hal_id = d.get("halId_s") or str(d.get("docid") or "")
            doi = (d.get("doiId_s") or "").lower().strip()
            key = doi or hal_id
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            seen_keys.add(hal_id)
            title_val = d.get("title_s")
            title = title_val[0] if isinstance(title_val, list) and title_val else str(title_val or "")
            year = d.get("producedDateY_i")
            candidates.append(
                {
                    "source": "hal",
                    "doc_id": hal_id,
                    "doi": doi,
                    "title": title,
                    "year": year,
                    "query": q,
                    "urls": [file_url],
                    "filename": make_filename("HAL", hal_id, year, title),
                }
            )
            added += 1
        print(f"[HAL] q={q[:50]!r} -> {added} new PDFs", flush=True)
        time.sleep(0.15)
    return candidates


def fetch_osti_candidates(seen_keys: set[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for q in OSTI_QUERIES:
        params = urllib.parse.urlencode({"q": q, "has_fulltext": "true", "rows": "60"})
        url = f"https://www.osti.gov/api/v1/records?{params}"
        status, body = curl_get_text(url, timeout=25)
        if status != 200:
            print(f"[OSTI] HTTP {status} for q={q[:40]!r}", flush=True)
            continue
        try:
            records = json.loads(body)
        except Exception:
            continue
        if not isinstance(records, list):
            continue
        added = 0
        for r in records:
            osti_id = str(r.get("osti_id") or "")
            doi = (r.get("doi") or "").lower().strip()
            key = doi or osti_id
            if not key or key in seen_keys:
                continue
            urls: list[str] = []
            for link in r.get("links") or []:
                if isinstance(link, dict) and link.get("rel") == "fulltext" and link.get("href"):
                    urls.append(link["href"])
            if osti_id:
                urls.append(f"https://www.osti.gov/servlets/purl/{osti_id}")
            if not urls:
                continue
            seen_keys.add(key)
            title = r.get("title") or ""
            pub_date = str(r.get("publication_date") or "")
            m_yr = re.search(r"(19|20)\d{2}", pub_date)
            year = int(m_yr.group(0)) if m_yr else None
            candidates.append(
                {
                    "source": "osti",
                    "doc_id": osti_id,
                    "doi": doi,
                    "title": title,
                    "year": year,
                    "query": q,
                    "urls": urls,
                    "filename": make_filename("OSTI", osti_id, year, title),
                }
            )
            added += 1
        print(f"[OSTI] q={q[:50]!r} -> {added} new PDFs", flush=True)
        time.sleep(0.2)
    return candidates


def fetch_arxiv_candidates(seen_keys: set[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for q in ARXIV_QUERIES:
        params = urllib.parse.urlencode({"search_query": q, "start": "0", "max_results": "50"})
        url = f"https://export.arxiv.org/api/query?{params}"
        status, body = curl_get_text(url, timeout=25, accept="application/atom+xml,text/xml")
        if status != 200:
            print(f"[ARXIV] HTTP {status} for q={q[:40]!r}", flush=True)
            continue
        try:
            root = ET.fromstring(body)
        except Exception:
            continue
        added = 0
        for entry in root.findall("atom:entry", ns):
            id_txt = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            m = re.search(r"arxiv\.org/abs/([^\s?#]+)", id_txt)
            if not m:
                continue
            ax_id = m.group(1)
            if ax_id in seen_keys:
                continue
            seen_keys.add(ax_id)
            title = " ".join((entry.findtext("atom:title", default="", namespaces=ns) or "").split())
            pub = entry.findtext("atom:published", default="", namespaces=ns) or ""
            year = int(pub[:4]) if len(pub) >= 4 and pub[:4].isdigit() else None
            candidates.append(
                {
                    "source": "arxiv",
                    "doc_id": ax_id,
                    "doi": "",
                    "title": title,
                    "year": year,
                    "query": q,
                    "urls": [f"https://arxiv.org/pdf/{ax_id}.pdf"],
                    "filename": make_filename("ARXIV", ax_id.replace("/", "_"), year, title),
                }
            )
            added += 1
        print(f"[ARXIV] q={q[:50]!r} -> {added} new PDFs", flush=True)
        time.sleep(0.5)
    return candidates


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_pdf_file(path: Path) -> tuple[bool, int, str]:
    if not path.exists():
        return False, 0, "missing"
    size = path.stat().st_size
    if size < MIN_PDF_BYTES:
        return False, size, "too_small"
    if size > MAX_PDF_BYTES:
        return False, size, "too_large"
    try:
        with path.open("rb") as f:
            head = f.read(5)
    except OSError:
        return False, size, "read_error"
    if head != b"%PDF-":
        return False, size, "not_pdf"
    return True, size, "ok"


def curl_download(url: str, tmp_path: Path) -> tuple[bool, str]:
    """Download URL with curl.exe -4 -sS -L, retrying once with --tlsv1.2 on TLS handshake/reset errors."""
    base_cmd = [
        "curl.exe",
        "-4",
        "-sS",
        "-L",
        "--fail",
        "--http1.1",
        "--ssl-no-revoke",
        "--max-time",
        "35",
        "--connect-timeout",
        "10",
        "--max-redirs",
        "6",
        "--max-filesize",
        str(MAX_PDF_BYTES),
        "-A",
        USER_AGENT,
        "-H",
        "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.5",
        "-o",
        str(tmp_path),
        url,
    ]
    for attempt in range(2):
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        cmd = list(base_cmd)
        if attempt == 1:
            cmd.insert(6, "--tlsv1.2")
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=40,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        except Exception:
            return False, "exec_error"
        if proc.returncode == 0:
            return True, "ok"
        if proc.returncode in (35, 56, 52) and attempt == 0:
            time.sleep(0.5)
            continue
        return False, f"curl_{proc.returncode}"
    return False, "curl_failed"


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for tmp in OUT_DIR.glob("*.tmp"):
        try:
            tmp.unlink()
        except OSError:
            pass

    state_lock = threading.Lock()
    stop_event = threading.Event()

    seen_hashes: set[str] = set()
    seen_keys: set[str] = set()
    records: list[dict[str, Any]] = []
    total_bytes = 0

    # Scan pre-existing verified PDFs in OUT_DIR
    for pdf_path in sorted(OUT_DIR.glob("*.pdf")):
        ok, size, _ = verify_pdf_file(pdf_path)
        if not ok:
            # Keep pre-existing valid PDFs up to 35 MB if already verified earlier
            if pdf_path.exists() and pdf_path.stat().st_size >= MIN_PDF_BYTES:
                try:
                    with pdf_path.open("rb") as f:
                        if f.read(5) == b"%PDF-":
                            ok = True
                            size = pdf_path.stat().st_size
                except OSError:
                    pass
        if not ok:
            try:
                pdf_path.unlink()
            except OSError:
                pass
            continue
        digest = sha256_file(pdf_path)
        if digest in seen_hashes:
            try:
                pdf_path.unlink()
            except OSError:
                pass
            continue
        seen_hashes.add(digest)
        total_bytes += size
        m_wid = re.match(r"^\d{4}_(?:OA_|EPMC_|HAL_|OSTI_|ARXIV_)?([A-Za-z0-9-]+)_", pdf_path.name)
        doc_id = m_wid.group(1) if m_wid else ""
        if doc_id:
            seen_keys.add(doc_id)
        records.append(
            {
                "filename": pdf_path.name,
                "sha256": digest,
                "bytes": size,
                "source": "openalex_preexisting" if doc_id.startswith("W") else "preexisting",
                "doc_id": doc_id,
                "doi": "",
                "title": pdf_path.stem,
                "year": int(pdf_path.name[:4]) if pdf_path.name[:4].isdigit() else None,
                "query": "preexisting",
                "url": "",
            }
        )

    if records:
        print(
            f"[INIT] Found {len(records)} existing verified PDFs "
            f"({total_bytes / (1024 * 1024):.2f} MB)",
            flush=True,
        )

    failure_reasons: Counter[str] = Counter()
    source_counts: Counter[str] = Counter(r["source"] for r in records)
    source_bytes: Counter[str] = Counter()
    for r in records:
        source_bytes[r["source"]] += r["bytes"]
    stats = {
        "duplicates_skipped": 0,
        "failed_downloads": 0,
        "invalid_or_small_skipped": 0,
        "too_large_skipped": 0,
    }

    def download_candidate(cand: dict[str, Any], idx: int) -> None:
        nonlocal total_bytes
        if stop_event.is_set():
            return

        tmp_path = OUT_DIR / f".dl_{os.getpid()}_{threading.get_ident()}_{idx}.tmp"
        succeeded = False
        last_reason = "failed"

        for url in cand["urls"][:3]:
            if stop_event.is_set():
                break
            dl_ok, dl_reason = curl_download(url, tmp_path)
            if not dl_ok:
                last_reason = dl_reason
                continue

            ok, size, reason = verify_pdf_file(tmp_path)
            if not ok:
                last_reason = reason
                continue

            digest = sha256_file(tmp_path)
            with state_lock:
                if total_bytes >= TARGET_BYTES:
                    stop_event.set()
                    break
                if digest in seen_hashes:
                    stats["duplicates_skipped"] += 1
                    succeeded = True
                    break

                dest_name = cand["filename"]
                dest_path = OUT_DIR / dest_name
                if dest_path.exists():
                    dest_name = f"{dest_path.stem}_{digest[:8]}.pdf"
                    dest_path = OUT_DIR / dest_name

                try:
                    tmp_path.replace(dest_path)
                except OSError:
                    last_reason = "rename_error"
                    continue

                seen_hashes.add(digest)
                total_bytes += size
                src = cand["source"]
                source_counts[src] += 1
                source_bytes[src] += size
                records.append(
                    {
                        "filename": dest_name,
                        "sha256": digest,
                        "bytes": size,
                        "source": src,
                        "doc_id": cand["doc_id"],
                        "doi": cand["doi"],
                        "title": cand["title"],
                        "year": cand["year"],
                        "query": cand["query"],
                        "url": url,
                    }
                )
                n_files = len(records)
                mb = total_bytes / (1024 * 1024)
                if n_files % 15 == 0 or total_bytes >= TARGET_BYTES:
                    print(
                        f"[PROGRESS] {n_files} PDFs | {mb:.2f} MB / {TARGET_BYTES / (1024 * 1024):.0f} MB",
                        flush=True,
                    )
                if total_bytes >= TARGET_BYTES:
                    stop_event.set()
                succeeded = True
                break

        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

        if not succeeded and not stop_event.is_set():
            with state_lock:
                failure_reasons[last_reason] += 1
                if last_reason in ("too_small", "not_pdf"):
                    stats["invalid_or_small_skipped"] += 1
                elif last_reason == "too_large":
                    stats["too_large_skipped"] += 1
                else:
                    stats["failed_downloads"] += 1

    def download_batch(label: str, cands: list[dict[str, Any]]) -> None:
        if not cands or total_bytes >= TARGET_BYTES:
            return
        print(f"[DOWNLOAD] {label}: {len(cands)} candidates (max_workers={MAX_WORKERS})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(download_candidate, c, i) for i, c in enumerate(cands)]
            for f in concurrent.futures.as_completed(futures):
                try:
                    f.result()
                except Exception as exc:
                    print(f"[WARN] Worker error: {exc}", flush=True)
        print(
            f"[BATCH DONE] {label}: {len(records)} PDFs | "
            f"{total_bytes / (1024 * 1024):.2f} MB | top_fails={dict(failure_reasons.most_common(5))}",
            flush=True,
        )

    # 1. Primary: OpenAlex API (exact required 4 queries, pages 1-3, per-page=50)
    oa_cands, oa_meta = fetch_openalex_candidates(seen_keys)
    download_batch("OpenAlex (primary)", oa_cands)

    # 2. Fallback 1: EuropePMC open-access full-text PDFs (PMC peer-reviewed papers)
    if total_bytes < TARGET_BYTES:
        epmc_cands = fetch_europepmc_candidates(seen_keys, max_pages_per_query=2)
        download_batch("EuropePMC (OA fallback)", epmc_cands)

    # 3. Fallback 2: HAL open archive (CNRS/CEA-LETI/IMEC papers & theses)
    if total_bytes < TARGET_BYTES:
        hal_cands = fetch_hal_candidates(seen_keys)
        download_batch("HAL (OA fallback)", hal_cands)

    # 4. Fallback 3: OSTI.gov DOE technical reports & papers
    if total_bytes < TARGET_BYTES:
        osti_cands = fetch_osti_candidates(seen_keys)
        download_batch("OSTI (OA fallback)", osti_cands)

    # 5. Fallback 4: arXiv preprints
    if total_bytes < TARGET_BYTES:
        ax_cands = fetch_arxiv_candidates(seen_keys)
        download_batch("arXiv (OA fallback)", ax_cands)

    # Cleanup any stray tmp files
    for tmp in OUT_DIR.glob("*.tmp"):
        try:
            tmp.unlink()
        except OSError:
            pass

    elapsed = round(time.time() - t0, 2)
    report = {
        "agent": "agentJ_wet_clean_amc",
        "topic": "Wafer Wet Cleaning (RCA/SC1/SC2/DHF/Megasonic), Particle Contamination, AMC, Cleanroom Filtration & UPW",
        "output_dir": str(OUT_DIR),
        "target_mb": round(TARGET_BYTES / (1024 * 1024), 2),
        "file_count": len(records),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "elapsed_seconds": elapsed,
        "openalex_meta": oa_meta,
        "primary_queries": PRIMARY_QUERIES,
        "per_source_files": dict(source_counts),
        "per_source_mb": {k: round(v / (1024 * 1024), 2) for k, v in source_bytes.items()},
        "duplicates_skipped": stats["duplicates_skipped"],
        "invalid_or_small_skipped": stats["invalid_or_small_skipped"],
        "too_large_skipped": stats["too_large_skipped"],
        "failed_downloads": stats["failed_downloads"],
        "failure_reasons": dict(failure_reasons),
        "files": records,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"[DONE] Verified unique PDFs: {report['file_count']} | "
        f"Total: {report['total_mb']:.2f} MB | Elapsed: {elapsed:.1f}s | "
        f"Report: {REPORT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
