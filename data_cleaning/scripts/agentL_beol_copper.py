#!/usr/bin/env python3
"""
Agent L: Download open-access semiconductor BEOL Interconnects, Copper Electroplating (ECD),
Barrier/Seed (TaN/TiN/Co/Ru), Low-k Dielectrics & Dual Damascene PDFs via OpenAlex API
(with automatic Zenodo, OSTI.gov, and arXiv OA fallbacks if OpenAlex returns HTTP 429).
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

OUTPUT_DIR = Path(r"./data\03_domain_textbooks_papers\13_beol_copper_lowk_electroplating")
REPORT_PATH = OUTPUT_DIR / "_agentL_report.json"

OPENALEX_API = "https://api.openalex.org/works"
ZENODO_API = "https://zenodo.org/api/records"
OSTI_API = "https://www.osti.gov/api/v1/records"
ARXIV_API = "https://export.arxiv.org/api/query"

MAILTO = "semi-beol-corpus@research.org"
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

PRIMARY_QUERIES = [
    "copper electroplating damascene interconnect semiconductor wafer",
    "low-k dielectric porous SiCOH BEOL semiconductor interconnect",
    "diffusion barrier TaN TiN cobalt ruthenium copper interconnect semiconductor",
    "BEOL via voiding stress migration copper dual damascene CMOS",
]

ZENODO_FALLBACK_QUERIES = [
    '"diffusion barrier" copper interconnect (TaN OR TiN OR cobalt OR ruthenium)',
    '"low-k" dielectric porous SiCOH interconnect OR BEOL',
    '("stress migration" OR electromigration OR "via voiding") copper interconnect damascene',
    'copper electroplating OR electrodeposition damascene interconnect',
    'BEOL copper dual damascene metallization CMOS',
    'copper interconnect barrier liner ruthenium cobalt semiconductor',
]

OSTI_FALLBACK_QUERIES = [
    "diffusion barrier TaN TiN cobalt ruthenium copper interconnect",
    "BEOL via voiding stress migration copper damascene",
    "low-k dielectric porous SiCOH BEOL interconnect",
    "copper electroplating damascene interconnect semiconductor",
    "copper interconnect electromigration voiding damascene",
    "porous organosilicate low-k dielectric plasma damage interconnect",
]

ARXIV_FALLBACK_QUERIES = [
    "all:copper AND all:interconnect AND all:damascene",
    "all:low-k AND all:dielectric AND all:interconnect",
    "all:copper AND all:interconnect AND (all:ruthenium OR all:cobalt OR all:TaN OR all:barrier)",
    "all:electromigration AND all:copper AND all:interconnect",
]

PER_PAGE = 50
PRIMARY_PAGES = [1, 2, 3]

TARGET_MB = 250
TARGET_BYTES = TARGET_MB * 1024 * 1024
MIN_PDF_BYTES = 25 * 1024  # 25 KB
MAX_PDF_BYTES = 50 * 1024 * 1024  # 50 MB cap per single PDF
MAX_WORKERS = 8

POSITIVE_KEYWORDS = (
    "interconnect",
    "damascene",
    "beol",
    "back-end-of-line",
    "back end of line",
    "low-k",
    "low k",
    "ultralow-k",
    "ultra-low-k",
    "sicoh",
    "organosilicate",
    "electroplat",
    "electrodepos",
    "electromigration",
    "stress migration",
    "stress-induced void",
    "via void",
    "diffusion barrier",
    "barrier layer",
    "metallization",
    "through-silicon via",
    "tsv",
    "cmos",
    "vlsi",
    "ulsi",
    "wafer",
    "superfilling",
    "superconformal",
    "copper line",
    "cu line",
    "cu via",
    "cu interconnect",
    "copper metallization",
)

NEGATIVE_KEYWORDS = (
    "lithium-ion",
    "lithium ion",
    "battery",
    "batteries",
    "supercapacitor",
    "cancer",
    "tumor",
    "clinical",
    "patient",
    "soil",
    "wastewater",
    "algae",
    "photosynthesis",
    "taxonomy",
    "beetle",
    "insect",
    "fish",
    "forest",
    "catalyst for co2",
    "her/oer",
    "water splitting",
    "fuel cell",
)


def is_beol_relevant(title: str, desc: str = "") -> bool:
    blob = f"{title} {desc}".lower()
    if any(neg in blob for neg in NEGATIVE_KEYWORDS):
        return False
    return any(pos in blob for pos in POSITIVE_KEYWORDS)


def sanitize_filename(text: str, max_len: int = 72) -> str:
    text = re.sub(r"\s+", " ", (text or "untitled")).strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", text)
    text = re.sub(r"[^A-Za-z0-9._\- ]", "", text)
    text = re.sub(r"\s+", "_", text).strip("._ ")
    if not text:
        text = "paper"
    return text[:max_len].rstrip("._ ")


def short_openalex_id(oa_id: str) -> str:
    if not oa_id:
        return "W0"
    return oa_id.rstrip("/").split("/")[-1]


def fetch_openalex_page(
    query: str, page: int, per_page: int = PER_PAGE
) -> tuple[list[dict[str, Any]], bool]:
    params_dict: dict[str, str] = {
        "search": query,
        "filter": "is_oa:true,has_fulltext:true",
        "per-page": str(per_page),
        "page": str(page),
        "mailto": MAILTO,
    }
    api_key = os.environ.get("OPENALEX_API_KEY")
    if api_key:
        params_dict["api_key"] = api_key

    url = f"{OPENALEX_API}?{urllib.parse.urlencode(params_dict)}"
    for attempt in range(2):
        cmd = [
            "curl.exe",
            "-sS",
            "-L",
            "--ssl-no-revoke",
            "-w",
            "\n__HTTP_CODE__:%{http_code}",
            "--connect-timeout",
            "15",
            "--max-time",
            "30",
            "-A",
            f"OpenAlexBEOLCollector/1.0 (mailto:{MAILTO})",
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0 and proc.stdout:
            raw = proc.stdout.decode("utf-8", errors="replace")
            body, sep, code_part = raw.rpartition("\n__HTTP_CODE__:")
            http_code = int(code_part.strip()) if sep and code_part.strip().isdigit() else 0
            if http_code == 429:
                print(f"[OpenAlex] HTTP 429 rate limit reached on query='{query[:45]}...' page={page}", flush=True)
                return [], True
            if http_code == 200:
                try:
                    data = json.loads(body)
                    return data.get("results", []) or [], False
                except json.JSONDecodeError:
                    pass
        time.sleep(1.0 + attempt)
    return [], False


def extract_openalex_urls(work: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add(u: str | None) -> None:
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not u.startswith(("http://", "https://")):
            return
        if u not in seen:
            seen.add(u)
            urls.append(u)

    def derive_pdf_urls(landing: str | None) -> list[str]:
        derived: list[str] = []
        if not landing or not isinstance(landing, str):
            return derived
        m = re.search(r"arxiv\.org/abs/([^\s?#]+)", landing)
        if m:
            derived.append(f"https://arxiv.org/pdf/{m.group(1)}.pdf")
        if "mdpi.com/" in landing and not landing.rstrip("/").endswith("/pdf"):
            derived.append(landing.rstrip("/") + "/pdf")
        return derived

    best_oa = work.get("best_oa_location") or {}
    add(best_oa.get("pdf_url"))

    primary = work.get("primary_location") or {}
    add(primary.get("pdf_url"))

    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            add(loc.get("pdf_url"))

    for loc in [best_oa, primary] + list(work.get("locations") or []):
        if isinstance(loc, dict):
            for u in derive_pdf_urls(loc.get("landing_page_url")):
                add(u)

    oa_info = work.get("open_access") or {}
    oa_url = oa_info.get("oa_url")
    for u in derive_pdf_urls(oa_url):
        add(u)
    if oa_url:
        add(oa_url)

    return urls


def fetch_zenodo_page(query: str, page: int, size: int = 50) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "type": "publication",
            "access_right": "open",
            "file_type": "pdf",
            "size": str(size),
            "page": str(page),
        }
    )
    url = f"{ZENODO_API}?{params}"
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--ssl-no-revoke",
        "--fail",
        "--connect-timeout",
        "15",
        "--max-time",
        "35",
        "-H",
        "Accept: application/json",
        "-A",
        USER_AGENT,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode == 0 and proc.stdout:
        try:
            data = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            return (data.get("hits") or {}).get("hits") or []
        except json.JSONDecodeError:
            pass
    return []


def collect_zenodo_candidates(
    queries: list[str],
    pages: list[int],
    seen_ids: set[str],
    query_stats: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    per_query_lists: list[list[dict[str, Any]]] = []
    for q in queries:
        q_items: list[dict[str, Any]] = []
        key = f"[Zenodo] {q}"
        stats = query_stats.setdefault(key, {"works_returned": 0, "unique_with_urls": 0, "downloaded": 0, "bytes": 0})
        for p in pages:
            hits = fetch_zenodo_page(q, p, size=50)
            stats["works_returned"] += len(hits)
            print(f"[Zenodo] query='{q[:55]}' page={p} -> {len(hits)} hits", flush=True)
            if not hits:
                break
            for hit in hits:
                rid = str(hit.get("id") or "").strip()
                if not rid:
                    continue
                uid = f"Zenodo:{rid}"
                if uid in seen_ids:
                    continue
                meta = hit.get("metadata") or {}
                title = meta.get("title") or hit.get("title") or "untitled"
                desc = meta.get("description") or ""
                if not is_beol_relevant(title, desc):
                    continue
                urls: list[str] = []
                for fobj in hit.get("files") or []:
                    if not isinstance(fobj, dict):
                        continue
                    fname = str(fobj.get("key") or "")
                    fsize = int(fobj.get("size") or 0)
                    link = (fobj.get("links") or {}).get("self")
                    if fname.lower().endswith(".pdf") and link and MIN_PDF_BYTES <= fsize <= MAX_PDF_BYTES:
                        urls.append(link)
                if not urls:
                    continue
                seen_ids.add(uid)
                stats["unique_with_urls"] += 1
                pub_date = str(meta.get("publication_date") or "")
                year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else 0
                q_items.append(
                    {
                        "id": uid,
                        "short_id": f"Z{rid}",
                        "title": title,
                        "year": year,
                        "doi": meta.get("doi") or hit.get("doi"),
                        "query": key,
                        "source": "zenodo",
                        "urls": urls[:2],
                    }
                )
            time.sleep(0.6)
        per_query_lists.append(q_items)

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst):
                interleaved.append(lst[i])
    return interleaved


def fetch_osti_page(query: str, page: int, rows: int = 50) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode({"q": query, "rows": str(rows), "page": str(page)})
    url = f"{OSTI_API}?{params}"
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--ssl-no-revoke",
        "--fail",
        "--connect-timeout",
        "15",
        "--max-time",
        "35",
        "-H",
        "Accept: application/json",
        "-A",
        USER_AGENT,
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode == 0 and proc.stdout:
        try:
            data = json.loads(proc.stdout.decode("utf-8", errors="replace"))
            if isinstance(data, list):
                return data
        except json.JSONDecodeError:
            pass
    return []


def collect_osti_candidates(
    queries: list[str],
    pages: list[int],
    seen_ids: set[str],
    query_stats: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    per_query_lists: list[list[dict[str, Any]]] = []
    for q in queries:
        q_items: list[dict[str, Any]] = []
        key = f"[OSTI] {q}"
        stats = query_stats.setdefault(key, {"works_returned": 0, "unique_with_urls": 0, "downloaded": 0, "bytes": 0})
        for p in pages:
            records = fetch_osti_page(q, p, rows=50)
            stats["works_returned"] += len(records)
            print(f"[OSTI] query='{q[:50]}' page={p} -> {len(records)} records", flush=True)
            if not records:
                break
            for rec in records:
                oid = str(rec.get("osti_id") or "").strip()
                if not oid:
                    continue
                uid = f"OSTI:{oid}"
                if uid in seen_ids:
                    continue
                title = rec.get("title") or "untitled"
                desc = rec.get("description") or ""
                if not is_beol_relevant(title, desc):
                    continue
                urls: list[str] = []
                for link in rec.get("links") or []:
                    if isinstance(link, dict) and link.get("rel") == "fulltext" and link.get("href"):
                        urls.append(link["href"])
                if not urls:
                    continue
                seen_ids.add(uid)
                stats["unique_with_urls"] += 1
                pub_date = str(rec.get("publication_date") or "")
                year = int(pub_date[:4]) if len(pub_date) >= 4 and pub_date[:4].isdigit() else 0
                q_items.append(
                    {
                        "id": uid,
                        "short_id": f"OSTI{oid}",
                        "title": title,
                        "year": year,
                        "doi": rec.get("doi"),
                        "query": key,
                        "source": "osti",
                        "urls": urls,
                    }
                )
            time.sleep(0.25)
        per_query_lists.append(q_items)

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst):
                interleaved.append(lst[i])
    return interleaved


def collect_arxiv_candidates(
    queries: list[str],
    max_results: int,
    seen_ids: set[str],
    query_stats: dict[str, dict[str, int]],
) -> list[dict[str, Any]]:
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    per_query_lists: list[list[dict[str, Any]]] = []
    for q in queries:
        q_items: list[dict[str, Any]] = []
        key = f"[arXiv] {q}"
        stats = query_stats.setdefault(key, {"works_returned": 0, "unique_with_urls": 0, "downloaded": 0, "bytes": 0})
        params = urllib.parse.urlencode({"search_query": q, "start": "0", "max_results": str(max_results)})
        url = f"{ARXIV_API}?{params}"
        cmd = [
            "curl.exe",
            "-sS",
            "-L",
            "--ssl-no-revoke",
            "--fail",
            "--connect-timeout",
            "15",
            "--max-time",
            "40",
            "-A",
            USER_AGENT,
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode == 0 and proc.stdout:
            try:
                root = ET.fromstring(proc.stdout)
                entries = root.findall("atom:entry", ns)
                stats["works_returned"] += len(entries)
                print(f"[arXiv] query='{q[:55]}' -> {len(entries)} entries", flush=True)
                for entry in entries:
                    aid_raw = (entry.findtext("atom:id", "", ns) or "").strip()
                    m = re.search(r"arxiv\.org/abs/([^\s?#]+)", aid_raw)
                    if not m:
                        continue
                    aid = m.group(1)
                    uid = f"arXiv:{aid}"
                    if uid in seen_ids:
                        continue
                    title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "untitled")).strip()
                    summary = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
                    if not is_beol_relevant(title, summary):
                        continue
                    seen_ids.add(uid)
                    stats["unique_with_urls"] += 1
                    published = (entry.findtext("atom:published", "", ns) or "").strip()
                    year = int(published[:4]) if len(published) >= 4 and published[:4].isdigit() else 0
                    safe_aid = aid.replace("/", "_")
                    q_items.append(
                        {
                            "id": uid,
                            "short_id": f"arXiv_{safe_aid}",
                            "title": title,
                            "year": year,
                            "doi": None,
                            "query": key,
                            "source": "arxiv",
                            "urls": [f"https://arxiv.org/pdf/{aid}.pdf"],
                        }
                    )
            except ET.ParseError:
                pass
        per_query_lists.append(q_items)
        time.sleep(3.2)

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst):
                interleaved.append(lst[i])
    return interleaved


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> tuple[bool, int]:
    try:
        size = path.stat().st_size
        if size < MIN_PDF_BYTES:
            return False, size
        with path.open("rb") as f:
            header = f.read(5)
        return header == b"%PDF-", size
    except OSError:
        return False, 0


def download_url_to_temp(url: str, tmp_dir: Path) -> Path | None:
    fd, tmp_name = tempfile.mkstemp(suffix=".pdf.part", dir=str(tmp_dir))
    os.close(fd)
    tmp_path = Path(tmp_name)
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--ssl-no-revoke",
        "--fail",
        "--max-redirs",
        "8",
        "--connect-timeout",
        "12",
        "--max-time",
        "45",
        "--max-filesize",
        str(MAX_PDF_BYTES),
        "-A",
        USER_AGENT,
        "-H",
        "Accept: application/pdf,*/*;q=0.8",
        "-o",
        str(tmp_path),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=55)
        if proc.returncode == 0:
            ok, _ = is_valid_pdf(tmp_path)
            if ok:
                return tmp_path
    except (subprocess.TimeoutExpired, OSError):
        pass
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError:
        pass
    return None


def collect_openalex_candidates(
    queries: list[str],
    pages: list[int],
    seen_ids: set[str],
    query_stats: dict[str, dict[str, int]],
) -> tuple[list[dict[str, Any]], bool]:
    per_query_lists: list[list[dict[str, Any]]] = []
    rate_limited = False
    for q in queries:
        if rate_limited:
            break
        q_items: list[dict[str, Any]] = []
        stats = query_stats.setdefault(q, {"works_returned": 0, "unique_with_urls": 0, "downloaded": 0, "bytes": 0})
        for p in pages:
            works, hit_429 = fetch_openalex_page(q, p, PER_PAGE)
            if hit_429:
                rate_limited = True
                break
            stats["works_returned"] += len(works)
            print(f"[OpenAlex] query='{q[:45]}...' page={p} -> {len(works)} works", flush=True)
            for w in works:
                wid = w.get("id") or ""
                if not wid or wid in seen_ids:
                    continue
                urls = extract_openalex_urls(w)
                if not urls:
                    continue
                seen_ids.add(wid)
                stats["unique_with_urls"] += 1
                q_items.append(
                    {
                        "id": wid,
                        "short_id": short_openalex_id(wid),
                        "title": w.get("title") or w.get("display_name") or "untitled",
                        "year": w.get("publication_year") or 0,
                        "doi": w.get("doi"),
                        "query": q,
                        "source": "openalex",
                        "urls": urls,
                    }
                )
            time.sleep(0.15)
        per_query_lists.append(q_items)

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst):
                interleaved.append(lst[i])
    return interleaved, rate_limited


def main() -> int:
    start_time = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = OUTPUT_DIR / ".tmp_downloads"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    stop_event = threading.Event()

    prev_meta_by_name: dict[str, dict[str, Any]] = {}
    prev_query_stats: dict[str, dict[str, int]] = {}
    if REPORT_PATH.exists():
        try:
            prev = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            for fobj in prev.get("files") or []:
                if isinstance(fobj, dict) and fobj.get("filename"):
                    prev_meta_by_name[fobj["filename"]] = fobj
            if isinstance(prev.get("query_stats"), dict):
                prev_query_stats = prev["query_stats"]
        except Exception:
            pass

    seen_hashes: set[str] = set()
    seen_work_ids: set[str] = set()
    existing_files: list[dict[str, Any]] = []
    total_bytes = 0

    for existing in sorted(OUTPUT_DIR.glob("*.pdf")):
        ok, size = is_valid_pdf(existing)
        if ok:
            digest = sha256_file(existing)
            if digest not in seen_hashes:
                seen_hashes.add(digest)
                total_bytes += size
                meta = dict(prev_meta_by_name.get(existing.name, {}))
                meta.update(
                    {
                        "filename": existing.name,
                        "sha256": digest,
                        "size_bytes": size,
                        "source": meta.get("source", "openalex"),
                    }
                )
                if meta.get("openalex_id"):
                    seen_work_ids.add(meta["openalex_id"])
                if meta.get("id"):
                    seen_work_ids.add(meta["id"])
                existing_files.append(meta)

    print(
        f"[Init] Indexed {len(existing_files)} existing verified PDFs "
        f"({total_bytes / (1024 * 1024):.2f} MB / {TARGET_MB} MB)",
        flush=True,
    )
    if total_bytes >= TARGET_BYTES:
        stop_event.set()

    downloaded_files: list[dict[str, Any]] = []
    query_stats: dict[str, dict[str, int]] = dict(prev_query_stats)
    counters = {
        "attempted": 0,
        "downloaded": 0,
        "skipped_duplicate": 0,
        "failed": 0,
        "stopped_early": 0,
    }
    openalex_rate_limited = False

    def process_candidate(cand: dict[str, Any]) -> None:
        nonlocal total_bytes
        if stop_event.is_set():
            with lock:
                counters["stopped_early"] += 1
            return

        with lock:
            counters["attempted"] += 1

        chosen_tmp: Path | None = None
        chosen_url: str | None = None
        for url in cand["urls"]:
            if stop_event.is_set():
                break
            tmp_path = download_url_to_temp(url, tmp_dir)
            if tmp_path is not None:
                chosen_tmp = tmp_path
                chosen_url = url
                break

        if chosen_tmp is None:
            with lock:
                counters["failed"] += 1
            return

        digest = sha256_file(chosen_tmp)
        size = chosen_tmp.stat().st_size

        with lock:
            if stop_event.is_set():
                chosen_tmp.unlink(missing_ok=True)
                counters["stopped_early"] += 1
                return
            if digest in seen_hashes:
                chosen_tmp.unlink(missing_ok=True)
                counters["skipped_duplicate"] += 1
                return

            year_str = str(cand["year"]) if cand["year"] else "0000"
            safe_title = sanitize_filename(cand["title"], max_len=72)
            base_name = f"{year_str}_{cand['short_id']}_{safe_title}.pdf"
            dest_path = OUTPUT_DIR / base_name
            if dest_path.exists():
                dest_path = OUTPUT_DIR / f"{year_str}_{cand['short_id']}_{digest[:8]}.pdf"

            shutil.move(str(chosen_tmp), str(dest_path))
            seen_hashes.add(digest)
            total_bytes += size
            counters["downloaded"] += 1
            qs = query_stats.setdefault(
                cand["query"], {"works_returned": 0, "unique_with_urls": 0, "downloaded": 0, "bytes": 0}
            )
            qs["downloaded"] += 1
            qs["bytes"] += size

            entry: dict[str, Any] = {
                "filename": dest_path.name,
                "sha256": digest,
                "size_bytes": size,
                "id": cand["id"],
                "source": cand.get("source", "openalex"),
                "doi": cand["doi"],
                "year": cand["year"],
                "title": cand["title"],
                "query": cand["query"],
                "url": chosen_url,
            }
            if cand.get("source") == "openalex":
                entry["openalex_id"] = cand["id"]
            downloaded_files.append(entry)

            mb_now = total_bytes / (1024 * 1024)
            print(
                f"[OK #{len(existing_files) + counters['downloaded']}] "
                f"{size / (1024 * 1024):.2f} MB | Total: {mb_now:.2f} / {TARGET_MB} MB | {dest_path.name}",
                flush=True,
            )
            if total_bytes >= TARGET_BYTES:
                stop_event.set()

    def run_batch(candidates: list[dict[str, Any]], label: str) -> None:
        if stop_event.is_set() or not candidates:
            return
        print(f"[Batch: {label}] Downloading from {len(candidates)} candidate works...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            futures = [executor.submit(process_candidate, c) for c in candidates]
            for fut in concurrent.futures.as_completed(futures):
                try:
                    fut.result()
                except Exception as exc:
                    print(f"[WARN] Worker error: {exc}", flush=True)

    # Phase 1: Required OpenAlex 4 queries, pages 1-3, per-page=50
    if not stop_event.is_set():
        oa_candidates, openalex_rate_limited = collect_openalex_candidates(
            PRIMARY_QUERIES, PRIMARY_PAGES, seen_work_ids, query_stats
        )
        run_batch(oa_candidates, "OpenAlex primary queries pages 1-3")

    # Phase 2: Zenodo OA publications fallback
    if not stop_event.is_set():
        print(
            f"[Info] At {total_bytes / (1024 * 1024):.2f} MB < {TARGET_MB} MB "
            f"(OpenAlex 429={openalex_rate_limited}). Querying Zenodo OA publications...",
            flush=True,
        )
        zenodo_candidates = collect_zenodo_candidates(ZENODO_FALLBACK_QUERIES, [1, 2], seen_work_ids, query_stats)
        run_batch(zenodo_candidates, "Zenodo BEOL OA publications")

    # Phase 3: arXiv OA fallback
    if not stop_event.is_set():
        print(
            f"[Info] At {total_bytes / (1024 * 1024):.2f} MB < {TARGET_MB} MB. Querying arXiv OA repository...",
            flush=True,
        )
        arxiv_candidates = collect_arxiv_candidates(ARXIV_FALLBACK_QUERIES, 40, seen_work_ids, query_stats)
        run_batch(arxiv_candidates, "arXiv BEOL fallback queries")

    # Phase 4: OSTI.gov OA fallback (with --ssl-no-revoke)
    if not stop_event.is_set():
        print(
            f"[Info] At {total_bytes / (1024 * 1024):.2f} MB < {TARGET_MB} MB. Querying OSTI.gov OA repository...",
            flush=True,
        )
        osti_candidates = collect_osti_candidates(OSTI_FALLBACK_QUERIES, [1, 2], seen_work_ids, query_stats)
        run_batch(osti_candidates, "OSTI.gov BEOL fallback queries")

    shutil.rmtree(tmp_dir, ignore_errors=True)

    elapsed = round(time.time() - start_time, 2)
    all_files = existing_files + downloaded_files
    source_breakdown: dict[str, dict[str, Any]] = {}
    for fobj in all_files:
        src = fobj.get("source", "unknown")
        sb = source_breakdown.setdefault(src, {"files": 0, "bytes": 0, "mb": 0.0})
        sb["files"] += 1
        sb["bytes"] += int(fobj.get("size_bytes", 0))
    for sb in source_breakdown.values():
        sb["mb"] = round(sb["bytes"] / (1024 * 1024), 2)

    report = {
        "agent": "agentL_beol_copper",
        "topic": "BEOL Interconnects, Copper Electroplating (ECD), Barrier/Seed (TaN/TiN/Co/Ru), Low-k Dielectrics & Dual Damascene",
        "output_dir": str(OUTPUT_DIR),
        "target_mb": TARGET_MB,
        "per_page": PER_PAGE,
        "primary_queries": PRIMARY_QUERIES,
        "primary_pages": PRIMARY_PAGES,
        "openalex_rate_limited_429": openalex_rate_limited,
        "total_files": len(all_files),
        "newly_downloaded_files": len(downloaded_files),
        "preexisting_files": len(existing_files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "source_breakdown": source_breakdown,
        "elapsed_seconds": elapsed,
        "counters": counters,
        "query_stats": query_stats,
        "files": all_files,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[DONE] Files: {report['total_files']} | Total: {report['total_mb']} MB | "
        f"Sources: {source_breakdown} | Elapsed: {elapsed}s | Report: {REPORT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
