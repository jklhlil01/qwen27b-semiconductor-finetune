#!/usr/bin/env python3
r"""
Agent Q: Download open-access Semiconductor Manufacturing Books, Dissertations,
Technical Handbooks & Recent 2024-2026 Preprints (PDF) into:
    ./data\07_open_textbooks_and_manuals\

Primary API: OpenAlex (https://api.openalex.org/works) targeting:
  - Long-form books, book-chapters, monographs, and PhD dissertations
    (filter=is_oa:true,has_fulltext:true,type:dissertation|book|monograph)
  - Recent 2024-2026 semiconductor manufacturing/process/equipment preprints
    (filter=is_oa:true,has_fulltext:true,type:preprint,publication_year:2024-2026)

Automatic Fallback / Supplement (if OpenAlex free IP budget returns 429 or yields < 350 MB):
  - MIT DSpace PhD & SM Dissertations (dspace.mit.edu)
  - arXiv 2024-2026 Preprints (export.arxiv.org)
  - US DOE OSTI Technical Reports, Handbooks & Dissertations (www.osti.gov)
  - Internet Archive Open Textbooks & Handbooks (archive.org, non-lending open PDFs)

Verification & Deduplication:
  - Concurrent downloads via ThreadPoolExecutor(max_workers=8) + curl.exe -sS -L (75s timeout)
  - Verified PDF header (%PDF-), >= 50 KB (and <= 60 MB per file for diversity)
  - Global SHA-256 deduplication against ALL existing PDFs in ./data\
  - Target: ~350 MB of verified unique PDFs in 07_open_textbooks_and_manuals\
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

DATA_ROOT = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
OUT_DIR = DATA_ROOT / "07_open_textbooks_and_manuals"
REPORT_PATH = OUT_DIR / "_agentQ_report.json"

OPENALEX_API = "https://api.openalex.org/works"
MIT_DSPACE_API = "https://dspace.mit.edu/server/api/discover/search/objects"
ARXIV_API = "https://export.arxiv.org/api/query"
OSTI_API = "https://www.osti.gov/api/v1/records"
IA_SEARCH_API = "https://archive.org/advancedsearch.php"

QUERIES = [
    "semiconductor manufacturing wafer fabrication cleanroom process",
    "plasma etching chemical vapor deposition lithography semiconductor",
    "semiconductor yield fault detection metrology wafer defect",
    "CMOS transistor fabrication reliability interconnect packaging",
]

# Focused arXiv queries mapped 1:1 to the 4 domain themes (2024-2026 preprints)
ARXIV_QUERIES = [
    (QUERIES[0], '(all:"semiconductor manufacturing" OR all:"wafer fabrication" OR all:"cleanroom" OR all:"wafer fab")'),
    (QUERIES[1], '(all:"plasma etching" OR all:"chemical vapor deposition" OR all:"atomic layer deposition" OR all:"photolithography" OR all:"EUV lithography") AND (all:wafer OR all:semiconductor OR all:silicon)'),
    (QUERIES[2], '(all:"wafer defect" OR all:"wafer map" OR all:"semiconductor yield" OR all:"virtual metrology" OR all:"fault detection") AND (all:semiconductor OR all:wafer)'),
    (QUERIES[3], '(all:"CMOS" OR all:"FinFET" OR all:"GAAFET" OR all:"transistor fabrication") AND (all:interconnect OR all:packaging OR all:reliability OR all:wafer OR all:fabrication)'),
]

# Focused MIT DSpace thesis queries mapped to the 4 themes
MIT_QUERIES = [
    (QUERIES[0], "semiconductor manufacturing wafer fabrication"),
    (QUERIES[1], "plasma etching chemical vapor deposition lithography wafer"),
    (QUERIES[2], "semiconductor yield metrology wafer defect process control"),
    (QUERIES[3], "CMOS transistor fabrication interconnect packaging reliability"),
    (QUERIES[0], "cleanroom microfabrication silicon wafer process"),
    (QUERIES[1], "photolithography reactive ion etching thin film deposition"),
    (QUERIES[2], "wafer inspection fault detection run-to-run control semiconductor"),
    (QUERIES[3], "MOSFET gate oxide chemical mechanical polishing copper interconnect"),
]

# Focused OSTI handbook / technical report / dissertation queries
OSTI_QUERIES = [
    (QUERIES[0], "semiconductor wafer fabrication cleanroom manufacturing"),
    (QUERIES[1], "plasma etching chemical vapor deposition lithography silicon wafer"),
    (QUERIES[2], "semiconductor yield defect metrology wafer inspection"),
    (QUERIES[3], "CMOS transistor fabrication reliability interconnect packaging"),
]

# Focused Internet Archive open books/handbooks queries
IA_QUERIES = [
    (QUERIES[0], '("semiconductor manufacturing" OR "wafer fabrication" OR "VLSI fabrication")'),
    (QUERIES[1], '("photolithography" OR "plasma etching" OR "chemical vapor deposition") AND (semiconductor OR wafer)'),
    (QUERIES[2], '("semiconductor metrology" OR "wafer inspection" OR "semiconductor yield")'),
    (QUERIES[3], '("CMOS" OR "semiconductor devices" OR "integrated circuit fabrication") AND (handbook OR textbook OR process)'),
]

MAX_WORKERS = 8
CURL_TIMEOUT = 75
MIN_PDF_BYTES = 50 * 1024             # 50 KB minimum
MAX_SINGLE_PDF_BYTES = 60 * 1024 * 1024  # 60 MB cap per single file for corpus diversity
TARGET_BYTES = 350 * 1024 * 1024      # ~350 MB target

# Domain relevance check keywords (title or description must match at least one)
RELEVANCE_TERMS = {
    "semiconductor", "wafer", "lithography", "photolithography", "euv", "etch", "etching",
    "plasma", "cvd", "pecvd", "lpcvd", "ald", "pvd", "sputter", "deposition", "cleanroom",
    "cmos", "mosfet", "finfet", "gaafet", "transistor", "vlsi", "ic fabrication", "microfabrication",
    "nanofabrication", "metrology", "yield", "defect", "fault detection", "interconnect",
    "damascene", "cmp", "planarization", "packaging", "tsv", "bonding", "dicing", "anneal",
    "implantation", "doping", "oxidation", "epitaxy", "silicon", "sic", "gan", "photomask",
    "reticle", "photoresist", "fab", "foundry", "reliability", "tddb", "electromigration",
    "dielectric", "thin film", "integrated circuit", "microelectronics", "wafer-level",
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/125.0.0.0 Safari/537.36"
)

TRANSIENT_CURL_RCS = {7, 28, 35, 52, 55, 56}


def sanitize_filename(text: str, max_len: int = 64) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text or "doc")
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return (cleaned or "doc")[:max_len]


def is_relevant_text(title: str, extra: str = "") -> bool:
    blob = f"{title} {extra}".lower()
    for term in RELEVANCE_TERMS:
        if term in blob:
            return True
    return False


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
    if size > MAX_SINGLE_PDF_BYTES:
        return False, size, "too_large"
    try:
        with path.open("rb") as f:
            head = f.read(16)
    except OSError:
        return False, size, "read_failed"
    if not head.startswith(b"%PDF-"):
        return False, size, "not_pdf_header"
    return True, size, "ok"


def http_get_with_retry(
    url: str,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: int = 25,
    retries: int = 5,
) -> requests.Response | None:
    hdrs = {"User-Agent": "SemiResearchCorpusBot/1.0 (mailto:research-corpus@example.org)"}
    if headers:
        hdrs.update(headers)
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=hdrs, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                # Do not endlessly retry OpenAlex daily budget 429
                if r.status_code == 429 and "Insufficient budget" in r.text:
                    return r
                time.sleep(min(8.0, 1.5 * (attempt + 1) + random.uniform(0.2, 0.8)))
                continue
            return r
        except Exception:
            time.sleep(min(8.0, 1.2 * (attempt + 1) + random.uniform(0.2, 0.9)))
    return None


def index_all_existing_pdfs() -> tuple[set[str], set[str], list[dict[str, Any]], int]:
    """Read-only SHA-256 index of ALL existing PDFs under DATA_ROOT.
    Never modifies or deletes any file outside OUT_DIR.
    """
    global_hashes: set[str] = set()
    out_hashes: set[str] = set()
    existing_out_records: list[dict[str, Any]] = []
    out_bytes = 0
    total_scanned = 0
    out_dir_resolved = OUT_DIR.resolve()

    print(f"[INFO] Scanning existing PDFs across {DATA_ROOT} for global SHA-256 dedup...", flush=True)
    for pdf_path in DATA_ROOT.rglob("*.pdf"):
        try:
            if not pdf_path.is_file():
                continue
            if pdf_path.name.startswith("_tmp_"):
                continue
            total_scanned += 1
            h = sha256_file(pdf_path)
            global_hashes.add(h)

            if pdf_path.resolve().parent == out_dir_resolved:
                ok, size, _ = is_valid_pdf(pdf_path)
                if ok and h not in out_hashes:
                    out_hashes.add(h)
                    out_bytes += size
                    existing_out_records.append({
                        "filename": pdf_path.name,
                        "bytes": size,
                        "sha256": h,
                        "source": "preexisting",
                    })
                elif not ok:
                    try:
                        pdf_path.unlink()
                    except OSError:
                        pass
        except OSError:
            continue

    print(
        f"[INFO] Global dedup index ready: scanned={total_scanned} unique_hashes={len(global_hashes)} "
        f"| preexisting_in_OUT_DIR={len(existing_out_records)} ({out_bytes / (1024 * 1024):.2f} MB)",
        flush=True,
    )
    return global_hashes, out_hashes, existing_out_records, out_bytes


# ---------------------------------------------------------------------------
# Source 1: OpenAlex API (Primary requested source)
# ---------------------------------------------------------------------------
def extract_openalex_pdf_urls(work: dict[str, Any]) -> list[str]:
    raw: list[str] = []
    for key in ("best_oa_location", "primary_location"):
        loc = work.get(key) or {}
        if isinstance(loc, dict) and loc.get("pdf_url"):
            raw.append(loc["pdf_url"])
    for loc in work.get("locations") or []:
        if isinstance(loc, dict) and loc.get("pdf_url"):
            raw.append(loc["pdf_url"])
    oa_url = (work.get("open_access") or {}).get("oa_url") or ""
    if oa_url:
        raw.append(oa_url)

    out: list[str] = []
    seen: set[str] = set()
    for u in raw:
        if not isinstance(u, str):
            continue
        u = u.strip()
        if not u.startswith(("http://", "https://")):
            continue
        m = re.match(r"^https?://arxiv\.org/abs/([^\s?#]+)", u)
        if m:
            for alt in (f"https://export.arxiv.org/pdf/{m.group(1)}.pdf", f"https://arxiv.org/pdf/{m.group(1)}.pdf"):
                if alt not in seen:
                    seen.add(alt)
                    out.append(alt)
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def fetch_openalex_candidates(stats: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()

    filter_sets = [
        ("openalex_book_thesis", "is_oa:true,has_fulltext:true,type:dissertation|book|monograph", [1, 2, 3]),
        ("openalex_book_chapter", "is_oa:true,has_fulltext:true,type:book-chapter", [1, 2]),
        ("openalex_preprint_24_26", "is_oa:true,has_fulltext:true,type:preprint,publication_year:2024-2026", [1, 2, 3]),
    ]

    print("[INFO] Phase 1: Querying OpenAlex API for books, dissertations, book-chapters & 2024-2026 preprints...", flush=True)
    for doc_type, flt, pages in filter_sets:
        for query in QUERIES:
            for page in pages:
                params: dict[str, Any] = {
                    "search": query,
                    "filter": flt,
                    "per-page": "50",
                    "page": str(page),
                    "mailto": "research-corpus@example.org",
                }
                if api_key:
                    params["api_key"] = api_key
                r = http_get_with_retry(OPENALEX_API, params=params, timeout=25, retries=3)
                if r is None:
                    stats["openalex_status"] = "connection_failed"
                    print("[WARN] OpenAlex connection failed; switching to fallback sources.", flush=True)
                    return candidates
                if r.status_code == 429 and "Insufficient budget" in r.text:
                    stats["openalex_status"] = "rate_limited_429_no_api_key_budget"
                    stats["openalex_message"] = r.text[:300]
                    print(f"[WARN] OpenAlex returned 429 (shared free IP daily budget exhausted): {r.text[:180]}", flush=True)
                    return candidates
                if r.status_code != 200:
                    # Handle case where OpenAlex rejects `monograph` enum value -> retry with dissertation|book
                    if "monograph" in flt and r.status_code == 400:
                        params["filter"] = flt.replace("|monograph", "")
                        r = http_get_with_retry(OPENALEX_API, params=params, timeout=25, retries=2)
                        if r is None or r.status_code != 200:
                            break
                    else:
                        break
                try:
                    data = r.json()
                except Exception:
                    break
                results = data.get("results") or []
                if not results:
                    break
                stats["openalex_status"] = "ok"
                for w in results:
                    wid = w.get("id") or ""
                    if not wid or wid in seen_ids:
                        continue
                    urls = extract_openalex_pdf_urls(w)
                    if not urls:
                        continue
                    title = w.get("title") or w.get("display_name") or wid
                    if not is_relevant_text(title):
                        continue
                    seen_ids.add(wid)
                    short_id = wid.rstrip("/").split("/")[-1]
                    candidates.append({
                        "source": "openalex",
                        "doc_type": doc_type,
                        "id": short_id,
                        "title": title,
                        "year": w.get("publication_year") or "nd",
                        "query": query,
                        "urls": urls,
                        "prefix": f"OA_{doc_type}_{short_id}",
                    })
                time.sleep(0.2)
    print(f"[INFO] OpenAlex collected {len(candidates)} candidate works.", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Source 2: MIT DSpace PhD & SM Dissertations (dspace.mit.edu)
# ---------------------------------------------------------------------------
def fetch_mit_dspace_candidates(max_per_query: int = 30) -> list[dict[str, Any]]:
    print("[INFO] Querying MIT DSpace for Semiconductor Manufacturing / Process PhD & SM Dissertations...", flush=True)
    candidates: list[dict[str, Any]] = []
    seen_uuids: set[str] = set()
    raw_items: list[tuple[str, dict[str, Any]]] = []

    for orig_query, mit_q in MIT_QUERIES:
        collected_q = 0
        for page in range(0, 3):
            if collected_q >= max_per_query:
                break
            params = {
                "query": mit_q,
                "dsoType": "item",
                "size": "25",
                "page": str(page),
            }
            r = http_get_with_retry(MIT_DSPACE_API, params=params, timeout=25, retries=4)
            if r is None or r.status_code != 200:
                break
            try:
                data = r.json()
                objs = data["_embedded"]["searchResult"]["_embedded"]["objects"]
            except Exception:
                break
            if not objs:
                break
            for obj in objs:
                item = (obj.get("_embedded") or {}).get("indexableObject") or {}
                uuid = item.get("uuid") or ""
                if not uuid or uuid in seen_uuids:
                    continue
                title = item.get("name") or ""
                md = item.get("metadata") or {}
                dc_types = [v.get("value", "") for v in md.get("dc.type", [])]
                abstracts = [v.get("value", "") for v in md.get("dc.description.abstract", [])]
                dates = [v.get("value", "") for v in md.get("dc.date.issued", [])]
                year_m = re.search(r"(19|20)\d{2}", dates[0]) if dates else None
                year = int(year_m.group(0)) if year_m else "nd"

                # Prefer Thesis / Dissertation / Technical Report / Book
                type_blob = " ".join(dc_types).lower()
                is_longform = any(k in type_blob for k in ("thesis", "dissertation", "book", "report", "monograph"))
                if not is_longform and dc_types:
                    continue
                if not is_relevant_text(title, " ".join(abstracts)[:500]):
                    continue

                bundles_href = ((item.get("_links") or {}).get("bundles") or {}).get("href")
                if not bundles_href:
                    continue
                seen_uuids.add(uuid)
                collected_q += 1
                raw_items.append((orig_query, {
                    "uuid": uuid,
                    "title": title,
                    "year": year,
                    "dc_type": dc_types[0] if dc_types else "Thesis",
                    "bundles_href": bundles_href,
                }))
            time.sleep(0.15)

    print(f"[INFO] MIT DSpace found {len(raw_items)} relevant thesis/report items; resolving PDF bitstream URLs...", flush=True)

    def resolve_mit_item(pair: tuple[str, dict[str, Any]]) -> dict[str, Any] | None:
        orig_query, meta = pair
        br = http_get_with_retry(meta["bundles_href"], timeout=20, retries=3)
        if br is None or br.status_code != 200:
            return None
        try:
            bundles = br.json().get("_embedded", {}).get("bundles", [])
        except Exception:
            return None
        for b in bundles:
            if b.get("name") != "ORIGINAL":
                continue
            bs_href = ((b.get("_links") or {}).get("bitstreams") or {}).get("href")
            if not bs_href:
                continue
            bsr = http_get_with_retry(bs_href, timeout=20, retries=3)
            if bsr is None or bsr.status_code != 200:
                continue
            try:
                bitstreams = bsr.json().get("_embedded", {}).get("bitstreams", [])
            except Exception:
                continue
            best_pdf = None
            for f in bitstreams:
                fname = (f.get("name") or "").lower()
                sz = f.get("sizeBytes") or 0
                if not fname.endswith(".pdf"):
                    continue
                if sz < MIN_PDF_BYTES or sz > MAX_SINGLE_PDF_BYTES:
                    continue
                href = ((f.get("_links") or {}).get("content") or {}).get("href")
                if not href:
                    continue
                if best_pdf is None or sz > best_pdf[0]:
                    best_pdf = (sz, href, f.get("name"))
            if best_pdf:
                return {
                    "source": "mit_dspace",
                    "doc_type": "dissertation_thesis",
                    "id": meta["uuid"][:12],
                    "title": meta["title"],
                    "year": meta["year"],
                    "query": orig_query,
                    "expected_bytes": best_pdf[0],
                    "urls": [best_pdf[1]],
                    "prefix": f"MIT_Thesis_{meta['year']}_{meta['uuid'][:8]}",
                }
        return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for res in ex.map(resolve_mit_item, raw_items):
            if res is not None:
                candidates.append(res)

    # Sort larger dissertations first (richer long-form textbooks/theses), interleaved across queries
    candidates.sort(key=lambda c: c.get("expected_bytes", 0), reverse=True)
    print(f"[INFO] MIT DSpace resolved {len(candidates)} direct PDF dissertations/theses.", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Source 3: arXiv 2024-2026 Semiconductor Manufacturing Preprints
# ---------------------------------------------------------------------------
def fetch_arxiv_2024_2026_candidates(max_per_query: int = 80) -> list[dict[str, Any]]:
    print("[INFO] Querying arXiv API for recent 2024-2026 semiconductor manufacturing/process preprints...", flush=True)
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for orig_query, aq in ARXIV_QUERIES:
        params = {
            "search_query": aq,
            "start": "0",
            "max_results": str(max_per_query),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        r = http_get_with_retry(ARXIV_API, params=params, timeout=30, retries=5)
        if r is None or r.status_code != 200:
            print(f"[WARN] arXiv query failed for: {orig_query[:45]}", flush=True)
            continue
        try:
            root = ET.fromstring(r.text)
        except Exception:
            continue
        for entry in root.findall("atom:entry", ns):
            id_el = entry.find("atom:id", ns)
            title_el = entry.find("atom:title", ns)
            pub_el = entry.find("atom:published", ns)
            sum_el = entry.find("atom:summary", ns)
            if id_el is None or title_el is None or pub_el is None:
                continue
            pub_str = (pub_el.text or "").strip()
            year_m = re.match(r"(\d{4})", pub_str)
            if not year_m:
                continue
            year = int(year_m.group(1))
            if year not in (2024, 2025, 2026):
                continue
            raw_id = (id_el.text or "").strip().split("/abs/")[-1]
            clean_id = re.sub(r"v\d+$", "", raw_id)
            if not clean_id or clean_id in seen_ids:
                continue
            title = re.sub(r"\s+", " ", (title_el.text or "").strip())
            summary = re.sub(r"\s+", " ", (sum_el.text or "").strip()) if sum_el is not None else ""
            if not is_relevant_text(title, summary[:400]):
                continue
            seen_ids.add(clean_id)
            safe_id = clean_id.replace("/", "_")
            candidates.append({
                "source": "arxiv",
                "doc_type": "preprint_2024_2026",
                "id": clean_id,
                "title": title,
                "year": year,
                "query": orig_query,
                "urls": [
                    f"https://export.arxiv.org/pdf/{clean_id}.pdf",
                    f"https://arxiv.org/pdf/{clean_id}.pdf",
                ],
                "prefix": f"arXiv_{year}_{safe_id}",
            })
        time.sleep(1.0)  # polite arXiv rate limit

    print(f"[INFO] arXiv collected {len(candidates)} relevant 2024-2026 preprints.", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Source 4: US DOE OSTI Technical Handbooks, Books, Reports & Dissertations
# ---------------------------------------------------------------------------
def fetch_osti_candidates(pages_per_query: int = 2) -> list[dict[str, Any]]:
    print("[INFO] Querying US DOE OSTI for Semiconductor Dissertations, Books, Handbooks & Technical Reports...", flush=True)
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # First query specifically for PhD Dissertations & Books, then general Technical Reports/Handbooks
    type_passes: list[tuple[str | None, int]] = [
        ("Thesis/Dissertation", 1),
        ("Book", 1),
        (None, pages_per_query),
    ]

    for ptype_filter, num_pages in type_passes:
        for orig_query, oq in OSTI_QUERIES:
            for page in range(1, num_pages + 1):
                params: dict[str, str] = {
                    "q": oq,
                    "rows": "35",
                    "page": str(page),
                    "has_fulltext": "true",
                }
                if ptype_filter:
                    params["product_type"] = ptype_filter
                r = http_get_with_retry(OSTI_API, params=params, headers={"Accept": "application/json"}, timeout=25, retries=4)
                if r is None or r.status_code != 200:
                    break
                try:
                    recs = r.json()
                    if not isinstance(recs, list) or not recs:
                        break
                except Exception:
                    break
                for rec in recs:
                    oid = str(rec.get("osti_id") or "").strip()
                    if not oid or oid in seen_ids:
                        continue
                    title = (rec.get("title") or "").strip()
                    desc = (rec.get("description") or "").strip()
                    if not is_relevant_text(title, desc[:400]):
                        continue
                    fulltext_urls = [
                        l.get("href") for l in (rec.get("links") or [])
                        if isinstance(l, dict) and l.get("rel") == "fulltext" and l.get("href")
                    ]
                    if not fulltext_urls:
                        continue
                    pub_date = str(rec.get("publication_date") or "")
                    ym = re.search(r"(19|20)\d{2}", pub_date)
                    year = int(ym.group(0)) if ym else "nd"
                    ptype = (rec.get("product_type") or ptype_filter or "Technical Report").lower()
                    if "thesis" in ptype or "dissertation" in ptype:
                        doc_type = "dissertation_thesis"
                        prefix = f"OSTI_Thesis_{year}_{oid}"
                    elif "book" in ptype or "monograph" in ptype:
                        doc_type = "book_handbook"
                        prefix = f"OSTI_Book_{year}_{oid}"
                    else:
                        doc_type = "technical_handbook_report"
                        prefix = f"OSTI_{year}_{oid}"
                    seen_ids.add(oid)
                    candidates.append({
                        "source": "osti",
                        "doc_type": doc_type,
                        "id": oid,
                        "title": title,
                        "year": year,
                        "query": orig_query,
                        "urls": fulltext_urls,
                        "prefix": prefix,
                    })
                time.sleep(0.2)
    print(f"[INFO] OSTI collected {len(candidates)} dissertations/books/technical reports.", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Source 5: Internet Archive Open Semiconductor Books & Handbooks (non-lending)
# ---------------------------------------------------------------------------
def fetch_archive_org_candidates(max_per_query: int = 12) -> list[dict[str, Any]]:
    print("[INFO] Querying Internet Archive for open-access semiconductor textbooks & handbooks...", flush=True)
    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    raw_docs: list[tuple[str, dict[str, Any]]] = []

    for orig_query, iaq in IA_QUERIES:
        params = {
            "q": f"{iaq} AND mediatype:texts AND format:PDF AND NOT collection:inlibrary AND NOT collection:printdisabled",
            "fl[]": ["identifier", "title", "year"],
            "rows": str(max_per_query),
            "output": "json",
        }
        r = http_get_with_retry(IA_SEARCH_API, params=params, timeout=25, retries=3)
        if r is None or r.status_code != 200:
            continue
        try:
            docs = r.json().get("response", {}).get("docs", [])
        except Exception:
            continue
        for doc in docs:
            ident = doc.get("identifier") or ""
            title = doc.get("title") or ident
            if not ident or ident in seen_ids:
                continue
            if not is_relevant_text(title):
                continue
            seen_ids.add(ident)
            raw_docs.append((orig_query, {"identifier": ident, "title": title, "year": doc.get("year") or "nd"}))

    def resolve_ia(pair: tuple[str, dict[str, Any]]) -> dict[str, Any] | None:
        orig_query, meta = pair
        ident = meta["identifier"]
        mr = http_get_with_retry(f"https://archive.org/metadata/{ident}/files", timeout=20, retries=3)
        if mr is None or mr.status_code != 200:
            return None
        try:
            files = mr.json().get("result", [])
        except Exception:
            return None
        best = None
        for f in files:
            name = f.get("name") or ""
            if not name.lower().endswith(".pdf"):
                continue
            if str(f.get("private", "")).lower() == "true":
                continue
            if "_encrypted" in name.lower():
                continue
            try:
                sz = int(f.get("size") or 0)
            except Exception:
                sz = 0
            if sz < MIN_PDF_BYTES or sz > MAX_SINGLE_PDF_BYTES:
                continue
            # Prefer text-searchable PDF over huge raw scan if both exist
            score = sz
            if best is None or score > best[0]:
                best = (score, name, sz)
        if not best:
            return None
        quoted_name = urllib.parse.quote(best[1])
        return {
            "source": "archive_org",
            "doc_type": "book_handbook",
            "id": ident[:24],
            "title": meta["title"],
            "year": meta["year"],
            "query": orig_query,
            "expected_bytes": best[2],
            "urls": [f"https://archive.org/download/{ident}/{quoted_name}"],
            "prefix": f"IA_Book_{meta['year']}_{sanitize_filename(ident, 20)}",
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for res in ex.map(resolve_ia, raw_docs):
            if res is not None:
                candidates.append(res)

    print(f"[INFO] Internet Archive resolved {len(candidates)} open-access textbook/handbook PDFs.", flush=True)
    return candidates


# ---------------------------------------------------------------------------
# Download Engine (curl.exe -sS -L, timeout 75s, retry on transient TLS reset)
# ---------------------------------------------------------------------------
def download_url_curl(url: str, dest: Path) -> tuple[bool, str]:
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--fail",
        "--max-redirs", "10",
        "--connect-timeout", "20",
        "--max-time", str(CURL_TIMEOUT),
        "-A", USER_AGENT,
        "-H", "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.5",
        "-o", str(dest),
        url,
    ]
    last_err = "unknown"
    for attempt in range(3):
        try:
            if dest.exists():
                dest.unlink()
        except OSError:
            pass
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=CURL_TIMEOUT + 12,
            )
            if res.returncode == 0:
                return True, "ok"
            last_err = f"curl_rc_{res.returncode}"
            if res.returncode not in TRANSIENT_CURL_RCS:
                return False, last_err
        except subprocess.TimeoutExpired:
            last_err = "timeout"
        except Exception as exc:
            last_err = f"exc:{exc}"
        time.sleep(1.2 * (attempt + 1) + random.uniform(0.2, 0.7))
    return False, last_err


def interleave_candidates(groups: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Round-robin interleave across multiple candidate pools for balanced topical & type coverage."""
    out: list[dict[str, Any]] = []
    max_len = max((len(g) for g in groups), default=0)
    for i in range(max_len):
        for g in groups:
            if i < len(g):
                out.append(g[i])
    return out


def main() -> int:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Clean up any stale temporary files ONLY inside OUT_DIR
    for tmp in OUT_DIR.glob("_tmp_*.pdf"):
        try:
            tmp.unlink()
        except OSError:
            pass

    global_hashes, out_hashes, existing_records, total_bytes = index_all_existing_pdfs()

    lock = threading.Lock()
    stop_event = threading.Event()
    if total_bytes >= TARGET_BYTES:
        stop_event.set()

    downloaded_records: list[dict[str, Any]] = []
    stats: dict[str, Any] = {
        "openalex_status": "not_run",
        "attempted": 0,
        "downloaded_new": 0,
        "skipped_duplicate_global_sha256": 0,
        "failed": 0,
        "discarded_after_target": 0,
        "existing_valid_pdfs": len(existing_records),
        "by_source": {},
        "by_doc_type": {},
    }

    def process_candidate(cand: dict[str, Any]) -> None:
        nonlocal total_bytes
        if stop_event.is_set():
            return
        with lock:
            if stop_event.is_set():
                return
            stats["attempted"] += 1

        tid = threading.get_ident()
        tmp_path = OUT_DIR / f"_tmp_{sanitize_filename(cand['id'], 20)}_{tid}.pdf"

        for url in cand["urls"][:3]:
            if stop_event.is_set():
                break
            ok_dl, _ = download_url_curl(url, tmp_path)
            if not ok_dl:
                continue

            valid, size, _ = is_valid_pdf(tmp_path)
            if not valid:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
                continue

            file_hash = sha256_file(tmp_path)
            slug = sanitize_filename(cand["title"], max_len=56)
            final_name = f"{cand['prefix']}_{slug}.pdf"
            final_path = OUT_DIR / final_name

            with lock:
                if stop_event.is_set() and total_bytes >= TARGET_BYTES:
                    stats["discarded_after_target"] += 1
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    return

                if file_hash in global_hashes:
                    stats["skipped_duplicate_global_sha256"] += 1
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    return

                if final_path.exists():
                    final_name = f"{cand['prefix']}_{file_hash[:8]}_{slug[:40]}.pdf"
                    final_path = OUT_DIR / final_name

                try:
                    os.replace(tmp_path, final_path)
                except OSError:
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                    continue

                global_hashes.add(file_hash)
                out_hashes.add(file_hash)
                total_bytes += size
                stats["downloaded_new"] += 1

                src = cand["source"]
                dt = cand["doc_type"]
                stats["by_source"].setdefault(src, {"count": 0, "bytes": 0})
                stats["by_source"][src]["count"] += 1
                stats["by_source"][src]["bytes"] += size
                stats["by_doc_type"].setdefault(dt, {"count": 0, "bytes": 0})
                stats["by_doc_type"][dt]["count"] += 1
                stats["by_doc_type"][dt]["bytes"] += size

                downloaded_records.append({
                    "filename": final_name,
                    "bytes": size,
                    "sha256": file_hash,
                    "source": src,
                    "doc_type": dt,
                    "id": cand["id"],
                    "title": cand["title"],
                    "year": cand["year"],
                    "query": cand["query"],
                    "url": url,
                })

                mb = total_bytes / (1024 * 1024)
                if stats["downloaded_new"] % 5 == 0 or total_bytes >= TARGET_BYTES:
                    print(
                        f"[PROGRESS] files={len(out_hashes)} total_mb={mb:.2f} / 350.00 MB "
                        f"(new={stats['downloaded_new']} failed={stats['failed']} dup={stats['skipped_duplicate_global_sha256']})",
                        flush=True,
                    )
                if total_bytes >= TARGET_BYTES:
                    stop_event.set()
                return

        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        with lock:
            stats["failed"] += 1

    # 1. Try OpenAlex first (as specified)
    if not stop_event.is_set():
        oa_cands = fetch_openalex_candidates(stats)
        if oa_cands:
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = [ex.submit(process_candidate, c) for c in oa_cands]
                concurrent.futures.wait(futs)

    # 2. High-value long-form Dissertations + Books/Handbooks + 2024-2026 Preprints
    if not stop_event.is_set():
        osti_cands = fetch_osti_candidates(pages_per_query=2)
        arxiv_cands = fetch_arxiv_2024_2026_candidates(max_per_query=50)
        # Prioritize OSTI dissertations/books first, interleaved with 2024-2026 arXiv preprints
        osti_theses_books = [c for c in osti_cands if c["doc_type"] in ("dissertation_thesis", "book_handbook")]
        osti_reports = [c for c in osti_cands if c["doc_type"] not in ("dissertation_thesis", "book_handbook")]
        wave2 = interleave_candidates([osti_theses_books, arxiv_cands, osti_reports])
        print(
            f"[INFO] Wave 2 downloading {len(wave2)} interleaved candidates "
            f"(OSTI_theses_books={len(osti_theses_books)}, OSTI_reports={len(osti_reports)}, arXiv24-26={len(arxiv_cands)})...",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = [ex.submit(process_candidate, c) for c in wave2]
            concurrent.futures.wait(futs)

    # 3. If still below 350 MB, pull MIT DSpace dissertations + Internet Archive open books
    if not stop_event.is_set():
        print(f"[INFO] After Wave 2: {total_bytes / (1024 * 1024):.2f} MB < 350 MB. Fetching MIT DSpace & Internet Archive...", flush=True)
        mit_cands = fetch_mit_dspace_candidates(max_per_query=15)
        ia_cands = fetch_archive_org_candidates(max_per_query=15)
        wave3 = interleave_candidates([mit_cands, ia_cands])
        if wave3:
            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
                futs = [ex.submit(process_candidate, c) for c in wave3]
                concurrent.futures.wait(futs)

    # Clean up stray temp files in OUT_DIR
    for tmp in OUT_DIR.glob("_tmp_*.pdf"):
        try:
            tmp.unlink()
        except OSError:
            pass

    # Load any prior metadata records so top-up runs preserve full attribution
    prior_by_name: dict[str, dict[str, Any]] = {}
    if REPORT_PATH.exists():
        try:
            prior = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            for r in prior.get("downloaded_records", []):
                if isinstance(r, dict) and r.get("filename"):
                    prior_by_name[r["filename"]] = r
        except Exception:
            pass
    for r in downloaded_records:
        prior_by_name[r["filename"]] = r

    # Final ground-truth verification of OUT_DIR (including cross-dir dedup check)
    other_hashes: set[str] = set()
    out_dir_resolved = OUT_DIR.resolve()
    for p in DATA_ROOT.rglob("*.pdf"):
        if p.parent.resolve() != out_dir_resolved and p.is_file():
            try:
                other_hashes.add(sha256_file(p))
            except OSError:
                pass

    verified_files: list[dict[str, Any]] = []
    verified_records: list[dict[str, Any]] = []
    verified_hashes: set[str] = set()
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
        if h in verified_hashes or h in other_hashes:
            try:
                pdf.unlink()
            except OSError:
                pass
            continue
        verified_hashes.add(h)
        verified_bytes += size
        verified_files.append({"filename": pdf.name, "bytes": size, "sha256": h})
        rec = prior_by_name.get(pdf.name) or {
            "filename": pdf.name,
            "bytes": size,
            "sha256": h,
            "source": "preexisting",
            "doc_type": "unknown",
        }
        verified_records.append(rec)

    by_source: dict[str, dict[str, int]] = {}
    by_doc_type: dict[str, dict[str, int]] = {}
    for rec in verified_records:
        s = rec.get("source", "unknown")
        dt = rec.get("doc_type", "unknown")
        b = int(rec.get("bytes", 0))
        by_source.setdefault(s, {"count": 0, "bytes": 0})
        by_source[s]["count"] += 1
        by_source[s]["bytes"] += b
        by_doc_type.setdefault(dt, {"count": 0, "bytes": 0})
        by_doc_type[dt]["count"] += 1
        by_doc_type[dt]["bytes"] += b
    stats["by_source"] = by_source
    stats["by_doc_type"] = by_doc_type

    elapsed = round(time.time() - t_start, 2)
    report = {
        "agent": "agentQ_textbooks_theses",
        "output_dir": str(OUT_DIR),
        "target_mb": round(TARGET_BYTES / (1024 * 1024), 2),
        "verified_pdf_count": len(verified_files),
        "verified_total_bytes": verified_bytes,
        "verified_total_mb": round(verified_bytes / (1024 * 1024), 2),
        "elapsed_seconds": elapsed,
        "queries": QUERIES,
        "stats": stats,
        "downloaded_records": verified_records,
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
