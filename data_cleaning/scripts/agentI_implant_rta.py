#!/usr/bin/env python3
r"""
Agent I: Download open-access semiconductor Ion Implantation, Rapid Thermal Annealing (RTA),
Diffusion, Gate Oxidation & Dopant Activation PDFs into:
  ./data\03_domain_textbooks_papers\10_ion_implant_rta_thermal\

Primary source: OpenAlex API (https://api.openalex.org/works) with
  filter=is_oa:true,has_fulltext:true, pages 1-3, per-page=50 across 4 queries.
Automatic fallback (when OpenAlex anonymous daily IP budget returns HTTP 429 or
yields < 250 MB): public open-access scholarly repositories (HAL Open Archive,
Europe PMC OA, OSTI.gov, arXiv) mapped to the exact same 4 process pillars.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

BASE_DIR = Path(r"./data\03_domain_textbooks_papers")
TARGET_DIR = BASE_DIR / "10_ion_implant_rta_thermal"
REPORT_PATH = TARGET_DIR / "_agentI_report.json"

OPENALEX_API = "https://api.openalex.org/works"
HAL_API = "https://api.archives-ouvertes.fr/search/"
EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
OSTI_API = "https://www.osti.gov/api/v1/records"
ARXIV_API = "https://export.arxiv.org/api/query"

MAILTO = "semifab_corpus_agentI@example.org"
API_UA = f"SemiconductorFabRAGCorpus-AgentI/1.0 (mailto:{MAILTO})"
BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)

OPENALEX_QUERIES: list[tuple[str, str]] = [
    (
        "ion_implant_dopant",
        "ion implantation silicon wafer dopant activation CMOS",
    ),
    (
        "rta_laser_anneal",
        "rapid thermal annealing RTA laser spike annealing silicon semiconductor",
    ),
    (
        "thermal_gate_oxide",
        "thermal oxidation gate oxide silicon dioxide semiconductor wafer fabrication",
    ),
    (
        "dopant_diffusion",
        "boron phosphorus arsenic diffusion silicon wafer annealing",
    ),
]

TAGS = [tag for tag, _ in OPENALEX_QUERIES]

HAL_QUERIES: list[tuple[str, str]] = [
    (
        "ion_implant_dopant",
        '("ion implantation" OR "dopant activation" OR "plasma immersion ion implantation") '
        'AND (silicon OR CMOS OR MOSFET OR wafer OR "ultra-shallow junction")',
    ),
    (
        "rta_laser_anneal",
        '("rapid thermal annealing" OR "laser annealing" OR "spike annealing" OR "millisecond annealing" OR "flash lamp annealing") '
        'AND (silicon OR semiconductor OR CMOS OR dopant OR wafer)',
    ),
    (
        "thermal_gate_oxide",
        '("thermal oxidation" OR "gate oxide" OR "silicon dioxide" OR "Deal-Grove") '
        'AND (silicon OR MOSFET OR CMOS OR wafer OR "Si/SiO2" OR "interface traps")',
    ),
    (
        "dopant_diffusion",
        '((boron OR phosphorus OR arsenic) AND diffusion AND silicon) '
        'AND (annealing OR implantation OR dopant OR CMOS OR "transient enhanced diffusion")',
    ),
]

EPMC_QUERIES: list[tuple[str, str]] = [
    (
        "ion_implant_dopant",
        'OPEN_ACCESS:Y AND ("ion implantation" OR "dopant activation") '
        'AND ("silicon wafer" OR "CMOS" OR "MOSFET" OR "ultra-shallow junction" OR "semiconductor")',
    ),
    (
        "rta_laser_anneal",
        'OPEN_ACCESS:Y AND ("rapid thermal annealing" OR "laser annealing" OR "flash lamp annealing" OR "spike annealing") '
        'AND ("silicon" OR "semiconductor" OR "CMOS" OR "wafer" OR "dopant")',
    ),
    (
        "thermal_gate_oxide",
        'OPEN_ACCESS:Y AND ("thermal oxidation" OR "gate oxide") '
        'AND ("silicon" OR "MOSFET" OR "CMOS" OR "SiO2" OR "wafer")',
    ),
    (
        "dopant_diffusion",
        'OPEN_ACCESS:Y AND ("boron" OR "phosphorus" OR "arsenic") AND "diffusion" AND "silicon" '
        'AND ("annealing" OR "implantation" OR "dopant" OR "semiconductor")',
    ),
]

OSTI_QUERIES: list[tuple[str, str]] = [
    ("ion_implant_dopant", "ion implantation silicon wafer dopant activation CMOS"),
    ("rta_laser_anneal", "rapid thermal annealing laser annealing silicon semiconductor wafer"),
    ("thermal_gate_oxide", "thermal oxidation gate oxide silicon dioxide MOSFET wafer"),
    ("dopant_diffusion", "boron phosphorus arsenic diffusion silicon wafer annealing"),
]

ARXIV_QUERIES: list[tuple[str, str]] = [
    ("ion_implant_dopant", 'all:"ion implantation" AND (all:silicon OR all:dopant OR all:CMOS OR all:MOSFET)'),
    (
        "rta_laser_anneal",
        '(all:"rapid thermal annealing" OR all:"laser annealing" OR all:"flash lamp annealing") '
        'AND (all:silicon OR all:semiconductor OR all:dopant)',
    ),
    (
        "thermal_gate_oxide",
        '(all:"thermal oxidation" OR all:"gate oxide") AND (all:silicon OR all:MOSFET OR all:CMOS OR all:SiO2)',
    ),
    (
        "dopant_diffusion",
        '(all:boron OR all:phosphorus OR all:arsenic) AND all:diffusion AND all:silicon '
        'AND (all:annealing OR all:implantation OR all:dopant)',
    ),
]

MIN_PDF_BYTES = 25 * 1024
MAX_SINGLE_PDF_BYTES = 50 * 1024 * 1024
TARGET_TOTAL_BYTES = 250 * 1024 * 1024
HARD_MAX_TOTAL_BYTES = 258 * 1024 * 1024
PER_QUERY_SOFT_BYTES = 66 * 1024 * 1024
PAGES_PER_QUERY = 3
PER_PAGE = 50
WORKERS = 8


def safe_slug(text: str, max_len: int = 52) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (text or "paper")).strip("_")[:max_len]
    return slug or "paper"


def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.exists():
            return False
        sz = path.stat().st_size
        if sz < MIN_PDF_BYTES or sz > MAX_SINGLE_PDF_BYTES:
            return False
        with open(path, "rb") as f:
            head = f.read(1024)
        return b"%PDF-" in head
    except Exception:
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_get_text(
    url: str,
    params: dict[str, Any] | None = None,
    accept: str = "application/json",
    timeout: int = 30,
    retries: int = 4,
) -> tuple[int, str, str]:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    cmd = [
        "curl.exe",
        "-4",
        "--http1.1",
        "-sS",
        "-L",
        "--connect-timeout",
        "12",
        "--max-time",
        str(timeout),
        "-A",
        API_UA,
        "-H",
        f"Accept: {accept}",
        "-w",
        "\n__HTTP_CODE__:%{http_code}",
        full_url,
    ]
    last_err = ""
    for attempt in range(retries):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
            if proc.returncode == 0 and proc.stdout:
                raw = proc.stdout.decode("utf-8", errors="replace")
                body, sep, code_s = raw.rpartition("\n__HTTP_CODE__:")
                code = int(code_s.strip()) if sep and code_s.strip().isdigit() else 0
                if code == 200 or code == 429 or (400 <= code < 500):
                    return code, body, "ok"
                last_err = f"HTTP {code}"
            else:
                err_txt = proc.stderr.decode("utf-8", errors="replace").strip()
                last_err = f"curl rc={proc.returncode}: {err_txt[:100]}"
        except Exception as e:
            last_err = str(e)[:100]
        time.sleep(1.2 * (attempt + 1))
    return 0, "", last_err


def index_existing_pdfs() -> tuple[set[str], set[str], list[dict[str, Any]], int, dict[str, int]]:
    """Read-only scan of all existing PDFs under BASE_DIR for SHA-256 dedup.
    Never modifies or deletes any files outside TARGET_DIR.
    """
    seen_sha: set[str] = set()
    seen_work_ids: set[str] = set()
    existing_target_records: list[dict[str, Any]] = []
    target_bytes = 0
    per_query_bytes: dict[str, int] = {tag: 0 for tag in TAGS}
    total_scanned = 0

    id_re = re.compile(r"(W\d{6,}|PMC\d+|hal-\d+|tel-\d+|OSTI\d+|arXiv_[\w.-]+)", re.IGNORECASE)
    for pdf_path in BASE_DIR.rglob("*.pdf"):
        try:
            if not pdf_path.is_file():
                continue
            total_scanned += 1
            h = sha256_file(pdf_path)
            seen_sha.add(h)
            m = id_re.search(pdf_path.name)
            if m:
                seen_work_ids.add(m.group(1))
            if pdf_path.parent.resolve() == TARGET_DIR.resolve():
                sz = pdf_path.stat().st_size
                target_bytes += sz
                matched_tag = "unknown"
                for tag in TAGS:
                    if pdf_path.name.startswith(tag + "_"):
                        matched_tag = tag
                        per_query_bytes[tag] += sz
                        break
                existing_target_records.append(
                    {
                        "query_tag": matched_tag,
                        "source": "preexisting",
                        "filename": pdf_path.name,
                        "size_bytes": sz,
                        "sha256": h,
                        "preexisting": True,
                    }
                )
        except Exception as e:
            print(f"  [WARN] Could not hash {pdf_path}: {e}", flush=True)

    print(
        f"Indexed {total_scanned} existing PDFs across {BASE_DIR} "
        f"({len(seen_sha)} unique SHA-256, {len(existing_target_records)} already in {TARGET_DIR.name}, "
        f"{target_bytes / 1048576:.2f} MB).",
        flush=True,
    )
    return seen_sha, seen_work_ids, existing_target_records, target_bytes, per_query_bytes


def extract_openalex_urls(work: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add_url(u: str | None) -> None:
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not u.startswith(("http://", "https://")):
            return
        if "arxiv.org/abs/" in u:
            u = u.replace("/abs/", "/pdf/")
            if not u.endswith(".pdf"):
                u += ".pdf"
        if u not in seen:
            seen.add(u)
            urls.append(u)

    for key in ("best_oa_location", "primary_location"):
        loc = work.get(key) or {}
        add_url(loc.get("pdf_url"))
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            add_url(loc.get("pdf_url"))
    oa_url = (work.get("open_access") or {}).get("oa_url") or ""
    if "arxiv.org/abs/" in oa_url or oa_url.lower().endswith(".pdf") or "/pdf" in oa_url.lower():
        add_url(oa_url)
    return urls


def query_openalex(
    seen_ids: set[str],
    seen_urls: set[str],
) -> tuple[dict[str, list[dict[str, Any]]], bool, str]:
    print(f"=== Querying OpenAlex API (pages 1-{PAGES_PER_QUERY}, per-page={PER_PAGE}) ===", flush=True)
    by_query: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    rate_limited = False
    status_note = "ok"

    for tag, query in OPENALEX_QUERIES:
        if rate_limited:
            break
        added = 0
        for page in range(1, PAGES_PER_QUERY + 1):
            params: dict[str, Any] = {
                "search": query,
                "filter": "is_oa:true,has_fulltext:true",
                "per-page": PER_PAGE,
                "page": page,
                "mailto": MAILTO,
                "select": "id,doi,title,publication_year,cited_by_count,best_oa_location,primary_location,locations,open_access",
            }
            if api_key:
                params["api_key"] = api_key
            code, body, err = curl_get_text(OPENALEX_API, params=params, timeout=25, retries=3)
            if code == 429:
                rate_limited = True
                status_note = f"OpenAlex HTTP 429 daily IP budget exhausted: {body[:180]}"
                print(f"  [WARN] {status_note}", flush=True)
                break
            if code != 200 or not body:
                print(f"  [WARN] OpenAlex {tag} p{page}: code={code} err={err}", flush=True)
                break
            try:
                results = (json.loads(body).get("results") or [])
            except Exception:
                break
            if not results:
                break
            for w in results:
                wid = (w.get("id") or "").split("/")[-1]
                if not wid or wid in seen_ids:
                    continue
                urls = [u for u in extract_openalex_urls(w) if u not in seen_urls]
                if not urls:
                    continue
                seen_ids.add(wid)
                seen_urls.update(urls)
                title = (w.get("title") or "paper").strip()
                year = w.get("publication_year") or "nd"
                fname = f"{tag}_{year}_{wid}_{safe_slug(title)}.pdf"
                by_query[tag].append(
                    {
                        "source": "openalex",
                        "query_tag": tag,
                        "query": query,
                        "work_id": wid,
                        "doi": w.get("doi"),
                        "title": title,
                        "year": year,
                        "pdf_urls": urls,
                        "filename": fname,
                    }
                )
                added += 1
            time.sleep(0.25)
        print(f"  [openalex:{tag}] queued={added}", flush=True)

    return by_query, rate_limited, status_note


def query_hal(
    seen_ids: set[str],
    seen_urls: set[str],
    rows: int = 120,
) -> dict[str, list[dict[str, Any]]]:
    print("=== Querying HAL Open Archive API (CEA-Leti / STMicro / CNRS / Theses) ===", flush=True)
    by_query: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    for tag, query in HAL_QUERIES:
        added = 0
        params = {
            "q": query,
            "fq": "submitType_s:file",
            "fl": "halId_s,title_s,producedDateY_i,doiId_s,fileMain_s,docType_s",
            "rows": rows,
            "wt": "json",
        }
        code, body, err = curl_get_text(HAL_API, params=params, timeout=30, retries=4)
        if code != 200 or not body:
            print(f"  [WARN] HAL {tag}: code={code} err={err}", flush=True)
            continue
        try:
            docs = (json.loads(body).get("response") or {}).get("docs") or []
        except Exception:
            continue
        for d in docs:
            hid = (d.get("halId_s") or "").strip()
            file_url = (d.get("fileMain_s") or "").strip()
            if not hid or not file_url or hid in seen_ids or file_url in seen_urls:
                continue
            seen_ids.add(hid)
            seen_urls.add(file_url)
            titles = d.get("title_s") or ["paper"]
            title = titles[0] if isinstance(titles, list) and titles else str(titles)
            year = d.get("producedDateY_i") or "nd"
            safe_hid = re.sub(r"[^A-Za-z0-9_-]+", "", hid)
            fname = f"{tag}_{year}_{safe_hid}_{safe_slug(title)}.pdf"
            by_query[tag].append(
                {
                    "source": "hal",
                    "query_tag": tag,
                    "query": query,
                    "work_id": hid,
                    "doi": d.get("doiId_s"),
                    "title": title,
                    "year": year,
                    "doc_type": d.get("docType_s"),
                    "pdf_urls": [file_url],
                    "filename": fname,
                }
            )
            added += 1
        print(f"  [hal:{tag}] queued={added}", flush=True)
        time.sleep(0.25)
    return by_query


def query_europepmc(
    seen_ids: set[str],
    seen_urls: set[str],
    pages: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    print("=== Querying Europe PMC OA API ===", flush=True)
    by_query: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    for tag, query in EPMC_QUERIES:
        added = 0
        cursor = "*"
        for _ in range(pages):
            params = {
                "query": query,
                "format": "json",
                "pageSize": 100,
                "resultType": "core",
                "cursorMark": cursor,
            }
            code, body, err = curl_get_text(EPMC_API, params=params, timeout=30, retries=4)
            if code != 200 or not body:
                print(f"  [WARN] EPMC {tag}: code={code} err={err}", flush=True)
                break
            try:
                data = json.loads(body)
            except Exception:
                break
            results = (data.get("resultList") or {}).get("result") or []
            if not results:
                break
            for r in results:
                pmcid = (r.get("pmcid") or "").strip()
                if not pmcid or pmcid in seen_ids:
                    continue
                pdf_url = f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf"
                if pdf_url in seen_urls:
                    continue
                seen_ids.add(pmcid)
                seen_urls.add(pdf_url)
                title = (r.get("title") or "paper").strip()
                year = r.get("pubYear") or "nd"
                fname = f"{tag}_{year}_{pmcid}_{safe_slug(title)}.pdf"
                by_query[tag].append(
                    {
                        "source": "europepmc",
                        "query_tag": tag,
                        "query": query,
                        "work_id": pmcid,
                        "doi": r.get("doi"),
                        "title": title,
                        "year": year,
                        "pdf_urls": [pdf_url],
                        "filename": fname,
                    }
                )
                added += 1
            next_cursor = data.get("nextCursorMark")
            if not next_cursor or next_cursor == cursor:
                break
            cursor = next_cursor
            time.sleep(0.25)
        print(f"  [europepmc:{tag}] queued={added}", flush=True)
    return by_query


def query_osti(
    seen_ids: set[str],
    seen_urls: set[str],
    pages: int = 2,
) -> dict[str, list[dict[str, Any]]]:
    print("=== Querying OSTI.gov OA API ===", flush=True)
    by_query: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    for tag, query in OSTI_QUERIES:
        added = 0
        for page in range(1, pages + 1):
            params = {"q": query, "rows": 50, "page": page}
            code, body, err = curl_get_text(OSTI_API, params=params, timeout=30, retries=3)
            if code != 200 or not body:
                print(f"  [WARN] OSTI {tag} p{page}: code={code} err={err}", flush=True)
                break
            try:
                records = json.loads(body)
            except Exception:
                break
            if not isinstance(records, list) or not records:
                break
            for rec in records:
                oid = str(rec.get("osti_id") or "").strip()
                if not oid:
                    continue
                wid = f"OSTI{oid}"
                if wid in seen_ids:
                    continue
                urls = [
                    lnk["href"]
                    for lnk in (rec.get("links") or [])
                    if isinstance(lnk, dict) and lnk.get("rel") == "fulltext" and lnk.get("href")
                ]
                urls = [u for u in urls if u not in seen_urls]
                if not urls:
                    continue
                seen_ids.add(wid)
                seen_urls.update(urls)
                title = (rec.get("title") or "paper").strip()
                pub_date = str(rec.get("publication_date") or "")
                year = pub_date[:4] if len(pub_date) >= 4 and pub_date[:4].isdigit() else "nd"
                fname = f"{tag}_{year}_{wid}_{safe_slug(title)}.pdf"
                by_query[tag].append(
                    {
                        "source": "osti",
                        "query_tag": tag,
                        "query": query,
                        "work_id": wid,
                        "doi": rec.get("doi"),
                        "title": title,
                        "year": year,
                        "pdf_urls": urls,
                        "filename": fname,
                    }
                )
                added += 1
            time.sleep(0.25)
        print(f"  [osti:{tag}] queued={added}", flush=True)
    return by_query


def query_arxiv(
    seen_ids: set[str],
    seen_urls: set[str],
    max_results: int = 50,
) -> dict[str, list[dict[str, Any]]]:
    print("=== Querying arXiv OA API ===", flush=True)
    by_query: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for tag, query in ARXIV_QUERIES:
        added = 0
        params = {
            "search_query": query,
            "start": 0,
            "max_results": max_results,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        code, body, err = curl_get_text(
            ARXIV_API, params=params, accept="application/atom+xml", timeout=35, retries=4
        )
        if code != 200 or not body:
            print(f"  [WARN] arXiv {tag}: code={code} err={err}", flush=True)
            continue
        try:
            root = ET.fromstring(body)
        except Exception:
            continue
        for entry in root.findall("atom:entry", ns):
            aid_raw = (entry.findtext("atom:id", "", ns) or "").strip()
            m = re.search(r"arxiv\.org/abs/([^\s?#]+)", aid_raw)
            if not m:
                continue
            aid = m.group(1)
            safe_aid = re.sub(r"[^A-Za-z0-9._-]+", "_", aid)
            wid = f"arXiv_{safe_aid}"
            pdf_url = f"https://arxiv.org/pdf/{aid}.pdf"
            if wid in seen_ids or pdf_url in seen_urls:
                continue
            seen_ids.add(wid)
            seen_urls.add(pdf_url)
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "paper", ns) or "paper")).strip()
            pub = (entry.findtext("atom:published", "", ns) or "").strip()
            year = pub[:4] if len(pub) >= 4 and pub[:4].isdigit() else "nd"
            fname = f"{tag}_{year}_{wid}_{safe_slug(title)}.pdf"
            by_query[tag].append(
                {
                    "source": "arxiv",
                    "query_tag": tag,
                    "query": query,
                    "work_id": wid,
                    "doi": None,
                    "title": title,
                    "year": year,
                    "pdf_urls": [pdf_url],
                    "filename": fname,
                }
            )
            added += 1
        print(f"  [arxiv:{tag}] queued={added}", flush=True)
        time.sleep(0.5)
    return by_query


def download_candidate_to_tmp(cand: dict[str, Any], timeout: int = 55) -> tuple[bool, Path | None, str, str]:
    safe_wid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cand["work_id"]))[:48]
    tmp = TARGET_DIR / f".tmp_{safe_wid}.part"
    last_err = "no urls"
    for url in cand["pdf_urls"]:
        for attempt in range(2):
            tmp.unlink(missing_ok=True)
            cmd = [
                "curl.exe",
                "-4",
                "--http1.1",
                "-sS",
                "-L",
                "--max-redirs",
                "8",
                "--connect-timeout",
                "12",
                "--max-time",
                str(timeout),
                "-A",
                BROWSER_UA,
                "-H",
                "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
                "-w",
                "\n%{http_code}",
                "-o",
                str(tmp),
                url,
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=timeout + 12,
                )
                if proc.returncode != 0:
                    last_err = f"curl rc={proc.returncode}"
                    if proc.returncode in (35, 52, 56, 28) and attempt == 0:
                        time.sleep(1.5)
                        continue
                    break
                lines = proc.stdout.strip().splitlines()
                code = lines[-1] if lines else "0"
                if not code.startswith("2"):
                    last_err = f"HTTP {code}"
                    if code in ("429", "502", "503", "504") and attempt == 0:
                        time.sleep(2.0)
                        continue
                    break
                if not is_valid_pdf(tmp):
                    sz = tmp.stat().st_size if tmp.exists() else 0
                    last_err = f"invalid pdf (size={sz})"
                    break
                return True, tmp, url, "ok"
            except Exception as e:
                last_err = str(e)[:100]
                break
    tmp.unlink(missing_ok=True)
    return False, None, cand["pdf_urls"][0], last_err


def merge_pools(*pools: dict[str, list[dict[str, Any]]]) -> dict[str, list[dict[str, Any]]]:
    merged: dict[str, list[dict[str, Any]]] = {tag: [] for tag in TAGS}
    # Interleave sources within each pillar so all repositories contribute cleanly
    for tag in TAGS:
        sublists = [p.get(tag, []) for p in pools if p.get(tag)]
        max_len = max((len(s) for s in sublists), default=0)
        for i in range(max_len):
            for s in sublists:
                if i < len(s):
                    merged[tag].append(s[i])
    return merged


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    seen_sha, seen_ids, records, total_bytes, per_query_bytes = index_existing_pdfs()
    seen_urls: set[str] = set()

    # 1. Primary: OpenAlex API (pages 1-3, per-page=50)
    oa_pool, oa_rate_limited, oa_note = query_openalex(seen_ids, seen_urls)
    oa_total_cands = sum(len(v) for v in oa_pool.values())

    fallback_pools: list[dict[str, list[dict[str, Any]]]] = []
    used_fallbacks: list[str] = []

    # 2. Automatic open-access scholarly fallbacks if OpenAlex hit 429 or yielded few candidates
    if oa_rate_limited or oa_total_cands < 180:
        print(
            f"\n[Fallback] OpenAlex queued {oa_total_cands} candidates (rate_limited={oa_rate_limited}); "
            "querying HAL, Europe PMC, OSTI.gov, and arXiv OA APIs for the same 4 pillars...",
            flush=True,
        )
        hal_pool = query_hal(seen_ids, seen_urls, rows=120)
        epmc_pool = query_europepmc(seen_ids, seen_urls, pages=2)
        osti_pool = query_osti(seen_ids, seen_urls, pages=2)
        arxiv_pool = query_arxiv(seen_ids, seen_urls, max_results=50)
        fallback_pools.extend([hal_pool, epmc_pool, osti_pool, arxiv_pool])
        used_fallbacks = ["hal", "europepmc", "osti", "arxiv"]

    by_query = merge_pools(oa_pool, *fallback_pools)
    print(
        "\n=== Total queued candidates by pillar: "
        + ", ".join(f"{t}={len(by_query[t])}" for t in TAGS)
        + " ===",
        flush=True,
    )

    lock = threading.Lock()
    per_query_ok: dict[str, int] = {tag: 0 for tag in TAGS}
    source_stats: dict[str, dict[str, int]] = {}
    for rec in records:
        tag = rec.get("query_tag", "unknown")
        if tag in per_query_ok:
            per_query_ok[tag] += 1
        src = rec.get("source", "preexisting")
        st = source_stats.setdefault(src, {"files": 0, "bytes": 0})
        st["files"] += 1
        st["bytes"] += rec.get("size_bytes", 0)

    ok_new = 0
    fail_n = 0
    dup_n = 0
    skipped_cap_n = 0
    total_count = len(records)

    def run_pass(pool_by_query: dict[str, list[dict[str, Any]]], per_query_byte_cap: int | None, label: str) -> None:
        nonlocal ok_new, fail_n, dup_n, skipped_cap_n, total_bytes, total_count
        queues = {tag: list(cands) for tag, cands in pool_by_query.items()}
        ordered: list[dict[str, Any]] = []
        while any(queues.values()):
            for tag in TAGS:
                if queues[tag]:
                    ordered.append(queues[tag].pop(0))

        cap_str = f"{per_query_byte_cap / 1048576:.1f} MB" if per_query_byte_cap else "unlimited"
        print(
            f"\n=== {label}: pool={len(ordered)}, per_query_byte_cap={cap_str}, "
            f"target={TARGET_TOTAL_BYTES / 1048576:.1f} MB ===",
            flush=True,
        )
        used_wids: set[str] = set()
        batch_size = 16
        idx = 0

        while idx < len(ordered):
            with lock:
                if total_bytes >= TARGET_TOTAL_BYTES:
                    break
            batch: list[dict[str, Any]] = []
            while idx < len(ordered) and len(batch) < batch_size:
                c = ordered[idx]
                idx += 1
                with lock:
                    if per_query_byte_cap is not None and per_query_bytes[c["query_tag"]] >= per_query_byte_cap:
                        continue
                batch.append(c)
                used_wids.add(c["work_id"])
            if not batch:
                break

            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                fut_map = {ex.submit(download_candidate_to_tmp, c, 55): c for c in batch}
                for fut in concurrent.futures.as_completed(fut_map):
                    c = fut_map[fut]
                    ok, tmp_path, used_url, _msg = fut.result()
                    if not ok or tmp_path is None:
                        with lock:
                            fail_n += 1
                        continue
                    try:
                        h = sha256_file(tmp_path)
                        sz = tmp_path.stat().st_size
                        with lock:
                            if h in seen_sha:
                                tmp_path.unlink(missing_ok=True)
                                dup_n += 1
                                continue
                            if (
                                total_bytes >= TARGET_TOTAL_BYTES
                                or total_bytes + sz > HARD_MAX_TOTAL_BYTES
                            ):
                                tmp_path.unlink(missing_ok=True)
                                skipped_cap_n += 1
                                continue
                            dest = TARGET_DIR / c["filename"]
                            if dest.exists():
                                safe_wid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(c["work_id"]))
                                dest = TARGET_DIR / f"{c['query_tag']}_{c['year']}_{safe_wid}.pdf"
                            tmp_path.replace(dest)
                            seen_sha.add(h)
                            total_bytes += sz
                            total_count += 1
                            ok_new += 1
                            per_query_ok[c["query_tag"]] += 1
                            per_query_bytes[c["query_tag"]] += sz
                            src = c["source"]
                            st = source_stats.setdefault(src, {"files": 0, "bytes": 0})
                            st["files"] += 1
                            st["bytes"] += sz
                            records.append(
                                {
                                    "source": src,
                                    "query_tag": c["query_tag"],
                                    "query": c["query"],
                                    "work_id": c["work_id"],
                                    "doi": c.get("doi"),
                                    "title": c["title"],
                                    "year": c["year"],
                                    "filename": dest.name,
                                    "url": used_url,
                                    "size_bytes": sz,
                                    "sha256": h,
                                }
                            )
                    except Exception:
                        tmp_path.unlink(missing_ok=True)
                        with lock:
                            fail_n += 1

            print(
                f"  Progress: total={total_count} pdfs "
                f"(new={ok_new}, fail={fail_n}, dup={dup_n}, cap_skip={skipped_cap_n}), "
                f"size={total_bytes / 1048576:.2f}/{TARGET_TOTAL_BYTES / 1048576:.0f} MB, "
                f"pillars={{ {', '.join(f'{t}: {per_query_ok[t]} ({per_query_bytes[t]/1048576:.1f}MB)' for t in TAGS)} }}",
                flush=True,
            )

        for tag in pool_by_query:
            pool_by_query[tag] = [c for c in pool_by_query[tag] if c["work_id"] not in used_wids]

    # Pass 1: Balanced across all 4 pillars
    run_pass(by_query, PER_QUERY_SOFT_BYTES, "Pass 1 (Balanced across 4 pillars)")

    # Pass 2: Backfill remaining candidates if under 250 MB
    if total_bytes < TARGET_TOTAL_BYTES and any(by_query.values()):
        run_pass(by_query, None, "Pass 2 (Backfill to 250 MB)")

    # Cleanup any stray temp files inside TARGET_DIR only
    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    # Final verification & local dedup check inside TARGET_DIR
    final_pdfs = sorted(TARGET_DIR.glob("*.pdf"))
    verified_count = 0
    verified_bytes = 0
    local_shas: set[str] = set()
    for p in final_pdfs:
        if is_valid_pdf(p):
            h = sha256_file(p)
            if h in local_shas:
                print(f"  [CLEANUP] Removing local duplicate {p.name}", flush=True)
                p.unlink(missing_ok=True)
                continue
            local_shas.add(h)
            verified_count += 1
            verified_bytes += p.stat().st_size
        else:
            print(f"  [CLEANUP] Removing invalid PDF {p.name}", flush=True)
            p.unlink(missing_ok=True)

    existing_names = {p.name for p in TARGET_DIR.glob("*.pdf")}
    records = [r for r in records if r.get("filename") in existing_names]

    source_breakdown = {
        src: {"files": st["files"], "bytes": st["bytes"], "mb": round(st["bytes"] / 1048576, 2)}
        for src, st in sorted(source_stats.items())
    }

    report = {
        "agent": "agentI_implant_rta",
        "topic": "Ion Implantation, Rapid Thermal Annealing (RTA), Diffusion, Gate Oxidation & Dopant Activation",
        "target_dir": str(TARGET_DIR),
        "pages_per_query": PAGES_PER_QUERY,
        "per_page": PER_PAGE,
        "target_mb": round(TARGET_TOTAL_BYTES / 1048576, 2),
        "openalex_rate_limited_429": oa_rate_limited,
        "openalex_status_note": oa_note,
        "fallback_sources_used": used_fallbacks,
        "queries": [
            {
                "tag": tag,
                "openalex_query": q,
                "count": per_query_ok[tag],
                "size_mb": round(per_query_bytes[tag] / 1048576, 2),
            }
            for tag, q in OPENALEX_QUERIES
        ],
        "source_breakdown": source_breakdown,
        "verified_pdf_count": verified_count,
        "new_downloaded_count": ok_new,
        "failed_attempts": fail_n,
        "duplicates_skipped": dup_n,
        "cap_skipped": skipped_cap_n,
        "total_bytes": verified_bytes,
        "total_mb": round(verified_bytes / 1048576, 2),
        "records": records,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== DONE Agent I: verified_pdfs={verified_count}, new={ok_new}, "
        f"dup_skipped={dup_n}, fail={fail_n}, total={verified_bytes / 1048576:.2f} MB ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
