#!/usr/bin/env python3
r"""
Agent K: Download open-access semiconductor Inline Metrology PDFs
(CD-SEM, Scatterometry/OCD, Spectroscopic Ellipsometry, XRR/XPS, AFM,
Optical & E-Beam Wafer Inspection) into:
  ./data\03_domain_textbooks_papers\12_metrology_cdsem_ocd_afm\

Primary source: OpenAlex API (https://api.openalex.org/works) with
  filter=is_oa:true,has_fulltext:true, pages 1-3, per-page=50 across 4 queries.
Automatic fallback (if OpenAlex daily anonymous IP budget returns HTTP 429 or
yields < 250 MiB): public open-access scholarly APIs (HAL Open Archive,
EuropePMC OA, arXiv, Zenodo) mapped to the same 4 inline metrology pillars.
"""

from __future__ import annotations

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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

TARGET_DIR = Path(r"./data\03_domain_textbooks_papers\12_metrology_cdsem_ocd_afm")
REPORT_PATH = TARGET_DIR / "_agentK_report.json"

OPENALEX_API = "https://api.openalex.org/works"
OPENALEX_FILTER = "is_oa:true,has_fulltext:true"
PER_PAGE = 50
PRIMARY_PAGES = (1, 2, 3)

TARGET_BYTES = 250 * 1024 * 1024  # 250 MiB
MIN_PDF_BYTES = 25 * 1024         # 25 KiB
MAX_PDF_BYTES = 45 * 1024 * 1024  # 45 MiB single-file cap
MAX_WORKERS = 8

PRIMARY_QUERIES = [
    ("cdsem", "CD-SEM critical dimension scanning electron microscopy semiconductor metrology"),
    ("ocd", "optical critical dimension scatterometry Mueller matrix semiconductor wafer metrology"),
    ("ellip_xrr", "spectroscopic ellipsometry X-ray reflectometry thin film thickness wafer metrology"),
    ("inspect", "e-beam optical wafer defect inspection brightfield darkfield semiconductor"),
]

# Same 4 inline metrology pillars across HAL, EuropePMC, arXiv, Zenodo
FALLBACK_SPECS = [
    {
        "tag": "cdsem",
        "label": "CD-SEM & AFM Critical Dimension Metrology",
        "hal_queries": [
            '("CD-SEM" OR "critical dimension" OR "line edge roughness") AND (semiconductor OR lithography OR metrology OR wafer)',
            '("atomic force microscopy" OR "CD-AFM") AND (semiconductor OR wafer OR lithography OR "critical dimension")',
        ],
        "epmc_queries": [
            '("CD-SEM" OR "critical dimension" OR "line edge roughness") AND (semiconductor OR lithography OR wafer) AND OPEN_ACCESS:y',
            '("atomic force microscopy" AND (wafer OR lithography OR "critical dimension") AND semiconductor) AND OPEN_ACCESS:y',
        ],
        "arxiv_queries": [
            'all:"critical dimension" AND (all:semiconductor OR all:lithography OR all:metrology)',
            'all:"line edge roughness" AND (all:lithography OR all:semiconductor OR all:SEM)',
            'all:"CD-SEM" OR (all:"scanning electron microscopy" AND all:wafer AND all:metrology)',
        ],
        "zenodo_queries": [
            '"critical dimension" metrology semiconductor',
            '"line edge roughness" lithography metrology',
            'CD-SEM AFM wafer metrology',
        ],
    },
    {
        "tag": "ocd",
        "label": "Optical Critical Dimension (OCD) / Scatterometry & Mueller Matrix",
        "hal_queries": [
            '(scatterometry OR "Mueller matrix" OR "optical critical dimension") AND (semiconductor OR wafer OR grating OR lithography OR metrology)',
            '("Mueller matrix" AND (ellipsometry OR polarimetry OR metrology OR nanostructure))',
        ],
        "epmc_queries": [
            '(scatterometry OR "optical critical dimension") AND (grating OR wafer OR semiconductor OR metrology) AND OPEN_ACCESS:y',
            '("Mueller matrix" AND (ellipsometry OR scatterometry OR metrology OR thin film)) AND OPEN_ACCESS:y',
        ],
        "arxiv_queries": [
            'all:scatterometry AND (all:metrology OR all:grating OR all:wafer OR all:semiconductor)',
            'all:"Mueller matrix" AND (all:ellipsometry OR all:scatterometry OR all:metrology OR all:grating)',
            'all:"overlay metrology" AND (all:lithography OR all:wafer OR all:diffraction)',
        ],
        "zenodo_queries": [
            'scatterometry metrology grating',
            '"Mueller matrix" ellipsometry metrology',
            'optical critical dimension wafer metrology',
        ],
    },
    {
        "tag": "ellip_xrr",
        "label": "Spectroscopic Ellipsometry, XRR & XPS Thin-Film Wafer Metrology",
        "hal_queries": [
            '("spectroscopic ellipsometry" OR "X-ray reflectometry" OR XRR) AND ("thin film" OR wafer OR semiconductor OR thickness)',
            '("X-ray photoelectron spectroscopy" OR XPS) AND ("thin film" OR "gate oxide" OR dielectric OR wafer) AND semiconductor',
        ],
        "epmc_queries": [
            '("spectroscopic ellipsometry" AND ("thin film" OR thickness) AND (silicon OR semiconductor OR wafer)) AND OPEN_ACCESS:y',
            '("X-ray reflectometry" AND ("thin film" OR thickness OR multilayer)) AND OPEN_ACCESS:y',
        ],
        "arxiv_queries": [
            'all:"spectroscopic ellipsometry" AND (all:"thin film" OR all:semiconductor OR all:wafer)',
            'all:"X-ray reflectometry" AND (all:"thin film" OR all:thickness OR all:multilayer)',
        ],
        "zenodo_queries": [
            '"spectroscopic ellipsometry" "thin film" thickness',
            '"X-ray reflectometry" thin film metrology',
            'XPS thin film silicon wafer metrology',
        ],
    },
    {
        "tag": "inspect",
        "label": "E-Beam & Optical Wafer Defect Inspection (Brightfield / Darkfield)",
        "hal_queries": [
            '(wafer AND ("defect inspection" OR "defect detection" OR "defect classification" OR brightfield OR darkfield))',
            '("semiconductor" AND ("wafer inspection" OR "wafer map" OR "defect detection" OR "e-beam inspection"))',
        ],
        "epmc_queries": [
            '(wafer AND ("defect inspection" OR "defect detection" OR "defect classification" OR "wafer map")) AND OPEN_ACCESS:y',
            '("semiconductor" AND ("wafer defect" OR "brightfield" OR "darkfield") AND inspection) AND OPEN_ACCESS:y',
        ],
        "arxiv_queries": [
            'all:"wafer" AND (all:"defect inspection" OR all:"defect detection" OR all:"defect classification" OR all:"wafer map")',
            'all:"semiconductor" AND (all:"defect inspection" OR all:"wafer inspection" OR all:"e-beam")',
        ],
        "zenodo_queries": [
            'wafer defect inspection semiconductor',
            'wafer map defect classification semiconductor',
        ],
    },
]

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)
API_UA = "OpenAlexMetrologyCollector/1.0 (mailto:semiconductor.metrology@example.org)"

# Detected proxy (populated at runtime)
ACTIVE_PROXY: str | None = None


def detect_windows_proxy() -> str | None:
    for env_key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val if "://" in val else f"http://{val}"
    try:
        import winreg  # type: ignore

        with winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Internet Settings",
        ) as key:
            server, _ = winreg.QueryValueEx(key, "ProxyServer")
            server = str(server).strip()
            if server:
                if "=" in server:
                    for part in server.split(";"):
                        if part.lower().startswith("https="):
                            server = part.split("=", 1)[1]
                            break
                        if part.lower().startswith("http="):
                            server = part.split("=", 1)[1]
                return server if "://" in server else f"http://{server}"
    except Exception:
        pass
    return None


def probe_network_proxy() -> str | None:
    """Test direct connectivity first; fall back to configured Windows proxy if direct fails."""
    test_url = "https://export.arxiv.org/api/query?search_query=all:ellipsometry&max_results=1"

    def try_probe(proxy: str | None) -> bool:
        cmd = [
            "curl.exe",
            "-sS",
            "-L",
            "--tls-max", "1.2",
            "--ssl-no-revoke",
            "--connect-timeout", "5",
            "--max-time", "10",
            "-o", os.devnull,
            "-w", "%{http_code}",
        ]
        if proxy:
            cmd += ["-x", proxy]
        cmd.append(test_url)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=14, check=False)
            code = proc.stdout.decode("ascii", errors="ignore").strip()
            return proc.returncode == 0 and code.startswith("2")
        except Exception:
            return False

    if try_probe(None):
        return None
    win_proxy = detect_windows_proxy()
    if win_proxy and try_probe(win_proxy):
        return win_proxy
    return win_proxy


def curl_fetch_text(
    url: str,
    timeout: int = 25,
    accept: str = "application/json",
    user_agent: str = API_UA,
    retries: int = 3,
) -> tuple[int, str]:
    """Return (http_status_code, body_text)."""
    marker = "\n__HTTP_STATUS__:"
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--tls-max", "1.2",
        "--ssl-no-revoke",
        "--connect-timeout", "12",
        "--max-time", str(timeout),
        "-A", user_agent,
        "-H", f"Accept: {accept}",
        "-w", f"{marker}%{{http_code}}",
    ]
    if ACTIVE_PROXY:
        cmd += ["-x", ACTIVE_PROXY]
    cmd.append(url)

    last_code = 0
    last_body = ""
    for attempt in range(retries):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10, check=False)
            raw = proc.stdout.decode("utf-8", errors="replace")
            if marker in raw:
                body, code_str = raw.rsplit(marker, 1)
                try:
                    code = int(code_str.strip())
                except ValueError:
                    code = 0
                last_code, last_body = code, body
                if code == 200 and body.strip():
                    return code, body
                if code in (400, 401, 403, 404, 429):
                    return code, body
        except Exception:
            pass
        time.sleep(1.2 * (attempt + 1))
    return last_code, last_body


def normalize_arxiv_pdf(url: str) -> str | None:
    m = re.search(
        r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}(?:v\d+)?|[a-z\-]+/[0-9]{7}(?:v\d+)?)",
        url,
        re.I,
    )
    if m:
        return f"https://arxiv.org/pdf/{m.group(1)}.pdf"
    return None


def extract_openalex_urls(work: dict[str, Any]) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add(u: Any) -> None:
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not u.startswith(("http://", "https://")):
            return
        if u not in seen:
            seen.add(u)
            urls.append(u)

    best_oa = work.get("best_oa_location") or {}
    primary = work.get("primary_location") or {}
    add(best_oa.get("pdf_url"))
    add(primary.get("pdf_url"))
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            add(loc.get("pdf_url"))

    ids = work.get("ids") or {}
    pmcid = str(ids.get("pmcid") or "")
    m_pmc = re.search(r"(PMC\d+)", pmcid, re.I)
    if m_pmc:
        add(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={m_pmc.group(1).upper()}&blobtype=pdf")

    landings = [
        best_oa.get("landing_page_url"),
        primary.get("landing_page_url"),
        (work.get("open_access") or {}).get("oa_url"),
    ]
    for loc in work.get("locations") or []:
        if isinstance(loc, dict):
            landings.append(loc.get("landing_page_url"))

    for lu in landings:
        if not isinstance(lu, str):
            continue
        if "arxiv.org" in lu.lower():
            apdf = normalize_arxiv_pdf(lu)
            if apdf:
                add(apdf)
        elif "mdpi.com/" in lu.lower() and "/pdf" not in lu.lower():
            add(lu.rstrip("/") + "/pdf")
        elif ("hal.science/" in lu.lower() or "hal.archives-ouvertes.fr/" in lu.lower()) and not lu.endswith("/document"):
            add(lu.rstrip("/") + "/document")

    add((work.get("open_access") or {}).get("oa_url"))
    return urls[:5]


def sanitize_filename(tag: str, source: str, item_id: str, year: Any, title: str) -> str:
    clean_id = re.sub(r"[^A-Za-z0-9_-]", "", item_id.rstrip("/").split("/")[-1])[:24] or "doc"
    yr = re.sub(r"[^0-9]", "", str(year or ""))[:4] or "0000"
    slug = re.sub(r"[^A-Za-z0-9]+", "_", (title or "paper").lower()).strip("_")[:56] or "paper"
    return f"{tag}_{source}_{clean_id}_{yr}_{slug}.pdf"


def query_openalex_primary(
    seen_ids: set[str],
    seen_urls: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the 4 required OpenAlex queries (pages 1-3, per-page=50)."""
    per_query_lists: list[list[dict[str, Any]]] = []
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    meta: dict[str, Any] = {
        "endpoint": OPENALEX_API,
        "filter": OPENALEX_FILTER,
        "pages": list(PRIMARY_PAGES),
        "per_page": PER_PAGE,
        "status": "ok",
        "rate_limit_detail": None,
        "queries": [],
    }
    budget_exhausted = False

    for tag, q in PRIMARY_QUERIES:
        q_items: list[dict[str, Any]] = []
        raw_count = 0
        pages_ok = 0

        for page in PRIMARY_PAGES:
            if budget_exhausted:
                break
            params: dict[str, str] = {
                "search": q,
                "filter": OPENALEX_FILTER,
                "per-page": str(PER_PAGE),
                "page": str(page),
            }
            if api_key:
                params["api_key"] = api_key
            url = f"{OPENALEX_API}?{urllib.parse.urlencode(params)}"
            code, body = curl_fetch_text(url, timeout=25, retries=2)

            if code == 429:
                meta["status"] = "rate_limited_429"
                try:
                    err_obj = json.loads(body)
                except Exception:
                    err_obj = {"raw": body[:400]}
                meta["rate_limit_detail"] = err_obj
                print(
                    f"[OpenAlex] HTTP 429 on {tag} p{page}: "
                    f"{err_obj.get('reason') or err_obj.get('message', '')[:140]}",
                    flush=True,
                )
                if isinstance(err_obj, dict) and err_obj.get("reason") == "daily_budget":
                    budget_exhausted = True
                    break
                time.sleep(2.0)
                continue

            if code != 200 or not body:
                print(f"[OpenAlex] {tag} p{page}: HTTP {code}", flush=True)
                continue

            try:
                data = json.loads(body)
            except Exception:
                continue

            results = data.get("results") or []
            pages_ok += 1
            raw_count += len(results)

            for w in results:
                wid = w.get("id") or ""
                if wid and wid in seen_ids:
                    continue
                cands = [u for u in extract_openalex_urls(w) if u not in seen_urls]
                if not cands:
                    continue
                if wid:
                    seen_ids.add(wid)
                for u in cands:
                    seen_urls.add(u)
                q_items.append(
                    {
                        "tag": tag,
                        "source": "openalex",
                        "item_id": wid.rstrip("/").split("/")[-1],
                        "title": w.get("display_name") or w.get("title") or "",
                        "year": w.get("publication_year"),
                        "doi": w.get("doi"),
                        "query": q,
                        "candidate_urls": cands,
                    }
                )
            if len(results) < PER_PAGE:
                break
            time.sleep(0.15)

        per_query_lists.append(q_items)
        meta["queries"].append(
            {
                "tag": tag,
                "query": q,
                "pages_succeeded": pages_ok,
                "raw_results": raw_count,
                "unique_candidates": len(q_items),
            }
        )
        print(f"[OpenAlex] {tag}: {raw_count} raw -> {len(q_items)} candidates", flush=True)

    interleaved: list[dict[str, Any]] = []
    max_len = max((len(lst) for lst in per_query_lists), default=0)
    for i in range(max_len):
        for lst in per_query_lists:
            if i < len(lst):
                interleaved.append(lst[i])
    return interleaved, meta


def fetch_hal_candidates(tag: str, query: str, rows: int = 80, english_only: bool = True) -> list[dict[str, Any]]:
    params = [
        ("q", query),
        ("fq", "submitType_s:file"),
        ("fl", "halId_s,title_s,producedDateY_i,fileMain_s,doiId_s,language_s"),
        ("rows", str(rows)),
        ("wt", "json"),
    ]
    if english_only:
        params.append(("fq", "language_s:en"))
    url = "https://api.archives-ouvertes.fr/search/?" + urllib.parse.urlencode(params)
    code, body = curl_fetch_text(url, timeout=25, retries=3)
    if code != 200:
        return []
    try:
        docs = json.loads(body).get("response", {}).get("docs", [])
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for d in docs:
        pdf_url = d.get("fileMain_s")
        hid = d.get("halId_s") or ""
        if not pdf_url and hid:
            pdf_url = f"https://hal.science/{hid}/document"
        if not pdf_url:
            continue
        title_val = d.get("title_s")
        title = title_val[0] if isinstance(title_val, list) and title_val else str(title_val or "")
        out.append(
            {
                "tag": tag,
                "source": "hal",
                "item_id": hid,
                "title": title,
                "year": d.get("producedDateY_i"),
                "doi": d.get("doiId_s"),
                "query": query,
                "candidate_urls": [pdf_url],
            }
        )
    return out


def fetch_epmc_candidates(tag: str, query: str, page_size: int = 75) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "query": query,
            "format": "json",
            "resultType": "core",
            "pageSize": str(page_size),
        }
    )
    url = f"https://www.ebi.ac.uk/europepmc/webservices/rest/search?{params}"
    code, body = curl_fetch_text(url, timeout=25, retries=3)
    if code != 200:
        return []
    try:
        results = json.loads(body).get("resultList", {}).get("result", [])
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for r in results:
        pmcid = r.get("pmcid") or ""
        cands: list[str] = []
        if pmcid:
            cands.append(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={pmcid}&blobtype=pdf")
        for ft in (r.get("fullTextUrlList") or {}).get("fullTextUrl") or []:
            if isinstance(ft, dict) and ft.get("documentStyle") == "pdf" and ft.get("url"):
                u = ft["url"]
                if u not in cands:
                    cands.append(u)
        if not cands:
            continue
        out.append(
            {
                "tag": tag,
                "source": "epmc",
                "item_id": pmcid or r.get("id") or "epmc",
                "title": r.get("title") or "",
                "year": r.get("pubYear"),
                "doi": r.get("doi"),
                "query": query,
                "candidate_urls": cands[:3],
            }
        )
    return out


def fetch_arxiv_candidates(tag: str, query: str, max_results: int = 60) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "search_query": query,
            "start": "0",
            "max_results": str(max_results),
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
    )
    url = f"https://export.arxiv.org/api/query?{params}"
    code, body = curl_fetch_text(url, timeout=25, accept="application/atom+xml,text/xml", retries=3)
    if code != 200 or not body:
        return []
    try:
        root = ET.fromstring(body)
    except Exception:
        return []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    out: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ns):
        id_el = entry.find("atom:id", ns)
        title_el = entry.find("atom:title", ns)
        pub_el = entry.find("atom:published", ns)
        if id_el is None or not id_el.text:
            continue
        raw_id = id_el.text.strip()
        pdf_url = normalize_arxiv_pdf(raw_id)
        if not pdf_url:
            continue
        short_id = raw_id.rstrip("/").split("/")[-1]
        year = (pub_el.text or "")[:4] if pub_el is not None else ""
        title = re.sub(r"\s+", " ", (title_el.text or "")).strip() if title_el is not None else ""
        out.append(
            {
                "tag": tag,
                "source": "arxiv",
                "item_id": short_id,
                "title": title,
                "year": year,
                "doi": None,
                "query": query,
                "candidate_urls": [pdf_url],
            }
        )
    return out


def fetch_zenodo_candidates(tag: str, query: str, size: int = 40) -> list[dict[str, Any]]:
    params = urllib.parse.urlencode(
        {
            "q": query,
            "size": str(size),
            "access_right": "open",
            "type": "publication",
        }
    )
    url = f"https://zenodo.org/api/records?{params}"
    code, body = curl_fetch_text(url, timeout=25, retries=3)
    if code != 200:
        return []
    try:
        hits = json.loads(body).get("hits", {}).get("hits", [])
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for h in hits:
        files = h.get("files") or []
        pdf_urls = []
        for f in files:
            key = str(f.get("key") or "")
            if key.lower().endswith(".pdf"):
                dl = (f.get("links") or {}).get("self")
                if dl:
                    pdf_urls.append(dl)
        if not pdf_urls:
            continue
        meta = h.get("metadata") or {}
        pub_date = str(meta.get("publication_date") or "")
        out.append(
            {
                "tag": tag,
                "source": "zenodo",
                "item_id": f"z{h.get('id')}",
                "title": meta.get("title") or "",
                "year": pub_date[:4],
                "doi": meta.get("doi"),
                "query": query,
                "candidate_urls": pdf_urls[:2],
            }
        )
    return out


def collect_fallback_candidates(
    seen_ids: set[str],
    seen_urls: set[str],
    include_non_en_hal: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Gather balanced candidates across HAL, EuropePMC, arXiv, Zenodo for all 4 metrology pillars."""
    pillar_buckets: dict[str, list[dict[str, Any]]] = {s["tag"]: [] for s in FALLBACK_SPECS}
    source_counts: dict[str, int] = {"hal": 0, "epmc": 0, "arxiv": 0, "zenodo": 0}

    def add_unique(tag: str, items: list[dict[str, Any]]) -> int:
        added = 0
        for it in items:
            uid = f"{it['source']}:{it['item_id']}"
            if uid in seen_ids:
                continue
            urls = [u for u in it["candidate_urls"] if u not in seen_urls]
            if not urls:
                continue
            seen_ids.add(uid)
            for u in urls:
                seen_urls.add(u)
            it["candidate_urls"] = urls
            pillar_buckets[tag].append(it)
            source_counts[it["source"]] = source_counts.get(it["source"], 0) + 1
            added += 1
        return added

    for spec in FALLBACK_SPECS:
        tag = spec["tag"]
        src_lists: list[list[dict[str, Any]]] = []

        hal_all: list[dict[str, Any]] = []
        for q in spec["hal_queries"]:
            hal_all.extend(fetch_hal_candidates(tag, q, rows=70, english_only=not include_non_en_hal))
        src_lists.append(hal_all)

        epmc_all: list[dict[str, Any]] = []
        for q in spec["epmc_queries"]:
            epmc_all.extend(fetch_epmc_candidates(tag, q, page_size=75))
        src_lists.append(epmc_all)

        arxiv_all: list[dict[str, Any]] = []
        for q in spec["arxiv_queries"]:
            arxiv_all.extend(fetch_arxiv_candidates(tag, q, max_results=50))
            time.sleep(0.5)
        src_lists.append(arxiv_all)

        zenodo_all: list[dict[str, Any]] = []
        for q in spec["zenodo_queries"]:
            zenodo_all.extend(fetch_zenodo_candidates(tag, q, size=35))
        src_lists.append(zenodo_all)

        # Interleave sources within each pillar
        interleaved_pillar: list[dict[str, Any]] = []
        mlen = max((len(x) for x in src_lists), default=0)
        for i in range(mlen):
            for sl in src_lists:
                if i < len(sl):
                    interleaved_pillar.append(sl[i])

        added = add_unique(tag, interleaved_pillar)
        print(
            f"[Fallback:{tag}] Collected {added} unique candidates "
            f"(HAL={len(hal_all)}, EPMC={len(epmc_all)}, arXiv={len(arxiv_all)}, Zenodo={len(zenodo_all)})",
            flush=True,
        )

    # Interleave across the 4 pillars round-robin
    tags = [s["tag"] for s in FALLBACK_SPECS]
    combined: list[dict[str, Any]] = []
    max_len = max((len(pillar_buckets[t]) for t in tags), default=0)
    for i in range(max_len):
        for t in tags:
            if i < len(pillar_buckets[t]):
                combined.append(pillar_buckets[t][i])

    return combined, source_counts


def verify_and_hash_pdf(path: Path) -> tuple[bool, int, str]:
    try:
        size = path.stat().st_size
        if size < MIN_PDF_BYTES or size > MAX_PDF_BYTES:
            return False, size, ""
        with path.open("rb") as f:
            head = f.read(1024)
            if b"%PDF-" not in head[:64]:
                return False, size, ""
            h = hashlib.sha256()
            h.update(head)
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return True, size, h.hexdigest()
    except Exception:
        return False, 0, ""


def download_via_curl(url: str, dest: Path) -> bool:
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--fail",
        "--tls-max", "1.2",
        "--ssl-no-revoke",
        "--connect-timeout", "12",
        "--max-time", "55",
        "--max-filesize", str(MAX_PDF_BYTES),
        "--max-redirs", "10",
        "-A", USER_AGENT,
        "-H", "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
        "-o", str(dest),
    ]
    if ACTIVE_PROXY:
        cmd += ["-x", ACTIVE_PROXY]
    cmd.append(url)

    for attempt in range(2):
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=65, check=False)
            if proc.returncode == 0 and dest.exists() and dest.stat().st_size >= MIN_PDF_BYTES:
                return True
        except Exception:
            pass
        if dest.exists():
            try:
                dest.unlink()
            except OSError:
                pass
        if attempt == 0:
            time.sleep(0.8)
    return False


def scan_existing_pdfs(target_dir: Path) -> tuple[set[str], int, list[dict[str, Any]]]:
    seen_hashes: set[str] = set()
    total_bytes = 0
    records: list[dict[str, Any]] = []
    for p in sorted(target_dir.glob("*.pdf")):
        ok, size, sha = verify_and_hash_pdf(p)
        if not ok or sha in seen_hashes:
            try:
                p.unlink()
            except OSError:
                pass
            continue
        seen_hashes.add(sha)
        total_bytes += size
        records.append(
            {
                "filename": p.name,
                "size_bytes": size,
                "sha256": sha,
                "preexisting": True,
            }
        )
    for p in target_dir.glob("*.part"):
        try:
            p.unlink()
        except OSError:
            pass
    return seen_hashes, total_bytes, records


def main() -> int:
    global ACTIVE_PROXY
    start_time = time.time()
    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    ACTIVE_PROXY = probe_network_proxy()
    print(f"[Init] Network proxy: {ACTIVE_PROXY or 'direct'}", flush=True)

    seen_hashes, total_bytes, file_records = scan_existing_pdfs(TARGET_DIR)
    print(
        f"[Init] Target dir: {TARGET_DIR} | Preexisting: {len(file_records)} PDFs "
        f"({total_bytes / (1024 * 1024):.2f} MiB)",
        flush=True,
    )

    lock = threading.Lock()
    stop_event = threading.Event()
    if total_bytes >= TARGET_BYTES:
        stop_event.set()

    counters = {
        "attempted": 0,
        "downloaded": 0,
        "duplicates_skipped": 0,
        "failed_or_non_pdf": 0,
        "skipped_after_target": 0,
    }
    by_pillar: dict[str, dict[str, int]] = {}
    by_source: dict[str, dict[str, int]] = {}

    def process_item(idx: int, item: dict[str, Any]) -> str:
        if stop_event.is_set():
            with lock:
                counters["skipped_after_target"] += 1
            return "stopped"

        with lock:
            counters["attempted"] += 1

        tid = threading.get_ident()
        tmp_path = TARGET_DIR / f".tmp_{idx}_{tid}.part"

        try:
            for url in item["candidate_urls"]:
                if stop_event.is_set():
                    return "stopped"

                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass

                if not download_via_curl(url, tmp_path):
                    continue

                ok_pdf, size, sha = verify_and_hash_pdf(tmp_path)
                if not ok_pdf:
                    continue

                final_name = sanitize_filename(
                    item["tag"], item["source"], item["item_id"], item["year"], item["title"]
                )
                final_path = TARGET_DIR / final_name

                with lock:
                    nonlocal total_bytes
                    if sha in seen_hashes:
                        counters["duplicates_skipped"] += 1
                        return "duplicate"
                    if total_bytes >= TARGET_BYTES:
                        stop_event.set()
                        counters["skipped_after_target"] += 1
                        return "stopped"

                    if final_path.exists():
                        final_name = f"{final_path.stem}_{sha[:8]}.pdf"
                        final_path = TARGET_DIR / final_name

                    os.replace(tmp_path, final_path)
                    seen_hashes.add(sha)
                    total_bytes += size
                    counters["downloaded"] += 1

                    pstat = by_pillar.setdefault(item["tag"], {"files": 0, "bytes": 0})
                    pstat["files"] += 1
                    pstat["bytes"] += size

                    sstat = by_source.setdefault(item["source"], {"files": 0, "bytes": 0})
                    sstat["files"] += 1
                    sstat["bytes"] += size

                    file_records.append(
                        {
                            "filename": final_name,
                            "pillar": item["tag"],
                            "source": item["source"],
                            "item_id": item["item_id"],
                            "doi": item.get("doi"),
                            "title": item["title"],
                            "year": item["year"],
                            "source_url": url,
                            "size_bytes": size,
                            "sha256": sha,
                        }
                    )

                    mb_now = total_bytes / (1024 * 1024)
                    if counters["downloaded"] % 10 == 0 or total_bytes >= TARGET_BYTES:
                        print(
                            f"[Progress] {len(file_records)} PDFs | {mb_now:.2f} MiB / "
                            f"{TARGET_BYTES / (1024 * 1024):.0f} MiB "
                            f"(attempted={counters['attempted']}, failed={counters['failed_or_non_pdf']}, "
                            f"dups={counters['duplicates_skipped']})",
                            flush=True,
                        )

                    if total_bytes >= TARGET_BYTES:
                        stop_event.set()
                    return "downloaded"

            with lock:
                counters["failed_or_non_pdf"] += 1
            return "failed"
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    def run_wave(name: str, items: list[dict[str, Any]]) -> None:
        if not items or stop_event.is_set():
            return
        print(f"[Wave:{name}] Downloading from {len(items)} candidates (workers={MAX_WORKERS})...", flush=True)
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = [ex.submit(process_item, i, it) for i, it in enumerate(items)]
            for fut in as_completed(futures):
                try:
                    fut.result()
                except Exception:
                    pass
                if stop_event.is_set():
                    for f in futures:
                        f.cancel()

    seen_ids: set[str] = set()
    seen_urls: set[str] = set()
    total_candidates = 0

    # Wave 1: OpenAlex primary 4 queries (pages 1-3, per-page=50)
    openalex_meta: dict[str, Any] = {}
    if not stop_event.is_set():
        oa_items, openalex_meta = query_openalex_primary(seen_ids, seen_urls)
        total_candidates += len(oa_items)
        run_wave("openalex_primary", oa_items)

    # Wave 2: Multi-source OA fallback (English HAL + EuropePMC + arXiv + Zenodo) if < 250 MiB
    fallback_counts: dict[str, int] = {}
    if not stop_event.is_set():
        print(
            f"[Fallback] Current total {total_bytes / (1024 * 1024):.2f} MiB < 250 MiB; "
            f"querying OA scholarly APIs (HAL, EuropePMC, arXiv, Zenodo)...",
            flush=True,
        )
        fb_items, fallback_counts = collect_fallback_candidates(
            seen_ids, seen_urls, include_non_en_hal=False
        )
        total_candidates += len(fb_items)
        run_wave("oa_fallback_en", fb_items)

    # Wave 3: Include all-language HAL theses/papers (e.g. CEA-Leti Grenoble PhD theses) if still < 250 MiB
    if not stop_event.is_set():
        print(
            f"[Fallback-2] Current total {total_bytes / (1024 * 1024):.2f} MiB < 250 MiB; "
            f"expanding HAL search across all languages...",
            flush=True,
        )
        fb2_items, fb2_counts = collect_fallback_candidates(
            seen_ids, seen_urls, include_non_en_hal=True
        )
        for k, v in fb2_counts.items():
            fallback_counts[k] = fallback_counts.get(k, 0) + v
        total_candidates += len(fb2_items)
        run_wave("oa_fallback_all_hal", fb2_items)

    # Clean up any leftover .part files
    for p in TARGET_DIR.glob("*.part"):
        try:
            p.unlink()
        except OSError:
            pass

    # Final ground-truth verification on disk
    disk_pdfs = sorted(TARGET_DIR.glob("*.pdf"))
    disk_bytes = sum(p.stat().st_size for p in disk_pdfs)
    elapsed = round(time.time() - start_time, 2)

    report = {
        "agent": "agentK_metrology",
        "topic": "Semiconductor Inline Metrology (CD-SEM, Scatterometry/OCD, Spectroscopic Ellipsometry, XRR/XPS, AFM, Optical & E-Beam Wafer Inspection)",
        "target_dir": str(TARGET_DIR),
        "target_mib": round(TARGET_BYTES / (1024 * 1024), 2),
        "network_proxy_used": ACTIVE_PROXY or "direct",
        "openalex": openalex_meta,
        "fallback_candidates_by_source": fallback_counts,
        "summary": {
            "file_count": len(disk_pdfs),
            "total_bytes": disk_bytes,
            "total_mib": round(disk_bytes / (1024 * 1024), 2),
            "total_mb": round(disk_bytes / 1_000_000, 2),
            "candidates_collected": total_candidates,
            "attempted": counters["attempted"],
            "downloaded": counters["downloaded"],
            "duplicates_skipped": counters["duplicates_skipped"],
            "failed_or_non_pdf": counters["failed_or_non_pdf"],
            "elapsed_seconds": elapsed,
        },
        "by_pillar": {
            k: {"files": v["files"], "mib": round(v["bytes"] / (1024 * 1024), 2)}
            for k, v in by_pillar.items()
        },
        "by_source": {
            k: {"files": v["files"], "mib": round(v["bytes"] / (1024 * 1024), 2)}
            for k, v in by_source.items()
        },
        "files": file_records,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[Done] Saved {len(disk_pdfs)} verified unique PDFs | "
        f"{disk_bytes / (1024 * 1024):.2f} MiB ({disk_bytes / 1_000_000:.2f} MB) | "
        f"Elapsed: {elapsed}s | Report: {REPORT_PATH}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
