import collections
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

import requests

TARGET_DIR = Path(r"./data\03_domain_textbooks_papers\15_specialty_bcd_eflash_cis_sic")
REPORT_PATH = TARGET_DIR / "_agentN_report.json"

OPENALEX_API = "https://api.openalex.org/works"
EPMC_API = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
HAL_API = "https://api.archives-ouvertes.fr/search/"
ARXIV_API = "https://export.arxiv.org/api/query"

MAILTO = "semifab_corpus_agentN@example.org"
API_HEADERS = {
    "User-Agent": f"SemiconductorFabRAGCorpus-AgentN/1.0 (mailto:{MAILTO})",
    "Accept": "application/json",
}
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36"

OPENALEX_QUERIES = [
    (
        "bcd_ldmos",
        "BCD LDMOS high voltage CMOS foundry process fabrication",
    ),
    (
        "eflash_nvm",
        "embedded flash eFlash RRAM MRAM non-volatile memory CMOS foundry",
    ),
    (
        "cis_bsi_pixel",
        "CMOS image sensor CIS backside illumination pixel fabrication dark current",
    ),
    (
        "rfsoi_sic_gan",
        "RF-SOI SiC GaN power semiconductor wafer fabrication epitaxy",
    ),
]

# Same-domain open-access queries for Europe PMC, HAL, and arXiv
# used when OpenAlex returns HTTP 429 daily IP budget exhaustion or falls short of 250 MB.
EPMC_QUERIES = [
    (
        "bcd_ldmos",
        'OPEN_ACCESS:Y AND ("LDMOS" OR "BCD process" OR "lateral DMOS" OR "RESURF") AND ("CMOS" OR "high voltage" OR "breakdown" OR "power IC")',
    ),
    (
        "eflash_nvm",
        'OPEN_ACCESS:Y AND ("embedded flash" OR "RRAM" OR "ReRAM" OR "STT-MRAM" OR "SONOS") AND ("CMOS" OR "foundry" OR "non-volatile memory")',
    ),
    (
        "cis_bsi_pixel",
        'OPEN_ACCESS:Y AND ("CMOS image sensor" OR "pinned photodiode") AND ("backside illumination" OR "dark current" OR "pixel")',
    ),
    (
        "rfsoi_sic_gan",
        'OPEN_ACCESS:Y AND ("RF-SOI" OR "SiC MOSFET" OR "GaN HEMT" OR "GaN-on-Si") AND ("epitaxy" OR "fabrication" OR "wafer" OR "substrate")',
    ),
]

HAL_QUERIES = [
    (
        "bcd_ldmos",
        '(LDMOS OR "BCD" OR "RESURF" OR "lateral DMOS") AND (CMOS OR "high voltage" OR "power IC" OR "breakdown")',
    ),
    (
        "eflash_nvm",
        '("embedded flash" OR eFlash OR RRAM OR OxRAM OR "STT-MRAM" OR MRAM OR SONOS) AND (CMOS OR foundry OR "non-volatile")',
    ),
    (
        "cis_bsi_pixel",
        '("CMOS image sensor" OR "backside illumination" OR "pinned photodiode") AND (pixel OR "dark current" OR SPAD)',
    ),
    (
        "rfsoi_sic_gan",
        '("RF-SOI" OR "trap-rich" OR "SiC MOSFET" OR "GaN HEMT" OR "GaN-on-Si") AND (epitaxy OR wafer OR fabrication OR substrate)',
    ),
]

ARXIV_QUERIES = [
    (
        "bcd_ldmos",
        '(all:LDMOS OR all:DMOS OR all:"high-voltage CMOS" OR all:"power IC" OR all:BiCMOS OR all:RESURF) AND (all:CMOS OR all:MOSFET OR all:breakdown OR all:silicon)',
    ),
    (
        "eflash_nvm",
        '(all:RRAM OR all:"STT-MRAM" OR all:"embedded flash") AND all:CMOS AND (all:fabrication OR all:foundry OR all:integration)',
    ),
    (
        "cis_bsi_pixel",
        'all:"CMOS image sensor" AND (all:pixel OR all:"dark current" OR all:backside OR all:SPAD)',
    ),
    (
        "rfsoi_sic_gan",
        '(all:"SiC MOSFET" OR all:"GaN HEMT" OR all:"RF-SOI") AND (all:epitaxy OR all:fabrication OR all:wafer)',
    ),
]

TAGS = [tag for tag, _ in OPENALEX_QUERIES]

MIN_PDF_BYTES = 25 * 1024
MAX_SINGLE_PDF_BYTES = 25 * 1024 * 1024
TARGET_TOTAL_BYTES = 250 * 1024 * 1024
HARD_MAX_BYTES = 278 * 1024 * 1024
MIN_PER_QUERY_BYTES = 20 * 1024 * 1024
PER_QUERY_BALANCED_BYTES = 66 * 1024 * 1024
PAGES_PER_QUERY = 3
PER_PAGE = 50
WORKERS = 8


def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.exists() or not path.is_file():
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


def safe_slug(text: str, max_len: int = 50) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", (text or "paper").strip()).strip("_")[:max_len]
    return s or "paper"


def extract_openalex_pdf_urls(work: dict) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()

    def add_url(u: str | None) -> None:
        if not u or not isinstance(u, str):
            return
        u = u.strip()
        if not u.startswith("http"):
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
    pmcid_raw = (work.get("ids") or {}).get("pmcid") or ""
    m_pmc = re.search(r"(PMC\d+)", str(pmcid_raw), re.IGNORECASE)
    if m_pmc:
        add_url(f"https://europepmc.org/backend/ptpmcrender.fcgi?accid={m_pmc.group(1).upper()}&blobtype=pdf")
    return urls


def fetch_text_resilient(
    session: requests.Session,
    url: str,
    params: dict | None = None,
    timeout: int = 30,
    accept: str = "application/json",
) -> tuple[int, str]:
    full_url = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    headers = {"User-Agent": API_HEADERS["User-Agent"], "Accept": accept}

    for attempt in range(4):
        if attempt % 2 == 0:
            try:
                r = session.get(url, params=params, headers=headers, timeout=timeout)
                return r.status_code, r.text
            except Exception as e:
                if attempt == 3:
                    print(f"  [WARN] requests err on {url}: {str(e)[:100]}", flush=True)
        else:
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
                headers["User-Agent"],
                "-H",
                f"Accept: {accept}",
                "-w",
                "\n%{http_code}",
                full_url,
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
                if proc.returncode == 0 and proc.stdout:
                    raw = proc.stdout.decode("utf-8", errors="replace")
                    body, _, code_s = raw.rpartition("\n")
                    code = int(code_s.strip()) if code_s.strip().isdigit() else 0
                    return code, body
            except Exception as e:
                if attempt == 3:
                    print(f"  [WARN] curl err on {url}: {str(e)[:100]}", flush=True)
        time.sleep(1.2 * (attempt + 1))
    return 0, ""


def index_existing_target_pdfs() -> tuple[set[str], set[str], list[dict], int, dict[str, int]]:
    """Index any pre-existing valid PDFs inside TARGET_DIR only."""
    seen_sha: set[str] = set()
    seen_ids: set[str] = set()
    records: list[dict] = []
    total_bytes = 0
    per_query_bytes: dict[str, int] = {tag: 0 for tag in TAGS}
    id_re = re.compile(r"(W\d{6,}|PMC\d+|hal-\d+|tel-\d+|arxiv_\d{4}\.\d+)", re.IGNORECASE)

    for pdf_path in sorted(TARGET_DIR.glob("*.pdf")):
        if not is_valid_pdf(pdf_path):
            pdf_path.unlink(missing_ok=True)
            continue
        h = sha256_file(pdf_path)
        if h in seen_sha:
            pdf_path.unlink(missing_ok=True)
            continue
        seen_sha.add(h)
        sz = pdf_path.stat().st_size
        total_bytes += sz
        m = id_re.search(pdf_path.name)
        if m:
            seen_ids.add(m.group(1))
        matched_tag = "unknown"
        for tag in TAGS:
            if pdf_path.name.startswith(tag + "_"):
                matched_tag = tag
                per_query_bytes[tag] += sz
                break
        inferred_source = "openalex" if re.search(r"_W\d{6,}_", pdf_path.name) else ("arxiv" if "_arxiv_" in pdf_path.name.lower() else "preexisting")
        records.append(
            {
                "query_tag": matched_tag,
                "source": inferred_source,
                "filename": pdf_path.name,
                "size_bytes": sz,
                "sha256": h,
                "preexisting": True,
            }
        )

    print(
        f"Indexed {len(records)} existing valid PDFs in {TARGET_DIR.name} "
        f"({total_bytes / 1048576:.2f} MB).",
        flush=True,
    )
    return seen_sha, seen_ids, records, total_bytes, per_query_bytes


def query_openalex(
    session: requests.Session,
    seen_ids: set[str],
    seen_urls: set[str],
) -> tuple[dict[str, list[dict]], bool, str]:
    print(f"=== Querying OpenAlex API (pages 1-{PAGES_PER_QUERY}, per-page={PER_PAGE}) ===", flush=True)
    by_query: dict[str, list[dict]] = {tag: [] for tag in TAGS}
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    budget_exhausted = False
    note = "ok"

    for tag, query in OPENALEX_QUERIES:
        if budget_exhausted:
            break
        added = 0
        for page in range(1, PAGES_PER_QUERY + 1):
            params = {
                "search": query,
                "filter": "is_oa:true,has_fulltext:true",
                "per-page": PER_PAGE,
                "page": page,
                "mailto": MAILTO,
                "select": "id,doi,ids,title,publication_year,cited_by_count,best_oa_location,primary_location,locations,open_access",
            }
            if api_key:
                params["api_key"] = api_key

            code, body = fetch_text_resilient(session, OPENALEX_API, params=params, timeout=25)
            if code == 429:
                if "Insufficient budget" in body or "daily budget" in body:
                    budget_exhausted = True
                    note = f"OpenAlex HTTP 429 daily IP budget exhausted: {body[:200]}"
                    print(f"  [WARN] {note}", flush=True)
                    break
                time.sleep(3.0)
                continue
            if code != 200 or not body:
                print(f"  [WARN] OpenAlex {tag} p{page}: HTTP {code}", flush=True)
                break
            try:
                data = json.loads(body)
            except Exception:
                break
            results = data.get("results") or []
            if not results:
                break
            for w in results:
                wid = (w.get("id") or "").split("/")[-1]
                if not wid or wid in seen_ids:
                    continue
                urls = [u for u in extract_openalex_pdf_urls(w) if u not in seen_urls]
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
            if len(results) < PER_PAGE:
                break
            time.sleep(0.3)
        print(f"  [openalex:{tag}] queued={added}", flush=True)

    return by_query, budget_exhausted, note


def query_europepmc(
    session: requests.Session,
    seen_ids: set[str],
    seen_urls: set[str],
) -> dict[str, list[dict]]:
    print("=== Querying Europe PMC OA API ===", flush=True)
    by_query: dict[str, list[dict]] = {tag: [] for tag in TAGS}

    for tag, query in EPMC_QUERIES:
        added = 0
        cursor = "*"
        for _page in range(2):
            params = {
                "query": query,
                "format": "json",
                "pageSize": 100,
                "resultType": "core",
                "cursorMark": cursor,
            }
            code, body = fetch_text_resilient(session, EPMC_API, params=params, timeout=30)
            if code != 200 or not body:
                print(f"  [WARN] EPMC {tag}: HTTP {code}", flush=True)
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


def query_hal(
    session: requests.Session,
    seen_ids: set[str],
    seen_urls: set[str],
) -> dict[str, list[dict]]:
    print("=== Querying HAL Open Archive API (CEA-Leti / ST / CNRS / Theses) ===", flush=True)
    by_query: dict[str, list[dict]] = {tag: [] for tag in TAGS}

    for tag, query in HAL_QUERIES:
        added = 0
        params = {
            "q": query,
            "fq": "submitType_s:file",
            "fl": "halId_s,title_s,producedDateY_i,doiId_s,fileMain_s,docType_s",
            "rows": 80,
            "wt": "json",
        }
        code, body = fetch_text_resilient(session, HAL_API, params=params, timeout=30)
        if code != 200 or not body:
            print(f"  [WARN] HAL {tag}: HTTP {code}", flush=True)
            continue
        try:
            data = json.loads(body)
        except Exception:
            continue
        docs = (data.get("response") or {}).get("docs") or []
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
                    "pdf_urls": [file_url],
                    "filename": fname,
                }
            )
            added += 1
        print(f"  [hal:{tag}] queued={added}", flush=True)
        time.sleep(0.25)

    return by_query


def query_arxiv(
    session: requests.Session,
    seen_ids: set[str],
    seen_urls: set[str],
) -> dict[str, list[dict]]:
    print("=== Querying arXiv OA API ===", flush=True)
    by_query: dict[str, list[dict]] = {tag: [] for tag in TAGS}
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for tag, query in ARXIV_QUERIES:
        added = 0
        params = {
            "search_query": query,
            "start": 0,
            "max_results": 60,
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        code, body = fetch_text_resilient(
            session, ARXIV_API, params=params, timeout=30, accept="application/atom+xml"
        )
        if code != 200 or not body:
            print(f"  [WARN] arXiv {tag}: HTTP {code}", flush=True)
            continue
        try:
            root = ET.fromstring(body)
        except Exception:
            continue
        for entry in root.findall("atom:entry", ns):
            id_el = entry.find("atom:id", ns)
            title_el = entry.find("atom:title", ns)
            pub_el = entry.find("atom:published", ns)
            if id_el is None or not id_el.text:
                continue
            raw_id = id_el.text.strip().split("/")[-1]
            aid = f"arxiv_{raw_id.split('v')[0]}"
            pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
            if aid in seen_ids or pdf_url in seen_urls:
                continue
            seen_ids.add(aid)
            seen_urls.add(pdf_url)
            title = re.sub(r"\s+", " ", (title_el.text if title_el is not None and title_el.text else "paper")).strip()
            year = (pub_el.text[:4] if pub_el is not None and pub_el.text else "nd")
            fname = f"{tag}_{year}_{safe_slug(aid, 24)}_{safe_slug(title)}.pdf"
            by_query[tag].append(
                {
                    "source": "arxiv",
                    "query_tag": tag,
                    "query": query,
                    "work_id": aid,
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


def download_candidate_to_tmp(cand: dict, timeout: int = 55) -> tuple[bool, Path | None, str, str]:
    safe_wid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(cand["work_id"]))[:40]
    tmp = TARGET_DIR / f".tmp_{safe_wid}.part"
    last_err = "no urls"
    for url in cand["pdf_urls"][:3]:
        for extra_flags in ([], ["-4", "--http1.1"]):
            tmp.unlink(missing_ok=True)
            cmd = [
                "curl.exe",
                *extra_flags,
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
                proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 10)
                if proc.returncode != 0:
                    last_err = f"curl_rc_{proc.returncode}"
                    if proc.returncode in (28, 35, 52, 56) and not extra_flags:
                        continue
                    break
                out_text = proc.stdout.decode("utf-8", errors="replace").strip()
                lines = out_text.splitlines()
                code = lines[-1] if lines else "0"
                if not code.startswith("2"):
                    last_err = f"HTTP_{code}"
                    break
                if not is_valid_pdf(tmp):
                    sz = tmp.stat().st_size if tmp.exists() else 0
                    last_err = "too_large" if sz > MAX_SINGLE_PDF_BYTES else "not_pdf_or_small"
                    break
                return True, tmp, url, "ok"
            except subprocess.TimeoutExpired:
                last_err = "timeout"
                if not extra_flags:
                    continue
                break
            except Exception as e:
                last_err = f"exc:{type(e).__name__}"
                break
    tmp.unlink(missing_ok=True)
    return False, None, cand["pdf_urls"][0], last_err


def merge_pools_interleaved(pools: list[dict[str, list[dict]]]) -> dict[str, list[dict]]:
    merged: dict[str, list[dict]] = {tag: [] for tag in TAGS}
    for tag in TAGS:
        qs = [list(p.get(tag, [])) for p in pools]
        while any(qs):
            for q in qs:
                if q:
                    merged[tag].append(q.pop(0))
    return merged


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    seen_sha, seen_ids, records, total_bytes, per_query_bytes = index_existing_target_pdfs()
    global_seen_ids = set(seen_ids)
    global_seen_urls: set[str] = set()

    lock = threading.Lock()
    per_query_ok: dict[str, int] = {tag: 0 for tag in TAGS}
    for rec in records:
        tag = rec.get("query_tag", "")
        if tag in per_query_ok:
            per_query_ok[tag] += 1

    ok_new = 0
    fail_n = 0
    dup_n = 0
    skipped_cap_n = 0
    total_count = len(records)
    fail_reasons: collections.Counter[str] = collections.Counter()
    source_counts: collections.Counter[str] = collections.Counter()

    def run_pass(by_query: dict[str, list[dict]], per_query_byte_cap: int, label: str) -> None:
        nonlocal ok_new, fail_n, dup_n, skipped_cap_n, total_bytes, total_count
        queues = {tag: list(cands) for tag, cands in by_query.items()}
        ordered: list[dict] = []
        while any(queues.values()):
            for tag in TAGS:
                if queues[tag]:
                    ordered.append(queues[tag].pop(0))

        print(
            f"\n=== {label}: pool={len(ordered)}, "
            f"per_query_cap={per_query_byte_cap / 1048576:.1f} MB, "
            f"current={total_bytes / 1048576:.2f} MB / {TARGET_TOTAL_BYTES / 1048576:.0f} MB ===",
            flush=True,
        )
        used_wids: set[str] = set()

        batch_size = 16
        idx = 0
        while idx < len(ordered):
            with lock:
                if total_bytes >= TARGET_TOTAL_BYTES:
                    break
            batch: list[dict] = []
            while idx < len(ordered) and len(batch) < batch_size:
                c = ordered[idx]
                idx += 1
                with lock:
                    if per_query_bytes[c["query_tag"]] >= per_query_byte_cap:
                        continue
                batch.append(c)
                used_wids.add(c["work_id"])
            if not batch:
                break

            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                fut_map = {ex.submit(download_candidate_to_tmp, c, 55): c for c in batch}
                for fut in concurrent.futures.as_completed(fut_map):
                    c = fut_map[fut]
                    ok, tmp_path, used_url, msg = fut.result()
                    if not ok or tmp_path is None:
                        with lock:
                            fail_n += 1
                            fail_reasons[msg] += 1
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
                                or total_bytes + sz > HARD_MAX_BYTES
                                or per_query_bytes[c["query_tag"]] >= per_query_byte_cap
                            ):
                                tmp_path.unlink(missing_ok=True)
                                skipped_cap_n += 1
                                continue
                            dest = TARGET_DIR / c["filename"]
                            if dest.exists():
                                safe_wid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(c["work_id"]))[:30]
                                dest = TARGET_DIR / f"{c['query_tag']}_{c['year']}_{safe_wid}.pdf"
                            tmp_path.replace(dest)
                            seen_sha.add(h)
                            total_bytes += sz
                            per_query_bytes[c["query_tag"]] += sz
                            total_count += 1
                            ok_new += 1
                            per_query_ok[c["query_tag"]] += 1
                            source_counts[c["source"]] += 1
                            records.append(
                                {
                                    "source": c["source"],
                                    "query_tag": c["query_tag"],
                                    "query": c["query"],
                                    "work_id": c["work_id"],
                                    "doi": c["doi"],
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
                            fail_reasons["save_exc"] += 1

            pq_mb = {k: round(v / 1048576, 2) for k, v in per_query_bytes.items()}
            print(
                f"  Progress: files={total_count} (new={ok_new}, fail={fail_n}, dup={dup_n}, cap_skip={skipped_cap_n}), "
                f"size={total_bytes / 1048576:.2f} MB / {TARGET_TOTAL_BYTES / 1048576:.0f} MB, "
                f"per_query_mb={pq_mb}",
                flush=True,
            )

        for tag in by_query:
            by_query[tag] = [c for c in by_query[tag] if c["work_id"] not in used_wids]

    session = requests.Session()

    # Stage 1: Query OpenAlex API across the 4 exact queries (pages 1-3, per-page=50)
    oa_pool, openalex_exhausted, openalex_note = query_openalex(session, global_seen_ids, global_seen_urls)
    if any(oa_pool.values()):
        run_pass(oa_pool, PER_QUERY_BALANCED_BYTES, "OpenAlex Pass 1 (Balanced)")
        if total_bytes < TARGET_TOTAL_BYTES:
            run_pass(oa_pool, HARD_MAX_BYTES, "OpenAlex Pass 2 (Backfill)")

    # Stage 2: Open-access scholarly API fallback (Europe PMC + HAL + arXiv) if OpenAlex was rate-limited or under 250 MB
    if total_bytes < TARGET_TOTAL_BYTES:
        epmc_pool = query_europepmc(session, global_seen_ids, global_seen_urls)
        hal_pool = query_hal(session, global_seen_ids, global_seen_urls)
        arxiv_pool = query_arxiv(session, global_seen_ids, global_seen_urls)
        merged_oa_pool = merge_pools_interleaved([epmc_pool, hal_pool, arxiv_pool])
        run_pass(merged_oa_pool, PER_QUERY_BALANCED_BYTES, "OA Fallback Pass 1 (Balanced)")
        if total_bytes < TARGET_TOTAL_BYTES:
            run_pass(merged_oa_pool, HARD_MAX_BYTES, "OA Fallback Pass 2 (Backfill)")

    # Stage 3: Ensure every specialty foundry domain has at least MIN_PER_QUERY_BYTES (~20 MB)
    under_tags = [t for t in TAGS if per_query_bytes[t] < MIN_PER_QUERY_BYTES]
    if under_tags and total_bytes < HARD_MAX_BYTES - 2 * 1024 * 1024:
        print(f"=== Stage 3: Topping up under-represented domains {under_tags} via arXiv ===", flush=True)
        arxiv_topup = query_arxiv(session, global_seen_ids, global_seen_urls)
        filtered_topup = {t: (arxiv_topup.get(t, []) if t in under_tags else []) for t in TAGS}
        # Temporarily raise TARGET_TOTAL_BYTES check inside top-up by running dedicated mini-loop
        topup_cands = [c for t in under_tags for c in filtered_topup[t]]
        idx = 0
        while idx < len(topup_cands):
            with lock:
                if all(per_query_bytes[t] >= MIN_PER_QUERY_BYTES for t in under_tags) or total_bytes >= HARD_MAX_BYTES - 1024 * 1024:
                    break
            batch = topup_cands[idx : idx + 12]
            idx += 12
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                fut_map = {ex.submit(download_candidate_to_tmp, c, 55): c for c in batch}
                for fut in concurrent.futures.as_completed(fut_map):
                    c = fut_map[fut]
                    ok, tmp_path, used_url, msg = fut.result()
                    if not ok or tmp_path is None:
                        with lock:
                            fail_n += 1
                            fail_reasons[msg] += 1
                        continue
                    try:
                        h = sha256_file(tmp_path)
                        sz = tmp_path.stat().st_size
                        with lock:
                            if h in seen_sha:
                                tmp_path.unlink(missing_ok=True)
                                dup_n += 1
                                continue
                            if per_query_bytes[c["query_tag"]] >= MIN_PER_QUERY_BYTES or total_bytes + sz > HARD_MAX_BYTES:
                                tmp_path.unlink(missing_ok=True)
                                skipped_cap_n += 1
                                continue
                            dest = TARGET_DIR / c["filename"]
                            if dest.exists():
                                safe_wid = re.sub(r"[^A-Za-z0-9_-]+", "_", str(c["work_id"]))[:30]
                                dest = TARGET_DIR / f"{c['query_tag']}_{c['year']}_{safe_wid}.pdf"
                            tmp_path.replace(dest)
                            seen_sha.add(h)
                            total_bytes += sz
                            per_query_bytes[c["query_tag"]] += sz
                            total_count += 1
                            ok_new += 1
                            per_query_ok[c["query_tag"]] += 1
                            source_counts[c["source"]] += 1
                            records.append(
                                {
                                    "source": c["source"],
                                    "query_tag": c["query_tag"],
                                    "query": c["query"],
                                    "work_id": c["work_id"],
                                    "doi": c["doi"],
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
                            fail_reasons["save_exc"] += 1
            pq_mb = {k: round(v / 1048576, 2) for k, v in per_query_bytes.items()}
            print(
                f"  Top-up progress: files={total_count}, size={total_bytes / 1048576:.2f} MB, per_query_mb={pq_mb}",
                flush=True,
            )

    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    # Final verification & SHA-256 deduplication audit strictly on TARGET_DIR
    final_pdfs = sorted(TARGET_DIR.glob("*.pdf"))
    verified_count = 0
    verified_bytes = 0
    verified_shas: set[str] = set()
    final_per_query_count: dict[str, int] = {tag: 0 for tag in TAGS}
    final_per_query_bytes: dict[str, int] = {tag: 0 for tag in TAGS}

    for p in final_pdfs:
        if not is_valid_pdf(p):
            print(f"  [CLEANUP] Removing invalid file {p.name}", flush=True)
            p.unlink(missing_ok=True)
            continue
        h = sha256_file(p)
        if h in verified_shas:
            print(f"  [CLEANUP] Removing duplicate file {p.name}", flush=True)
            p.unlink(missing_ok=True)
            continue
        verified_shas.add(h)
        sz = p.stat().st_size
        verified_count += 1
        verified_bytes += sz
        for tag in TAGS:
            if p.name.startswith(tag + "_"):
                final_per_query_count[tag] += 1
                final_per_query_bytes[tag] += sz
                break

    kept_names = {p.name for p in TARGET_DIR.glob("*.pdf")}
    clean_records = [r for r in records if r.get("filename") in kept_names]

    report = {
        "agent": "agentN_specialty_foundry",
        "target_dir": str(TARGET_DIR),
        "openalex_rate_limited": openalex_exhausted,
        "openalex_status": openalex_note,
        "new_downloads_by_source": dict(source_counts),
        "queries": [
            {
                "tag": tag,
                "primary_query": q,
                "count": final_per_query_count[tag],
                "mb": round(final_per_query_bytes[tag] / 1048576, 2),
            }
            for tag, q in OPENALEX_QUERIES
        ],
        "verified_pdf_count": verified_count,
        "new_downloaded_count": ok_new,
        "failed_attempts": fail_n,
        "fail_reasons": dict(fail_reasons.most_common(10)),
        "duplicates_skipped": dup_n,
        "cap_skipped": skipped_cap_n,
        "total_bytes": verified_bytes,
        "total_mb": round(verified_bytes / 1048576, 2),
        "records": clean_records,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== DONE Agent N: verified_pdfs={verified_count}, new={ok_new}, "
        f"dup_skipped={dup_n}, fail={fail_n}, total={verified_bytes / 1048576:.2f} MB ===",
        flush=True,
    )
    print(f"By source: {dict(source_counts)} | Fail breakdown: {dict(fail_reasons.most_common(10))}", flush=True)


if __name__ == "__main__":
    main()
