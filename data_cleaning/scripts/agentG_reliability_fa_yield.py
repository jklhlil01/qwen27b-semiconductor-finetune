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
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

BASE_DIR = Path(r"./data\03_domain_textbooks_papers")
TARGET_DIR = BASE_DIR / "09_reliability_fa_yield"
REPORT_PATH = TARGET_DIR / "_agentG_report.json"

USER_AGENT = "SemiconductorFabRAGCorpus/1.0 (mailto:research@example.org)"
BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36"

QUERIES = [
    {
        "tag": "tddb_bti_hci",
        "openalex": "TDDB NBTI PBTI hot carrier injection CMOS reliability gate oxide",
        "hal": '(TDDB OR NBTI OR PBTI OR "hot carrier" OR "gate oxide breakdown") AND (CMOS OR MOSFET OR FinFET OR transistor)',
        "arxiv": '(all:TDDB OR all:NBTI OR all:PBTI OR all:"hot carrier" OR all:"gate oxide") AND (all:CMOS OR all:MOSFET OR all:semiconductor OR all:transistor)',
        "crossref": "TDDB NBTI PBTI hot carrier injection CMOS gate oxide reliability",
    },
    {
        "tag": "electromigration_beol",
        "openalex": "electromigration copper interconnect BEOL semiconductor reliability",
        "hal": "electromigration AND (copper OR BEOL OR interconnect OR damascene OR metallization)",
        "arxiv": "all:electromigration AND (all:copper OR all:interconnect OR all:BEOL OR all:semiconductor OR all:via)",
        "crossref": "electromigration copper interconnect BEOL semiconductor reliability",
    },
    {
        "tag": "failure_analysis_fib_tem",
        "openalex": "semiconductor failure analysis FIB TEM SEM OBIRCH defect localization",
        "hal": '("failure analysis" OR OBIRCH OR "laser stimulation" OR "photon emission" OR "focused ion beam") AND (semiconductor OR microelectronics OR wafer OR "integrated circuit")',
        "arxiv": '(all:"failure analysis" OR all:"focused ion beam" OR all:"defect localization" OR all:OBIRCH) AND (all:semiconductor OR all:wafer OR all:CMOS OR all:"integrated circuit")',
        "crossref": "semiconductor failure analysis FIB TEM SEM OBIRCH defect localization",
    },
    {
        "tag": "yield_learning_inline_defect",
        "openalex": "semiconductor yield learning killer defect inline inspection wafer fab",
        "hal": '(yield OR "wafer map" OR "defect inspection" OR "defect classification") AND (semiconductor OR "wafer fab" OR microelectronics)',
        "arxiv": '(all:"wafer map" OR all:"wafer defect" OR all:"yield learning" OR all:"yield prediction" OR all:"defect inspection") AND (all:semiconductor OR all:wafer OR all:fab)',
        "crossref": "semiconductor yield learning killer defect inline inspection wafer fab",
    },
]

MIN_PDF_BYTES = 25 * 1024
MAX_SINGLE_PDF_BYTES = 6 * 1024 * 1024
MAX_TOTAL_BYTES = 220 * 1024 * 1024
TARGET_TOTAL_PDFS = 74
PER_QUERY_INITIAL_CAP = 19
PAGES_PER_QUERY = 4
PER_PAGE = 50
WORKERS = 8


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


def curl_get_text(url: str, timeout: int = 20, accept: str = "application/json") -> tuple[int, str, str]:
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--connect-timeout",
        "10",
        "--max-time",
        str(timeout),
        "-A",
        USER_AGENT,
        "-H",
        f"Accept: {accept}",
        "-w",
        "\n%{http_code}",
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=False, timeout=timeout + 10)
        if proc.returncode != 0:
            err = proc.stderr.decode("utf-8", errors="replace").strip()[:160]
            return 0, "", f"curl rc={proc.returncode}: {err}"
        raw = proc.stdout.decode("utf-8", errors="replace")
        idx = raw.rfind("\n")
        if idx == -1:
            return 0, raw, "missing http_code"
        body = raw[:idx]
        code_str = raw[idx + 1 :].strip()
        code = int(code_str) if code_str.isdigit() else 0
        return code, body, "ok"
    except Exception as e:
        return 0, "", str(e)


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

    return urls


def safe_slug(title: str, max_len: int = 48) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", (title or "paper").strip()).strip("_")[:max_len]
    return s or "paper"


def index_existing_pdfs() -> tuple[set[str], set[str], list[dict], int]:
    """Read-only scan of all existing PDFs under BASE_DIR for SHA-256 dedup.
    Never modifies or deletes any files outside TARGET_DIR.
    """
    seen_sha: set[str] = set()
    seen_ids: set[str] = set()
    existing_target_records: list[dict] = []
    target_bytes = 0
    total_scanned = 0

    id_re = re.compile(r"(W\d{6,}|hal\d+|arxiv_\d{4}_\d{4,5}|cr_[0-9a-f]{10})")
    tag_map = {q["tag"]: q["openalex"] for q in QUERIES}

    for pdf_path in BASE_DIR.rglob("*.pdf"):
        try:
            if not pdf_path.is_file():
                continue
            in_target = pdf_path.parent.resolve() == TARGET_DIR.resolve()
            if in_target and not is_valid_pdf(pdf_path):
                pdf_path.unlink(missing_ok=True)
                continue

            total_scanned += 1
            h = sha256_file(pdf_path)
            if in_target and h in seen_sha:
                pdf_path.unlink(missing_ok=True)
                continue
            seen_sha.add(h)

            m = id_re.search(pdf_path.name)
            wid = m.group(1) if m else None
            if wid:
                seen_ids.add(wid)

            if in_target:
                sz = pdf_path.stat().st_size
                target_bytes += sz
                matched_tag = "unknown"
                for tag in tag_map:
                    if pdf_path.name.startswith(tag + "_"):
                        matched_tag = tag
                        break
                source = "openalex"
                if wid and wid.startswith("hal"):
                    source = "hal"
                elif wid and wid.startswith("arxiv_"):
                    source = "arxiv"
                elif wid and wid.startswith("cr_"):
                    source = "crossref"
                existing_target_records.append(
                    {
                        "source": source,
                        "query_tag": matched_tag,
                        "query": tag_map.get(matched_tag, ""),
                        "work_id": wid,
                        "filename": pdf_path.name,
                        "size_bytes": sz,
                        "sha256": h,
                        "preexisting": True,
                    }
                )
        except Exception as e:
            print(f"  [WARN] Could not hash {pdf_path}: {e}")

    print(
        f"Indexed {total_scanned} existing PDFs across {BASE_DIR} "
        f"({len(seen_sha)} unique SHA-256, {len(existing_target_records)} already in {TARGET_DIR.name}, "
        f"{target_bytes / 1048576:.2f} MB)."
    )
    return seen_sha, seen_ids, existing_target_records, target_bytes


def query_openalex(
    seen_ids: set[str],
    seen_urls: set[str],
) -> tuple[dict[str, list[dict]], bool]:
    print("=== [1/4] Querying OpenAlex API (filter=is_oa:true,has_fulltext:true) ===")
    by_query: dict[str, list[dict]] = {q["tag"]: [] for q in QUERIES}
    api_key = os.environ.get("OPENALEX_API_KEY", "").strip()
    rate_limited = False

    for qinfo in QUERIES:
        if rate_limited:
            break
        tag = qinfo["tag"]
        query = qinfo["openalex"]
        for page in range(1, PAGES_PER_QUERY + 1):
            params = {
                "search": query,
                "filter": "is_oa:true,has_fulltext:true",
                "per-page": str(PER_PAGE),
                "page": str(page),
                "select": "id,doi,title,publication_year,cited_by_count,best_oa_location,primary_location,locations,open_access",
            }
            if api_key:
                params["api_key"] = api_key
            url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
            code, body, err = curl_get_text(url, timeout=20)
            if code == 429:
                print(f"  [OPENALEX 429] Rate/budget limit reached on {tag} p{page}; switching to OA fallback APIs.")
                rate_limited = True
                break
            if code != 200 or not body:
                print(f"  [WARN] OpenAlex {tag} p{page}: code={code} {err}")
                break
            try:
                data = json.loads(body)
            except Exception:
                break
            results = data.get("results", [])
            if not results:
                break
            for w in results:
                wid = (w.get("id") or "").split("/")[-1]
                if not wid or wid in seen_ids:
                    continue
                pdf_urls = [u for u in extract_openalex_pdf_urls(w) if u not in seen_urls]
                if not pdf_urls:
                    continue
                seen_ids.add(wid)
                seen_urls.update(pdf_urls)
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
                        "pdf_urls": pdf_urls,
                        "filename": fname,
                    }
                )
            time.sleep(0.2)
        print(f"  [openalex:{tag}] queued {len(by_query[tag])} candidates")

    return by_query, rate_limited


def query_hal_fallback(
    by_query: dict[str, list[dict]],
    seen_ids: set[str],
    seen_urls: set[str],
) -> None:
    print("=== [2/4] Querying HAL Open Archive API (direct OA PDFs) ===")
    for qinfo in QUERIES:
        tag = qinfo["tag"]
        added = 0
        # Prefer journal/conference articles first, then other direct-file deposits
        for doc_filter in ("docType_s:(ART OR COMM)", "docType_s:(POSTER OR UNDEFINED OR THESE OR REPORT)"):
            params = {
                "q": qinfo["hal"],
                "fq": ["submitType_s:file", doc_filter],
                "rows": "45",
                "wt": "json",
                "fl": "docid,title_s,fileMain_s,producedDateY_i,doiId_s,docType_s",
            }
            url = "https://api.archives-ouvertes.fr/search/?" + urllib.parse.urlencode(params, doseq=True)
            code, body, err = curl_get_text(url, timeout=22)
            if code != 200 or not body:
                print(f"  [WARN] HAL {tag} ({doc_filter}): code={code} {err}")
                continue
            try:
                docs = json.loads(body).get("response", {}).get("docs", [])
            except Exception:
                continue
            for d in docs:
                docid = f"hal{d.get('docid', '')}"
                pdf_url = (d.get("fileMain_s") or "").strip()
                if not docid or docid in seen_ids or not pdf_url.startswith("http") or pdf_url in seen_urls:
                    continue
                titles = d.get("title_s") or ["paper"]
                title = (titles[0] if isinstance(titles, list) else str(titles)).strip()
                year = d.get("producedDateY_i") or "nd"
                seen_ids.add(docid)
                seen_urls.add(pdf_url)
                fname = f"{tag}_{year}_{docid}_{safe_slug(title)}.pdf"
                by_query[tag].append(
                    {
                        "source": "hal",
                        "query_tag": tag,
                        "query": qinfo["openalex"],
                        "work_id": docid,
                        "doi": d.get("doiId_s"),
                        "title": title,
                        "year": year,
                        "pdf_urls": [pdf_url],
                        "filename": fname,
                    }
                )
                added += 1
            time.sleep(0.2)
        print(f"  [hal:{tag}] queued +{added} candidates (total={len(by_query[tag])})")


def query_arxiv_fallback(
    by_query: dict[str, list[dict]],
    seen_ids: set[str],
    seen_urls: set[str],
) -> None:
    print("=== [3/4] Querying arXiv API (direct OA PDFs) ===")
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for qinfo in QUERIES:
        tag = qinfo["tag"]
        added = 0
        params = {
            "search_query": qinfo["arxiv"],
            "start": "0",
            "max_results": "40",
            "sortBy": "relevance",
            "sortOrder": "descending",
        }
        url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
        code, body, err = curl_get_text(url, timeout=25, accept="application/atom+xml")
        if code != 200 or not body:
            print(f"  [WARN] arXiv {tag}: code={code} {err}")
            continue
        try:
            root = ET.fromstring(body)
        except Exception as e:
            print(f"  [WARN] arXiv XML parse error {tag}: {e}")
            continue
        for entry in root.findall("atom:entry", ns):
            id_text = (entry.findtext("atom:id", default="", namespaces=ns) or "").strip()
            m = re.search(r"arxiv\.org/abs/([^v/]+)", id_text)
            if not m:
                continue
            raw_id = m.group(1)
            wid = "arxiv_" + re.sub(r"[^A-Za-z0-9]+", "_", raw_id)
            pdf_url = f"https://arxiv.org/pdf/{raw_id}.pdf"
            if wid in seen_ids or pdf_url in seen_urls:
                continue
            title = re.sub(r"\s+", " ", (entry.findtext("atom:title", default="paper", namespaces=ns) or "")).strip()
            pub = (entry.findtext("atom:published", default="", namespaces=ns) or "")[:4]
            year = int(pub) if pub.isdigit() else "nd"
            seen_ids.add(wid)
            seen_urls.add(pdf_url)
            fname = f"{tag}_{year}_{wid}_{safe_slug(title)}.pdf"
            by_query[tag].append(
                {
                    "source": "arxiv",
                    "query_tag": tag,
                    "query": qinfo["openalex"],
                    "work_id": wid,
                    "doi": f"https://doi.org/10.48550/arXiv.{raw_id}",
                    "title": title,
                    "year": year,
                    "pdf_urls": [pdf_url],
                    "filename": fname,
                }
            )
            added += 1
        print(f"  [arxiv:{tag}] queued +{added} candidates (total={len(by_query[tag])})")
        time.sleep(0.5)


def query_crossref_fallback(
    by_query: dict[str, list[dict]],
    seen_ids: set[str],
    seen_urls: set[str],
) -> None:
    print("=== [4/4] Querying Crossref OA PDF links ===")
    for qinfo in QUERIES:
        tag = qinfo["tag"]
        added = 0
        params = {
            "query": qinfo["crossref"],
            "filter": "has-full-text:true,has-license:true,type:journal-article",
            "rows": "60",
            "select": "DOI,title,published,link",
        }
        url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
        code, body, err = curl_get_text(url, timeout=25)
        if code != 200 or not body:
            print(f"  [WARN] Crossref {tag}: code={code} {err}")
            continue
        try:
            items = json.loads(body).get("message", {}).get("items", [])
        except Exception:
            continue
        for item in items:
            doi = (item.get("DOI") or "").strip()
            if not doi:
                continue
            pdf_urls: list[str] = []
            for lk in item.get("link") or []:
                u = (lk.get("URL") or "").strip()
                ct = (lk.get("content-type") or "").lower()
                if not u.startswith("http"):
                    continue
                # Skip paywalled API endpoints
                if "api.elsevier.com" in u or "xplorestaging.ieee.org" in u:
                    continue
                if "pdf" in ct or u.lower().endswith(".pdf") or "/pdf" in u.lower() or "/download/" in u.lower():
                    if u not in seen_urls:
                        pdf_urls.append(u)
            if not pdf_urls:
                continue
            wid = "cr_" + hashlib.md5(doi.encode("utf-8")).hexdigest()[:10]
            if wid in seen_ids:
                continue
            titles = item.get("title") or ["paper"]
            title = (titles[0] if isinstance(titles, list) else str(titles)).strip()
            parts = ((item.get("published") or {}).get("date-parts") or [[]])[0]
            year = parts[0] if parts else "nd"
            seen_ids.add(wid)
            seen_urls.update(pdf_urls)
            fname = f"{tag}_{year}_{wid}_{safe_slug(title)}.pdf"
            by_query[tag].append(
                {
                    "source": "crossref",
                    "query_tag": tag,
                    "query": qinfo["openalex"],
                    "work_id": wid,
                    "doi": f"https://doi.org/{doi}",
                    "title": title,
                    "year": year,
                    "pdf_urls": pdf_urls,
                    "filename": fname,
                }
            )
            added += 1
        print(f"  [crossref:{tag}] queued +{added} candidates (total={len(by_query[tag])})")
        time.sleep(0.2)


def download_candidate_to_tmp(cand: dict, timeout: int = 35) -> tuple[bool, Path | None, str, str]:
    tmp = TARGET_DIR / f".tmp_{cand['work_id']}.part"
    last_err = "no urls"
    for url in cand["pdf_urls"]:
        tmp.unlink(missing_ok=True)
        cmd = [
            "curl.exe",
            "-sS",
            "-L",
            "--max-redirs",
            "8",
            "--connect-timeout",
            "10",
            "--max-time",
            str(timeout),
            "--max-filesize",
            str(MAX_SINGLE_PDF_BYTES),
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
            proc = subprocess.run(cmd, capture_output=True, text=False, timeout=timeout + 10)
            if proc.returncode != 0:
                last_err = f"curl rc={proc.returncode}"
                continue
            out_txt = proc.stdout.decode("ascii", errors="ignore").strip()
            lines = out_txt.splitlines()
            code = lines[-1] if lines else "0"
            if not code.startswith("2"):
                last_err = f"HTTP {code}"
                continue
            if not is_valid_pdf(tmp):
                sz = tmp.stat().st_size if tmp.exists() else 0
                last_err = f"invalid pdf (size={sz})"
                continue
            return True, tmp, url, "ok"
        except Exception as e:
            last_err = str(e)
    tmp.unlink(missing_ok=True)
    return False, None, cand["pdf_urls"][0], last_err


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    seen_sha, seen_ids, records, total_bytes = index_existing_pdfs()
    seen_urls: set[str] = set()

    by_query, oa_rate_limited = query_openalex(seen_ids, seen_urls)

    # Always supplement via HAL / arXiv / Crossref OA if OpenAlex is rate-limited or sparse
    if oa_rate_limited or any(len(v) < 30 for v in by_query.values()):
        query_hal_fallback(by_query, seen_ids, seen_urls)
        query_arxiv_fallback(by_query, seen_ids, seen_urls)
        query_crossref_fallback(by_query, seen_ids, seen_urls)

    lock = threading.Lock()
    per_query_ok: dict[str, int] = {q["tag"]: 0 for q in QUERIES}
    per_source_ok: dict[str, int] = {}
    for rec in records:
        tag = rec.get("query_tag", "")
        if tag in per_query_ok:
            per_query_ok[tag] += 1
        src = rec.get("source", "openalex")
        per_source_ok[src] = per_source_ok.get(src, 0) + 1

    ok_new = 0
    fail_n = 0
    dup_n = 0
    skipped_cap_n = 0
    consecutive_cap_skips = 0
    total_count = len(records)

    def run_pass(per_query_limit: int, label: str) -> None:
        nonlocal ok_new, fail_n, dup_n, skipped_cap_n, consecutive_cap_skips, total_bytes, total_count
        queues = {q["tag"]: list(by_query[q["tag"]]) for q in QUERIES}
        ordered: list[dict] = []
        while any(queues.values()):
            for q in QUERIES:
                t = q["tag"]
                if queues[t]:
                    ordered.append(queues[t].pop(0))

        print(
            f"\n=== {label}: pool={len(ordered)}, per_query_limit={per_query_limit}, "
            f"target_total={TARGET_TOTAL_PDFS}, start_count={total_count}, start_mb={total_bytes/1048576:.2f} ==="
        )
        used_wids: set[str] = set()

        batch_size = 16
        idx = 0
        while idx < len(ordered):
            with lock:
                if (
                    total_count >= TARGET_TOTAL_PDFS
                    or total_bytes >= MAX_TOTAL_BYTES - 1024 * 1024
                    or consecutive_cap_skips >= 12
                ):
                    break
            batch: list[dict] = []
            while idx < len(ordered) and len(batch) < batch_size:
                c = ordered[idx]
                idx += 1
                with lock:
                    if per_query_ok[c["query_tag"]] >= per_query_limit:
                        continue
                batch.append(c)
                used_wids.add(c["work_id"])
            if not batch:
                break

            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
                fut_map = {ex.submit(download_candidate_to_tmp, c, 35): c for c in batch}
                for fut in concurrent.futures.as_completed(fut_map):
                    c = fut_map[fut]
                    ok, tmp_path, used_url, msg = fut.result()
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
                                total_count >= TARGET_TOTAL_PDFS
                                or per_query_ok[c["query_tag"]] >= per_query_limit
                                or total_bytes + sz > MAX_TOTAL_BYTES
                            ):
                                tmp_path.unlink(missing_ok=True)
                                skipped_cap_n += 1
                                if total_bytes + sz > MAX_TOTAL_BYTES:
                                    consecutive_cap_skips += 1
                                continue
                            dest = TARGET_DIR / c["filename"]
                            if dest.exists():
                                dest = TARGET_DIR / f"{c['query_tag']}_{c['year']}_{c['work_id']}.pdf"
                            tmp_path.replace(dest)
                            seen_sha.add(h)
                            total_bytes += sz
                            total_count += 1
                            ok_new += 1
                            consecutive_cap_skips = 0
                            per_query_ok[c["query_tag"]] += 1
                            src = c["source"]
                            per_source_ok[src] = per_source_ok.get(src, 0) + 1
                            records.append(
                                {
                                    "source": src,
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

            print(
                f"  Progress: total={total_count}/{TARGET_TOTAL_PDFS} "
                f"(new={ok_new}, fail={fail_n}, dup={dup_n}, cap_skip={skipped_cap_n}), "
                f"size={total_bytes / 1048576:.2f} MB, per_query={per_query_ok}"
            )

        for tag in by_query:
            by_query[tag] = [c for c in by_query[tag] if c["work_id"] not in used_wids]

    run_pass(PER_QUERY_INITIAL_CAP, "Pass 1 (Balanced)")

    if total_count < TARGET_TOTAL_PDFS and total_bytes < MAX_TOTAL_BYTES - 2 * 1024 * 1024:
        run_pass(35, "Pass 2 (Backfill)")

    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    final_pdfs = sorted(TARGET_DIR.glob("*.pdf"))
    verified_count = 0
    verified_bytes = 0
    for p in final_pdfs:
        if is_valid_pdf(p):
            verified_count += 1
            verified_bytes += p.stat().st_size
        else:
            p.unlink(missing_ok=True)

    report = {
        "target_dir": str(TARGET_DIR),
        "openalex_rate_limited": oa_rate_limited,
        "queries": [
            {"tag": q["tag"], "query": q["openalex"], "count": per_query_ok[q["tag"]]}
            for q in QUERIES
        ],
        "source_counts": per_source_ok,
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
        f"\n=== DONE Agent G: verified_pdfs={verified_count}, new={ok_new}, "
        f"dup_skipped={dup_n}, fail={fail_n}, total={verified_bytes / 1048576:.2f} MB, "
        f"sources={per_source_ok} ==="
    )


if __name__ == "__main__":
    main()
