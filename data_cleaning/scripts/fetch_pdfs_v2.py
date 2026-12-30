import concurrent.futures
import hashlib
import json
import re
import subprocess
import time
import urllib.parse
from pathlib import Path

import requests

BASE_DIR = Path(r"./data\03_domain_textbooks_papers")
HEADERS = {"User-Agent": "SemiconductorFabRAGCorpus/1.0 (mailto:research@example.org)"}

# Direct textbook/whitepaper PDFs (MIT OCW + Lam Research)
DIRECT_TEXTBOOKS = [
    ("00_textbooks_and_whitepapers", "MIT_6_012_F09_Lec01_Intro_Semiconductors.pdf", "https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2009/pages/lecture-notes/MIT6_012F09_lec01.pdf"),
    ("00_textbooks_and_whitepapers", "MIT_6_012_F05_Lec02_Semiconductor_Physics.pdf", "https://ocw.mit.edu/courses/6-012-microelectronic-devices-and-circuits-fall-2005/pages/lecture-notes/lec2.pdf"),
    ("00_textbooks_and_whitepapers", "Lam_Research_Whitepaper_1.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFgzvopLq5JQaJ9oxhkmKfNvbOUzi3m2I5c8iTGI9oGKWY2SyMgLkQEwQMEO7Xx9zpjaATcx5903WiEg-JjwwKi7nMi6kzhh3ygW9nMNtF2iK-eaYyMmEYfztsmko4dIfdkx4c-X7lF1vEL3gt13xKU5ExFCGWvqlKSfl7T1DOiDS2beNMfsrT6glq0W5w1"),
    ("00_textbooks_and_whitepapers", "Lam_Research_Whitepaper_2.pdf", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEVRsgU7EgE6anaxfacVqPJsJm11V1c8V7r6Z4k_lGYiTi1aTHeStimBurH1RzSaMMVEdiZxqAlnXPlR3JcD8Bjz43kUEZZJf5b7AxC5X_rH7xTrneZY56u-56TTNSmT8ndyROeDun7_6RV_Z5CsJd1Vz2LPQGUsX3K1RjxYKCk8igRT98OfQ3W2oC0SnHRGsqA7Ic4DPjcJg=="),
]

# 8 Wafer-Fab Modules queried via OpenAlex (open-access PDFs across arXiv, MDPI Micromachines, IEEE OA, SpringerOpen, etc.)
OPENALEX_TOPICS = [
    ("01_fdc_pdm_fault_diagnosis", "semiconductor manufacturing fault detection predictive maintenance root cause", 65),
    ("02_wafer_defect_yield_metrology", "wafer map defect classification virtual metrology semiconductor yield", 75),
    ("03_lithography_opc_overlay", "photolithography optical proximity correction EUV DUV overlay wafer", 65),
    ("04_etching_plasma_chamber", "plasma etching reactive ion etching atomic layer etching silicon wafer", 65),
    ("05_cvd_ald_pvd_cmp", "chemical mechanical planarization atomic layer deposition PECVD LPCVD wafer", 65),
    ("06_cmos_process_integration", "28nm FinFET HKMG CMOS fabrication copper damascene wafer reliability", 65),
    ("07_apc_r2r_fab_scheduling", "wafer fab scheduling run-to-run process control AMHS semiconductor manufacturing", 65),
    ("08_semiconductor_llm_rag_agents", "semiconductor manufacturing large language model knowledge graph digital twin failure analysis", 55),
]

TARGET_TOTAL_BYTES = 600 * 1024 * 1024  # ~600 MB of unique verified PDFs


def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 25 * 1024:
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


def curl_pdf(url: str, dest: Path, timeout: int = 50) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pdf.part")
    cmd = [
        "curl.exe", "-sS", "-L", "--max-redirs", "8",
        "--connect-timeout", "12", "--max-time", str(timeout),
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36",
        "-w", "\n%{http_code}",
        "-o", str(tmp),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 12)
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            return False, f"rc={proc.returncode}"
        code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
        if not code.startswith("2"):
            tmp.unlink(missing_ok=True)
            return False, f"HTTP {code}"
        if not is_valid_pdf(tmp):
            tmp.unlink(missing_ok=True)
            return False, "not valid PDF"
        tmp.replace(dest)
        return True, "ok"
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return False, str(e)


def collect_openalex_candidates() -> list[dict]:
    print("=== Querying OpenAlex API for Open-Access Semiconductor Fab PDFs ===")
    candidates = []
    seen_work_ids = set()
    seen_urls = set()

    for subdir, query, target_n in OPENALEX_TOPICS:
        added = 0
        for page in (1, 2):
            if added >= target_n:
                break
            params = {
                "search": query,
                "filter": "is_oa:true,has_fulltext:true",
                "per-page": 50,
                "page": page,
                "select": "id,doi,title,publication_year,best_oa_location,primary_location,open_access",
            }
            try:
                r = requests.get("https://api.openalex.org/works", params=params, headers=HEADERS, timeout=25)
                if r.status_code != 200:
                    print(f"  [WARN] {subdir} p{page} HTTP {r.status_code}")
                    break
                results = r.json().get("results", [])
                if not results:
                    break
                for w in results:
                    wid = (w.get("id") or "").split("/")[-1]
                    if not wid or wid in seen_work_ids:
                        continue
                    pdf_url = None
                    for loc_key in ("best_oa_location", "primary_location"):
                        loc = w.get(loc_key) or {}
                        u = loc.get("pdf_url")
                        if u and u.startswith("http"):
                            pdf_url = u
                            break
                    if not pdf_url:
                        oa_url = (w.get("open_access") or {}).get("oa_url") or ""
                        if "arxiv.org/abs/" in oa_url:
                            pdf_url = oa_url.replace("/abs/", "/pdf/") + ".pdf"
                        elif oa_url.lower().endswith(".pdf"):
                            pdf_url = oa_url
                    if not pdf_url or pdf_url in seen_urls:
                        continue
                    seen_work_ids.add(wid)
                    seen_urls.add(pdf_url)
                    title = (w.get("title") or "paper").strip()
                    year = w.get("publication_year") or "nd"
                    safe_t = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:55]
                    fname = f"{year}_{wid}_{safe_t}.pdf"
                    candidates.append({
                        "subdir": subdir,
                        "work_id": wid,
                        "title": title,
                        "year": year,
                        "pdf_url": pdf_url,
                        "dest": BASE_DIR / subdir / fname,
                    })
                    added += 1
                    if added >= target_n:
                        break
            except Exception as e:
                print(f"  [ERR] {subdir} p{page}: {e}")
            time.sleep(0.2)
        print(f"  {subdir}: queued {added} candidates (total={len(candidates)})")
    return candidates


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    seen_sha = set()
    total_bytes = 0
    saved_records = []

    # Index any existing valid PDFs first
    for existing in BASE_DIR.rglob("*.pdf"):
        if is_valid_pdf(existing):
            h = sha256_file(existing)
            if h in seen_sha:
                existing.unlink()
            else:
                seen_sha.add(h)
                total_bytes += existing.stat().st_size

    # 1. Direct textbooks / whitepapers
    print("=== Downloading Textbooks & Industry Whitepapers ===")
    for subdir, fname, url in DIRECT_TEXTBOOKS:
        dest = BASE_DIR / subdir / fname
        if is_valid_pdf(dest):
            print(f"  [SKIP] {fname}")
            continue
        ok, msg = curl_pdf(url, dest, timeout=60)
        if ok:
            h = sha256_file(dest)
            if h in seen_sha:
                dest.unlink()
                print(f"  [DUP-DEL] {fname}")
            else:
                seen_sha.add(h)
                total_bytes += dest.stat().st_size
                print(f"  [OK] {fname} ({dest.stat().st_size/1048576:.2f} MB)")
                saved_records.append({"subdir": subdir, "filename": fname, "url": url, "size_bytes": dest.stat().st_size, "sha256": h})
        else:
            print(f"  [FAIL] {fname}: {msg}")

    # 2. OpenAlex semiconductor fab PDFs
    candidates = collect_openalex_candidates()
    print(f"\n=== Downloading up to {TARGET_TOTAL_BYTES/1048576:.0f} MB from {len(candidates)} OpenAlex PDF candidates (8 threads) ===")

    # Process in waves of 32 so we stop cleanly once we hit TARGET_TOTAL_BYTES
    ok_n = 0
    fail_n = 0
    dup_n = 0
    for start in range(0, len(candidates), 32):
        if total_bytes >= TARGET_TOTAL_BYTES:
            print(f"  Reached target size ({total_bytes/1048576:.1f} MB >= {TARGET_TOTAL_BYTES/1048576:.0f} MB). Stopping cleanly.")
            break
        batch = candidates[start:start + 32]
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            fut_map = {ex.submit(curl_pdf, c["pdf_url"], c["dest"], 45): c for c in batch}
            for fut in concurrent.futures.as_completed(fut_map):
                c = fut_map[fut]
                ok, msg = fut.result()
                if not ok:
                    fail_n += 1
                    continue
                dest = c["dest"]
                h = sha256_file(dest)
                if h in seen_sha:
                    dest.unlink(missing_ok=True)
                    dup_n += 1
                    continue
                seen_sha.add(h)
                sz = dest.stat().st_size
                total_bytes += sz
                ok_n += 1
                saved_records.append({
                    "subdir": c["subdir"],
                    "filename": dest.name,
                    "title": c["title"],
                    "year": c["year"],
                    "url": c["pdf_url"],
                    "size_bytes": sz,
                    "sha256": h,
                })
        print(f"  Wave {start//32 + 1}: ok={ok_n}, fail={fail_n}, dup_removed={dup_n}, total={total_bytes/1048576:.1f} MB")

    report_path = BASE_DIR / "_pdfs_v2_report.json"
    report_path.write_text(json.dumps({
        "ok_count": ok_n,
        "fail_count": fail_n,
        "dup_removed": dup_n,
        "total_mb": round(total_bytes / 1048576, 2),
        "records": saved_records,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== DONE PDFs v2: ok={ok_n}, total={total_bytes/1048576:.2f} MB ===")


if __name__ == "__main__":
    main()
