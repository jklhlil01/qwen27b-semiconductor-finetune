import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))

EXTRA_OEM_PDFS = [
    {
        "category": "01_oem_manuals/metrology_wat_test",
        "filename": "Keithley_4200_SCS_Semiconductor_Characterization_UserManual.pdf",
        "vendor": "Keithley / Tektronix",
        "module": "WAT / Parametric Test",
        "tool_model": "4200-SCS",
        "url": "https://download.tek.com/manual/4200-SCS-900-01_B_RevC_Jan2011_User.pdf",
    },
    {
        "category": "01_oem_manuals/metrology_wat_test",
        "filename": "Keithley_4200A_SCS_Parameter_Analyzer_ReferenceManual.pdf",
        "vendor": "Keithley / Tektronix",
        "module": "WAT / Parametric Test",
        "tool_model": "4200A-SCS",
        "url": "https://download.tek.com/manual/4200A-901-01_B_Sep2016_Ref.pdf",
    },
    {
        "category": "01_oem_manuals/metrology_wat_test",
        "filename": "Keysight_B1500A_Semiconductor_Analyzer_ProgrammingGuide.pdf",
        "vendor": "Keysight Technologies",
        "module": "WAT / Parametric Test",
        "tool_model": "B1500A",
        "url": "https://www.keysight.com/upload/cmw_download/B1500A-Programming-Guide.pdf",
    },
]

# 8 wafer-fab modules on arXiv -> ~280 unique high-relevance semiconductor manufacturing PDFs
ARXIV_TOPICS = [
    ("01_fdc_pdm_fault_diagnosis", 'all:"semiconductor manufacturing" AND (all:"fault detection" OR all:"predictive maintenance" OR all:"anomaly detection" OR all:"root cause")', 45),
    ("02_wafer_defect_yield_metrology", '(all:"wafer map" OR all:"wafer defect" OR all:"virtual metrology") AND (all:"semiconductor" OR all:"fab" OR all:"yield")', 55),
    ("03_lithography_opc_overlay", '(all:"photolithography" OR all:"optical proximity correction" OR all:"EUV lithography" OR all:"DUV lithography" OR all:"overlay control") AND all:"wafer"', 45),
    ("04_etching_plasma_chamber", '(all:"plasma etching" OR all:"reactive ion etching" OR all:"atomic layer etching" OR all:"etch rate") AND (all:"silicon" OR all:"wafer" OR all:"semiconductor")', 40),
    ("05_cvd_ald_pvd_cmp", '(all:"chemical mechanical planarization" OR all:"atomic layer deposition" OR all:"PECVD" OR all:"LPCVD") AND (all:"wafer" OR all:"semiconductor")', 40),
    ("06_cmos_process_integration", '(all:"28 nm" OR all:"28nm" OR all:"FinFET" OR all:"HKMG" OR all:"copper damascene" OR all:"CMOS fabrication") AND (all:"transistor" OR all:"wafer" OR all:"reliability")', 45),
    ("07_apc_r2r_fab_scheduling", '(all:"wafer fab" OR all:"semiconductor fab") AND (all:"scheduling" OR all:"run-to-run" OR all:"dispatching" OR all:"AMHS" OR all:"yield")', 40),
    ("08_semiconductor_llm_rag_agents", 'all:"semiconductor" AND (all:"large language model" OR all:"retrieval-augmented" OR all:"knowledge graph" OR all:"digital twin")', 35),
]


def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 10240:
            return False
        with open(path, "rb") as f:
            return b"%PDF-" in f.read(1024)
    except Exception:
        return False


def curl_download(url: str, dest: Path, timeout: int = 75) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl.exe", "-sS", "-L", "--max-redirs", "10",
        "--connect-timeout", "15", "--max-time", str(timeout),
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36",
        "-w", "\n%{http_code}",
        "-o", str(tmp),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            return False, f"curl rc={proc.returncode}"
        code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
        if not code.startswith("2"):
            tmp.unlink(missing_ok=True)
            return False, f"HTTP {code}"
        if not is_valid_pdf(tmp):
            tmp.unlink(missing_ok=True)
            return False, "invalid PDF"
        tmp.replace(dest)
        return True, "ok"
    except Exception as e:
        tmp.unlink(missing_ok=True)
        return False, str(e)


def download_extra_oems():
    print("=== Downloading Extra OEM WAT / Metrology Manuals ===")
    results = []
    for item in EXTRA_OEM_PDFS:
        dest = BASE_DIR / item["category"] / item["filename"]
        if is_valid_pdf(dest):
            print(f"[SKIP] {item['filename']} ({dest.stat().st_size/1048576:.2f} MB)")
            results.append({**item, "local_path": str(dest), "size_bytes": dest.stat().st_size, "status": "ok"})
            continue
        ok, msg = curl_download(item["url"], dest, timeout=120)
        if ok:
            print(f"[OK] {item['filename']} ({dest.stat().st_size/1048576:.2f} MB)")
            results.append({**item, "local_path": str(dest), "size_bytes": dest.stat().st_size, "status": "ok"})
        else:
            print(f"[FAIL] {item['filename']}: {msg}")
    return results


def fetch_arxiv_metadata():
    print("\n=== Querying arXiv API across 8 Wafer-Fab Modules ===")
    papers = []
    seen_base_ids = set()
    ns = {"atom": "http://www.w3.org/2005/Atom"}

    for subdir, query, max_res in ARXIV_TOPICS:
        api_url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
            "search_query": query,
            "start": 0,
            "max_results": max_res,
            "sortBy": "relevance",
            "sortOrder": "descending",
        })
        tmp_xml = BASE_DIR / "03_domain_textbooks_papers" / f"_query_{subdir}.xml"
        tmp_xml.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "curl.exe", "-sS", "-L", "--connect-timeout", "15", "--max-time", "45",
            "-A", "SemiconductorFabRAGCorpusBuilder/1.0",
            "-o", str(tmp_xml),
            api_url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not tmp_xml.exists() or tmp_xml.stat().st_size < 200:
            print(f"[FAIL-API] {subdir}: rc={proc.returncode}")
            tmp_xml.unlink(missing_ok=True)
            continue
        try:
            root = ET.parse(tmp_xml).getroot()
            added = 0
            for entry in root.findall("atom:entry", ns):
                id_url = entry.findtext("atom:id", "", ns).strip()
                raw_id = id_url.split("/abs/")[-1]
                base_id = re.sub(r"v\d+$", "", raw_id)
                if not base_id or base_id in seen_base_ids:
                    continue
                seen_base_ids.add(base_id)
                title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns)).strip()
                published = entry.findtext("atom:published", "", ns).strip()[:10]
                safe_title = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:55]
                safe_id = base_id.replace("/", "_")
                fname = f"arXiv_{safe_id}_{safe_title}.pdf"
                papers.append({
                    "subdir": subdir,
                    "arxiv_id": base_id,
                    "title": title,
                    "published": published,
                    "filename": fname,
                    "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
                    "dest": BASE_DIR / "03_domain_textbooks_papers" / subdir / fname,
                })
                added += 1
            print(f"  {subdir}: +{added} unique papers (total queued: {len(papers)})")
        except Exception as e:
            print(f"[ERR-XML] {subdir}: {e}")
        finally:
            tmp_xml.unlink(missing_ok=True)
        time.sleep(1.2)
    return papers


def download_one_paper(p: dict) -> dict:
    dest: Path = p["dest"]
    if is_valid_pdf(dest):
        return {**p, "dest": str(dest), "size_bytes": dest.stat().st_size, "status": "ok"}
    ok, msg = curl_download(p["pdf_url"], dest, timeout=60)
    if ok:
        return {**p, "dest": str(dest), "size_bytes": dest.stat().st_size, "status": "ok"}
    return {**p, "dest": str(dest), "size_bytes": 0, "status": "failed", "error": msg}


def main():
    oem_res = download_extra_oems()
    papers = fetch_arxiv_metadata()
    print(f"\n=== Downloading {len(papers)} unique arXiv PDFs (6 threads) ===")

    ok_count = 0
    total_bytes = 0
    paper_res = []
    # Cap arXiv PDF total around ~680 MB so we stay fast and leave room for TXT/MD diversity
    size_cap_bytes = 720 * 1024 * 1024

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(download_one_paper, p) for p in papers]
        for idx, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            r = fut.result()
            paper_res.append(r)
            if r["status"] == "ok":
                ok_count += 1
                total_bytes += r["size_bytes"]
            if idx % 25 == 0 or idx == len(papers):
                print(f"  Progress: {idx}/{len(papers)} | ok={ok_count} | {total_bytes/1048576:.1f} MB")

    report = {
        "extra_oem": oem_res,
        "arxiv_ok": ok_count,
        "arxiv_total_mb": round(total_bytes / 1048576, 2),
        "arxiv_papers": [r for r in paper_res if r["status"] == "ok"],
    }
    rep_path = BASE_DIR / "03_domain_textbooks_papers" / "_arxiv_expansion_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== DONE PDF EXPANSION: extra_oem={len(oem_res)}, arxiv_ok={ok_count}, arxiv_mb={total_bytes/1048576:.2f} MB ===")


if __name__ == "__main__":
    main()
