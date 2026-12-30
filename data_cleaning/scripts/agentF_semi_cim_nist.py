"""Agent F: Download open-access PDFs on SEMI/CIM/SECS-GEM/EDA (Interface A),
SEMATECH fab productivity/OEE/metrology/contamination/yield reports, and
NIST Semiconductor Metrology & Microelectronics Special Publications.

Target directory: c:\\AAA\\semi\\llm\\data\\01_oem_manuals\\semi_cim_sematech\\
SHA-256 deduplicated (read-only) against all of c:\\AAA\\semi\\llm\\data\\01_oem_manuals\\.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import requests

OEM_MANUALS_ROOT = Path(r"./data\01_oem_manuals")
TARGET_DIR = OEM_MANUALS_ROOT / "semi_cim_sematech"
REPORT_PATH = TARGET_DIR / "_agentF_report.json"

MIN_PDF_BYTES = 20 * 1024  # 20 KB
MAX_SINGLE_PDF_BYTES = 40 * 1024 * 1024  # 40 MB
TARGET_MAX_PDFS = 28
WORKERS = 2

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
)

# Curated open-access PDF candidates across all 3 required domains.
CANDIDATES: list[dict] = [
    # --- Pillar 1: SEMI / CIM / SECS-GEM / GEM300 / EDA (Interface A) ---
    {
        "category": "semi_cim_eda",
        "filename": "Cimetrix_Introduction_to_SEMI_EDA_Interface_A_WhitePaper.pdf",
        "title": "Introduction to the SEMI Standards: EDA (Interface A) White Paper (E120/E125/E128/E132/E134/E164)",
        "url": "https://www.cimetrix.com/hubfs/docs/Whitepapers/Introduction-to-EDA-WhitePaper.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Cimetrix_Intro_SEMI_Standards_GEM_E30_and_PV2.pdf",
        "title": "Introduction to the SEMI Standards: Implementing GEM (SEMI E30) and PV2",
        "url": "https://www.cimetrix.com/hubfs/docs/Whitepapers/Intro-SEMI-Standards-GEM-and-PV2.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Cimetrix_Gigafab_Minute_and_SEMI_Standards_GEM300_EDA.pdf",
        "title": "The Gigafab Minute and SEMI Standards: GEM, GEM300, and EDA (Interface A)",
        "url": "https://www.cimetrix.com/hubfs/News%20and%20Events/The-Gigafab-Minute-and-SEMI-Standards-A-Modern-Miracle.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Cimetrix_Accelerating_Advanced_Backend_Automation_GEM300_EDA.pdf",
        "title": "Accelerating Advanced Backend Semiconductor Automation with GEM300 & EDA",
        "url": "https://www.cimetrix.com/hubfs/Blog_Files/Accelerating-Advanced-Backend-Automation-Weber-Kollex-presentation.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Cimetrix_CIMControlFramework_SEMI_GEM300_EDA_Datasheet.pdf",
        "title": "Cimetrix CIMControlFramework Supervisory Control & SEMI Standards (GEM/GEM300/EDA)",
        "url": "https://www.cimetrix.com/hubfs/docs/Datasheets/CIMControlFramework_DataSheet_2020.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Mitsubishi_SECS_GEM_GEM300_Standards_Reference_Manual_SH082616ENGB.pdf",
        "title": "Mitsubishi Electric SECS/GEM Communication Software Reference Manual for GEM300 Standards (E40/E87/E90/E94)",
        "url": "https://dl.mitsubishielectric.com/dl/fa/document/manual/plc/sh082616eng/sh082616engb.pdf",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Omron_NJ_Series_SECS_GEM_CPU_Units_Users_Manual_W528.pdf",
        "title": "Omron NJ-Series SECS/GEM CPU Units User's Manual (SEMI E4/E5/E30/E37 Implementation)",
        "url": "https://files.omron.eu/downloads/latest/manual/en/w528_nj-series_secs_gem_cpu_units_users_manual_en.pdf?v=1",
    },
    {
        "category": "semi_cim_eda",
        "filename": "Selete_ISMT_SEMATECH_300mm_Equipment_Base_Software_Requirements_Phase2_EN.pdf",
        "title": "Selete & International SEMATECH (ISMT) 300mm Equipment Base Software Functionality Requirements (Phase 2, English)",
        "url": "http://www.jeita-smtj.com/jp/pdf/Selete/Selete%EF%BC%88%E6%97%A7)/%E3%83%A9%E3%82%A4%E3%83%B3%E7%94%9F%E7%94%A3%E5%8A%B9%E7%8E%87%E5%90%91%E4%B8%8A/ISMI%E5%8D%94%E6%A5%AD%E8%A3%BD%E9%80%A0%E8%A3%85%E7%BD%AE%E9%96%A2%E4%BF%82/Selete%EF%BD%A5ISMT%20300mm%E8%A3%BD%E9%80%A0%E8%A3%85%E7%BD%AE%E3%82%BD%E3%83%95%E3%83%88%E3%82%A6%E3%82%A8%E3%82%A2%E5%9F%BA%E6%9C%AC%E6%A9%9F%E8%83%BD%E8%A6%81%E6%B1%82%E4%BB%95%E6%A7%98%E6%9B%B8(Phase2%E8%8B%B1%E8%AA%9E%E7%89%88).pdf",
    },
    # --- Pillar 2: SEMATECH Fab Productivity / OEE / Contamination / Yield ---
    {
        "category": "sematech_fab_oee_contam",
        "filename": "SEMATECH_Projects_in_Advanced_Process_Control_APC_OEE.pdf",
        "title": "SEMATECH Projects in Advanced Process Control (APC, FDC, R2R, OEE & Scatterometry)",
        "url": "https://www.euvlitho.com/Publications/SEMATECH%20Projects%20in%20Advanced%20Process%20Control.pdf",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "ISMI_SEMATECH_06124825A_Environmental_Characterization_Semiconductor_Equipment.pdf",
        "title": "ISMI / SEMATECH Technology Transfer #06124825A-ENG: Guideline for Environmental Characterization of Semiconductor Process Equipment",
        "url": "https://supplier-tst.intel.com/ehs/4825aeng.pdf",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "GAO_RCED_92_223BR_SEMATECH_Technological_Progress_Contamination_Yield.pdf",
        "title": "US GAO Report: SEMATECH's Technological Progress & R&D Program (Contamination-Free Manufacturing, COO, Yield)",
        "url": "https://www.gao.gov/assets/rced-92-223br.pdf",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_ORNL_658386_Rapid_Yield_Learning_Optical_Defect_Analysis.pdf",
        "title": "ORNL / SEMATECH: Rapid Yield Learning Through Optical Defect and Electrical Test Analysis",
        "url": "https://www.osti.gov/servlets/purl/658386",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_CFMRC_554148_Contamination_Free_Manufacturing.pdf",
        "title": "DOE / SEMATECH Center for Contamination Free Manufacturing (CFMRC) Technical Report",
        "url": "https://www.osti.gov/servlets/purl/554148",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_8463_Particle_Defect_Reduction_PVD_Systems.pdf",
        "title": "SEMATECH / Sandia: Particle Defect Reduction in Semiconductor PVD Systems",
        "url": "https://www.osti.gov/servlets/purl/8463",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_ORNL_245638_Spatial_Signature_Analysis_Wafermaps.pdf",
        "title": "ORNL / SEMATECH: Spatial Signature Analysis (SSA) for Semiconductor Wafermap Defect Classification",
        "url": "https://www.osti.gov/servlets/purl/245638",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_ORNL_453520_Automated_Defect_Classification_SSA.pdf",
        "title": "ORNL / SEMATECH: Automated Defect Classification and Spatial Signature Analysis for Yield Enhancement",
        "url": "https://www.osti.gov/servlets/purl/453520",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "OSTI_SEMATECH_973695_Contaminated_EUV_Mask_Cleaning_Evaluation.pdf",
        "title": "SEMATECH / LBNL: Lithographic Performance Evaluation of a Contaminated EUV Mask After Cleaning",
        "url": "https://www.osti.gov/servlets/purl/973695",
    },
    {
        "category": "sematech_fab_oee_contam",
        "filename": "PMS_ISO_14644_2_Cleanroom_Contamination_Monitoring_Guide.pdf",
        "title": "ISO 14644-2:2015 Cleanroom Particle Monitoring and Contamination Control Application Guide",
        "url": "https://www.pmeasuring.com/wp-content/uploads/2019/03/246_iso-14644-2-2015-cleanroom-monitoring_010517.pdf",
    },
    # --- Pillar 3: NIST Semiconductor Metrology & Microelectronics Special Publications ---
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_400_100_Thin_Film_Reference_Materials_Ellipsometry.pdf",
        "title": "NIST SP 400-100: Semiconductor Measurement Technology - Thin Film Reference Materials Development (Ellipsometry)",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication400-100.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_400_99_Interlaboratory_Study_Ellipsometry_SiO2_on_Si.pdf",
        "title": "NIST SP 400-99: Interlaboratory Study of Ellipsometric Measurements of Thin Film SiO2 on Silicon",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication400-99.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_250_96_Dimensional_Measurement_Nanostructures_CD_SEM.pdf",
        "title": "NIST SP 250-96: Dimensional Measurement of Nanostructures with Scanning Electron Microscopy (CD-SEM)",
        "url": "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.250-96.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_260_165_Calibrated_Overlay_Wafer_Standard_SRM5000.pdf",
        "title": "NIST SP 260-165: Calibrated Overlay Wafer Standard (SRM 5000)",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication260-165.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NBS_SP_400_64_Resistivity_Dopant_Density_Silicon_Wafer.pdf",
        "title": "NBS SP 400-64: Relationship Between Resistivity and Dopant Density for Phosphorus- and Boron-Doped Silicon",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication400-64.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_400_97_Wafer_Level_DC_Parametric_Test_Structures.pdf",
        "title": "NIST SP 400-97: Wafer-Level DC Parametric Test Structures and Test Methods",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication400-97.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_400_83_Analysis_of_Ellipsometric_Measurements.pdf",
        "title": "NIST SP 400-83: A Software Program for Aiding the Analysis of Ellipsometric Measurements (Simple Models)",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication400-83.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_960_1_Particle_Size_Characterization_Recommended_Practice.pdf",
        "title": "NIST SP 960-1: Recommended Practice Guide - Particle Size Characterization",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication960-1.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_SP_960_13_XRay_Porosimetry_Low_k_Dielectric_Thin_Films.pdf",
        "title": "NIST SP 960-13: X-Ray Porosimetry for Low-k Dielectric Thin Films in Semiconductor Manufacturing",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication960-13.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NISTIR_6498_SEM_Sentinel_CD_SEM_Performance_Measurement.pdf",
        "title": "NISTIR 6498: SEM Sentinel - Scanning Electron Microscope Performance Measurement System",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6498.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NISTIR_6884_Silicon_Microelectronics_Programs_at_NIST.pdf",
        "title": "NISTIR 6884: Silicon Microelectronics Programs at NIST (Metrology, Interconnects, Plasma, EUV)",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir6884.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NISTIR_7604_Semiconductor_Microelectronics_Nanoelectronics_Programs.pdf",
        "title": "NISTIR 7604: Semiconductor Microelectronics and Nanoelectronics Programs at NIST",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir7604.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_CNST_NanoFab_Cleanroom_Lab_Manual.pdf",
        "title": "NIST CNST NanoFab Cleanroom Laboratory Manual",
        "url": "https://www.nist.gov/system/files/documents/2017/05/09/cleanroom_lab_manual.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NIST_CNST_NanoFab_Cleanroom_Safety_Manual.pdf",
        "title": "NIST CNST NanoFab Cleanroom Safety and Contamination Control Manual",
        "url": "https://www.nist.gov/system/files/documents/2017/05/09/cleanroom_safety_manual.pdf",
    },
    {
        "category": "nist_semiconductor_metrology",
        "filename": "NISTIR_5851_National_Semiconductor_Metrology_Program_Portfolio.pdf",
        "title": "NISTIR 5851: National Semiconductor Metrology Program Project Portfolio",
        "url": "https://nvlpubs.nist.gov/nistpubs/Legacy/IR/nistir5851r1999.pdf",
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    sz = path.stat().st_size
    if sz < MIN_PDF_BYTES:
        return False, f"too_small ({sz} bytes)"
    if sz > MAX_SINGLE_PDF_BYTES:
        return False, f"too_large ({sz} bytes)"
    with open(path, "rb") as f:
        head = f.read(1024)
    if b"%PDF-" not in head:
        return False, "not_pdf_magic"
    return True, "ok"


def scan_existing_hashes() -> tuple[dict[str, str], dict[str, dict]]:
    """Read-only SHA-256 index across all PDFs in 01_oem_manuals/."""
    global_hashes: dict[str, str] = {}
    target_existing: dict[str, dict] = {}
    for p in OEM_MANUALS_ROOT.rglob("*.pdf"):
        if not p.is_file():
            continue
        try:
            digest = sha256_file(p)
        except Exception:
            continue
        rel = str(p.relative_to(OEM_MANUALS_ROOT))
        global_hashes[digest] = rel
        if p.parent == TARGET_DIR:
            target_existing[p.name] = {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": digest,
            }
    return global_hashes, target_existing


def download_with_requests(url: str, dest_tmp: Path, timeout: int = 45) -> tuple[bool, str]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
    }
    last_err = "unknown"
    for attempt in range(3):
        dest_tmp.unlink(missing_ok=True)
        try:
            with requests.get(
                url, headers=headers, timeout=(15, timeout), stream=True, allow_redirects=True
            ) as r:
                if r.status_code != 200:
                    last_err = f"req_http_{r.status_code}"
                    if r.status_code in (403, 404, 410):
                        return False, last_err
                    time.sleep(1.5 * (attempt + 1))
                    continue
                total = 0
                with open(dest_tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            total += len(chunk)
                            if total > MAX_SINGLE_PDF_BYTES:
                                return False, "too_large_stream"
                            f.write(chunk)
            ok, reason = is_valid_pdf(dest_tmp)
            if ok:
                return True, "req_http_200"
            dest_tmp.unlink(missing_ok=True)
            return False, f"req_{reason}"
        except Exception as e:
            dest_tmp.unlink(missing_ok=True)
            last_err = f"req_exc: {str(e)[:100]}"
            time.sleep(1.5 * (attempt + 1))
    return False, last_err


def download_with_curl(url: str, dest_tmp: Path, timeout: int = 60) -> tuple[bool, str]:
    dest_tmp.unlink(missing_ok=True)
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--http1.1",
        "--retry",
        "3",
        "--retry-all-errors",
        "--retry-delay",
        "2",
        "--max-redirs",
        "10",
        "--connect-timeout",
        "15",
        "--max-time",
        str(timeout),
        "-A",
        USER_AGENT,
        "-H",
        "Accept: application/pdf,application/octet-stream;q=0.9,*/*;q=0.8",
        "-w",
        "\n%{http_code}",
        "-o",
        str(dest_tmp),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 25)
        if proc.returncode != 0:
            dest_tmp.unlink(missing_ok=True)
            return False, f"curl_rc={proc.returncode}: {proc.stderr.strip()[:120]}"
        lines = proc.stdout.strip().splitlines()
        code = lines[-1] if lines else "0"
        if not code.startswith("2"):
            dest_tmp.unlink(missing_ok=True)
            return False, f"http_{code}"
        ok, reason = is_valid_pdf(dest_tmp)
        if not ok:
            dest_tmp.unlink(missing_ok=True)
            return False, reason
        return True, f"curl_http_{code}"
    except Exception as e:
        dest_tmp.unlink(missing_ok=True)
        return False, f"curl_exc: {e}"


def download_resilient(url: str, dest_tmp: Path) -> tuple[bool, str]:
    # Try requests first (uses OpenSSL, avoids Windows schannel TLS resets), fallback to curl.exe
    ok, detail = download_with_requests(url, dest_tmp)
    if ok:
        return True, detail
    if detail in ("req_http_404", "req_http_410", "req_not_pdf_magic"):
        return False, detail
    ok2, detail2 = download_with_curl(url, dest_tmp)
    if ok2:
        return True, detail2
    return False, f"{detail} | {detail2}"


def interleave_candidates(cands: list[dict]) -> list[dict]:
    """Round-robin interleave across categories so all 3 pillars are balanced."""
    buckets: dict[str, list[dict]] = {}
    for c in cands:
        buckets.setdefault(c["category"], []).append(c)
    order: list[dict] = []
    keys = list(buckets.keys())
    idx = 0
    while any(buckets[k] for k in keys):
        k = keys[idx % len(keys)]
        if buckets[k]:
            order.append(buckets[k].pop(0))
        idx += 1
    return order


def main() -> None:
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    global_hashes, target_existing = scan_existing_hashes()
    print(f"[INIT] Indexed {len(global_hashes)} existing PDFs in {OEM_MANUALS_ROOT}", flush=True)
    print(f"[INIT] Existing PDFs in target dir: {len(target_existing)}", flush=True)

    lock = threading.Lock()
    downloaded_records: list[dict] = []
    skipped_duplicates: list[dict] = []
    failed_records: list[dict] = []

    cand_by_name = {c["filename"]: c for c in CANDIDATES}
    for fname, info in sorted(target_existing.items()):
        c = cand_by_name.get(fname, {})
        downloaded_records.append(
            {
                "category": c.get("category", "existing"),
                "filename": fname,
                "title": c.get("title", fname),
                "url": c.get("url", ""),
                "bytes": info["bytes"],
                "mb": round(info["bytes"] / (1024 * 1024), 3),
                "sha256": info["sha256"],
                "status": "already_present",
            }
        )

    ordered = interleave_candidates(CANDIDATES)
    to_fetch = [c for c in ordered if c["filename"] not in target_existing]

    def process_one(cand: dict) -> None:
        with lock:
            if len(downloaded_records) >= TARGET_MAX_PDFS:
                return
        tmp = TARGET_DIR / f".tmp_{cand['filename']}.part"
        ok, detail = download_resilient(cand["url"], tmp)
        if not ok:
            with lock:
                failed_records.append(
                    {
                        "category": cand["category"],
                        "filename": cand["filename"],
                        "url": cand["url"],
                        "reason": detail,
                    }
                )
            print(f"  [FAIL] {cand['filename']} -> {detail}", flush=True)
            return

        digest = sha256_file(tmp)
        size_b = tmp.stat().st_size
        with lock:
            if len(downloaded_records) >= TARGET_MAX_PDFS:
                tmp.unlink(missing_ok=True)
                return
            if digest in global_hashes:
                dup_of = global_hashes[digest]
                tmp.unlink(missing_ok=True)
                skipped_duplicates.append(
                    {
                        "category": cand["category"],
                        "filename": cand["filename"],
                        "url": cand["url"],
                        "sha256": digest,
                        "duplicate_of": dup_of,
                    }
                )
                print(f"  [DUP ] {cand['filename']} == {dup_of}", flush=True)
                return

            final_path = TARGET_DIR / cand["filename"]
            tmp.replace(final_path)
            global_hashes[digest] = str(final_path.relative_to(OEM_MANUALS_ROOT))
            rec = {
                "category": cand["category"],
                "filename": cand["filename"],
                "title": cand["title"],
                "url": cand["url"],
                "bytes": size_b,
                "mb": round(size_b / (1024 * 1024), 3),
                "sha256": digest,
                "status": f"downloaded ({detail})",
            }
            downloaded_records.append(rec)
            print(
                f"  [OK  ] ({len(downloaded_records)}/{TARGET_MAX_PDFS}) "
                f"{cand['filename']} ({rec['mb']:.2f} MB) [{detail}]",
                flush=True,
            )

    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = []
        for cand in to_fetch:
            futs.append(ex.submit(process_one, cand))
            time.sleep(0.3)
        for f in concurrent.futures.as_completed(futs):
            f.result()

    for part in TARGET_DIR.glob(".tmp_*.part"):
        part.unlink(missing_ok=True)

    by_category: dict[str, dict] = {}
    total_bytes = 0
    for rec in downloaded_records:
        cat = rec["category"]
        by_category.setdefault(cat, {"count": 0, "bytes": 0, "mb": 0.0})
        by_category[cat]["count"] += 1
        by_category[cat]["bytes"] += rec["bytes"]
        total_bytes += rec["bytes"]
    for cat in by_category:
        by_category[cat]["mb"] = round(by_category[cat]["bytes"] / (1024 * 1024), 3)

    report = {
        "agent": "agentF_semi_cim_nist",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "target_dir": str(TARGET_DIR),
        "dedup_scope": str(OEM_MANUALS_ROOT),
        "total_verified_pdfs": len(downloaded_records),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
        "by_category": by_category,
        "skipped_duplicates_count": len(skipped_duplicates),
        "failed_count": len(failed_records),
        "files": downloaded_records,
        "skipped_duplicates": skipped_duplicates,
        "failures": failed_records,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===", flush=True)
    print(f"Verified PDFs : {report['total_verified_pdfs']}", flush=True)
    print(f"Total MB      : {report['total_mb']} MB", flush=True)
    for cat, stats in by_category.items():
        print(f"  - {cat:30s}: {stats['count']} PDFs ({stats['mb']} MB)", flush=True)
    print(f"Duplicates    : {len(skipped_duplicates)}", flush=True)
    print(f"Failures      : {len(failed_records)}", flush=True)
    print(f"Report saved  : {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
