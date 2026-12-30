import concurrent.futures
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

OEM_ROOT = Path(r"./data\01_oem_manuals")
DEST_DIR = OEM_ROOT / "expanded_oem"
REPORT_PATH = DEST_DIR / "_agentB_report.json"

MIN_PDF_BYTES = 20 * 1024  # 20 KB minimum
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)

OEM_EXPANDED_SOURCES = [
    # --- 1. KLA-Tencor ---
    {
        "filename": "KLA_Tencor_P17_P7_Surface_Profiler_Manual.pdf",
        "vendor": "KLA-Tencor",
        "category": "Metrology / Surface Profiler",
        "tool_model": "P-17 / P-7",
        "urls": [
            "https://atc.zju.edu.cn/upload/file/20240428/1714270842497215.pdf",
        ],
    },
    {
        "filename": "KLA_Tencor_AlphaStep_DSeries_User_Manual.pdf",
        "vendor": "KLA-Tencor",
        "category": "Metrology / Surface Profiler",
        "tool_model": "Alpha-Step D-500 / D-600 / P-15",
        "urls": [
            "https://www.epfl.ch/research/facilities/cmi/wp-content/uploads/2020/06/D-Series_User_Manual.pdf",
            "https://nfc.arizona.edu/sites/default/files/2022-02/P15%20Manual.pdf",
        ],
    },
    {
        "filename": "KLA_Tencor_Surfscan_Operations_Manual.pdf",
        "vendor": "KLA-Tencor",
        "category": "Metrology / Wafer Defect Inspection",
        "tool_model": "Surfscan 6100 / 6200",
        "urls": [
            "https://wiki.nanofab.ucsb.edu/w/images/9/96/Surfscan-Operation-Manual.pdf",
        ],
    },
    # --- 2. SUSS MicroTec / Karl Suss ---
    {
        "filename": "SUSS_MA6_MA8_Mask_Aligner_Manual.pdf",
        "vendor": "SUSS MicroTec / Karl Suss",
        "category": "Lithography / Mask Aligner",
        "tool_model": "MA6 / MA8 / BA6",
        "urls": [
            "https://www.cnfusers.cornell.edu/sites/default/files/Equipment-Resources/User%20Manual_0.pdf",
            "https://www.epfl.ch/research/facilities/cmi/wp-content/uploads/2024/11/MJB4_manual_2024.pdf",
        ],
    },
    {
        "filename": "SUSS_MJB4_Mask_Aligner_User_Manual.pdf",
        "vendor": "SUSS MicroTec / Karl Suss",
        "category": "Lithography / Mask Aligner",
        "tool_model": "MJB4",
        "urls": [
            "https://cns1.rc.fas.harvard.edu/facilities/docs/SOP041_r1_6_MJB4%20User%20Manual.pdf",
            "https://www.epfl.ch/research/facilities/cmi/wp-content/uploads/2024/11/MJB4_manual_2024.pdf",
            "https://wiki.nanofab.usc.edu/images/c/c4/Mask_Aligner_MJB4_SOP.pdf",
        ],
    },
    # --- 3. Leybold Vacuum ---
    {
        "filename": "Leybold_TURBOVAC_Classic_Operating_Manual.pdf",
        "vendor": "Leybold",
        "category": "Vacuum / Turbo Pump",
        "tool_model": "TURBOVAC Classic Line",
        "urls": [
            "https://uhvts.com/wp-content/uploads/2021/03/Leybold-Vacuum-TURBOVAC-Classic-Line-Operating-Instructions.pdf",
            "https://www.ajvs.com/technical-library-download?filename=Leybold_TURBOVAC_90i_250i_350i_450i.pdf&fileid=2045",
        ],
    },
    {
        "filename": "Leybold_DRYVAC_DV450_DV1200_Manual.pdf",
        "vendor": "Leybold",
        "category": "Vacuum / Dry Roots Pump",
        "tool_model": "DRYVAC DV 450 / DV 650 / DV 1200",
        "urls": [
            "https://www.ptb-sales.com/manuals/leybold/dryvac-dv450-1200.pdf",
            "https://www.ptb-sales.com/manuals/leybold/dryvac-p.pdf",
        ],
    },
    {
        "filename": "Leybold_SOGEVAC_SV630B_SV750B_Manual.pdf",
        "vendor": "Leybold",
        "category": "Vacuum / Rotary Vane Pump",
        "tool_model": "SOGEVAC SV630 B / SV750 B",
        "urls": [
            "https://www.lesker.com/newweb/vacuum_pumps/pdf/manuals/sv630b%20manual.pdf",
            "https://www.ajvs.com/library/Leybold_SV200_SV300_Manual_Operation_Instructions.pdf",
        ],
    },
    {
        "filename": "Leybold_Phoenix_L300i_Leak_Detector_Manual.pdf",
        "vendor": "Leybold",
        "category": "Vacuum / Helium Leak Detector",
        "tool_model": "PHOENIX L300i / Vario",
        "urls": [
            "https://www.ajvs.com/technical-library-download?filename=Leybold%20Phoenix%20L300i%20Leak%20Detector%20Operation%20Manual.pdf&fileid=3372",
            "https://www.ajvs.com/library/PhoeniX%20Vario.pdf",
        ],
    },
    # --- 4. INFICON ---
    {
        "filename": "INFICON_VGC501_VGC502_VGC503_Manual.pdf",
        "vendor": "INFICON",
        "category": "Vacuum / Gauge Controller",
        "tool_model": "VGC501 / VGC502 / VGC503",
        "urls": [
            "https://eurovacuum.eu/app/uploads/2016/09/User-Manual-VGC50x-EN.pdf",
        ],
    },
    {
        "filename": "INFICON_VGC402_VGC403_Gauge_Controller_Manual.pdf",
        "vendor": "INFICON",
        "category": "Vacuum / Gauge Controller",
        "tool_model": "VGC402 / VGC403",
        "urls": [
            "https://www.artisantg.com/info/Inficon_VGC403_Manual_201851410859.pdf",
        ],
    },
    # --- 5. Varian / Agilent ---
    {
        "filename": "Agilent_Varian_TV301SF_Turbo_Pump_Manual.pdf",
        "vendor": "Agilent / Varian",
        "category": "Vacuum / Turbo Pump",
        "tool_model": "Turbo-V 301 SF",
        "urls": [
            "https://www.ajvs.com/technical-library-download?filename=Agilent_TV_301SF_Turbo_Pump_User_Manual.pdf&fileid=1261",
            "https://www.ajvs.com/technical-library-download?filename=Agilent_TV301_Pumping_Station_Manual.pdf&fileid=113",
        ],
    },
    {
        "filename": "Agilent_Varian_VS_Series_Leak_Detector_Manual.pdf",
        "vendor": "Agilent / Varian",
        "category": "Vacuum / Helium Leak Detector",
        "tool_model": "VS Series",
        "urls": [
            "https://www.ajvs.com/technical-library-download?filename=Agilent_VS_Series_Leak_Detector_Instruction_Manual.pdf&fileid=906",
            "https://www.ajvs.com/technical-library-download?filename=Varian%20979C%20Helium%20Leak%20Detector%20Operations%20Manual.pdf&fileid=1899",
        ],
    },
    {
        "filename": "Agilent_XGS600_Vacuum_Gauge_Controller_Manual.pdf",
        "vendor": "Agilent / Varian",
        "category": "Vacuum / Gauge Controller",
        "tool_model": "XGS-600",
        "urls": [
            "https://www.ajvs.com/technical-library-download?filename=Agilent_XGS_600_Gauge_Controller_Instruction_Manual.pdf&fileid=1058",
        ],
    },
    # --- 6. Brooks Automation / CTI-Cryogenics ---
    {
        "filename": "Brooks_CTI_OnBoard_IS1000_Cryopump_Manual.pdf",
        "vendor": "Brooks / CTI-Cryogenics",
        "category": "Vacuum / Cryopump",
        "tool_model": "On-Board IS 1000",
        "urls": [
            "https://www.ptbsales.com/media/productattach//o/n/on-board-is-1000.pdf",
        ],
    },
    {
        "filename": "Brooks_CTI_8200_Cryopump_Compressor_Manual.pdf",
        "vendor": "Brooks / CTI-Cryogenics",
        "category": "Vacuum / Cryopump Compressor",
        "tool_model": "CTI-Cryogenics 8200 Compressor",
        "urls": [
            "https://www.nanofab.utah.edu/wp-content/uploads/2022/11/TMV-Manual.pdf",
        ],
    },
    {
        "filename": "Brooks_Automation_Guidance_1000A_Robot_Controller_Manual.pdf",
        "vendor": "Brooks Automation",
        "category": "Wafer Handling / Robotics Controller",
        "tool_model": "Guidance 1000A (MagnaTran)",
        "urls": [
            "https://manuals.brooks.com/getmedia/60b56764-b559-419d-b035-46eb7d413380/Guidance1000A.pdf",
        ],
    },
    # --- 7. Thermo NESLAB / SMC ---
    {
        "filename": "Thermo_NESLAB_ThermoFlex_Chiller_Manual.pdf",
        "vendor": "Thermo Scientific / NESLAB",
        "category": "Thermal / Recirculating Chiller",
        "tool_model": "ThermoFlex Series",
        "urls": [
            "https://documents.thermofisher.com/TFS-Assets/CMD/Product-Guides/Neslab-ThermoFlex-Manual-rev07-11-08.pdf",
        ],
    },
    {
        "filename": "Thermo_NESLAB_Merlin_Chiller_Manual.pdf",
        "vendor": "Thermo Scientific / NESLAB",
        "category": "Thermal / Recirculating Chiller",
        "tool_model": "Merlin Series",
        "urls": [
            "https://neurophysics.ucsd.edu/Manuals/Thermo/NESLAB%20Merlin%20Recirculating%20Chillers.pdf",
        ],
    },
    {
        "filename": "SMC_HRS_Series_ThermoChiller_Manual.pdf",
        "vendor": "SMC",
        "category": "Thermal / Thermo-Chiller",
        "tool_model": "HRS012 / HRS018 / HRS024 / HRS030",
        "urls": [
            "https://static.smc.eu/binaries/content/assets/smc_global/product-documentation/installationmaintenance-manuals/en/imm_hrs_tfr02en.pdf",
        ],
    },
    # --- 8. Keithley 4200 / Keysight B1500A / Cascade ---
    {
        "filename": "Keithley_4200_SCS_Reference_Manual.pdf",
        "vendor": "Keithley / Tektronix",
        "category": "Parametric Test / Semiconductor Analyzer",
        "tool_model": "4200-SCS",
        "urls": [
            "https://download.tek.com/manual/4200-901-01S_May2017_Ref_0.pdf",
        ],
    },
    {
        "filename": "Keysight_B1500A_User_Guide.pdf",
        "vendor": "Keysight Technologies",
        "category": "Parametric Test / Semiconductor Analyzer",
        "tool_model": "B1500A",
        "urls": [
            "https://www.keysight.com/us/en/assets/9018-01850/user-manuals/9018-01850.pdf",
            "https://www.keysight.com/us/en/assets/7018-04177/handbooks/5992-1533EN.pdf",
            "https://www.keysight.com/us/en/assets/7018-04177/technical-overviews-archived/5991-3569.pdf",
        ],
    },
    {
        "filename": "Cascade_Microtech_Summit_Probe_Station_Manual.pdf",
        "vendor": "Cascade Microtech / FormFactor",
        "category": "Wafer Probing / Probe Station",
        "tool_model": "Summit 11861 / MS1",
        "urls": [
            "https://www.scu.edu/media/school-of-engineering/photos/cns/Cascade-11861-6-Manual.pdf",
            "https://www.artisantg.com/info/Cascade_Microtech_MS1_Manual_202313174523.pdf",
        ],
    },
    # --- 9. Applied Materials / Canon ---
    {
        "filename": "AppliedMaterials_P5000_TEOS_Chamber_SOP.pdf",
        "vendor": "Applied Materials (RIT SMFL)",
        "category": "CVD / Etch Process Tool",
        "tool_model": "P5000",
        "urls": [
            "https://nano-fab.git-pages.rit.edu/lab-user-information/Manuals/P5000_Chamber_A_TEOS.pdf",
            "https://www.limitekltd.com/resources/uploads/pdf/(AM023)%20AMAT%20P5000.pdf",
        ],
    },
    {
        "filename": "Canon_Stepper_Reticle_Operation_Guide.pdf",
        "vendor": "Canon (DTU Nanolab)",
        "category": "Lithography / Stepper",
        "tool_model": "Canon FPA Stepper",
        "urls": [
            "https://labadviser.nanolab.dtu.dk/images/9/91/Canon_Stepper_Reticle_Guide_v0_03.pdf",
        ],
    },
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_existing_hashes() -> dict[str, str]:
    """Return {sha256: relative_path} for all existing PDFs in 01_oem_manuals outside expanded_oem."""
    hashes: dict[str, str] = {}
    for p in OEM_ROOT.rglob("*"):
        if not p.is_file():
            continue
        if DEST_DIR in p.parents:
            continue
        if p.suffix.lower() != ".pdf":
            continue
        hashes[sha256_file(p)] = str(p.relative_to(OEM_ROOT))
    return hashes


def inspect_pdf(path: Path) -> tuple[bool, str]:
    if not path.exists():
        return False, "file missing"
    size = path.stat().st_size
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except Exception as e:
        return False, f"read error: {e}"
    if not head.startswith(b"%PDF-"):
        if b"<html" in head.lower() or b"<!doctype html" in head.lower():
            return False, f"HTML response instead of PDF ({size} bytes)"
        return False, f"does not start with %PDF- (size={size}, head={head[:24]!r})"
    if size < MIN_PDF_BYTES:
        return False, f"PDF too small ({size} bytes < {MIN_PDF_BYTES})"
    return True, "ok"


def curl_download(url: str, dest: Path, timeout: int = 120) -> tuple[bool, int, str, str]:
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--retry", "3",
        "--retry-delay", "2",
        "--retry-all-errors",
        "--max-redirs", "15",
        "--connect-timeout", "20",
        "--max-time", str(timeout),
        "-A", USER_AGENT,
        "-w", "\n%{http_code}\t%{url_effective}",
        "-o", str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 30)
        lines = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        parts = tail.split("\t", 1)
        code = int(parts[0]) if parts and parts[0].isdigit() else 0
        final_url = parts[1] if len(parts) > 1 else url
        if proc.returncode != 0:
            return False, code, final_url, f"curl exit {proc.returncode}: {proc.stderr.strip()[:200]}"
        if code < 200 or code >= 300:
            return False, code, final_url, f"HTTP {code}"
        return True, code, final_url, ""
    except Exception as e:
        return False, 0, url, str(e)


def urllib_download(url: str, dest: Path, timeout: int = 90) -> tuple[bool, str, str]:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            with open(dest, "wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    f.write(chunk)
        return True, final_url, ""
    except Exception as e:
        return False, url, f"urllib error: {e}"


def download_one(item: dict) -> dict:
    dest = DEST_DIR / item["filename"]
    entry = {
        "filename": item["filename"],
        "vendor": item["vendor"],
        "category": item["category"],
        "tool_model": item["tool_model"],
        "resolved_url": item["urls"][0],
        "size_bytes": 0,
        "sha256": "",
        "status": "failed",
        "error": "",
    }

    if dest.exists():
        valid, _ = inspect_pdf(dest)
        if valid:
            entry["size_bytes"] = dest.stat().st_size
            entry["sha256"] = sha256_file(dest)
            entry["status"] = "ok"
            print(f"[SKIP-OK] {item['filename']} ({entry['size_bytes'] // 1024} KB)", flush=True)
            return entry
        dest.unlink(missing_ok=True)

    last_err = ""
    last_url = item["urls"][0]

    for url in item["urls"]:
        ok, code, final_url, err = curl_download(url, dest, timeout=120)
        last_url = final_url or url
        if not ok:
            dest.unlink(missing_ok=True)
            # Fallback to Python OpenSSL (urllib) in case Windows Schannel failed
            ok2, final_url2, err2 = urllib_download(url, dest, timeout=90)
            if ok2:
                last_url = final_url2 or url
            else:
                dest.unlink(missing_ok=True)
                last_err = f"{err} | {err2}"
                continue

        valid, detail = inspect_pdf(dest)
        if valid:
            entry["resolved_url"] = last_url
            entry["size_bytes"] = dest.stat().st_size
            entry["sha256"] = sha256_file(dest)
            entry["status"] = "ok"
            entry["error"] = ""
            print(f"[OK] {item['filename']} ({entry['size_bytes'] // 1024} KB) <- {last_url[:95]}", flush=True)
            return entry

        dest.unlink(missing_ok=True)
        last_err = detail

    entry["resolved_url"] = last_url
    entry["error"] = last_err
    print(f"[FAIL] {item['filename']} -> {last_err} (resolved={last_url[:95]})", flush=True)
    return entry


def main():
    DEST_DIR.mkdir(parents=True, exist_ok=True)
    existing_hashes = load_existing_hashes()
    print(f"Loaded {len(existing_hashes)} existing OEM PDF SHA-256 hashes for deduplication.", flush=True)

    expected_names = {item["filename"] for item in OEM_EXPANDED_SOURCES}
    for p in DEST_DIR.iterdir():
        if p.is_file() and p.suffix.lower() == ".pdf" and p.name not in expected_names:
            p.unlink(missing_ok=True)
            print(f"[CLEANUP] Removed stray file: {p.name}", flush=True)

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        futs = [ex.submit(download_one, item) for item in OEM_EXPANDED_SOURCES]
        for fut in futs:
            results.append(fut.result())

    # Deduplicate against existing 01_oem_manuals and within expanded_oem
    seen_hashes = dict(existing_hashes)
    duplicates_removed = []
    for r in results:
        if r["status"] != "ok":
            continue
        h = r["sha256"]
        dest = DEST_DIR / r["filename"]
        if h in seen_hashes:
            dest.unlink(missing_ok=True)
            r["status"] = "duplicate_removed"
            r["error"] = f"Duplicate SHA-256 of {seen_hashes[h]}"
            r["size_bytes"] = 0
            duplicates_removed.append({"filename": r["filename"], "duplicate_of": seen_hashes[h]})
            print(f"[DEDUP] Removed {r['filename']} (duplicate of {seen_hashes[h]})", flush=True)
        else:
            seen_hashes[h] = f"expanded_oem/{r['filename']}"

    # Final verification sweep over expanded_oem
    invalid_removed = []
    for p in DEST_DIR.iterdir():
        if not p.is_file() or p.name.startswith("_"):
            continue
        valid, detail = inspect_pdf(p)
        if not valid:
            p.unlink(missing_ok=True)
            invalid_removed.append({"filename": p.name, "reason": detail})

    ok_files = [r for r in results if r["status"] == "ok"]
    failed_files = [r for r in results if r["status"] != "ok"]
    total_bytes = sum(r["size_bytes"] for r in ok_files)

    report = {
        "summary": {
            "total_attempted": len(results),
            "succeeded": len(ok_files),
            "failed": len(failed_files),
            "duplicates_removed": len(duplicates_removed),
            "invalid_removed": len(invalid_removed),
            "total_size_bytes": total_bytes,
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        },
        "files": results,
        "duplicates_removed": duplicates_removed,
        "invalid_removed": invalid_removed,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n=== AGENT B SUMMARY: {len(ok_files)}/{len(results)} valid unique PDFs, "
        f"{report['summary']['total_size_mb']:.2f} MB ===",
        flush=True,
    )
    print(f"Report saved to: {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
