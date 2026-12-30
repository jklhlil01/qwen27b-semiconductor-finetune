import concurrent.futures
import json
import subprocess
from pathlib import Path

BASE_DIR = Path(r"./data\01_oem_manuals")
REPORT_PATH = BASE_DIR / "_agent1_report.json"

SUBDIRS = [
    "vacuum_pumps",
    "rf_power_generators",
    "gas_mfc_pressure_valves",
    "secs_gem_standards",
]

MIN_PDF_BYTES = 10 * 1024  # 10 KB

OEM_PDF_SOURCES = [
    # --- vacuum_pumps ---
    {
        "subdir": "vacuum_pumps",
        "filename": "Edwards_EPX_HiVac_Dry_Pump_Manual_Alarms.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "EPX HiVac",
        "urls": [
            "https://www.trilliumus.com/content/dam/brands/trillium/documents/product-manuals/dry-pumps/boc-edwards-epx-pump-manual.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Edwards_EXS_Dry_Screw_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "EXS Series",
        "urls": [
            "https://aresvakum.com/wp-content/uploads/2022/06/EXS-Instructions.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Edwards_QDP40_QDP80_Drystar_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "QDP40/QDP80",
        "urls": [
            "https://nfc.arizona.edu/sites/default/files/2022-02/edwards_install.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Edwards_nXRi_Dry_Vacuum_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "nXR30i-120i",
        "urls": [
            "https://www.lesker.com/newweb/vacuum_pumps/pdf/manuals/nxri-manual.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Edwards_Vacuum_Systems_Safety_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Safety",
        "tool_model": "General Vacuum",
        "urls": [
            "https://www.edwardsvacuum.com/content/dam/brands/edwards-vacuum/edwards-website-assets/corporate/documents/edwards-vacuum-safety-booklet.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Pfeiffer_HiPace_300_TC400_Manual_ErrorCodes.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 300 / TC 400",
        "urls": [
            "https://www.fergutec.com/wp-content/uploads/2014/05/Pfeiffer-HiPace-300.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Pfeiffer_HiPace_1500_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 1500",
        "urls": [
            "https://www.ptb-sales.com/manuals/pfeiffer/hipace1500.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Pfeiffer_HiPace_800M_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 800 M",
        "urls": [
            "https://www.elettra.eu/images/Documents/Materials%20Science/manuals/download/HiPace800M.pdf",
        ],
    },
    {
        "subdir": "vacuum_pumps",
        "filename": "Pfeiffer_HiPace_Artisan_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace Series",
        "urls": [
            "https://www.artisantg.com/info/Pfeiffer_Vacuum_DCU_002_Manual_202671414211.pdf",
        ],
    },
    # --- rf_power_generators ---
    {
        "subdir": "rf_power_generators",
        "filename": "AdvancedEnergy_MDX500_Magnetron_Drive_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF / DC Power (PVD/Etch)",
        "tool_model": "MDX 500",
        "urls": [
            "https://uhv.cheme.cmu.edu/manuals/mdx.500.magnetrondrive.pdf",
        ],
    },
    {
        "subdir": "rf_power_generators",
        "filename": "AdvancedEnergy_MDX_MIT_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF / DC Power (PVD/Etch)",
        "tool_model": "MDX Series",
        "urls": [
            "https://mtl.mit.edu/pipermail/labnetwork/attachments/20130523/0d446f2c/attachment.pdf",
        ],
    },
    {
        "subdir": "rf_power_generators",
        "filename": "AdvancedEnergy_Cesar_1310_RF_Generator_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF Power (Etch/CVD)",
        "tool_model": "Cesar 1310",
        "urls": [
            "http://systa.kr/PDF/CESAR_1310-01E.pdf",
        ],
    },
    {
        "subdir": "rf_power_generators",
        "filename": "AdvancedEnergy_RFX600_RF_Generator_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF Power (Etch/CVD)",
        "tool_model": "RFX 600 / RFX 600A",
        "urls": [
            "https://www.nanofab.utah.edu/wp-content/uploads/2022/10/AdvancedEnergy-RFX600generator-manual.pdf",
        ],
    },
    # --- gas_mfc_pressure_valves ---
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "MKS_247D_FourChannel_MFC_Readout_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Gas Delivery / MFC",
        "tool_model": "Type 247D",
        "urls": [
            "https://www.lesker.com/newweb/process_instruments/pdf/manuals/kjlc-mks-247d-mfc-controller-manual.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "MKS_GSeries_GE50A_GM50A_MFC_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Gas Delivery / MFC",
        "tool_model": "GE50A / GM50A",
        "urls": [
            "https://www.lesker.com/newweb/process_instruments/pdf/manuals/mks-mfc-gseries-manual.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "MKS_Baratron_Pressure_Transducer_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Chamber Pressure / Baratron",
        "tool_model": "Baratron 622A-629A",
        "urls": [
            "https://uhv.cheme.cmu.edu/manuals/mks.absolutepressure.trans.pdf.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "Horiba_SEC_N100_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "SEC-N100",
        "urls": [
            "https://static.horiba.com/fileadmin/Horiba/Semiconductor/Resources/Manual_Downloads/N100/I031233400A.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "Horiba_S48_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "S48 Series",
        "urls": [
            "https://static.horiba.com/fileadmin/Horiba/Products/Semiconductor/Fluid_Control/S48_Series/CI300005C_S48_M__Bx2x1_E_.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "Horiba_SEC_Z500_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "SEC-Z500",
        "urls": [
            "https://static.horiba.com/fileadmin/Horiba/Semiconductor/Resources/Manual_Downloads/Z500/I031017300.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "VAT_Series_10_8_UHV_Gate_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Isolation Valve",
        "tool_model": "Series 10.8",
        "urls": [
            "https://www.vatgroup.com/uploads/downloads/file/108_UHV_Gate_Valve_10836_CE48_Manual-278737EB_r.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "VAT_Series_651_Pendulum_Control_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Pressure Control Valve",
        "tool_model": "Series 651",
        "urls": [
            "https://www.artisantg.com/info/VAT_238086_Manual_20181029172534.pdf",
        ],
    },
    {
        "subdir": "gas_mfc_pressure_valves",
        "filename": "VAT_Series_01_Mini_UHV_Gate_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Isolation Valve",
        "tool_model": "Series 01",
        "urls": [
            "https://www.elettra.eu/images/Documents/Materials%20Science/manuals/download/VAT.pdf",
        ],
    },
    # --- secs_gem_standards ---
    {
        "subdir": "secs_gem_standards",
        "filename": "Mitsubishi_SECS_GEM_Interface_Manual.pdf",
        "vendor": "Mitsubishi Electric / SEMI",
        "module": "CIM / SECS-GEM (E5/E30)",
        "tool_model": "SECS/GEM",
        "urls": [
            "https://dl.mitsubishielectric.com/dl/fa/document/manual/plc/sh082483eng/sh082483engg.pdf",
        ],
    },
    {
        "subdir": "secs_gem_standards",
        "filename": "GPD_Global_SECS_GEM_Standards_Guide.pdf",
        "vendor": "GPD Global / SEMI",
        "module": "CIM / SECS-GEM (E4/E5/E30)",
        "tool_model": "SECS/GEM",
        "urls": [
            "https://gpd-global.com/pdf/doc/FLOwareGEMInterface_1.2.0.pdf",
        ],
    },
    {
        "subdir": "secs_gem_standards",
        "filename": "EdgeIntegration_GEM_SECS_HSMS_Guide.pdf",
        "vendor": "Edge Integration / SEMI",
        "module": "CIM / SECS-GEM (E5/E30/E37)",
        "tool_model": "SECS/GEM/HSMS",
        "urls": [
            "http://www.edgeintegration.com/downloads/Guide_to_understanding_SECS.pdf",
        ],
    },
    {
        "subdir": "secs_gem_standards",
        "filename": "GatherTech_SECS_GEM_Interface_Manual.pdf",
        "vendor": "Gather System Technology / SEMI",
        "module": "CIM / SECS-GEM (E5/E30/E37)",
        "tool_model": "SECS/GEM/HSMS",
        "urls": [
            "https://secs-docs.gathertech.com.tw/",
        ],
    },
]


def ensure_dirs():
    for s in SUBDIRS:
        (BASE_DIR / s).mkdir(parents=True, exist_ok=True)


def load_prev_resolved() -> dict[str, str]:
    if not REPORT_PATH.exists():
        return {}
    try:
        data = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        return {
            f["filename"]: f["resolved_url"]
            for f in data.get("files", [])
            if f.get("status") == "ok" and f.get("resolved_url")
        }
    except Exception:
        return {}


def inspect_file(path: Path) -> tuple[bool, bool, str]:
    """
    Returns (is_valid_pdf, requires_login, detail).
    A valid PDF must start with %PDF- and be > 10 KB.
    """
    if not path.exists():
        return False, False, "file missing"
    size = path.stat().st_size
    try:
        with open(path, "rb") as f:
            head = f.read(4096)
    except Exception as e:
        return False, False, f"read error: {e}"

    starts_pdf = head.startswith(b"%PDF-")
    if starts_pdf and size > MIN_PDF_BYTES:
        return True, False, "ok"

    text_lower = head.decode("utf-8", errors="ignore").lower()
    login_hints = (
        "sign in", "log in", "login", "account", "password", "sso",
        "authentication", "access denied", "unauthorized", "register to download",
    )
    requires_login = any(h in text_lower for h in login_hints)

    if starts_pdf and size <= MIN_PDF_BYTES:
        return False, False, f"PDF too small ({size} bytes <= {MIN_PDF_BYTES})"
    if b"<html" in head.lower() or b"<!doctype html" in head.lower():
        return False, requires_login, "HTML page instead of PDF" + (" (login/access wall)" if requires_login else "")
    return False, requires_login, f"does not start with %PDF- (size={size}, head={head[:24]!r})"


def curl_download(url: str, dest: Path, timeout: int = 75) -> tuple[bool, int, str, str]:
    """Download using curl.exe -L. Returns (curl_ok, http_code, effective_url, err_msg)."""
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--max-redirs", "12",
        "--connect-timeout", "15",
        "--max-time", str(timeout),
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        "-w", "\n%{http_code}\t%{url_effective}",
        "-o", str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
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


def process_one(item: dict, prev_resolved: dict[str, str]) -> dict:
    dest = BASE_DIR / item["subdir"] / item["filename"]
    urls = item["urls"]
    base_entry = {
        "subdir": item["subdir"],
        "filename": item["filename"],
        "vendor": item["vendor"],
        "module": item["module"],
        "tool_model": item["tool_model"],
        "resolved_url": prev_resolved.get(item["filename"], urls[0]),
        "size_bytes": 0,
        "status": "failed",
        "requires_login": False,
        "error": "",
    }

    if dest.exists():
        valid, _, _ = inspect_file(dest)
        if valid:
            base_entry["size_bytes"] = dest.stat().st_size
            base_entry["status"] = "ok"
            print(f"[SKIP-OK] {item['subdir']}/{item['filename']} ({base_entry['size_bytes'] // 1024} KB)", flush=True)
            return base_entry
        else:
            dest.unlink(missing_ok=True)

    last_err = ""
    last_url = urls[0]
    any_login = False

    for candidate_url in urls:
        curl_ok, http_code, final_url, err = curl_download(candidate_url, dest, timeout=75)
        last_url = final_url or candidate_url
        url_lower = last_url.lower()
        url_login_hint = any(k in url_lower for k in ("login", "signin", "sign-in", "auth", "sso", "account"))

        if not curl_ok:
            req_login = http_code in (401, 403) or url_login_hint
            if dest.exists():
                _, file_login, _ = inspect_file(dest)
                req_login = req_login or file_login
                dest.unlink(missing_ok=True)
            any_login = any_login or req_login
            last_err = err
            continue

        valid, file_login, detail = inspect_file(dest)
        if valid:
            base_entry["resolved_url"] = last_url
            base_entry["size_bytes"] = dest.stat().st_size
            base_entry["status"] = "ok"
            base_entry["error"] = ""
            base_entry["requires_login"] = False
            print(f"[OK] {item['subdir']}/{item['filename']} ({base_entry['size_bytes'] // 1024} KB) <- {last_url[:90]}", flush=True)
            return base_entry
        else:
            dest.unlink(missing_ok=True)
            any_login = any_login or file_login or url_login_hint
            last_err = detail

    base_entry["resolved_url"] = last_url
    base_entry["requires_login"] = any_login
    base_entry["error"] = last_err
    print(f"[FAIL] {item['subdir']}/{item['filename']} -> {last_err} (resolved={last_url[:90]})", flush=True)
    return base_entry


def verify_all_on_disk() -> list[str]:
    """Final sweep over every PDF in 01_oem_manuals to ensure 0 invalid files remain."""
    deleted = []
    for sub in SUBDIRS:
        folder = BASE_DIR / sub
        if not folder.exists():
            continue
        for p in folder.iterdir():
            if p.is_file():
                valid, _, _ = inspect_file(p)
                if not valid:
                    p.unlink(missing_ok=True)
                    deleted.append(str(p))
    return deleted


def main():
    ensure_dirs()
    prev_resolved = load_prev_resolved()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futures = [ex.submit(process_one, item, prev_resolved) for item in OEM_PDF_SOURCES]
        for fut in futures:
            results.append(fut.result())

    deleted = verify_all_on_disk()
    if deleted:
        print(f"[CLEANUP] Deleted invalid files on disk: {deleted}")

    ok_files = [r for r in results if r["status"] == "ok"]
    failed_files = [r for r in results if r["status"] != "ok"]
    login_urls = [
        {
            "filename": r["filename"],
            "vendor": r["vendor"],
            "tool_model": r["tool_model"],
            "resolved_url": r["resolved_url"],
            "error": r["error"],
        }
        for r in failed_files
        if r.get("requires_login")
    ]

    report = {
        "summary": {
            "total_attempted": len(results),
            "succeeded": len(ok_files),
            "failed": len(failed_files),
            "total_size_bytes": sum(r["size_bytes"] for r in ok_files),
            "by_subdir": {
                s: sum(1 for r in ok_files if r["subdir"] == s) for s in SUBDIRS
            },
        },
        "files": [
            {
                "subdir": r["subdir"],
                "filename": r["filename"],
                "vendor": r["vendor"],
                "module": r["module"],
                "tool_model": r["tool_model"],
                "resolved_url": r["resolved_url"],
                "size_bytes": r["size_bytes"],
                "status": r["status"],
                **({"error": r["error"]} if r.get("error") else {}),
                **({"requires_login": True} if r.get("requires_login") else {}),
            }
            for r in results
        ],
        "login_required_urls": login_urls,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    total_mb = report["summary"]["total_size_bytes"] / (1024 * 1024)
    print(f"\n=== SUMMARY: {len(ok_files)}/{len(results)} succeeded, {len(failed_files)} failed, {total_mb:.2f} MB ===")
    print(f"By subdir: {report['summary']['by_subdir']}")
    print(f"Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
