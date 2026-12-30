import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(r"./data\02_fab_sops_and_processes")

TARGET_SUBDIRS = [
    "lithography",
    "etch_and_cvd",
    "cmp_pvd_metrology",
    "cleanroom_safety",
]

MIN_PDF_BYTES = 10 * 1024  # > 10 KB

# Starter URLs from download_rag_data.py (02_fab_sops_and_processes/*)
STARTER_SOURCES = [
    # --- lithography ---
    {
        "source_group": "starter",
        "subdir": "lithography",
        "filename": "CNF_ASML_300C_DUV_Stepper_InfoSheet.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHIMF-Txba-CKOBKXQlVbrusjGOYwpqyWwejnzKM7izZEzl3w8K9YJ905Ld1qEKe5MzosiMwl0T5LTljXxZkw9ZAjfi2nMYgCEdeQNQh0unF-ZG348ANx2rLD5LPRKALuTFbVkdeOUMWCXIaGKFaIPchXScITt2pM63HdjE71A8EjE48F4d6GQXuOgpOphSaN7Jk2E3KJeQUP4=",
    },
    {
        "source_group": "starter",
        "subdir": "lithography",
        "filename": "CNF_ASML_User_Operation_Guide_SOP.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG6hAF36bhL338fKTZANlhXHK0RpBGobjb4XcQ8DFnclKIHR5KNYiSBk87PzEDO7CCN3296gC15NKfLhatdQbEuZidqSJf1vcsxLawFjIvim_zZrV78BWGwxgJIQ98uFlgVJHgRXXUITIDuiEm7q89A7ZX-76W82q1RhUtjOeBqN8H0bSr1nZbzuugokIh1Fl9omDCXOpXYZ38elXb4Iw==",
    },
    {
        "source_group": "starter",
        "subdir": "lithography",
        "filename": "CNF_ASML_Job_CheatSheet.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGr4gd4SzguStLxWMLN0Ca2wvBm61B7O_cO55aBCTaghA8dG7qojxN_1k_jAUt64SYt67i9FrdbctCrKqIctQYBZKFW2ttMxt6OEiefvP43Fs3Hcq_4KBn3rhZWmwfF3xqStvTrjdO_cEMM8Mgst-6MfiC7LxpcNmEnSicB3MJNQwnG6_UJrBVfkBibzL5mX3sqv2f0N6WwzlwH_AamFunSUw==",
    },
    # --- etch_and_cvd ---
    {
        "source_group": "starter",
        "subdir": "etch_and_cvd",
        "filename": "CNF_GSI_PECVD_InfoSheet_SOP.pdf",
        "vendor": "GSI (Cornell CNF)",
        "module": "CVD / PECVD",
        "tool_model": "GSI PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGg2q0GhzIyzE-Z8AYPDqIjpDt9sejrs60jbqJy7UhVsDvotDhp357hELTC0kNynp7iwwyx2o_vABZ6ul3RGaUzgdYqsFBKi49DtSJP6IRuZbMqGMOiXJKbHF3zGzepEvI1ODkak_8YwWnqlS308TcAlRfSasvln8tJo3NwAvfaoMN51g7DevaVkBSe5TeZlpRQKuDK1ztGQfritaXVQ==",
    },
    {
        "source_group": "starter",
        "subdir": "etch_and_cvd",
        "filename": "CNF_Oxford_Cobra_ICP_Dielectric_Etch_SOP.pdf",
        "vendor": "Oxford Instruments (Cornell CNF)",
        "module": "Dry Etch / ICP",
        "tool_model": "Oxford Cobra ICP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEC0SNuXY0ZDdRyzKPWFOxA-ceg9ik44roLPg5KohsJxuTkEZL3Q46OmkM1JhDsCFiZ-yz2LzXJ6gOKbsdpTUVXv8D0BdRkMJUBtBS9dCJt3ex-CNHToS_8UzL35DFL7TBhKkr9dRQlLULR",
    },
    {
        "source_group": "starter",
        "subdir": "etch_and_cvd",
        "filename": "Oxford_Basic_PECVD_SiH4_Process_Guidelines.pdf",
        "vendor": "Oxford Instruments",
        "module": "CVD / PECVD",
        "tool_model": "Plasmalab PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGB6tOkjvBW-eEHNVjx2Q4jTYLHJ1j3AhU5AL6kknob5LPt_28euiPxARrlzZNaxAXkI4-ogIZZ7g22xZYGu7ZNN9eHrMz1qzMLc6UmjCTcxtyg_xlUdXOUeQt3qYliJClfVlUG2d_cnJPqugcZfmLcf_EZ42I=",
    },
    {
        "source_group": "starter",
        "subdir": "etch_and_cvd",
        "filename": "Stanford_Submicron_Metal_Patterning_LPCVD_RIE_SOP.pdf",
        "vendor": "Stanford SNF",
        "module": "LPCVD / Litho / RIE Etch",
        "tool_model": "Multi-tool Process Flow",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEPLcOOtwCzHnxvEu_66G5m0pIiat-fRsvaBcoF6IdG3fU6S2kOr47CquuqyqTnBmPUiYdm0O44AazVuVWa-o49xcGaCVjKe5Xb1tlj-jPKosL-p0BZoU0odQl04kVqERDEaiqDHthMuCD5Guggp0St1cUnWVf5fiir1FaPMfsNEpJX",
    },
    # --- cmp_pvd_metrology ---
    {
        "source_group": "starter",
        "subdir": "cmp_pvd_metrology",
        "filename": "Utah_CMP_System_SOP.pdf",
        "vendor": "Utah Nanofab",
        "module": "CMP",
        "tool_model": "CMP System",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHdKrBtWuv88mf8QkJLmQufL0bxP8JGrt20FTpBZq-J9Z7cHHPggm9txX2Cv8Ao2c3hd-_ZoaGbcoO4QuB3O_saVCCk15EhytqIm9ERMDjho2jabmtcR8Op5ExeAy3u3er9PRGyr-Dt0pfbLG2F9LjP6wLh4JErYVIHjs2mwHoUer5jGQjioJubk_MzTD5FByPHdnzMivvPgm6HY8pN4YxUg-LBTbeMp6WnSoxaA05R8U_gMBRvU9ezZLRIt3A=",
    },
    {
        "source_group": "starter",
        "subdir": "cmp_pvd_metrology",
        "filename": "Utah_Gaertner_L117_Ellipsometer_SOP.pdf",
        "vendor": "Gaertner (Utah Nanofab)",
        "module": "Metrology / Thin Film",
        "tool_model": "L117 Ellipsometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHrn8FVBjAVKB5t7VB-prNSUH234MowZhIUnBIlUSw-THyogMjKZXq2SZUUvoujsaPZgP6zHIhmfPxKgLHGH7-UMz-b_1yF5MTaK0WFlpw05Q4PFNXRKV__nsbvp_erd8UerrkkUkP1umVqKRpjkA99bbYroh0RxFDNoV80ITz_oX-TXRYUgKIz2fFJ3CCVPFaYjHCNrSDuzFkiDmlTD5qvRIOvlDMuwxq1WLMYdjGAM7qtOt3p68Vf-jYAaQMdTK2abKuaLyj8KTCN3FBGE_dRbLeyJS9VAlXBRdt92ArR585WHXa5u6_mkT_VCNnpJV2nHr5AEmU2gz6Axd-GLwpKs2M1",
    },
    {
        "source_group": "starter",
        "subdir": "cmp_pvd_metrology",
        "filename": "Utah_Denton_Sputter_PVD_SOP.pdf",
        "vendor": "Denton (Utah Nanofab)",
        "module": "PVD / Sputtering",
        "tool_model": "Denton Sputter",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFAuGtdTZDRQbEMZK5UCP3T06m4XktUb7bYcmARmsvHLT1sNBIBdR8oJECtAHlGoE1ZvIdTCGECIZhoWqbYf7ewRDKBHt836p52uDKctfwt4NwDJYV1hGPj7ZoJsjlRLQ8k62V_z78DnjKEk73nXMGCZQ0pLnEd-V03T--3tuEojOenyjmnpdBE",
    },
    {
        "source_group": "starter",
        "subdir": "cmp_pvd_metrology",
        "filename": "Utah_Disco_DAD3220_Dicing_Saw_SOP.pdf",
        "vendor": "DISCO (Utah Nanofab)",
        "module": "Back-end / Dicing",
        "tool_model": "DAD 3220",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG6iezuaPCnuKfqlTzj69BB_pFp_a4D-An3HSPBtP-_ov1oiQBmo3WYImCyfJgaGE75oHorJybD75Ogn_vmVvSeRMw5rNh1aCdDEf6yuzTckKARFkOLMMSEtfcfndt7a4bMvcqXLAphUHtNgEipeICpAg9lDZywlM4pcMP8pKaqy1-fuftmwHwqgn39qWbK",
    },
    # --- cleanroom_safety ---
    {
        "source_group": "starter",
        "subdir": "cleanroom_safety",
        "filename": "NIST_CNST_NanoFab_Cleanroom_Safety_Manual.pdf",
        "vendor": "NIST CNST",
        "module": "Cleanroom Safety & EHS",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFjdDJw5OIBNCuwnzOkQnl5Cg1W9bjiMRzOIrsNpz0PYHh1STjufbfMZOJjnAeSJXdZJW1arhuujPAOjAt36TYiclLHJ2dz4U54aYnRB9U-h-qPLoD4aYhF3rdxnXtFXxQHNoVDBCUcqQqwS48=",
    },
    {
        "source_group": "starter",
        "subdir": "cleanroom_safety",
        "filename": "CNF_Laboratory_Usage_and_Safety_Manual.pdf",
        "vendor": "Cornell CNF",
        "module": "Cleanroom Safety & EHS",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG3coA5XxVALS_mKO0dHEZYVJbzvVAm9LZMUCFEbN-j83jvVtrdHGtZaY7Ugk6YR7CXaPGWaf8DmwwOzHLy7Nxat6HFWKcgVYYnTL_7tLa8bMDCizY-kOMdDJxkVo56epaYGwkaFndEUTgHI4frbI7e5A_0W10ZVkeZdunzSAg8fDLirQH9Sk2QgJ5t1A4=",
    },
    {
        "source_group": "starter",
        "subdir": "cleanroom_safety",
        "filename": "RIT_Semiconductor_Nanofabrication_Lab_Manual.pdf",
        "vendor": "RIT SMFL",
        "module": "Fab Operations & Safety",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFMcTtqw1VP5w5qZbexcK3JgbXpUyv-Sj0L8O95FonrCS0roARLOHgYZ6yT1ZzqfWhMBEvRlpC66f0BG2_zgUQrBHpMQvh1PWM2122qN3N30pvQlFvGcj4yy8Z3gXonR9Pja3TgIWPVHXjRNYIZFt6vYIMtETVKCBfbSw==",
    },
]

# Additional public university / gov nanofab SOPs covering core 28nm-55nm wafer fab modules
ADDITIONAL_SOURCES = [
    {
        "source_group": "additional",
        "subdir": "etch_and_cvd",
        "filename": "UCI_INRF_RCA2_SC2_Wafer_Cleaning_SOP.pdf",
        "vendor": "UC Irvine INRF",
        "module": "Wet Clean / RCA Clean (SC-2)",
        "tool_model": "RCA Wet Bench (SC-2 Ionic/Metal Clean)",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFw-eJeZlKpIA7wPzYuSMZ1QzMaLYMWkqKslSC1Q_yvIQWq0LlzkKbF5-wIEyu4O5DhxiGPSMG4weQY6W1DVGsjfsdUhBHugd7qJeMk7iDma1r8felnv_1dp4wF0e5S0aKqmkWE6t69ncUGw-wJ9MYxiv8eIvqIHQ9UsK8lOs3pQbBvVlUR0orKs_w-LxBK8ZVLQIz6uQ==",
    },
    {
        "source_group": "additional",
        "subdir": "etch_and_cvd",
        "filename": "MIT_Expertech_CTR200_LPCVD_Furnace_SOP.pdf",
        "vendor": "MIT.nano",
        "module": "Thermal / LPCVD Furnace",
        "tool_model": "Expertech CTR200 LPCVD Tube",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGq6z6OaX4F88rJ5lHQI_GCKOVOSCuKSi_y5CoJSL_KeqbX_Jy6pEgaIvkGzmS10L3JAvpaCOsc98nAongWCUxV1y67Az-E5VAdfezz2xZCCi1_luUr2Y_uYpd58ovsOyK-V6iXnQZDVs4CZZnyQGGOUA==",
    },
    {
        "source_group": "additional",
        "subdir": "etch_and_cvd",
        "filename": "Utah_Cambridge_Fiji_F200_ALD_SOP.pdf",
        "vendor": "Utah Nanofab",
        "module": "Thin Film / ALD",
        "tool_model": "Cambridge NanoTech Fiji F200 ALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG8VlAiffthnWAeb4qZJfEqvFZlP5tTHJFimvmCJAbG_SXzpK2xly5nIB7U0REQb7D5_t4P3szfSZdN1zMFf2wOaBwdL3YVrgo7lehyiJ6u3i9G-ZjkqiAvglRxcHPEt89oTkgt2uNThVAIk5jWyvxo7VVuo0MBAWqUD22NE-P1B2AIfkVk_QV75XBoYpcOC_tSlGszvV-d7PhbV4I=",
    },
    {
        "source_group": "additional",
        "subdir": "etch_and_cvd",
        "filename": "NIST_Unaxis_Shuttleline_ICP_RIE_Metal_Etch_Manual.pdf",
        "vendor": "NIST CNST NanoFab",
        "module": "Dry Etch / ICP-RIE Metal Etch",
        "tool_model": "Unaxis Shuttleline ICP-RIE",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFIfgNGfwWVAaz9vpU77Dw7FlyUqE8cMduUKVGCcT878aYHP2iotf2vnOAsx47hlHD8gWargf72y56vQIIq-JtuGX90ptQ6eaZkBdJ2RaXSJWntomuzkwo5VPwwlhFJk9GZpZVFawAFlquv9LSeNTJPDoVFnTIZVy9seIzdY4_z",
    },
    {
        "source_group": "additional",
        "subdir": "lithography",
        "filename": "GMU_Photoresist_Workstation_SpinCoater_SOP.pdf",
        "vendor": "George Mason University NFF",
        "module": "Lithography / Coat & Bake Track",
        "tool_model": "Photoresist Spin Coater & Hotplate",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFRQ31jJhDo0vk5ZUWZFfxMGwhxKOnCiyuln3hoa6x5stQG2iAza6lRzoAMcP3h75s5CR--3YP0ZvgYrJTINAgkQHBM9MpGz5yu-uhF1qQByfhSiZUXaAd3L-inxekinzvaxAS0R7Ewxr4M3w4ksCh_SM1nKaum4susU077amlN8lPYFSI=",
    },
    {
        "source_group": "additional",
        "subdir": "cmp_pvd_metrology",
        "filename": "Stanford_SNF_Woollam_Ellipsometer_SOP.pdf",
        "vendor": "Stanford SNF",
        "module": "Metrology / Spectroscopic Ellipsometry",
        "tool_model": "J.A. Woollam Spectroscopic Ellipsometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGvTVu8u9g1Iy45TDY_WPutlxtO-0aaITF4IFx--KPxKWDnMDHAqjmp_NW6eZyM59EGc_nXJyBhuXakzieNjGkrdCp56BNE7Jng4rIi5QD2mog_h94NHfIOpu8jqa9IxAENZhHfcK2czMVA3Nr_AvryvD1-kq5rf7uyTTFzUhnTrv1pHbg=",
    },
    {
        "source_group": "additional",
        "subdir": "cmp_pvd_metrology",
        "filename": "ASU_Hitachi_S4700_FESEM_SOP.pdf",
        "vendor": "Arizona State University NanoFab",
        "module": "Metrology / SEM Inspection",
        "tool_model": "Hitachi S-4700 FESEM",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGrm8IUxE70BuMmTUbC8uEiSSVEKckaKYAr3YXDd2DkWt489F1AvMvB-fYh8pHGae_lPfIQms-vCQ55VyJ5IOoByYo8w5QxMDZzV6XkwxK8cx9Sn8DRDOZWtpbCSmvPEEVDa0kIEpyzPvLOItLl0vAcJBBf7MifGwFw4fZcgO9kNjesD-UtZHi_Ny3TV-TfNZG32ZO7",
    },
    {
        "source_group": "additional",
        "subdir": "cleanroom_safety",
        "filename": "Drexel_Hydrofluoric_Acid_Safety_SOP.pdf",
        "vendor": "Drexel University EHS",
        "module": "Cleanroom Safety / HF Wet Etch Safety",
        "tool_model": "HF / BOE Chemical Handling",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH4HNzkIp9mdO-FPFsZn_6XqHqPLn7DK9cvR1XsrfnX-_VGwKeXQsp6S6t7O2h7_DgDEuRijA0W9whtguOMT7tj6j1vWLlKAVyzXd67sPO4qqy_fWn7qgX10IJ0po1qozilbuCcR_NiKV2oyX2pFXPncas3T9VdMF7nwgG46gY9W-XSQZi3widyMwz6WOyfp0EHIr4PiA_VJqICwIhUINWPC-hEx5lz67qki9wlm16lvBYCh9nolsCSbuhFNiK_7tc=",
    },
]

ALL_SOURCES = STARTER_SOURCES + ADDITIONAL_SOURCES


def ensure_dirs() -> None:
    for sub in TARGET_SUBDIRS:
        (BASE_DIR / sub).mkdir(parents=True, exist_ok=True)


def verify_pdf(path: Path) -> tuple[bool, int, str]:
    """Verify file exists, is > 10 KB, and starts with %PDF-."""
    if not path.exists():
        return False, 0, "File does not exist"
    size = path.stat().st_size
    if size <= MIN_PDF_BYTES:
        return False, size, f"File too small ({size} bytes <= {MIN_PDF_BYTES} bytes)"
    try:
        with open(path, "rb") as f:
            header = f.read(16)
    except Exception as exc:
        return False, size, f"Read error: {exc}"
    if not header.startswith(b"%PDF-"):
        snippet = header.decode("latin-1", errors="replace").replace("\n", " ").replace("\r", " ")
        return False, size, f"Invalid PDF magic header (got: {snippet!r})"
    return True, size, ""


def curl_download(url: str, dest: Path, timeout: int = 60) -> tuple[bool, str, str]:
    """Download file using curl.exe -L and return (ok, resolved_url, error)."""
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--max-redirs",
        "10",
        "--connect-timeout",
        "15",
        "--max-time",
        str(timeout),
        "-A",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36",
        "-w",
        "\n%{http_code}\t%{url_effective}",
        "-o",
        str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        if proc.returncode != 0:
            if dest.exists():
                dest.unlink()
            return False, "", f"curl exit {proc.returncode}: {proc.stderr.strip()[:200]}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        parts = tail.split("\t", 1)
        code = parts[0].strip() if parts else "0"
        final_url = parts[1].strip() if len(parts) > 1 else url
        if not code.startswith("2"):
            if dest.exists():
                dest.unlink()
            return False, final_url, f"HTTP {code}"
        return True, final_url, ""
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        return False, "", str(exc)


def main() -> int:
    ensure_dirs()
    results = []

    report_path = BASE_DIR / "_agent2_report.json"
    prev_resolved = {}
    if report_path.exists():
        try:
            prev_data = json.loads(report_path.read_text(encoding="utf-8"))
            for entry in prev_data.get("files", []):
                if entry.get("status") == "ok" and entry.get("filename") and entry.get("resolved_url"):
                    prev_resolved[entry["filename"]] = entry["resolved_url"]
        except Exception:
            pass

    print(f"=== Agent 2: Downloading {len(ALL_SOURCES)} Fab SOP & Safety PDFs into {BASE_DIR} ===")
    for item in ALL_SOURCES:
        dest = BASE_DIR / item["subdir"] / item["filename"]
        resolved_url = prev_resolved.get(item["filename"], item["url"])

        if dest.exists():
            valid, size, err = verify_pdf(dest)
            if valid:
                print(f"[SKIP-EXISTS] {item['subdir']}/{item['filename']} ({size / 1024:.1f} KB)")
                results.append({
                    "filename": item["filename"],
                    "subdir": item["subdir"],
                    "source_group": item["source_group"],
                    "vendor": item["vendor"],
                    "source": item["vendor"],
                    "module": item["module"],
                    "tool_model": item["tool_model"],
                    "resolved_url": resolved_url,
                    "local_path": str(dest),
                    "size_bytes": size,
                    "status": "ok",
                })
                continue
            else:
                dest.unlink()

        ok, final_url, err = curl_download(item["url"], dest, timeout=60)
        resolved_url = final_url or item["url"]

        if ok:
            valid, size, verr = verify_pdf(dest)
            if valid:
                print(f"[OK]   {item['subdir']}/{item['filename']} ({size / 1024:.1f} KB) <- {resolved_url[:100]}")
                results.append({
                    "filename": item["filename"],
                    "subdir": item["subdir"],
                    "source_group": item["source_group"],
                    "vendor": item["vendor"],
                    "source": item["vendor"],
                    "module": item["module"],
                    "tool_model": item["tool_model"],
                    "resolved_url": resolved_url,
                    "local_path": str(dest),
                    "size_bytes": size,
                    "status": "ok",
                })
            else:
                if dest.exists():
                    dest.unlink()
                print(f"[FAIL] {item['subdir']}/{item['filename']} -> {verr} (deleted) <- {resolved_url[:100]}")
                results.append({
                    "filename": item["filename"],
                    "subdir": item["subdir"],
                    "source_group": item["source_group"],
                    "vendor": item["vendor"],
                    "source": item["vendor"],
                    "module": item["module"],
                    "tool_model": item["tool_model"],
                    "resolved_url": resolved_url,
                    "local_path": None,
                    "size_bytes": 0,
                    "status": "failed",
                    "error": verr,
                })
        else:
            if dest.exists():
                dest.unlink()
            print(f"[FAIL] {item['subdir']}/{item['filename']} -> {err} <- {resolved_url[:100]}")
            results.append({
                "filename": item["filename"],
                "subdir": item["subdir"],
                "source_group": item["source_group"],
                "vendor": item["vendor"],
                "source": item["vendor"],
                "module": item["module"],
                "tool_model": item["tool_model"],
                "resolved_url": resolved_url,
                "local_path": None,
                "size_bytes": 0,
                "status": "failed",
                "error": err,
            })

    # Clean up any unexpected invalid files in target subdirs just in case
    for sub in TARGET_SUBDIRS:
        for p in (BASE_DIR / sub).glob("*"):
            if p.is_file():
                valid, _, _ = verify_pdf(p)
                if not valid:
                    print(f"[CLEANUP] Removing invalid file: {p}")
                    p.unlink()

    ok_items = [r for r in results if r["status"] == "ok"]
    fail_items = [r for r in results if r["status"] != "ok"]
    total_bytes = sum(r["size_bytes"] for r in ok_items)

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_dir": str(BASE_DIR),
        "summary": {
            "total_attempted": len(results),
            "succeeded": len(ok_items),
            "failed": len(fail_items),
            "starter_succeeded": sum(1 for r in ok_items if r["source_group"] == "starter"),
            "additional_succeeded": sum(1 for r in ok_items if r["source_group"] == "additional"),
            "total_size_bytes": total_bytes,
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        },
        "files": results,
    }

    report_path = BASE_DIR / "_agent2_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n=== SUMMARY: {len(ok_items)}/{len(results)} succeeded "
        f"(starter={report['summary']['starter_succeeded']}, additional={report['summary']['additional_succeeded']}), "
        f"{len(fail_items)} failed, total={report['summary']['total_size_mb']:.2f} MB ==="
    )
    print(f"Report written to: {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
