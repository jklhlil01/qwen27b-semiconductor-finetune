import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
DATA_ROOT = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
PDF_BASE = DATA_ROOT / "03_domain_textbooks_papers"
TXT_BASE = DATA_ROOT / "04_semiconductor_text_corpus"
PATENT_OUT = TXT_BASE / "uspto_semiconductor_patents_txt"
EXTRA_HF_OUT = TXT_BASE / "extra_hf_semi"
REPORT_PATH = PDF_BASE / "_agentE_report.json"

CURL_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36"

# Part (a): 3 missing semiconductor PDF modules (~35 unique verified PDFs each)
MODULES_CONFIG = [
    {
        "subdir": "06_cmos_process_integration",
        "target_n": 36,
        "openalex_queries": [
            "28nm FinFET HKMG CMOS fabrication copper damascene wafer reliability",
            "CMOS process integration shallow trench isolation high-k metal gate TDDB BTI",
        ],
        "arxiv_queries": [
            'all:("FinFET" OR "HKMG" OR "high-k metal gate" OR "28nm" OR "40nm") AND all:("CMOS" OR "MOSFET" OR "transistor")',
            'all:("copper interconnect" OR "damascene" OR "shallow trench isolation" OR "electromigration") AND all:("CMOS" OR "semiconductor" OR "wafer")',
            'all:("TDDB" OR "NBTI" OR "PBTI" OR "BTI" OR "gate oxide reliability") AND all:("CMOS" OR "MOSFET" OR "FinFET")',
            'all:("CMOS" AND "process integration") OR (all:"FD-SOI" AND all:"28nm")',
        ],
        "hal_queries": [
            '("FinFET" OR "HKMG" OR "28nm" OR "FD-SOI") AND ("CMOS" OR "transistor")',
            '("copper interconnect" OR "damascene" OR "TDDB" OR "NBTI" OR "BTI") AND ("CMOS" OR "reliability")',
            '("shallow trench isolation" OR "gate dielectric" OR "silicide") AND "CMOS"',
        ],
        "zenodo_queries": [
            "FinFET HKMG CMOS reliability",
            "CMOS copper interconnect TDDB BTI wafer",
        ],
    },
    {
        "subdir": "07_apc_r2r_fab_scheduling",
        "target_n": 36,
        "openalex_queries": [
            "wafer fab scheduling run-to-run process control AMHS semiconductor manufacturing",
            "semiconductor wafer fabrication dispatching cycle time CIM APC EWMA",
        ],
        "arxiv_queries": [
            'all:("wafer fab" OR "semiconductor manufacturing") AND all:("scheduling" OR "dispatching" OR "cycle time")',
            'all:("run-to-run" OR "advanced process control" OR "EWMA") AND all:("semiconductor" OR "wafer" OR "fabrication")',
            'all:("AMHS" OR "automated material handling" OR "OHT") AND all:("wafer" OR "semiconductor" OR "fab")',
            'all:("semiconductor" AND ("job shop" OR "re-entrant" OR "fab scheduling" OR "wafer fabrication"))',
        ],
        "hal_queries": [
            '("wafer fab" OR "semiconductor manufacturing") AND ("scheduling" OR "dispatching" OR "cycle time")',
            '("run-to-run" OR "advanced process control" OR "APC") AND ("semiconductor" OR "wafer")',
            '("AMHS" OR "CIM" OR "re-entrant") AND ("semiconductor" OR "wafer fab")',
        ],
        "zenodo_queries": [
            "wafer fab scheduling semiconductor manufacturing",
            "run-to-run APC semiconductor wafer fabrication",
        ],
    },
    {
        "subdir": "08_semiconductor_llm_rag_agents",
        "target_n": 36,
        "openalex_queries": [
            "semiconductor manufacturing large language model knowledge graph failure analysis yield",
            "large language model RAG semiconductor defect root cause analytics",
        ],
        "arxiv_queries": [
            'all:("large language model" OR "LLM" OR "RAG" OR "retrieval-augmented") AND all:("semiconductor" OR "wafer" OR "chip design" OR "EDA")',
            'all:("knowledge graph") AND all:("semiconductor" OR "wafer" OR "failure analysis" OR "yield")',
            'all:("failure analysis" OR "root cause" OR "yield analytics") AND all:("semiconductor" OR "wafer") AND all:("AI" OR "deep learning" OR "agent" OR "LLM")',
            'all:("foundation model" OR "multimodal" OR "agent") AND all:("wafer defect" OR "semiconductor manufacturing" OR "lithography")',
        ],
        "hal_queries": [
            '("knowledge graph" OR "large language model" OR "LLM") AND ("semiconductor" OR "wafer")',
            '("failure analysis" OR "root cause" OR "yield") AND ("semiconductor" OR "wafer") AND ("machine learning" OR "artificial intelligence")',
        ],
        "zenodo_queries": [
            "semiconductor failure analysis yield machine learning",
            "semiconductor knowledge graph wafer defect analytics",
        ],
    },
]

# Strict semiconductor wafer fabrication regex (matching fetch_md_and_txt_v2.py)
SEMI_PATENT_RE = re.compile(
    r"\b(wafer|photolithograph|lithography|plasma\s+etch|reactive\s+ion\s+etch|chemical\s+mechanical\s+planar|"
    r"chemical\s+vapor\s+deposition|atomic\s+layer\s+deposition|physical\s+vapor\s+deposition|pecvd|lpcvd|mocvd|"
    r"semiconductor\s+substrate|semiconductor\s+device|shallow\s+trench\s+isolation|gate\s+dielectric|finfet|"
    r"copper\s+interconnect|damascene|photoresist|reticle|photomask|ion\s+implantation|epitaxial\s+layer|"
    r"wafer\s+fab|cleanroom|electrostatic\s+chuck|showerhead\s+electrode|mass\s+flow\s+controller|"
    r"integrated\s+circuit\s+fabrication|mosfet|cmos\s+transistor|sputter\s+target|wafer\s+inspection)\b",
    re.I,
)

SEMI_CPC_PREFIXES = ("H01L", "G03F", "C23C", "H10")
PATENT_SEP_RE = re.compile(r"={76}\r?\nPATENT_ID:[^\n]+\r?\n={76}\r?\n")


def log(msg: str):
    print(msg, flush=True)


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", "ignore")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_pdf(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size < 25 * 1024:
            return False
        with open(path, "rb") as f:
            head = f.read(1024)
        return b"%PDF-" in head
    except Exception:
        return False


def curl_fetch_text(url: str, timeout: int = 25, retries: int = 3) -> tuple[int, str]:
    """Fetch a text/JSON/XML URL via curl.exe with retry on transient TLS/timeout resets."""
    for attempt in range(retries):
        cmd = [
            "curl.exe", "-sS", "-L", "--max-redirs", "8",
            "--connect-timeout", "12", "--max-time", str(timeout),
            "-A", CURL_UA,
            "-w", "\n%{http_code}",
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout + 12)
            out = proc.stdout.decode("utf-8", errors="replace")
            lines = out.splitlines()
            code_str = lines[-1].strip() if lines else "0"
            code = int(code_str) if code_str.isdigit() else 0
            body = "\n".join(lines[:-1])
            if proc.returncode == 0 and code == 200:
                return code, body
            if code == 429:
                return code, body
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return code, body
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
                continue
            return 0, ""
    return 0, ""


def curl_download(
    url: str,
    dest: Path,
    timeout: int = 180,
    max_filesize: int | None = None,
    retries: int = 3,
    resume: bool = False,
) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    if not resume:
        tmp.unlink(missing_ok=True)
    for attempt in range(retries):
        if not resume:
            tmp.unlink(missing_ok=True)
        cmd = [
            "curl.exe", "-sS", "-L", "--max-redirs", "10",
            "--connect-timeout", "15", "--max-time", str(timeout),
            "-A", CURL_UA,
            "-w", "\n%{http_code}",
            "-o", str(tmp),
        ]
        if resume and tmp.exists() and tmp.stat().st_size > 0:
            cmd.extend(["-C", "-"])
        if max_filesize:
            cmd.extend(["--max-filesize", str(max_filesize)])
        cmd.append(url)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 25)
            code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
            if proc.returncode == 0 and code.startswith("2") and tmp.exists() and tmp.stat().st_size >= 16:
                tmp.replace(dest)
                return True, "ok"
            # Retry on transient TLS/connection errors (rc 28/35/52/56/18) or 5xx/429
            if attempt + 1 < retries and (proc.returncode in (18, 28, 35, 52, 56, 7) or code in ("429", "500", "502", "503", "504", "000")):
                time.sleep(2.0 * (attempt + 1))
                continue
            tmp.unlink(missing_ok=True)
            return False, f"rc={proc.returncode} HTTP={code}"
        except Exception as e:
            if attempt + 1 < retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            tmp.unlink(missing_ok=True)
            return False, str(e)
    tmp.unlink(missing_ok=True)
    return False, "retries_exhausted"


def curl_pdf(url: str, dest: Path, timeout: int = 45, retries: int = 3) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(retries):
        tmp.unlink(missing_ok=True)
        cmd = [
            "curl.exe", "-sS", "-L", "--max-redirs", "8",
            "--connect-timeout", "12", "--max-time", str(timeout),
            "--max-filesize", str(60 * 1024 * 1024),
            "-A", CURL_UA,
            "-w", "\n%{http_code}",
            "-o", str(tmp),
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 12)
            code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
            if proc.returncode == 0 and code.startswith("2"):
                if is_valid_pdf(tmp):
                    tmp.replace(dest)
                    return True, "ok"
                tmp.unlink(missing_ok=True)
                return False, "not valid PDF"
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries and (proc.returncode in (18, 28, 35, 52, 56, 7) or code in ("429", "500", "502", "503", "504", "000")):
                time.sleep(1.2 * (attempt + 1))
                continue
            return False, f"rc={proc.returncode} HTTP={code}"
        except Exception as e:
            tmp.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(1.2 * (attempt + 1))
                continue
            return False, str(e)
    tmp.unlink(missing_ok=True)
    return False, "retries_exhausted"


# ===========================================================================
# PART A: Open-Access Semiconductor PDF Modules (06, 07, 08)
# ===========================================================================
def gather_candidates_for_module(cfg: dict, seen_ids: set[str], openalex_state: dict) -> list[dict]:
    subdir = cfg["subdir"]
    mod_dir = PDF_BASE / subdir
    candidates = []
    seen_urls = set()

    def add_cand(source: str, cid: str, title: str, year: str, pdf_url: str):
        if not pdf_url or not pdf_url.startswith("http"):
            return
        if cid in seen_ids or pdf_url in seen_urls:
            return
        seen_ids.add(cid)
        seen_urls.add(pdf_url)
        safe_t = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:55] or "paper"
        safe_id = re.sub(r"[^A-Za-z0-9_\-]+", "_", cid).strip("_")[:24]
        fname = f"{year}_{safe_id}_{safe_t}.pdf"
        candidates.append({
            "subdir": subdir,
            "source": source,
            "work_id": cid,
            "title": title,
            "year": year,
            "pdf_url": pdf_url,
            "dest": mod_dir / fname,
        })

    # 1. Try OpenAlex API first (skip immediately if IP daily budget is 429-exhausted)
    if not openalex_state["rate_limited"]:
        for q in cfg.get("openalex_queries", []):
            if openalex_state["rate_limited"]:
                break
            params = urllib.parse.urlencode({
                "search": q,
                "filter": "is_oa:true,has_fulltext:true",
                "per-page": 50,
                "page": 1,
                "select": "id,title,publication_year,best_oa_location,primary_location,open_access",
            })
            code, body = curl_fetch_text(f"https://api.openalex.org/works?{params}", timeout=20, retries=2)
            if code == 429:
                log("  [INFO] OpenAlex API returned HTTP 429 (daily IP budget exhausted); using arXiv + HAL + Zenodo OA APIs.")
                openalex_state["rate_limited"] = True
                break
            if code == 200 and body:
                try:
                    for w in json.loads(body).get("results", []):
                        wid = (w.get("id") or "").split("/")[-1]
                        pu = None
                        for lk in ("best_oa_location", "primary_location"):
                            u = (w.get(lk) or {}).get("pdf_url")
                            if u and u.startswith("http"):
                                pu = u
                                break
                        if pu and wid:
                            add_cand("openalex", wid, (w.get("title") or "paper").strip(), str(w.get("publication_year") or "nd"), pu)
                except Exception:
                    pass
            time.sleep(0.3)

    # 2. arXiv API (direct high-reliability open-access PDFs)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    for aq in cfg.get("arxiv_queries", []):
        enc_q = urllib.parse.quote(aq)
        url = f"https://export.arxiv.org/api/query?search_query={enc_q}&start=0&max_results=30&sortBy=relevance&sortOrder=descending"
        code, body = curl_fetch_text(url, timeout=25, retries=3)
        if code == 200 and body:
            try:
                root = ET.fromstring(body)
                for entry in root.findall("a:entry", ns):
                    raw_id = (entry.findtext("a:id", "", ns) or "").strip()
                    m = re.search(r"arxiv\.org/abs/([^\s]+)", raw_id)
                    if not m:
                        continue
                    aid = re.sub(r"v\d+$", "", m.group(1))
                    title = re.sub(r"\s+", " ", (entry.findtext("a:title", "", ns) or "paper")).strip()
                    pub = (entry.findtext("a:published", "", ns) or "")[:4] or "nd"
                    pdf_u = f"https://arxiv.org/pdf/{aid}.pdf"
                    add_cand("arxiv", f"arXiv_{aid.replace('/', '_')}", title, pub, pdf_u)
            except Exception as e:
                log(f"  [WARN] arXiv parse err: {e}")
        time.sleep(0.5)

    # 3. HAL Open Archive (CEA-Leti, STMicroelectronics, Grenoble INP, IMEC, CNRS open-access PDFs)
    for hq in cfg.get("hal_queries", []):
        params = urllib.parse.urlencode({
            "q": hq,
            "fq": "submitType_s:file",
            "wt": "json",
            "rows": 30,
            "fl": "docid,title_s,fileMain_s,producedDateY_i",
        })
        code, body = curl_fetch_text(f"https://api.archives-ouvertes.fr/search/?{params}", timeout=25, retries=3)
        if code == 200 and body:
            try:
                docs = json.loads(body).get("response", {}).get("docs", [])
                for doc in docs:
                    pdf_u = doc.get("fileMain_s")
                    if not pdf_u or not isinstance(pdf_u, str):
                        continue
                    docid = f"HAL_{doc.get('docid', '')}"
                    t_raw = doc.get("title_s")
                    title = t_raw[0] if isinstance(t_raw, list) and t_raw else str(t_raw or "paper")
                    year = str(doc.get("producedDateY_i") or "nd")
                    add_cand("hal", docid, title.strip(), year, pdf_u)
            except Exception as e:
                log(f"  [WARN] HAL parse err: {e}")
        time.sleep(0.3)

    # 4. Zenodo Open-Access Publications
    for zq in cfg.get("zenodo_queries", []):
        params = urllib.parse.urlencode({"q": zq, "type": "publication", "size": 25})
        code, body = curl_fetch_text(f"https://zenodo.org/api/records?{params}", timeout=25, retries=3)
        if code == 200 and body:
            try:
                hits = json.loads(body).get("hits", {}).get("hits", [])
                for hit in hits:
                    pdf_u = None
                    for fl in hit.get("files", []):
                        key = (fl.get("key") or "").lower()
                        if key.endswith(".pdf"):
                            pdf_u = (fl.get("links") or {}).get("self")
                            if pdf_u:
                                break
                    if not pdf_u:
                        continue
                    zid = f"Zenodo_{hit.get('id', '')}"
                    meta = hit.get("metadata") or {}
                    title = str(meta.get("title") or "paper").strip()
                    year = str(meta.get("publication_date") or "nd")[:4]
                    add_cand("zenodo", zid, title, year, pdf_u)
            except Exception as e:
                log(f"  [WARN] Zenodo parse err: {e}")
        time.sleep(0.3)

    return candidates


def expand_openalex_modules() -> dict:
    log("\n=== [PART A] Expanding Semiconductor PDF Modules (06, 07, 08) ===")
    PDF_BASE.mkdir(parents=True, exist_ok=True)

    # Read-only index of ALL existing valid PDFs under 03_domain_textbooks_papers (NEVER delete existing files!)
    seen_sha = set()
    seen_ids = set()
    existing_count = 0
    for existing in PDF_BASE.rglob("*.pdf"):
        if is_valid_pdf(existing):
            seen_sha.add(sha256_file(existing))
            existing_count += 1
            for pat in (r"_(W\d+)_", r"_(arXiv_[0-9._]+)_", r"_(HAL_\d+)_", r"_(Zenodo_\d+)_"):
                m = re.search(pat, existing.name)
                if m:
                    seen_ids.add(m.group(1))
    log(f"  Indexed {existing_count} existing valid PDFs ({len(seen_sha)} unique SHA-256)")

    openalex_state = {"rate_limited": False}
    module_stats = {}
    total_added_files = 0
    total_added_bytes = 0
    total_dup_skipped = 0
    total_failed = 0
    all_records = []

    for cfg in MODULES_CONFIG:
        subdir = cfg["subdir"]
        target_n = cfg["target_n"]
        mod_dir = PDF_BASE / subdir
        mod_dir.mkdir(parents=True, exist_ok=True)
        existing_in_mod = sum(1 for p in mod_dir.glob("*.pdf") if is_valid_pdf(p))
        existing_mb_in_mod = sum(p.stat().st_size for p in mod_dir.glob("*.pdf") if is_valid_pdf(p)) / 1048576
        need = max(0, target_n - existing_in_mod)
        log(f"\n--- Module {subdir}: existing={existing_in_mod} ({existing_mb_in_mod:.2f} MB), target={target_n}, need={need} ---")

        if need == 0:
            module_stats[subdir] = {
                "existing_before_run": existing_in_mod,
                "added_this_run": 0,
                "total_files_now": existing_in_mod,
                "total_mb_now": round(existing_mb_in_mod, 2),
                "added_mb_this_run": 0.0,
                "dup_skipped": 0,
                "failed_attempts": 0,
            }
            continue

        candidates = gather_candidates_for_module(cfg, seen_ids, openalex_state)
        src_counts = {}
        for c in candidates:
            src_counts[c["source"]] = src_counts.get(c["source"], 0) + 1
        log(f"  Queued {len(candidates)} candidates for {subdir}: {src_counts}")

        # Interleave sources so we get balanced diversity (arXiv + HAL + Zenodo)
        by_src = {}
        for c in candidates:
            by_src.setdefault(c["source"], []).append(c)
        interleaved = []
        max_len = max((len(v) for v in by_src.values()), default=0)
        for i in range(max_len):
            for s in ("openalex", "hal", "arxiv", "zenodo"):
                lst = by_src.get(s, [])
                if i < len(lst):
                    interleaved.append(lst[i])

        mod_ok = 0
        mod_bytes = 0
        mod_fail = 0
        mod_dup = 0

        def dl_one(c: dict):
            dest = c["dest"]
            if is_valid_pdf(dest):
                return ("skip_exists", c, "")
            ok, msg = curl_pdf(c["pdf_url"], dest, timeout=45, retries=3)
            return ("ok" if ok else "fail", c, msg)

        for start in range(0, len(interleaved), 18):
            if mod_ok >= need:
                break
            batch = interleaved[start:start + 18]
            with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                futs = [ex.submit(dl_one, c) for c in batch]
                for fut in concurrent.futures.as_completed(futs):
                    status, c, msg = fut.result()
                    if status == "skip_exists":
                        continue
                    if status == "fail":
                        mod_fail += 1
                        continue
                    dest = c["dest"]
                    if mod_ok >= need:
                        dest.unlink(missing_ok=True)
                        continue
                    h = sha256_file(dest)
                    if h in seen_sha:
                        dest.unlink(missing_ok=True)
                        mod_dup += 1
                        continue
                    seen_sha.add(h)
                    sz = dest.stat().st_size
                    mod_ok += 1
                    mod_bytes += sz
                    all_records.append({
                        "subdir": subdir,
                        "source": c["source"],
                        "filename": dest.name,
                        "work_id": c["work_id"],
                        "title": c["title"],
                        "year": c["year"],
                        "url": c["pdf_url"],
                        "size_bytes": sz,
                        "sha256": h,
                    })
            log(f"  [{subdir}] wave {start//18 + 1}: +{mod_ok}/{need} (total={existing_in_mod+mod_ok}), fail={mod_fail}, dup={mod_dup}, +{mod_bytes/1048576:.2f} MB")

        total_added_files += mod_ok
        total_added_bytes += mod_bytes
        total_dup_skipped += mod_dup
        total_failed += mod_fail
        total_mod_mb = sum(p.stat().st_size for p in mod_dir.glob("*.pdf") if is_valid_pdf(p)) / 1048576
        total_mod_files = sum(1 for p in mod_dir.glob("*.pdf") if is_valid_pdf(p))
        module_stats[subdir] = {
            "existing_before_run": existing_in_mod,
            "added_this_run": mod_ok,
            "total_files_now": total_mod_files,
            "total_mb_now": round(total_mod_mb, 2),
            "added_mb_this_run": round(mod_bytes / 1048576, 2),
            "dup_skipped": mod_dup,
            "failed_attempts": mod_fail,
        }
        log(f"  [DONE {subdir}] now={total_mod_files} unique PDFs ({total_mod_mb:.2f} MB total; +{mod_ok} this run)")

    # Total across modules 06+07+08 (all newly added by Agent E!)
    all_mod_files = sum(m["total_files_now"] for m in module_stats.values())
    all_mod_mb = round(sum(m["total_mb_now"] for m in module_stats.values()), 2)
    return {
        "openalex_rate_limited": openalex_state["rate_limited"],
        "total_files_in_06_07_08": all_mod_files,
        "total_mb_in_06_07_08": all_mod_mb,
        "added_this_run_files": total_added_files,
        "added_this_run_mb": round(total_added_bytes / 1048576, 2),
        "total_dup_skipped": total_dup_skipped,
        "total_failed": total_failed,
        "modules": module_stats,
        "records": all_records,
    }


# ===========================================================================
# PART B: Extra HuggingFace Semiconductor Datasets -> extra_hf_semi\
# ===========================================================================
def process_extra_hf_datasets() -> dict:
    log("\n=== [PART B] Downloading & Converting Extra HF Semiconductor Datasets ===")
    EXTRA_HF_OUT.mkdir(parents=True, exist_ok=True)
    tmp_dir = DATA_ROOT / "_tmp_agentE_hf"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes = set()
    summary = {}
    total_files_written = 0
    total_bytes_written = 0

    try:
        # 1. ShivamChand/SemiFA-930 (train.jsonl + val.jsonl -> clean Markdown grouped by defect class)
        log("  [B1] Processing ShivamChand/SemiFA-930 (JSONL text/FA root causes only, skipping PNGs)...")
        semifa_out = EXTRA_HF_OUT / "semifa_930_md"
        semifa_out.mkdir(parents=True, exist_ok=True)
        semifa_tmp = tmp_dir / "semifa_930"
        semifa_tmp.mkdir(parents=True, exist_ok=True)

        by_defect = {}
        semifa_records = 0
        for split_name, fname in [("train", "train.jsonl"), ("validation", "val.jsonl")]:
            url = f"https://huggingface.co/datasets/ShivamChand/SemiFA-930/resolve/main/{fname}"
            local_f = semifa_tmp / fname
            ok, msg = curl_download(url, local_f, timeout=120, retries=3)
            if not ok:
                log(f"    [WARN] Failed to download {fname}: {msg}")
                continue
            with open(local_f, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    rid = str(rec.get("id", "") or "").strip()
                    defect = str(rec.get("defect_class", "unknown") or "unknown").strip()
                    src = str(rec.get("source", "") or "").strip()
                    img_ref = str(rec.get("image", "") or "").strip()
                    convs = rec.get("conversations") or []
                    human_parts = []
                    asst_parts = []
                    for turn in convs:
                        role = str(turn.get("from", "")).lower()
                        val = str(turn.get("value", "") or "").replace("<image>\n", "").replace("<image>", "").strip()
                        if not val:
                            continue
                        if role in ("human", "user"):
                            human_parts.append(val)
                        else:
                            asst_parts.append(val)
                    if not asst_parts:
                        continue
                    body_key = f"{defect}\n{' '.join(asst_parts)}"
                    h = norm_hash(body_key)
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)
                    by_defect.setdefault(defect, []).append({
                        "id": rid,
                        "split": split_name,
                        "defect_class": defect,
                        "source": src,
                        "image_ref": img_ref,
                        "prompt": "\n\n".join(human_parts),
                        "analysis": "\n\n".join(asst_parts),
                    })
                    semifa_records += 1
            local_f.unlink(missing_ok=True)

        semifa_files = 0
        semifa_bytes = 0
        for defect, items in sorted(by_defect.items()):
            safe_d = re.sub(r"[^A-Za-z0-9_\-]+", "_", defect).strip("_").lower() or "other"
            lines = [
                "---",
                'dataset: "ShivamChand/SemiFA-930"',
                f'defect_class: "{defect}"',
                f"records: {len(items)}",
                'format: "markdown"',
                "---\n",
                f"# Semiconductor Failure Analysis (SemiFA-930) — Defect Class: {defect}\n",
            ]
            for it in items:
                lines.append(f"## Case `{it['id']}` ({it['split']} | source: {it['source']})")
                if it["image_ref"]:
                    lines.append(f"- **Reference Image:** `{it['image_ref']}`")
                if it["prompt"]:
                    lines.append(f"- **Inspection Prompt:** {it['prompt']}")
                lines.append("\n### Failure Analysis & Root Cause\n")
                lines.append(it["analysis"])
                lines.append("\n---\n")
            dest = semifa_out / f"semifa_930_{safe_d}.md"
            dest.write_text("\n".join(lines), encoding="utf-8")
            semifa_files += 1
            semifa_bytes += dest.stat().st_size

        total_files_written += semifa_files
        total_bytes_written += semifa_bytes
        summary["ShivamChand/SemiFA-930"] = {
            "records": semifa_records,
            "files": semifa_files,
            "mb": round(semifa_bytes / 1048576, 3),
        }
        log(f"    [OK] SemiFA-930: {semifa_records} unique FA records -> {semifa_files} .md files ({semifa_bytes/1048576:.2f} MB)")

        # 2. johnsonafooll/Semiconductor-Dataset
        log("  [B2] Processing johnsonafooll/Semiconductor-Dataset...")
        j_out = EXTRA_HF_OUT / "johnsonafooll_semiconductor_dataset_md"
        j_out.mkdir(parents=True, exist_ok=True)
        j_pq = tmp_dir / "johnsonafooll_train.parquet"
        ok, msg = curl_download(
            "https://huggingface.co/datasets/johnsonafooll/Semiconductor-Dataset/resolve/main/data/train-00000-of-00001.parquet",
            j_pq,
            timeout=90,
            retries=3,
        )
        j_records = 0
        j_bytes = 0
        j_files = 0
        if ok:
            try:
                df = pd.read_parquet(j_pq)
            finally:
                j_pq.unlink(missing_ok=True)
            label_map = {0: "semiconductor_domain_specific", 1: "semiconductor_domain_general"}
            lines = [
                "---",
                'dataset: "johnsonafooll/Semiconductor-Dataset"',
                f"rows_raw: {len(df)}",
                'format: "markdown"',
                "---\n",
                "# Semiconductor Domain Classification & Prompts Dataset (`johnsonafooll/Semiconductor-Dataset`)\n",
            ]
            grouped = {}
            for row in df.to_dict(orient="records"):
                txt = str(row.get("text", "") or "").strip()
                lbl = row.get("label", "")
                lbl_name = label_map.get(lbl, str(lbl))
                if not txt:
                    continue
                h = norm_hash(f"johnson|{txt}")
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                grouped.setdefault(lbl_name, []).append(txt)
                j_records += 1
            for lbl_name, texts in sorted(grouped.items()):
                lines.append(f"\n## Category: `{lbl_name}` ({len(texts)} entries)\n")
                for idx, t in enumerate(texts, 1):
                    lines.append(f"{idx}. {t}")
            dest = j_out / "johnsonafooll_semiconductor_dataset.md"
            dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
            j_files = 1
            j_bytes = dest.stat().st_size
            total_files_written += j_files
            total_bytes_written += j_bytes
            log(f"    [OK] johnsonafooll/Semiconductor-Dataset: {j_records} records -> {dest.name} ({j_bytes/1024:.1f} KB)")
        else:
            log(f"    [WARN] Failed johnsonafooll/Semiconductor-Dataset: {msg}")
        summary["johnsonafooll/Semiconductor-Dataset"] = {
            "records": j_records,
            "files": j_files,
            "mb": round(j_bytes / 1048576, 4),
        }

        # 3. OpenLithoHub/litho-tiny (text/metadata ONLY, skip binary image/npy columns)
        log("  [B3] Processing OpenLithoHub/litho-tiny (text/metadata only, skipping binary masks/aerials)...")
        l_out = EXTRA_HF_OUT / "openlithohub_litho_tiny_md"
        l_out.mkdir(parents=True, exist_ok=True)
        l_pq = tmp_dir / "litho_tiny_train.parquet"
        l_readme = tmp_dir / "litho_tiny_README.md"

        readme_text = ""
        ok_rm, _ = curl_download(
            "https://huggingface.co/datasets/OpenLithoHub/litho-tiny/resolve/main/README.md",
            l_readme,
            timeout=60,
            retries=3,
        )
        if ok_rm and l_readme.exists():
            readme_text = l_readme.read_text(encoding="utf-8", errors="replace").strip()
            l_readme.unlink(missing_ok=True)

        ok_pq, msg_pq = curl_download(
            "https://huggingface.co/datasets/OpenLithoHub/litho-tiny/resolve/main/data/train-00000-of-00001.parquet",
            l_pq,
            timeout=180,
            retries=3,
        )
        l_records = 0
        l_files = 0
        l_bytes = 0
        if ok_pq and l_pq.exists():
            try:
                pf = pq.ParquetFile(l_pq)
                meta_cols = [
                    field.name
                    for field in pf.schema_arrow
                    if not str(field.type).startswith(("binary", "large_binary", "fixed_size_binary"))
                    and field.name.lower() not in ("mask", "aerial", "mask_npy", "aerial_npy", "image")
                ]
                tbl = pq.read_table(l_pq, columns=meta_cols)
                df_meta = tbl.to_pandas()
                l_records = len(df_meta)

                pattern_counts = df_meta["pattern"].value_counts().to_dict() if "pattern" in df_meta.columns else {}
                pdk_counts = df_meta["pdk"].value_counts().to_dict() if "pdk" in df_meta.columns else {}

                lines = [
                    "---",
                    'dataset: "OpenLithoHub/litho-tiny"',
                    f"records: {l_records}",
                    f"metadata_columns: {json.dumps(meta_cols)}",
                    'binary_columns_skipped: ["mask", "aerial", "mask_npy", "aerial_npy"]',
                    'format: "markdown"',
                    "---\n",
                    "# OpenLithoHub Lithography Dataset Metadata (`OpenLithoHub/litho-tiny`)\n",
                ]
                if readme_text:
                    lines.append("## Dataset Overview (README)\n")
                    lines.append(readme_text)
                    lines.append("\n---\n")

                lines.append("## Summary Statistics\n")
                lines.append(f"- **Total lithography mask/aerial simulation entries:** {l_records}")
                if pattern_counts:
                    lines.append(f"- **Pattern distribution:** {json.dumps(pattern_counts)}")
                if pdk_counts:
                    lines.append(f"- **PDK distribution:** {json.dumps(pdk_counts)}")

                lines.append("\n## Sample Metadata Catalog\n")
                lines.append("| " + " | ".join(meta_cols) + " |")
                lines.append("| " + " | ".join(["---"] * len(meta_cols)) + " |")
                for row in df_meta.to_dict(orient="records"):
                    vals = [str(row.get(c, "")).replace("|", "/") for c in meta_cols]
                    lines.append("| " + " | ".join(vals) + " |")

                dest = l_out / "openlithohub_litho_tiny_metadata.md"
                dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
                l_files = 1
                l_bytes = dest.stat().st_size
                total_files_written += l_files
                total_bytes_written += l_bytes
                log(f"    [OK] OpenLithoHub/litho-tiny: {l_records} metadata entries (binary skipped) -> {dest.name} ({l_bytes/1024:.1f} KB)")
            finally:
                l_pq.unlink(missing_ok=True)
        else:
            log(f"    [WARN] Failed OpenLithoHub/litho-tiny: {msg_pq}")

        summary["OpenLithoHub/litho-tiny"] = {
            "records": l_records,
            "files": l_files,
            "mb": round(l_bytes / 1048576, 4),
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "total_files": total_files_written,
        "total_mb": round(total_bytes_written / 1048576, 3),
        "datasets": summary,
    }


# ===========================================================================
# PART C: Additional Deduplicated USPTO Semiconductor Patents (.txt shards)
# ===========================================================================
def index_existing_patents(out_dir: Path) -> tuple[set[str], set[str], int, int]:
    exact_hashes = set()
    body_hashes = set()
    max_idx = 0
    existing_patents = 0

    for p in sorted(out_dir.glob("*.txt")):
        m = re.search(r"_(\d+)\.txt$", p.name)
        if m:
            max_idx = max(max_idx, int(m.group(1)))
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
            blocks = PATENT_SEP_RE.split(text)
            for blk in blocks[1:]:
                b = blk.strip()
                if len(b) < 200:
                    continue
                exact_hashes.add(norm_hash(b[:4000]))
                clean_b = re.sub(r"^\[[A-Z0-9_ ]+\]\s*", "", b, flags=re.M)
                body_hashes.add(norm_hash(clean_b[:1500]))
                existing_patents += 1
        except Exception as e:
            log(f"  [WARN] Could not index {p.name}: {e}")

    return exact_hashes, body_hashes, max_idx + 1, existing_patents


def process_parquet_for_patents(
    local_f: Path,
    default_cpc_tag: str,
    exact_hashes: set[str],
    body_hashes: set[str],
    writer_state: dict,
    added_target_bytes: int,
) -> tuple[int, int, int]:
    pf = pq.ParquetFile(local_f)
    cols = pf.schema_arrow.names
    text_cols = [c for c in cols if any(k in c.lower() for k in ("text", "description", "abstract", "claim", "title", "body"))]
    cpc_cols = [c for c in cols if any(k in c.lower() for k in ("cpc", "ipc", "class", "code", "section"))]
    id_cols = [c for c in cols if any(k in c.lower() for k in ("id", "patent", "pub", "number"))]
    read_cols = list(dict.fromkeys(text_cols + cpc_cols + id_cols))
    log(f"    Parquet rows={pf.metadata.num_rows}, cols={cols[:10]} -> reading {read_cols}")

    kept = 0
    dups = 0
    scanned = 0

    for batch in pf.iter_batches(batch_size=400, columns=read_cols):
        if writer_state["added_bytes"] >= added_target_bytes:
            break
        rows = batch.to_pylist()
        for row in rows:
            if writer_state["added_bytes"] >= added_target_bytes:
                break
            scanned += 1

            is_semi_cpc = False
            cpc_vals = []
            for cc in cpc_cols:
                val = row.get(cc)
                if val is not None:
                    s = str(val).strip()
                    if s and s.lower() != "none":
                        cpc_vals.append(s)
                        if any(code in s.upper() for code in SEMI_CPC_PREFIXES):
                            is_semi_cpc = True
            cpc_str = " ".join(cpc_vals).strip() or default_cpc_tag

            parts = []
            for tc in text_cols:
                val = row.get(tc)
                if val is not None:
                    sv = str(val).strip()
                    if sv and sv.lower() != "none":
                        parts.append(f"[{tc.upper()}]\n{sv}")
            full_txt = "\n\n".join(parts)
            if len(full_txt) < 1200:
                continue

            hits = set(m.group(0).lower() for m in SEMI_PATENT_RE.finditer(full_txt[:8000]))
            if is_semi_cpc:
                if len(hits) < 1:
                    continue
            else:
                if len(hits) < 3:
                    continue

            h_exact = norm_hash(full_txt[:4000])
            clean_b = re.sub(r"^\[[A-Z0-9_ ]+\]\s*", "", full_txt, flags=re.M)
            h_body = norm_hash(clean_b[:1500])
            if h_exact in exact_hashes or h_body in body_hashes:
                dups += 1
                continue
            exact_hashes.add(h_exact)
            body_hashes.add(h_body)

            pid = ""
            for ic in id_cols:
                v = row.get(ic)
                if v is not None and str(v).strip():
                    pid = str(v).strip()
                    break

            header = (
                f"\n{'='*76}\n"
                f"PATENT_ID: {pid or 'USPTO'} | CPC: {cpc_str[:60]} | KEYWORDS: {', '.join(sorted(hits)[:8])}\n"
                f"{'='*76}\n"
            )
            block = header + full_txt[:35000] + "\n"
            b = len(block.encode("utf-8", "ignore"))

            if writer_state["buf"] and writer_state["buf_bytes"] + b > writer_state["shard_cap"]:
                dest = writer_state["out_dir"] / f"uspto_semiconductor_patents_{writer_state['shard_idx']:03d}.txt"
                dest.write_text("".join(writer_state["buf"]), encoding="utf-8")
                sz = dest.stat().st_size
                writer_state["added_bytes"] += sz
                writer_state["new_shards"].append({"file": dest.name, "mb": round(sz / 1048576, 2)})
                writer_state["shard_idx"] += 1
                writer_state["buf"] = []
                writer_state["buf_bytes"] = 0

            writer_state["buf"].append(block)
            writer_state["buf_bytes"] += b
            kept += 1

    return scanned, kept, dups


def expand_uspto_patents() -> dict:
    log("\n=== [PART C] Expanding Deduplicated USPTO Semiconductor Patents (.txt) ===")
    PATENT_OUT.mkdir(parents=True, exist_ok=True)
    tmp_dir = DATA_ROOT / "_tmp_agentE_patents"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    exact_hashes, body_hashes, start_shard_idx, existing_patents = index_existing_patents(PATENT_OUT)
    existing_bytes = sum(p.stat().st_size for p in PATENT_OUT.glob("*.txt"))
    log(
        f"  Indexed existing patents: {existing_patents} records across shards 001..{start_shard_idx-1:03d} "
        f"({existing_bytes/1048576:.2f} MB). Next shard starts at {start_shard_idx:03d}."
    )

    added_target_bytes = 185 * 1024 * 1024  # ~185 MB added (inside 150-200 MB target)
    writer_state = {
        "out_dir": PATENT_OUT,
        "shard_idx": start_shard_idx,
        "shard_cap": 8 * 1024 * 1024,  # ~8 MB per .txt shard
        "buf": [],
        "buf_bytes": 0,
        "added_bytes": 0,
        "new_shards": [],
    }

    shards_processed = []
    total_scanned = 0
    total_kept = 0
    total_dups = 0

    try:
        # Plan:
        # 1) Start with allenai/us-patents shard index 111 (439 MB, >= index 5) + part_0005 & part_0006 (index 5+)
        #    if download succeeds cleanly.
        # 2) Then continue with untouched CPC-targeted shards from NortheasternUniversity/big_patent
        #    (Section H = H01L Semiconductor Devices, Section G = G03F Photolithography, Section C = C23C CVD/ALD/PVD),
        #    strictly starting from h/train-00000..00007, g/train-00000..00002, c/train-00000..00001
        #    (none of which were scanned by fetch_md_and_txt_v2.py!) until we reach ~185 MB added.
        plan = [
            ("allenai/us-patents", "train/part_0111.parquet", "H01L/G03F/C23C"),
            ("NortheasternUniversity/big_patent", "h/train-00000-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "h/train-00001-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "g/train-00000-of-00018.parquet", "G03F-Section-G"),
            ("NortheasternUniversity/big_patent", "h/train-00002-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "c/train-00000-of-00010.parquet", "C23C-Section-C"),
            ("NortheasternUniversity/big_patent", "h/train-00003-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "g/train-00001-of-00018.parquet", "G03F-Section-G"),
            ("NortheasternUniversity/big_patent", "h/train-00004-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "h/train-00005-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "c/train-00001-of-00010.parquet", "C23C-Section-C"),
            ("NortheasternUniversity/big_patent", "h/train-00006-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "h/train-00007-of-00017.parquet", "H01L-Section-H"),
            ("NortheasternUniversity/big_patent", "g/train-00002-of-00018.parquet", "G03F-Section-G"),
            ("NortheasternUniversity/big_patent", "h/test-00000-of-00001.parquet", "H01L-Section-H"),
        ]

        for repo, rel_path, cpc_tag in plan:
            if writer_state["added_bytes"] >= added_target_bytes:
                log(f"  Reached added patent target ({writer_state['added_bytes']/1048576:.1f} MB >= {added_target_bytes/1048576:.0f} MB). Stopping cleanly.")
                break

            local_f = tmp_dir / (repo.replace("/", "__") + "__" + Path(rel_path).name)
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rel_path)}"
            log(f"  Downloading {repo} :: {rel_path} ...")
            t0 = time.time()
            dl_timeout = 300 if repo == "allenai/us-patents" else 200
            ok, msg = curl_download(url, local_f, timeout=dl_timeout, retries=3, resume=True)
            if not ok:
                log(f"    [FAIL] {repo}/{rel_path}: {msg}")
                local_f.unlink(missing_ok=True)
                continue

            dl_mb = local_f.stat().st_size / 1048576
            log(f"    Downloaded {dl_mb:.1f} MB in {time.time() - t0:.1f}s. Streaming & filtering...")
            try:
                scanned, kept, dups = process_parquet_for_patents(
                    local_f, cpc_tag, exact_hashes, body_hashes, writer_state, added_target_bytes
                )
                total_scanned += scanned
                total_kept += kept
                total_dups += dups
                shards_processed.append({
                    "repo": repo,
                    "path": rel_path,
                    "scanned": scanned,
                    "kept": kept,
                    "dups_skipped": dups,
                    "cumulative_added_mb": round((writer_state["added_bytes"] + writer_state["buf_bytes"]) / 1048576, 2),
                })
                log(
                    f"    Shard done: scanned={scanned}, kept={kept}, dups={dups}, "
                    f"cumulative_added={(writer_state['added_bytes'] + writer_state['buf_bytes'])/1048576:.2f} MB"
                )
            except Exception as e:
                log(f"    [WARN] Error processing {rel_path}: {e}")
            finally:
                # Immediately delete temp parquet file!
                local_f.unlink(missing_ok=True)
                log(f"    Deleted temp parquet {local_f.name}")

        if writer_state["buf"]:
            dest = writer_state["out_dir"] / f"uspto_semiconductor_patents_{writer_state['shard_idx']:03d}.txt"
            dest.write_text("".join(writer_state["buf"]), encoding="utf-8")
            sz = dest.stat().st_size
            writer_state["added_bytes"] += sz
            writer_state["new_shards"].append({"file": dest.name, "mb": round(sz / 1048576, 2)})
            writer_state["buf"] = []
            writer_state["buf_bytes"] = 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log(
        f"  [DONE Patents] +{len(writer_state['new_shards'])} shards "
        f"(+{total_kept} unique patents, {total_dups} dups skipped, +{writer_state['added_bytes']/1048576:.2f} MB)"
    )

    return {
        "existing_shards_before": start_shard_idx - 1,
        "existing_mb_before": round(existing_bytes / 1048576, 2),
        "new_shards_count": len(writer_state["new_shards"]),
        "new_shards": writer_state["new_shards"],
        "added_patents": total_kept,
        "dups_skipped": total_dups,
        "total_rows_scanned": total_scanned,
        "added_mb": round(writer_state["added_bytes"] / 1048576, 2),
        "source_shards_processed": shards_processed,
    }


def main():
    t_start = time.time()
    part_a = expand_openalex_modules()
    part_b = process_extra_hf_datasets()
    part_c = expand_uspto_patents()

    total_added_mb = round(part_a["total_mb_in_06_07_08"] + part_b["total_mb"] + part_c["added_mb"], 2)
    report = {
        "generated_at_epoch": int(time.time()),
        "elapsed_seconds": round(time.time() - t_start, 1),
        "total_added_mb": total_added_mb,
        "part_a_semiconductor_pdfs_06_07_08": part_a,
        "part_b_extra_hf_semi": part_b,
        "part_c_uspto_patents": part_c,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"\n=== ALL DONE in {report['elapsed_seconds']}s | Total added: {total_added_mb:.2f} MB | Report: {REPORT_PATH} ===")


if __name__ == "__main__":
    main()
