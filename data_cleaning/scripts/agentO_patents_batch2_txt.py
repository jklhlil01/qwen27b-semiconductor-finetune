import os
import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import pyarrow.parquet as pq
import requests

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
BATCH1_DIR = BASE_DIR / "04_semiconductor_text_corpus" / "uspto_semiconductor_patents_txt"
OUT_DIR = BASE_DIR / "04_semiconductor_text_corpus" / "uspto_patents_batch2_txt"
TMP_DIR = BASE_DIR / "_tmp_patents_agentO"
REPORT_PATH = OUT_DIR / "_agentO_report.json"

# Same candidate repo resolution order as Batch 1 (fetch_md_and_txt_v2.py):
# allenai/us-patents shards are ~1.08 GB (>350MB cap), so 1MB-350MB filter resolves to
# NortheasternUniversity/big_patent (where reverse-sorted indices 12..25 are h/train-00015..00002, CPC Section H).
CANDIDATE_REPOS = [
    "allenai/us-patents",
    "NortheasternUniversity/big_patent",
]
HEADERS = {"User-Agent": "SemiconductorFabRAGCorpus/2.0 (agentO)"}

# CRITICAL NON-OVERLAP RULE:
# Previous agents scanned indices 0..11 of reverse-alphabetically sorted .parquet shards (1MB-350MB).
# Agent O MUST scan ONLY shard indices 12..25 (inclusive).
SHARD_START_IDX = 12
SHARD_END_IDX = 25  # inclusive -> slice [12:26]

TARGET_BYTES = 355 * 1024 * 1024  # ~350-355 MB pure semiconductor wafer-fab patent text
SHARD_CAP_BYTES = 8 * 1024 * 1024  # ~8 MB per .txt shard
MIN_PATENT_CHARS = 1200
MAX_PATENT_CHARS = 38000

# Ultra-fast C-level substring prefilter before regex matching
FAST_PREFILTER_SUBSTRS = (
    "wafer",
    "semiconductor",
    "lithograph",
    "photoresist",
    "plasma etch",
    "reactive ion",
    "vapor deposition",
    "layer deposition",
    "mosfet",
    "cmos",
    "finfet",
    "reticle",
    "photomask",
    "damascene",
    "cleanroom",
    "clean room",
    "ion implant",
    "epitax",
    "electrostatic chuck",
    "showerhead",
)

# Canonical semiconductor wafer-fabrication concepts (all lowercase, matched against lowercased text).
# Requiring >= 3 DISTINCT canonical concept hits (or H01L/G03F/H10/C23C CPC/IPC + concept hit)
# ensures pure semiconductor wafer-fab manufacturing patents.
SEMI_CONCEPT_PATTERNS = [
    ("wafer", r"\b(?:silicon\s+wafer|semiconductor\s+wafer|wafer\s+fab|wafer\s+handling|wafer\s+inspection|wafer\s+carrier|wafer\s+chuck|wafer\s+stage|wafer\s+thinning|wafer\s+bonding|wafers?)\b"),
    ("lithography", r"\b(?:photolithograph\w*|lithograph\w*|euv\s+lithography|immersion\s+lithography|wafer\s+stepper|lithography\s+scanner|extreme\s+ultraviolet|optical\s+proximity\s+correction|double\s+patterning|critical\s+dimension)\b"),
    ("photoresist", r"\b(?:photoresist|resist\s+layer|resist\s+pattern|antireflective\s+coating|bottom\s+anti-reflective|spin\s+coating)\b"),
    ("reticle_mask", r"\b(?:reticle|photomask|pellicle|mask\s+aligner|phase-shift\s+mask)\b"),
    ("plasma_etch", r"\b(?:plasma\s+etch\w*|reactive\s+ion\s+etch\w*|dry\s+etch\w*|wet\s+etch\w*|inductively\s+coupled\s+plasma|capacitively\s+coupled\s+plasma|atomic\s+layer\s+etch\w*|deep\s+reactive\s+ion|etch\s+stop|etchant)\b"),
    ("cvd", r"\b(?:chemical\s+vapor\s+deposition|pecvd|lpcvd|mocvd|hdpcvd|hdp-cvd|plasma-enhanced\s+chemical\s+vapor)\b"),
    ("ald", r"\b(?:atomic\s+layer\s+deposition|precursor\s+gas|self-limiting\s+surface)\b"),
    ("pvd_sputter", r"\b(?:physical\s+vapor\s+deposition|sputter\w*\s+target|magnetron\s+sputter\w*|sputter\s+deposition)\b"),
    ("cmp", r"\b(?:chemical\s+mechanical\s+planar\w*|chemical\s+mechanical\s+polish\w*|chemical-mechanical\s+polish\w*|cmp\s+slurry|cmp\s+pad)\b"),
    ("damascene_interconnect", r"\b(?:damascene|dual\s+damascene|copper\s+interconnect|interlayer\s+dielectric|low-k\s+dielectric|barrier\s+layer|metallization|through-silicon\s+via)\b"),
    ("chamber", r"\b(?:process\s+chamber|etch\s+chamber|deposition\s+chamber|plasma\s+chamber|reaction\s+chamber|processing\s+chamber|wafer\s+processing\s+chamber|load\s+lock\s+chamber)\b"),
    ("chamber_hardware", r"\b(?:electrostatic\s+chuck|showerhead\s+electrode|gas\s+distribution\s+showerhead|mass\s+flow\s+controller|susceptor|rf\s+matching\s+network|edge\s+ring|focus\s+ring)\b"),
    ("cleanroom", r"\b(?:cleanroom|clean\s+room|front\s+opening\s+unified\s+pod|\bfoup\b|wafer\s+cassette|overhead\s+hoist\s+transport|amhs|particle\s+contamination)\b"),
    ("ion_implant", r"\b(?:ion\s+implantation|ion\s+implanter|dopant\s+implantation|doped\s+region|lightly\s+doped\s+drain)\b"),
    ("epitaxy_thermal", r"\b(?:epitaxial\s+layer|epitaxial\s+growth|rapid\s+thermal\s+anneal\w*|rapid\s+thermal\s+processing|thermal\s+oxidation|silicon-on-insulator)\b"),
    ("mosfet_transistor", r"\b(?:mosfet|cmos|finfet|gaafet|gate-all-around|gate\s+dielectric|high-k\s+dielectric|metal\s+gate|polysilicon\s+gate|gate\s+oxide|source/drain|silicide)\b"),
    ("sti_isolation", r"\b(?:shallow\s+trench\s+isolation|trench\s+isolation|field\s+oxide|spacer\s+layer|sidewall\s+spacer)\b"),
    ("semi_substrate", r"\b(?:semiconductor\s+substrate|silicon\s+substrate|semiconductor\s+device|semiconductor\s+structure|integrated\s+circuit\s+fabrication|semiconductor\s+manufacturing|semiconductor\s+processing)\b"),
    ("memory_fab", r"\b(?:dram\s+cell|nand\s+flash|3d\s+nand|sram\s+cell|floating\s+gate|charge\s+trap)\b"),
    ("metrology_yield", r"\b(?:wafer\s+metrology|overlay\s+error|defect\s+inspection|ellipsometr\w*|scatterometr\w*|critical\s+dimension\s+scanning|backside\s+grinding)\b"),
]

SEMI_COMBINED_RE = re.compile(
    "|".join(f"(?P<{name}>{pat})" for name, pat in SEMI_CONCEPT_PATTERNS)
)
CPC_SEMI_RE = re.compile(r"\b(?:H01L|G03F|C23C|H10)", re.I)
CPC_STRICT_RE = re.compile(r"\b(?:H01L|G03F|H10)", re.I)
WHITESPACE_RE = re.compile(r"\s+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
LEADING_SPACES_RE = re.compile(r"(?m)^[ \t]{2,}")
SHARD_HEADER_RE = re.compile(r"SHARD:\s*(\d+):")
DESC_SECTION_RE = re.compile(r"\[DESCRIPTION\]\s*(.*)", re.S)


def norm_hash(text: str) -> str:
    return hashlib.sha256(
        WHITESPACE_RE.sub(" ", text.strip().lower()).encode("utf-8", "ignore")
    ).hexdigest()


def clean_patent_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = LEADING_SPACES_RE.sub("", text)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def preload_hashes_from_dir(directory: Path, label: str, track_shards: bool = False):
    """Load normalized prefix/desc/full hashes from existing patent .txt shards."""
    prefix_hashes = set()
    desc_hashes = set()
    full_hashes = set()
    seen_shard_indices = set()
    patent_count = 0
    existing_files = []
    existing_bytes = 0

    if not directory.exists():
        return prefix_hashes, desc_hashes, full_hashes, seen_shard_indices, patent_count, existing_files, existing_bytes

    sep = "=" * 76
    t0 = time.time()
    for p in sorted(directory.glob("*.txt")):
        sz = p.stat().st_size
        existing_bytes += sz
        existing_files.append({"name": p.name, "size_bytes": sz, "size_mb": round(sz / 1048576, 3)})
        try:
            content = p.read_text(encoding="utf-8", errors="ignore")
            parts = content.split(sep)
            for i in range(1, len(parts) - 1, 2):
                hdr = parts[i]
                body = parts[i + 1].strip()
                if len(body) < 400:
                    continue
                patent_count += 1
                if track_shards:
                    m_sh = SHARD_HEADER_RE.search(hdr)
                    if m_sh:
                        seen_shard_indices.add(int(m_sh.group(1)))
                prefix_hashes.add(norm_hash(body[:4000]))
                full_hashes.add(norm_hash(body))
                m_desc = DESC_SECTION_RE.search(body)
                if m_desc:
                    desc_hashes.add(norm_hash(m_desc.group(1)[:3000]))
                else:
                    stripped = re.sub(r"^\[[A-Z_]+\]\s*", "", body)
                    desc_hashes.add(norm_hash(stripped[:3000]))
        except Exception as e:
            print(f"  [WARN] preload {p.name}: {e}")
    print(
        f"Preloaded {label}: {patent_count} patents ({len(existing_files)} files, "
        f"{existing_bytes/1048576:.2f} MB) in {time.time() - t0:.1f}s"
    )
    return prefix_hashes, desc_hashes, full_hashes, seen_shard_indices, patent_count, existing_files, existing_bytes


def list_target_shards():
    """Find first candidate repo with 1MB-350MB .parquet shards, reverse-sort by path, slice [12:26]."""
    for repo in CANDIDATE_REPOS:
        url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
        max_attempts = 3 if repo == "allenai/us-patents" else 8
        entries = None
        last_err = None
        for attempt in range(1, max_attempts + 1):
            try:
                r = requests.get(url, headers=HEADERS, timeout=(20, 35))
                if r.status_code == 200:
                    entries = r.json()
                    break
                last_err = f"HTTP {r.status_code}: {r.text[:160]}"
            except Exception as e:
                last_err = str(e)
            print(f"  [RETRY {attempt}/{max_attempts}] {repo} tree API: {last_err[:120]}")
            time.sleep(min(2 * attempt, 8))

        if entries is None:
            print(f"  [SKIP] {repo}: could not fetch tree ({last_err})")
            continue

        all_pq = [
            e for e in entries
            if e.get("type") == "file" and e.get("path", "").lower().endswith(".parquet")
        ]
        files = [
            e for e in all_pq
            if 1024 * 1024 < (e.get("size") or 0) < 350 * 1024 * 1024
        ]
        files.sort(key=lambda x: x["path"], reverse=True)
        print(f"  Repo {repo}: total_parquet={len(all_pq)}, in_1MB_350MB={len(files)}")
        if files:
            selected = [
                (idx, files[idx])
                for idx in range(SHARD_START_IDX, min(SHARD_END_IDX + 1, len(files)))
            ]
            return repo, len(files), selected

    raise RuntimeError("No candidate HuggingFace patent repo yielded .parquet shards in 1MB-350MB range.")


def download_shard(url: str, dest: Path, expected_size: int = 0) -> bool:
    """Download parquet shard reliably using requests streaming (OpenSSL) with resume/retry and curl fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 7):
        try:
            existing = dest.stat().st_size if dest.exists() else 0
            if expected_size and existing == expected_size:
                return True
            if expected_size and existing > expected_size:
                dest.unlink(missing_ok=True)
                existing = 0

            req_headers = dict(HEADERS)
            mode = "wb"
            if existing > 0:
                req_headers["Range"] = f"bytes={existing}-"
                mode = "ab"

            with requests.get(url, headers=req_headers, stream=True, timeout=(25, 90), allow_redirects=True) as r:
                if r.status_code == 416 and expected_size and existing >= expected_size:
                    return True
                if r.status_code == 200 and existing > 0:
                    mode = "wb"
                    existing = 0
                elif r.status_code not in (200, 206):
                    print(f"    [RETRY {attempt}/6] HTTP {r.status_code}")
                    time.sleep(min(2 * attempt, 10))
                    continue

                written = existing
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)

                if (expected_size and written >= expected_size) or (not expected_size and written > 100_000):
                    return True
                print(f"    [RETRY {attempt}/6] incomplete download: {written}/{expected_size} bytes")
        except Exception as e:
            print(f"    [RETRY {attempt}/6] requests stream err: {str(e)[:140]}")
        time.sleep(min(2 * attempt, 10))

    # Fallback to curl.exe with resume (-C -)
    for attempt in range(1, 3):
        cmd = [
            "curl.exe", "-sS", "-L", "-C", "-", "--max-redirs", "10",
            "--connect-timeout", "25", "--max-time", "300",
            "-A", "SemiconductorFabRAGCorpus/2.0",
            "-w", "\n%{http_code}",
            "-o", str(dest),
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=330)
            code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
            if proc.returncode == 0 and code.startswith("2") and dest.exists():
                if not expected_size or dest.stat().st_size >= expected_size:
                    return True
            print(f"    [CURL RETRY {attempt}/2] rc={proc.returncode} http={code} err={proc.stderr.strip()[:120]}")
        except Exception as e:
            print(f"    [CURL RETRY {attempt}/2] exc={e}")
        time.sleep(3)

    dest.unlink(missing_ok=True)
    return False


def match_semi_concepts(sample_lower: str) -> set:
    hits = set()
    for m in SEMI_COMBINED_RE.finditer(sample_lower):
        hits.add(m.lastgroup)
        if len(hits) >= 5:
            break
    return hits


def format_val(val) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, (list, tuple)):
        parts = [format_val(x) for x in val]
        return " ".join(p for p in parts if p)
    if isinstance(val, dict):
        return json.dumps(val, ensure_ascii=False)
    s = str(val).strip()
    return "" if s.lower() == "none" else s


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Clean any stale temp files from an interrupted run before starting
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Preload Batch 1 hashes (zero overlap with Batch 1)
    b1_pref, b1_desc, _, _, b1_count, _, _ = preload_hashes_from_dir(BATCH1_DIR, "Batch 1", track_shards=False)
    # 2. Preload any existing Batch 2 shards (resume-safe after interruption)
    b2_pref, b2_desc, b2_full, b2_shards, existing_b2_patents, output_files, written_bytes = preload_hashes_from_dir(
        OUT_DIR, "Existing Batch 2", track_shards=True
    )

    seen_prefix_hashes = b1_pref | b2_pref
    seen_desc_hashes = b1_desc | b2_desc
    seen_full_hashes = set(b2_full)

    # Any shard index strictly less than max(b2_shards) is guaranteed 100% completed already
    completed_before_resume = {s for s in b2_shards if s < max(b2_shards)} if b2_shards else set()
    if completed_before_resume:
        print(f"Resuming cleanly: skipping already-completed shard indices {sorted(completed_before_resume)}; resuming from idx={max(b2_shards)}")

    chosen_repo, total_available, selected_shards = list_target_shards()
    print(f"\nChosen HF repo: {chosen_repo} ({total_available} .parquet shards in 1MB-350MB)")
    print(f"Allowed non-overlapping shard indices {SHARD_START_IDX}..{SHARD_END_IDX} ({len(selected_shards)} shards)")

    shard_out_idx = len(output_files) + 1
    buf = []
    buf_bytes = 0
    kept_patents = existing_b2_patents
    new_patents_this_run = 0
    dup_skipped = 0
    total_rows_scanned = 0
    shard_reports = [
        {"index": idx, "status": "completed_prior_run"}
        for idx in sorted(completed_before_resume)
    ]

    def flush_buf():
        nonlocal written_bytes, shard_out_idx, buf, buf_bytes
        if not buf:
            return
        dest = OUT_DIR / f"uspto_semi_batch2_{shard_out_idx:03d}.txt"
        dest.write_text("".join(buf), encoding="utf-8")
        sz = dest.stat().st_size
        written_bytes += sz
        output_files.append({"name": dest.name, "size_bytes": sz, "size_mb": round(sz / 1048576, 3)})
        print(f"    -> Wrote {dest.name} ({sz/1048576:.2f} MB) | Cumulative written: {written_bytes/1048576:.2f} MB")
        shard_out_idx += 1
        buf = []
        buf_bytes = 0

    try:
        for idx, entry in selected_shards:
            if idx in completed_before_resume:
                continue
            if written_bytes + buf_bytes >= TARGET_BYTES:
                print(f"\nReached target size ({(written_bytes + buf_bytes)/1048576:.2f} MB >= {TARGET_BYTES/1048576:.1f} MB). Stopping.")
                break

            rel_path = entry["path"]
            shard_size = entry.get("size") or 0
            local_f = TMP_DIR / f"shard_{idx:02d}_{Path(rel_path).name}"
            url = f"https://huggingface.co/datasets/{chosen_repo}/resolve/main/{urllib.parse.quote(rel_path)}"

            t_shard = time.time()
            print(f"\n[Shard idx={idx}] Downloading {rel_path} ({shard_size/1048576:.1f} MB)...")
            if not download_shard(url, local_f, expected_size=shard_size):
                print(f"  [FAIL] Could not download {rel_path}; skipping.")
                shard_reports.append({
                    "index": idx,
                    "path": rel_path,
                    "size_bytes": shard_size,
                    "status": "download_failed",
                })
                continue

            dl_sec = round(time.time() - t_shard, 1)
            print(f"  Downloaded {local_f.stat().st_size/1048576:.1f} MB in {dl_sec}s. Filtering patents...")

            rows_in_shard = 0
            kept_in_shard = 0
            dups_in_shard = 0
            try:
                with open(local_f, "rb") as fh:
                    pf = pq.ParquetFile(fh)
                    cols = list(pf.schema_arrow.names)
                    text_cols = [
                        c for c in cols
                        if any(k in c.lower() for k in ("title", "abstract", "description", "claim", "text", "body"))
                    ]
                    def col_priority(c: str) -> int:
                        cl = c.lower()
                        if "title" in cl:
                            return 0
                        if "abstract" in cl:
                            return 1
                        if "description" in cl or "text" in cl or "body" in cl:
                            return 2
                        if "claim" in cl:
                            return 3
                        return 4

                    text_cols.sort(key=col_priority)
                    desc_col = next((c for c in text_cols if "description" in c.lower() or "text" in c.lower() or "body" in c.lower()), text_cols[0] if text_cols else None)
                    cpc_cols = [
                        c for c in cols
                        if any(k in c.lower() for k in ("cpc", "ipc", "class", "code", "section"))
                    ]
                    id_cols = [
                        c for c in cols
                        if any(k in c.lower() for k in ("id", "patent", "pub", "number", "doc"))
                    ]
                    read_cols = list(dict.fromkeys(text_cols + cpc_cols + id_cols))
                    if not read_cols:
                        read_cols = cols

                    path_section = rel_path.split("/")[0].upper() if "/" in rel_path else ""
                    print(f"  Opened parquet: {pf.metadata.num_rows} rows | cols={cols} | path_section={path_section}")

                    for batch in pf.iter_batches(batch_size=1024, columns=read_cols):
                        if written_bytes + buf_bytes >= TARGET_BYTES:
                            break
                        for row in batch.to_pylist():
                            if written_bytes + buf_bytes >= TARGET_BYTES:
                                break
                            rows_in_shard += 1
                            total_rows_scanned += 1

                            cpc_parts = []
                            for cc in cpc_cols:
                                v = format_val(row.get(cc))
                                if v:
                                    cpc_parts.append(v)
                            cpc_str = " ".join(cpc_parts)
                            is_strict_cpc = bool(CPC_STRICT_RE.search(cpc_str)) if cpc_str else False
                            is_any_semi_cpc = is_strict_cpc or (bool(CPC_SEMI_RE.search(cpc_str)) if cpc_str else False)

                            parts = []
                            desc_val = ""
                            for tc in text_cols:
                                sv = format_val(row.get(tc))
                                if sv:
                                    if tc == desc_col:
                                        desc_val = sv
                                    parts.append(f"[{tc.upper()}]\n{sv}")
                            if not parts:
                                continue

                            raw_full_txt = "\n\n".join(parts)
                            if len(raw_full_txt) < MIN_PATENT_CHARS:
                                continue

                            sample_lower = raw_full_txt[:15000].lower()

                            # Fast C-level prefilter (skip regex if no core wafer-fab root and no CPC match)
                            if not is_any_semi_cpc and not any(sub in sample_lower for sub in FAST_PREFILTER_SUBSTRS):
                                continue

                            hits = match_semi_concepts(sample_lower)

                            qualifies = (
                                (is_strict_cpc and len(hits) >= 1)
                                or (is_any_semi_cpc and len(hits) >= 2)
                                or (len(hits) >= 3)
                            )
                            if not qualifies:
                                continue

                            h_prefix = norm_hash(raw_full_txt[:4000])
                            h_desc = norm_hash((desc_val or raw_full_txt)[:3000])
                            if h_prefix in seen_prefix_hashes or h_desc in seen_desc_hashes:
                                dup_skipped += 1
                                dups_in_shard += 1
                                continue

                            cleaned_txt = clean_patent_text(raw_full_txt)
                            if len(cleaned_txt) < MIN_PATENT_CHARS:
                                continue

                            h_full = norm_hash(cleaned_txt)
                            if h_full in seen_full_hashes:
                                dup_skipped += 1
                                dups_in_shard += 1
                                continue

                            seen_prefix_hashes.add(h_prefix)
                            seen_desc_hashes.add(h_desc)
                            seen_full_hashes.add(h_full)

                            pid = ""
                            for ic in id_cols:
                                v = format_val(row.get(ic))
                                if v:
                                    pid = v[:64]
                                    break

                            cpc_label = cpc_str[:60] if cpc_str else (f"CPC_{path_section}" if path_section else "")
                            header = (
                                f"\n{'='*76}\n"
                                f"PATENT_ID: {pid or 'USPTO'} | SHARD: {idx:02d}:{Path(rel_path).name} | "
                                f"CPC: {cpc_label} | KEYWORDS: {', '.join(sorted(hits)[:8])}\n"
                                f"{'='*76}\n"
                            )
                            block = header + cleaned_txt[:MAX_PATENT_CHARS] + "\n"
                            b = len(block.encode("utf-8", "ignore"))

                            if buf and buf_bytes + b > SHARD_CAP_BYTES:
                                flush_buf()

                            buf.append(block)
                            buf_bytes += b
                            kept_patents += 1
                            new_patents_this_run += 1
                            kept_in_shard += 1

                    del pf
            except Exception as e:
                print(f"  [WARN] Error processing {rel_path}: {e}")
            finally:
                # IMMEDIATELY delete temporary .parquet shard after extraction
                if local_f.exists():
                    try:
                        local_f.unlink()
                    except Exception as del_err:
                        print(f"  [WARN] Failed to delete temp shard {local_f}: {del_err}")

            elapsed = round(time.time() - t_shard, 2)
            print(
                f"  [DONE idx={idx}] rows={rows_in_shard} kept={kept_in_shard} dups={dups_in_shard} "
                f"elapsed={elapsed}s | total_kept={kept_patents} ({(written_bytes + buf_bytes)/1048576:.2f} MB)"
            )
            shard_reports.append({
                "index": idx,
                "path": rel_path,
                "size_bytes": shard_size,
                "status": "ok",
                "rows_scanned": rows_in_shard,
                "patents_kept": kept_in_shard,
                "duplicates_skipped": dups_in_shard,
                "download_sec": dl_sec,
                "elapsed_sec": elapsed,
            })

        # Flush remaining buffer
        flush_buf()

    finally:
        # Delete private temp directory completely at exit
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    temp_cleaned = not TMP_DIR.exists()
    report = {
        "agent": "agentO",
        "repo": chosen_repo,
        "shard_index_range_allowed": [SHARD_START_IDX, SHARD_END_IDX],
        "total_matching_parquet_shards_in_repo": total_available,
        "shards_scanned_count": len(shard_reports),
        "shards_scanned": shard_reports,
        "preloaded_batch1_hashes": b1_count,
        "existing_batch2_patents_resumed": existing_b2_patents,
        "new_patents_this_run": new_patents_this_run,
        "total_rows_scanned_this_run": total_rows_scanned,
        "kept_patents": kept_patents,
        "duplicates_skipped": dup_skipped,
        "shard_count": len(output_files),
        "total_bytes": written_bytes,
        "total_mb": round(written_bytes / 1048576, 2),
        "output_dir": str(OUT_DIR),
        "output_files": output_files,
        "temp_dir_cleaned": temp_cleaned,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n================ AGENT O SUMMARY ================")
    print(f"Repo used    : {chosen_repo}")
    print(f"Kept patents : {kept_patents} (resumed: {existing_b2_patents}, new: {new_patents_this_run}, dups skipped: {dup_skipped})")
    print(f"Output shards: {len(output_files)}")
    print(f"Total size   : {written_bytes/1048576:.2f} MB ({written_bytes} bytes)")
    print(f"Temp cleaned : {temp_cleaned}")
    print(f"Report saved : {REPORT_PATH}")


if __name__ == "__main__":
    main()
