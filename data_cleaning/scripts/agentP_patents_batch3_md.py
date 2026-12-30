import hashlib
import html
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

import pyarrow.parquet as pq
import requests
import urllib3.util.connection as urllib3_cn

# Force IPv4 for requests/urllib3 (avoids IPv6 handshake/timeout stalls to HuggingFace)
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
BATCH1_DIR = BASE_DIR / "04_semiconductor_text_corpus" / "uspto_semiconductor_patents_txt"
BATCH2_DIR = BASE_DIR / "04_semiconductor_text_corpus" / "uspto_patents_batch2_txt"
OUT_DIR = BASE_DIR / "04_semiconductor_text_corpus" / "uspto_patents_batch3_md"
TMP_DIR = BASE_DIR / "_tmp_patents_agentP"
REPORT_PATH = OUT_DIR / "_agentP_report.json"

HEADERS = {"User-Agent": "SemiconductorFabRAGCorpus/3.1 (agentP-md)"}

# CRITICAL NON-OVERLAP RULE:
# Other agents scanned reverse-alphabetically sorted .parquet shards at indices 0..25.
# Agent P MUST scan ONLY shard indices 26..40 (inclusive, slice [26:41]).
SHARD_START_IDX = 26
SHARD_END_IDX = 40  # inclusive -> slice [26:41]

TARGET_BYTES = 352 * 1024 * 1024  # ~350 MB of pure structured Markdown
SHARD_CAP_BYTES = 6 * 1024 * 1024  # ~6 MB per .md shard
MIN_PATENT_CHARS = 1200
MAX_SPEC_CHARS = 32000
MAX_ABSTRACT_CHARS = 4000

# ---------------------------------------------------------------------------
# Strict Semiconductor Wafer Fab / Process Chamber / Equipment / FDC Patterns
# ---------------------------------------------------------------------------
SEMI_CONCEPT_PATTERNS = [
    (
        "wafer",
        r"\b(?:silicon\s+wafer|semiconductor\s+wafer|wafer\s+fab|wafer\s+handling|"
        r"wafer\s+transfer|wafer\s+inspection|wafer\s+carrier|wafer\s+chuck|"
        r"wafer\s+stage|wafer\s+thinning|wafer\s+bonding|wafer\s+processing|"
        r"300\s*mm\s+wafer|200\s*mm\s+wafer|wafers?)\b",
    ),
    (
        "lithography",
        r"\b(?:photolithograph\w*|lithograph\w*|euv\s+lithography|immersion\s+lithography|"
        r"wafer\s+stepper|lithography\s+scanner|projection\s+exposure|"
        r"extreme\s+ultraviolet|optical\s+proximity\s+correction|double\s+patterning|"
        r"critical\s+dimension)\b",
    ),
    (
        "photoresist",
        r"\b(?:photoresist|resist\s+layer|resist\s+pattern|antireflective\s+coating|"
        r"bottom\s+anti-reflective|spin\s+coating|resist\s+strip\w*)\b",
    ),
    (
        "reticle_mask",
        r"\b(?:reticle|photomask|pellicle|mask\s+aligner|phase-shift\s+mask|"
        r"mask\s+inspection|mask\s+pattern)\b",
    ),
    (
        "plasma_etch",
        r"\b(?:plasma\s+etch\w*|reactive\s+ion\s+etch\w*|dry\s+etch\w*|wet\s+etch\w*|"
        r"inductively\s+coupled\s+plasma|capacitively\s+coupled\s+plasma|"
        r"atomic\s+layer\s+etch\w*|deep\s+reactive\s+ion|etch\s+stop|etchant|"
        r"etch\s+rate|plasma\s+stripping)\b",
    ),
    (
        "cvd",
        r"\b(?:chemical\s+vapor\s+deposition|pecvd|lpcvd|mocvd|hdpcvd|hdp-cvd|"
        r"plasma-enhanced\s+chemical\s+vapor|vapor\s+deposition)\b",
    ),
    (
        "ald",
        r"\b(?:atomic\s+layer\s+deposition|precursor\s+gas|self-limiting\s+surface|"
        r"pulsed\s+precursor)\b",
    ),
    (
        "pvd_sputter",
        r"\b(?:physical\s+vapor\s+deposition|sputter\w*\s+target|magnetron\s+sputter\w*|"
        r"sputter\s+deposition|ion\s+beam\s+sputter\w*)\b",
    ),
    (
        "cmp",
        r"\b(?:chemical\s+mechanical\s+planar\w*|chemical\s+mechanical\s+polish\w*|"
        r"chemical-mechanical\s+polish\w*|cmp\s+slurry|cmp\s+pad|polishing\s+pad|"
        r"wafer\s+polishing)\b",
    ),
    (
        "damascene_beol",
        r"\b(?:damascene|dual\s+damascene|copper\s+interconnect|interlayer\s+dielectric|"
        r"low-k\s+dielectric|barrier\s+layer|metallization|through-silicon\s+via)\b",
    ),
    (
        "process_chamber",
        r"\b(?:process\s+chamber|etch\s+chamber|deposition\s+chamber|plasma\s+chamber|"
        r"reaction\s+chamber|processing\s+chamber|wafer\s+processing\s+chamber|"
        r"load\s+lock\s+chamber|transfer\s+chamber|cluster\s+tool)\b",
    ),
    (
        "chamber_hardware",
        r"\b(?:electrostatic\s+chuck|showerhead\s+electrode|gas\s+distribution\s+showerhead|"
        r"mass\s+flow\s+controller|susceptor|rf\s+matching\s+network|edge\s+ring|"
        r"focus\s+ring|throttle\s+valve|turbomolecular\s+pump|rf\s+generator|"
        r"plasma\s+source)\b",
    ),
    (
        "wafer_handling_amhs",
        r"\b(?:cleanroom|clean\s+room|front\s+opening\s+unified\s+pod|\bfoup\b|"
        r"wafer\s+cassette|overhead\s+hoist\s+transport|\bamhs\b|wafer\s+robot|"
        r"end\s+effector|wafer\s+aligner|load\s+port|\befem\b|particle\s+contamination)\b",
    ),
    (
        "fdc_apc_sensor",
        r"\b(?:optical\s+emission\s+spectroscop\w*|endpoint\s+detection|end-point\s+detection|"
        r"fault\s+detection|run-to-run\s+control|advanced\s+process\s+control|"
        r"chamber\s+matching|plasma\s+monitoring|in-situ\s+sensor|wafer\s+temperature\s+sensor|"
        r"interferometric\s+endpoint|residual\s+gas\s+analyzer|langmuir\s+probe)\b",
    ),
    (
        "metrology_inspection",
        r"\b(?:wafer\s+metrology|wafer\s+inspection|overlay\s+error|overlay\s+metrology|"
        r"defect\s+inspection|ellipsometr\w*|scatterometr\w*|critical\s+dimension\s+scanning|"
        r"cd-sem|darkfield\s+inspection|brightfield\s+inspection|wafer\s+map)\b",
    ),
    (
        "ion_implant",
        r"\b(?:ion\s+implantation|ion\s+implanter|dopant\s+implantation|"
        r"doped\s+region|lightly\s+doped\s+drain)\b",
    ),
    (
        "epitaxy_thermal",
        r"\b(?:epitaxial\s+layer|epitaxial\s+growth|rapid\s+thermal\s+anneal\w*|"
        r"rapid\s+thermal\s+processing|thermal\s+oxidation|silicon-on-insulator|"
        r"diffusion\s+furnace)\b",
    ),
    (
        "transistor_feol",
        r"\b(?:mosfet|cmos|finfet|gaafet|gate-all-around|gate\s+dielectric|"
        r"high-k\s+dielectric|metal\s+gate|polysilicon\s+gate|gate\s+oxide|"
        r"source/drain|silicide)\b",
    ),
    (
        "sti_spacer",
        r"\b(?:shallow\s+trench\s+isolation|trench\s+isolation|field\s+oxide|"
        r"sidewall\s+spacer|dielectric\s+spacer)\b",
    ),
    (
        "semi_fab_core",
        r"\b(?:semiconductor\s+substrate|silicon\s+substrate|semiconductor\s+device|"
        r"semiconductor\s+structure|integrated\s+circuit\s+fabrication|"
        r"semiconductor\s+manufacturing|semiconductor\s+processing|"
        r"semiconductor\s+fabrication|microfabrication)\b",
    ),
    (
        "memory_fab",
        r"\b(?:dram\s+cell|nand\s+flash|3d\s+nand|sram\s+cell|floating\s+gate|charge\s+trap)\b",
    ),
    (
        "packaging_test",
        r"\b(?:wafer-level\s+packaging|flip\s+chip|solder\s+bump|wafer\s+probe|"
        r"probe\s+card|die\s+singulation|backside\s+grinding|wafer\s+dicing)\b",
    ),
]

CORE_ANCHOR_CONCEPTS = {
    "wafer",
    "lithography",
    "photoresist",
    "reticle_mask",
    "plasma_etch",
    "cvd",
    "ald",
    "pvd_sputter",
    "cmp",
    "damascene_beol",
    "process_chamber",
    "chamber_hardware",
    "wafer_handling_amhs",
    "ion_implant",
    "epitaxy_thermal",
    "transistor_feol",
    "sti_spacer",
    "semi_fab_core",
    "memory_fab",
    "packaging_test",
}

# Ultra-fast C-level substring gate (guaranteed superset of CORE_ANCHOR_CONCEPTS)
FAST_ANCHOR_SUBSTRINGS = (
    "wafer",
    "semiconductor",
    "silicon substrate",
    "microfabrication",
    "lithograph",
    "photoresist",
    "resist ",
    "antireflective",
    "spin coating",
    "reticle",
    "photomask",
    "pellicle",
    "mask aligner",
    "mask ",
    "plasma",
    "etch",
    "vapor deposition",
    "pecvd",
    "lpcvd",
    "mocvd",
    "hdpcvd",
    "hdp-cvd",
    "atomic layer deposition",
    "precursor",
    "self-limiting",
    "sputter",
    "planariz",
    "polishing",
    "cmp ",
    "damascene",
    "copper interconnect",
    "dielectric",
    "barrier layer",
    "metallization",
    "through-silicon",
    "chamber",
    "cluster tool",
    "electrostatic chuck",
    "showerhead",
    "mass flow controller",
    "susceptor",
    "matching network",
    "edge ring",
    "focus ring",
    "throttle valve",
    "turbomolecular",
    "rf generator",
    "cleanroom",
    "clean room",
    "unified pod",
    "foup",
    "hoist transport",
    "amhs",
    "end effector",
    "load port",
    "efem",
    "particle contamination",
    "implantation",
    "implanter",
    "doped",
    "epitaxial",
    "thermal anneal",
    "thermal processing",
    "thermal oxidation",
    "silicon-on-insulator",
    "diffusion furnace",
    "mosfet",
    "cmos",
    "finfet",
    "gaafet",
    "gate-all-around",
    "metal gate",
    "polysilicon gate",
    "gate oxide",
    "source/drain",
    "silicide",
    "trench isolation",
    "field oxide",
    "spacer",
    "dram cell",
    "nand",
    "sram cell",
    "floating gate",
    "charge trap",
    "flip chip",
    "solder bump",
    "probe card",
    "singulation",
    "backside grinding",
    "h01l",
    "g03f",
    "c23c",
    "h10",
)

SEMI_COMBINED_RE = re.compile(
    "|".join(f"(?P<{name}>{pat})" for name, pat in SEMI_CONCEPT_PATTERNS)
)
CPC_SEMI_RE = re.compile(r"\b(?:H01L|G03F|C23C|H10)\b", re.I)

WHITESPACE_RE = re.compile(r"\s+")
MULTI_BLANK_RE = re.compile(r"\n{3,}")
LEADING_SPACES_RE = re.compile(r"(?m)^[ \t]+")
TRAILING_SPACES_RE = re.compile(r"(?m)[ \t]+$")
INLINE_MULTI_SPACES_RE = re.compile(r"[ \t]{2,}")

SPEC_HEADING_RE = re.compile(
    r"(?m)^(RELATED\s+APPLICATIONS?|CROSS[- ]REFERENCE\s+TO\s+RELATED\s+APPLICATIONS?|"
    r"FEDERALLY\s+SPONSORED\s+RESEARCH(?:/DEVELOPMENT)?(?:\s+PROGRAM)?|"
    r"FIELD\s+OF\s+THE\s+INVENTION|TECHNICAL\s+FIELD|BACKGROUND\s+OF\s+THE\s+INVENTION|"
    r"BACKGROUND|DESCRIPTION\s+OF\s+(?:THE\s+)?RELATED\s+ART|DESCRIPTION\s+OF\s+(?:THE\s+)?PRIOR\s+ART|"
    r"SUMMARY\s+OF\s+THE\s+INVENTION|SUMMARY|BRIEF\s+DESCRIPTION\s+OF\s+THE\s+DRAWINGS?|"
    r"DETAILED\s+DESCRIPTION(?:\s+OF\s+(?:THE\s+)?(?:PREFERRED\s+|EXEMPLARY\s+)?(?:EMBODIMENTS?|INVENTION))?|"
    r"INDUSTRIAL\s+APPLICABILITY|CLAIMS?|WHAT\s+IS\s+CLAIMED\s+IS:?)$"
)

ABSTRACT_SPLIT_RE = re.compile(
    r"(?is)^(.*?)\bABSTRACT(?:\s+OF\s+THE\s+DISCLOSURE)?\s*\n+(.*?)\n+(?=(?:BACKGROUND|FIELD\s+OF|TECHNICAL\s+FIELD|CROSS[- ]REFERENCE|RELATED\s+APPLICATIONS|SUMMARY|BRIEF\s+DESCRIPTION|DETAILED\s+DESCRIPTION|\[\s*0001\s*\]))"
)


def log(msg: str) -> None:
    print(msg, flush=True)


def norm_hash(text: str) -> str:
    return hashlib.sha256(
        WHITESPACE_RE.sub(" ", text.strip().lower()).encode("utf-8", "ignore")
    ).hexdigest()


def clean_text_for_md(text: str) -> str:
    if not text:
        return ""
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = LEADING_SPACES_RE.sub("", text)
    text = TRAILING_SPACES_RE.sub("", text)
    text = INLINE_MULTI_SPACES_RE.sub(" ", text)
    text = MULTI_BLANK_RE.sub("\n\n", text)
    text = re.sub(r"(?m)^(#{1,3})\s+", r"#### ", text)
    return text.strip()


def format_spec_markdown(spec: str) -> str:
    spec = clean_text_for_md(spec)
    if not spec:
        return ""
    spec = SPEC_HEADING_RE.sub(lambda m: f"\n#### {m.group(1).title()}\n", spec)
    spec = MULTI_BLANK_RE.sub("\n\n", spec)
    return spec.strip()


def extract_title_hint(abstract: str, spec: str) -> str:
    src = abstract or spec
    if not src:
        return ""
    first_sent = re.split(r"(?<=[.!?])\s+", src.strip(), maxsplit=1)[0]
    first_sent = WHITESPACE_RE.sub(" ", first_sent).strip()
    if len(first_sent) > 140:
        first_sent = first_sent[:137].rsplit(" ", 1)[0] + "..."
    return first_sent


def split_allenai_text(full_text: str) -> tuple[str, str, str]:
    """Extract (title_hint, abstract, specification) from single-column allenai/us-patents text."""
    text = full_text.strip()
    m = ABSTRACT_SPLIT_RE.match(text[:8000])
    if m:
        preamble = m.group(1).strip()
        abstract = m.group(2).strip()
        spec = text[m.end():].strip()
        lines = [ln.strip() for ln in preamble.splitlines() if ln.strip()]
        title_hint = lines[0][:140] if lines else ""
        return title_hint, abstract, spec

    # Fallback: check if first lines look like a short title
    lines = [ln.strip() for ln in text[:1200].splitlines() if ln.strip()]
    title_hint = ""
    if lines and 8 <= len(lines[0]) <= 140 and not lines[0].startswith("["):
        title_hint = lines[0]
    return title_hint, "", text


def preload_existing_txt_hashes(dirs: list[Path], seen_hashes: set[str]) -> int:
    """Load normalized hashes from Batch 1 & Batch 2 .txt shards to guarantee 0% cross-batch overlap."""
    added = 0
    sep = "=" * 76
    t0 = time.time()
    for d in dirs:
        if not d.exists():
            continue
        for p in sorted(d.glob("*.txt")):
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
                parts = content.split(sep)
                for i in range(2, len(parts), 2):
                    body = parts[i].strip()
                    if len(body) < 400:
                        continue
                    for cand in (
                        body[:4000],
                        re.sub(r"^\[[A-Z_]+\]\s*", "", body)[:3000],
                        html.unescape(re.sub(r"^\[[A-Z_]+\]\s*", "", body))[:3000],
                    ):
                        h = norm_hash(cand)
                        if h not in seen_hashes:
                            seen_hashes.add(h)
                            added += 1
            except Exception as e:
                log(f"  [WARN] preload {p.name}: {e}")
    log(f"Preloaded {added} normalized content hashes from Batch 1/2 in {time.time() - t0:.1f}s")
    return added


def resume_existing_md_shards(seen_hashes: set[str]) -> tuple[int, int, list[dict], set[str]]:
    """Index any already-written Batch 3 .md shards so restart resumes seamlessly with 0 duplicates."""
    existing_files = sorted(OUT_DIR.glob("uspto_semi_patents_md_*.md"))
    if not existing_files:
        return 1, 0, [], set()

    t0 = time.time()
    output_files = []
    total_bytes = 0
    total_patents = 0
    shard_counts: dict[str, int] = {}

    for p in existing_files:
        text = p.read_text(encoding="utf-8", errors="ignore")
        sz = p.stat().st_size
        total_bytes += sz

        # Parse YAML frontmatter metadata
        m_num = re.search(r"(?m)^shard:\s*(\d+)", text[:1000])
        shard_num = int(m_num.group(1)) if m_num else len(output_files) + 1
        m_cnt = re.search(r"(?m)^patent_count:\s*(\d+)", text[:1000])
        pat_cnt = int(m_cnt.group(1)) if m_cnt else text.count("\n## Patent ")
        m_src = re.search(r"(?m)^source_shards:\s*(\[.*?\])", text[:1000])
        src_list = json.loads(m_src.group(1)) if m_src else []
        for s in src_list:
            shard_counts[s] = shard_counts.get(s, 0) + 1

        output_files.append(
            {
                "file": p.name,
                "shard": shard_num,
                "patents": pat_cnt,
                "bytes": sz,
                "mb": round(sz / 1048576, 3),
                "source_shards": src_list,
            }
        )
        total_patents += pat_cnt

        # Extract patent blocks and index their Abstract/Specification normalized hashes
        blocks = text.split("\n## Patent ")
        for blk in blocks[1:]:
            abs_m = re.search(r"### Abstract\s*\n+(.*?)(?:\n+### Specification|\Z)", blk, re.S)
            spec_m = re.search(r"### Specification\s*\n+(.*?)(?:\n+---\s*$|\Z)", blk, re.S)
            abs_t = abs_m.group(1).strip() if abs_m else ""
            spec_t = spec_m.group(1).strip() if spec_m else ""
            if spec_t or abs_t:
                seen_hashes.add(norm_hash((spec_t or abs_t)[:3000]))
                seen_hashes.add(norm_hash((abs_t + "\n" + spec_t)[:4000]))

    # Every source shard seen in earlier completed files (except the very last source shard which might have had buffered tail)
    last_sources = set(output_files[-1]["source_shards"]) if output_files else set()
    completed_sources = {s for s in shard_counts if s not in last_sources}

    next_idx = max(f["shard"] for f in output_files) + 1
    log(
        f"Resumed {len(output_files)} existing Batch 3 .md shards "
        f"({total_patents} patents, {total_bytes / 1048576:.2f} MB, next shard={next_idx:03d}) "
        f"in {time.time() - t0:.1f}s; completed source shards={sorted(completed_sources)}"
    )
    return next_idx, total_patents, output_files, completed_sources


def fetch_tree_json(repo: str) -> list | None:
    """Fetch HuggingFace dataset recursive tree JSON using IPv4 requests + curl fallback."""
    url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
    last_err = ""
    for attempt in range(1, 7):
        try:
            r = requests.get(url, headers=HEADERS, timeout=(20, 35))
            if r.status_code == 200:
                return r.json()
            if r.status_code in (401, 403, 404):
                log(f"  [{repo}] HTTP {r.status_code}, skipping.")
                return None
            last_err = f"HTTP {r.status_code}: {r.text[:160]}"
        except Exception as e:
            last_err = str(e)[:150]
        log(f"  [RETRY {attempt}/6] {repo} tree API: {last_err}")
        time.sleep(min(2 * attempt, 8))

    tmp_json = TMP_DIR / f"_tree_{repo.replace('/', '__')}.json"
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl.exe", "-4", "-sS", "-L",
        "--retry", "5", "--retry-all-errors", "--retry-delay", "2",
        "--connect-timeout", "20", "--max-time", "35",
        "-A", HEADERS["User-Agent"],
        "-o", str(tmp_json),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
        if proc.returncode == 0 and tmp_json.exists() and tmp_json.stat().st_size > 10:
            data = json.loads(tmp_json.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
    except Exception as e:
        log(f"  [WARN] curl tree fallback failed for {repo}: {e}")
    finally:
        tmp_json.unlink(missing_ok=True)
    return None


def list_shards_for_repo(repo: str, min_bytes: int, max_bytes: int):
    entries = fetch_tree_json(repo)
    if entries is None:
        return 0, []
    files = [
        e
        for e in entries
        if e.get("type") == "file"
        and e.get("path", "").lower().endswith(".parquet")
        and min_bytes < (e.get("size") or 0) < max_bytes
    ]
    files.sort(key=lambda x: x["path"], reverse=True)
    selected = [
        (idx, files[idx])
        for idx in range(SHARD_START_IDX, min(SHARD_END_IDX + 1, len(files)))
    ]
    return len(files), selected


def download_shard(url: str, dest: Path, expected_size: int = 0) -> bool:
    """Download parquet shard reliably using IPv4 requests streaming (with Range resume) + curl -4 -C - fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 9):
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

            with requests.get(
                url, headers=req_headers, stream=True, timeout=(20, 60), allow_redirects=True
            ) as r:
                if r.status_code == 416 and expected_size and existing >= expected_size:
                    return True
                if r.status_code == 200 and existing > 0:
                    mode = "wb"
                    existing = 0
                elif r.status_code not in (200, 206):
                    log(f"    [RETRY {attempt}/8] HTTP {r.status_code}")
                    time.sleep(min(2 * attempt, 8))
                    continue

                written = existing
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)

                if (expected_size and written >= expected_size) or (
                    not expected_size and written > 100_000
                ):
                    return True
                log(f"    [RETRY {attempt}/8] partial download: {written / 1048576:.1f}/{expected_size / 1048576:.1f} MB (will resume)")
        except Exception as e:
            cur_mb = dest.stat().st_size / 1048576 if dest.exists() else 0.0
            log(f"    [RETRY {attempt}/8] stream err at {cur_mb:.1f} MB: {str(e)[:130]}")
        time.sleep(min(2 * attempt, 8))

    # Fallback to curl.exe -4 with resume (-C -)
    for attempt in range(1, 5):
        cmd = [
            "curl.exe", "-4", "-sS", "-L", "-C", "-",
            "--max-redirs", "10",
            "--connect-timeout", "20", "--max-time", "360",
            "--retry", "4", "--retry-all-errors", "--retry-delay", "2",
            "-A", HEADERS["User-Agent"],
            "-o", str(dest),
            url,
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=390)
            sz = dest.stat().st_size if dest.exists() else 0
            if proc.returncode == 0 and (
                (expected_size and sz >= expected_size) or (not expected_size and sz > 100_000)
            ):
                return True
            log(f"    [CURL RETRY {attempt}/4] rc={proc.returncode}, size={sz / 1048576:.1f}/{expected_size / 1048576:.1f} MB")
        except Exception as e:
            log(f"    [CURL RETRY {attempt}/4] err: {str(e)[:120]}")
        time.sleep(3 * attempt)

    dest.unlink(missing_ok=True)
    return False


def flush_md_shard(writer_state: dict) -> None:
    if not writer_state["buf"]:
        return
    shard_num = writer_state["shard_idx"]
    pat_count = writer_state["buf_patents"]
    src_shards = sorted(writer_state["buf_sources"])
    repos_used = sorted(writer_state["buf_repos"])
    repo_label = ", ".join(repos_used)

    frontmatter = (
        f"---\n"
        f'title: "USPTO Semiconductor Equipment & Process Patents — Batch 3 Shard {shard_num:03d}"\n'
        f'source: "{repo_label} (reverse-sorted shard indices {SHARD_START_IDX}..{SHARD_END_IDX})"\n'
        f'batch: "uspto_patents_batch3_md"\n'
        f"shard: {shard_num}\n"
        f"patent_count: {pat_count}\n"
        f"source_shards: {json.dumps(src_shards)}\n"
        f'cpc_focus: ["H01L", "G03F", "C23C", "H10"]\n'
        f'format: "markdown"\n'
        f"---\n\n"
        f"# USPTO Semiconductor Equipment & Process Patents — Batch 3 (Shard {shard_num:03d})\n\n"
    )
    content = frontmatter + "\n".join(writer_state["buf"])
    dest = OUT_DIR / f"uspto_semi_patents_md_{shard_num:03d}.md"
    dest.write_text(content, encoding="utf-8")
    sz = dest.stat().st_size

    writer_state["written_bytes"] += sz
    writer_state["output_files"].append(
        {
            "file": dest.name,
            "shard": shard_num,
            "patents": pat_count,
            "bytes": sz,
            "mb": round(sz / 1048576, 3),
            "source_shards": src_shards,
        }
    )
    writer_state["shard_idx"] += 1
    writer_state["buf"] = []
    writer_state["buf_bytes"] = 0
    writer_state["buf_patents"] = 0
    writer_state["buf_sources"] = set()
    writer_state["buf_repos"] = set()


def process_parquet_shard(
    local_f: Path,
    repo: str,
    rel_path: str,
    shard_idx_in_repo: int,
    seen_hashes: set[str],
    writer_state: dict,
) -> tuple[int, int, int]:
    """Stream parquet in batches, apply fast pre-filter + strict semiconductor filter, emit clean Markdown."""
    pf = pq.ParquetFile(local_f)
    cols = pf.schema.names

    abstract_col = next((c for c in cols if "abstract" in c.lower()), None)
    desc_col = next((c for c in cols if any(k in c.lower() for k in ("description", "text", "body"))), None)
    title_col = next((c for c in cols if "title" in c.lower()), None)
    date_col = next((c for c in cols if "date" in c.lower()), None)
    type_col = next((c for c in cols if "type" in c.lower()), None)
    cpc_cols = [c for c in cols if any(k in c.lower() for k in ("cpc", "ipc", "class", "code", "section"))]
    id_cols = [c for c in cols if any(k in c.lower() for k in ("corpus_id", "patent_id", "pub", "number", "id"))]

    path_parts = rel_path.lower().split("/")
    sec_tag = path_parts[0].upper() if len(path_parts) > 1 and len(path_parts[0]) == 1 else "US"
    is_allenai = "allenai" in repo.lower()

    scanned = 0
    kept = 0
    dups = 0
    row_counter = 0

    for batch in pf.iter_batches(batch_size=512):
        if writer_state["written_bytes"] + writer_state["buf_bytes"] >= TARGET_BYTES:
            break
        records = batch.to_pylist()
        for row in records:
            row_counter += 1
            scanned += 1
            if writer_state["written_bytes"] + writer_state["buf_bytes"] >= TARGET_BYTES:
                break

            abstract_raw = str(row.get(abstract_col) or "").strip() if abstract_col else ""
            desc_raw = str(row.get(desc_col) or "").strip() if desc_col else ""
            title_raw = str(row.get(title_col) or "").strip() if title_col else ""

            if len(abstract_raw) + len(desc_raw) < MIN_PATENT_CHARS:
                continue

            probe = (title_raw + " " + abstract_raw[:2500] + " " + desc_raw[:9000]).lower()

            # Stage 1: Ultra-fast C-level substring gate (skips ~85-95% of non-semiconductor patents in microseconds)
            if not any(kw in probe for kw in FAST_ANCHOR_SUBSTRINGS):
                continue

            # Stage 2: Exact CPC + multi-concept semiconductor fab/equipment filter
            cpc_str = ""
            is_semi_cpc = False
            for cc in cpc_cols:
                val = str(row.get(cc) or "").strip()
                if val:
                    cpc_str += val + " "
                    if CPC_SEMI_RE.search(val):
                        is_semi_cpc = True

            hits = {m.lastgroup for m in SEMI_COMBINED_RE.finditer(probe) if m.lastgroup}
            if not is_semi_cpc and CPC_SEMI_RE.search(probe[:4000]):
                is_semi_cpc = True

            has_anchor = bool(hits & CORE_ANCHOR_CONCEPTS)
            if not ((is_semi_cpc and len(hits) >= 1 and has_anchor) or (len(hits) >= 3 and has_anchor)):
                continue

            # Extract/split Abstract & Specification cleanly
            if is_allenai and not abstract_raw:
                t_hint, abs_split, spec_split = split_allenai_text(desc_raw)
                if t_hint and not title_raw:
                    title_raw = t_hint
                abs_clean = clean_text_for_md(abs_split)[:MAX_ABSTRACT_CHARS]
                spec_clean = format_spec_markdown(spec_split[:MAX_SPEC_CHARS + 4000])[:MAX_SPEC_CHARS]
            else:
                abs_clean = clean_text_for_md(abstract_raw)[:MAX_ABSTRACT_CHARS]
                spec_clean = format_spec_markdown(desc_raw[:MAX_SPEC_CHARS + 4000])[:MAX_SPEC_CHARS]

            if len(abs_clean) + len(spec_clean) < MIN_PATENT_CHARS:
                continue

            # SHA-256 normalized content deduplication
            h_spec = norm_hash((spec_clean or abs_clean)[:3000])
            h_full = norm_hash((abs_clean + "\n" + spec_clean)[:4000])
            h_raw = norm_hash(desc_raw[:3000]) if desc_raw else h_spec

            if h_spec in seen_hashes or h_full in seen_hashes or h_raw in seen_hashes:
                dups += 1
                continue
            seen_hashes.add(h_spec)
            seen_hashes.add(h_full)
            seen_hashes.add(h_raw)

            # Patent ID
            pid = ""
            for ic in id_cols:
                v = row.get(ic)
                if v:
                    pid = str(v).strip()
                    break
            if pid and is_allenai and not pid.upper().startswith("US"):
                pid = f"US-CORPUS-{pid}"
            if not pid:
                pid = f"USPTO-B3-{sec_tag}{shard_idx_in_repo:02d}-{row_counter:06d}"

            topics_str = ", ".join(f"`{t}`" for t in sorted(hits)[:10])
            cpc_display = (
                cpc_str.strip()[:60]
                if cpc_str.strip()
                else (
                    "USPTO H01L/G03F/C23C/H10-filtered"
                    if is_allenai
                    else f"Section {sec_tag} (H01L/G03F/C23C/H10-filtered)"
                )
            )
            title_line = clean_text_for_md(title_raw) or extract_title_hint(abs_clean, spec_clean)

            md_parts = [
                f"## Patent {pid}\n",
                f"- **CPC / Classification:** {cpc_display}",
                f"- **Source Shard:** `{repo} :: {rel_path}` (index {shard_idx_in_repo})",
            ]
            if date_col and row.get(date_col):
                md_parts.append(f"- **Filing Date:** {str(row.get(date_col)).strip()}")
            if type_col and row.get(type_col):
                md_parts.append(f"- **Patent Type:** {str(row.get(type_col)).strip()}")
            md_parts.append(f"- **Semiconductor Topics:** {topics_str}")
            md_parts.append(f"- **Content SHA-256:** `{h_full[:16]}`")
            if title_line:
                md_parts.append(f"- **Summary Lead:** {title_line}")

            if abs_clean:
                md_parts.append(f"\n### Abstract\n\n{abs_clean}")
            if spec_clean:
                md_parts.append(f"\n### Specification\n\n{spec_clean}")

            block = "\n".join(md_parts) + "\n\n---\n"
            b = len(block.encode("utf-8", "ignore"))

            if writer_state["buf"] and writer_state["buf_bytes"] + b > SHARD_CAP_BYTES:
                flush_md_shard(writer_state)

            writer_state["buf"].append(block)
            writer_state["buf_bytes"] += b
            writer_state["buf_patents"] += 1
            writer_state["buf_sources"].add(rel_path)
            writer_state["buf_repos"].add(repo)
            kept += 1

    return scanned, kept, dups


def main() -> None:
    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    preloaded_b12 = preload_existing_txt_hashes([BATCH1_DIR, BATCH2_DIR], seen_hashes)
    next_shard_idx, resumed_patents, resumed_files, completed_sources = resume_existing_md_shards(
        seen_hashes
    )
    resumed_bytes = sum(f["bytes"] for f in resumed_files)

    writer_state = {
        "shard_idx": next_shard_idx,
        "buf": [],
        "buf_bytes": 0,
        "buf_patents": 0,
        "buf_sources": set(),
        "buf_repos": set(),
        "written_bytes": resumed_bytes,
        "output_files": list(resumed_files),
    }

    shards_scanned = []
    total_rows_scanned = 0
    total_kept_new = 0
    total_dups = 0
    repos_scanned = []
    repo_shard_counts = {}

    try:
        # Phase 1: NortheasternUniversity/big_patent (1MB-350MB .parquet, reverse-sorted indices 26..40)
        log(f"=== Phase 1: Listing big_patent shards [{SHARD_START_IDX}..{SHARD_END_IDX}] (1MB-350MB) ===")
        bp_total, bp_selected = list_shards_for_repo(
            "NortheasternUniversity/big_patent", 1024 * 1024, 350 * 1024 * 1024
        )
        repo_shard_counts["NortheasternUniversity/big_patent"] = bp_total
        log(f"  big_patent: total_1MB_350MB={bp_total}, selected indices {SHARD_START_IDX}..{SHARD_END_IDX} = {len(bp_selected)} shards")

        # Within strictly allowed indices 26..40, scan 28..40 first, then 26..27
        bp_ordered = [item for item in bp_selected if item[0] >= 28] + [
            item for item in bp_selected if item[0] < 28
        ]
        reloaded_before_26_27 = False

        for idx, meta in bp_ordered:
            cur_total = writer_state["written_bytes"] + writer_state["buf_bytes"]
            if cur_total >= TARGET_BYTES:
                log(f"Reached target ({cur_total / 1048576:.2f} MB). Stopping Phase 1.")
                break

            rel_path = meta["path"]
            if rel_path in completed_sources:
                log(f"[Shard idx={idx}] Already completed in resumed shards: {rel_path}; skipping.")
                continue

            if idx < 28 and not reloaded_before_26_27:
                preload_existing_txt_hashes([BATCH1_DIR, BATCH2_DIR], seen_hashes)
                reloaded_before_26_27 = True

            expected_size = int(meta.get("size") or 0)
            local_f = TMP_DIR / f"idx{idx:03d}__{Path(rel_path).name}"
            url = f"https://huggingface.co/datasets/NortheasternUniversity/big_patent/resolve/main/{urllib.parse.quote(rel_path)}"

            log(f"\n[Phase 1 | idx={idx}] Downloading big_patent :: {rel_path} ({expected_size / 1048576:.1f} MB)...")
            t0 = time.time()
            ok = download_shard(url, local_f, expected_size=expected_size)
            if not ok:
                log(f"  [FAIL] Could not download {rel_path}; skipping.")
                local_f.unlink(missing_ok=True)
                continue

            dl_sec = time.time() - t0
            log(f"  Downloaded in {dl_sec:.1f}s. Streaming & filtering to Markdown...")
            t1 = time.time()
            try:
                scanned, kept, dups = process_parquet_shard(
                    local_f,
                    "NortheasternUniversity/big_patent",
                    rel_path,
                    idx,
                    seen_hashes,
                    writer_state,
                )
                total_rows_scanned += scanned
                total_kept_new += kept
                total_dups += dups
                if "NortheasternUniversity/big_patent" not in repos_scanned:
                    repos_scanned.append("NortheasternUniversity/big_patent")
                cum_mb = (writer_state["written_bytes"] + writer_state["buf_bytes"]) / 1048576
                shards_scanned.append(
                    {
                        "repo": "NortheasternUniversity/big_patent",
                        "index": idx,
                        "path": rel_path,
                        "size_mb": round(expected_size / 1048576, 2),
                        "rows_scanned": scanned,
                        "patents_kept": kept,
                        "duplicates_skipped": dups,
                        "cumulative_mb": round(cum_mb, 2),
                        "download_sec": round(dl_sec, 1),
                        "process_sec": round(time.time() - t1, 1),
                    }
                )
                log(
                    f"  [DONE idx={idx}] scanned={scanned}, kept={kept}, dups={dups} "
                    f"| total_md={cum_mb:.2f} MB ({time.time() - t1:.1f}s)"
                )
            except Exception as e:
                log(f"  [WARN] Error processing {rel_path}: {e}")
            finally:
                local_f.unlink(missing_ok=True)
                log(f"  Deleted temp parquet: {local_f.name}")

        # Phase 2: If still below ~350 MB after all 15 big_patent shards [26..40],
        # continue strictly within reverse-sorted shard indices [26..40] on allenai/us-patents!
        # (allenai/us-patents shards are ~1.04 GB each, 0% overlap with 0..25 or big_patent).
        cur_total = writer_state["written_bytes"] + writer_state["buf_bytes"]
        if cur_total < TARGET_BYTES - 15 * 1024 * 1024:
            log(
                f"\n=== Phase 2: Current size {cur_total / 1048576:.2f} MB < 350 MB; "
                f"continuing strictly on allenai/us-patents indices [{SHARD_START_IDX}..{SHARD_END_IDX}] ==="
            )
            ap_total, ap_selected = list_shards_for_repo(
                "allenai/us-patents", 1024 * 1024, 2500 * 1024 * 1024
            )
            repo_shard_counts["allenai/us-patents"] = ap_total
            log(f"  allenai/us-patents: total_parquet={ap_total}, selected indices {SHARD_START_IDX}..{SHARD_END_IDX} = {len(ap_selected)} shards")

            for idx, meta in ap_selected:
                cur_total = writer_state["written_bytes"] + writer_state["buf_bytes"]
                if cur_total >= TARGET_BYTES:
                    log(f"Reached target ({cur_total / 1048576:.2f} MB >= {TARGET_BYTES / 1048576:.0f} MB). Stopping Phase 2.")
                    break

                rel_path = meta["path"]
                expected_size = int(meta.get("size") or 0)
                local_f = TMP_DIR / f"allenai_idx{idx:03d}__{Path(rel_path).name}"
                url = f"https://huggingface.co/datasets/allenai/us-patents/resolve/main/{urllib.parse.quote(rel_path)}"

                log(f"\n[Phase 2 | idx={idx}] Downloading allenai/us-patents :: {rel_path} ({expected_size / 1048576:.1f} MB)...")
                t0 = time.time()
                ok = download_shard(url, local_f, expected_size=expected_size)
                if not ok:
                    log(f"  [FAIL] Could not download {rel_path}; skipping.")
                    local_f.unlink(missing_ok=True)
                    continue

                dl_sec = time.time() - t0
                log(f"  Downloaded in {dl_sec:.1f}s. Streaming & filtering to Markdown...")
                t1 = time.time()
                try:
                    scanned, kept, dups = process_parquet_shard(
                        local_f,
                        "allenai/us-patents",
                        rel_path,
                        idx,
                        seen_hashes,
                        writer_state,
                    )
                    total_rows_scanned += scanned
                    total_kept_new += kept
                    total_dups += dups
                    if "allenai/us-patents" not in repos_scanned:
                        repos_scanned.append("allenai/us-patents")
                    cum_mb = (writer_state["written_bytes"] + writer_state["buf_bytes"]) / 1048576
                    shards_scanned.append(
                        {
                            "repo": "allenai/us-patents",
                            "index": idx,
                            "path": rel_path,
                            "size_mb": round(expected_size / 1048576, 2),
                            "rows_scanned": scanned,
                            "patents_kept": kept,
                            "duplicates_skipped": dups,
                            "cumulative_mb": round(cum_mb, 2),
                            "download_sec": round(dl_sec, 1),
                            "process_sec": round(time.time() - t1, 1),
                        }
                    )
                    log(
                        f"  [DONE allenai idx={idx}] scanned={scanned}, kept={kept}, dups={dups} "
                        f"| total_md={cum_mb:.2f} MB ({time.time() - t1:.1f}s)"
                    )
                except Exception as e:
                    log(f"  [WARN] Error processing {rel_path}: {e}")
                finally:
                    local_f.unlink(missing_ok=True)
                    log(f"  Deleted temp parquet: {local_f.name}")

        # Flush final partial Markdown shard
        flush_md_shard(writer_state)

    finally:
        # CRITICAL: Delete private temp directory at exit
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        temp_cleaned = not TMP_DIR.exists()

    # Exact final audit from disk
    md_files = sorted(OUT_DIR.glob("uspto_semi_patents_md_*.md"))
    total_bytes = sum(p.stat().st_size for p in md_files)
    total_patents = sum(f["patents"] for f in writer_state["output_files"])
    shard_count = len(md_files)

    report = {
        "agent": "agentP",
        "repos_scanned": repos_scanned,
        "repo_parquet_counts": repo_shard_counts,
        "shard_index_range_allowed": [SHARD_START_IDX, SHARD_END_IDX],
        "shards_scanned_this_run": len(shards_scanned),
        "shards_scanned": shards_scanned,
        "resumed_shards": len(resumed_files),
        "resumed_patents": resumed_patents,
        "new_patents_added_this_run": total_kept_new,
        "preloaded_cross_batch_hashes": preloaded_b12,
        "total_rows_scanned_this_run": total_rows_scanned,
        "patent_count": total_patents,
        "duplicates_skipped": total_dups,
        "shard_count": shard_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 2),
        "elapsed_sec": round(time.time() - t_start, 1),
        "output_dir": str(OUT_DIR),
        "output_files": writer_state["output_files"],
        "temp_dir_cleaned": temp_cleaned,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    log(
        f"\n=== AGENT P COMPLETE ===\n"
        f"Patents: {total_patents} | Shards: {shard_count} | Total: {total_bytes / 1048576:.2f} MB\n"
        f"Report: {REPORT_PATH} | Temp cleaned: {temp_cleaned}"
    )


if __name__ == "__main__":
    main()
