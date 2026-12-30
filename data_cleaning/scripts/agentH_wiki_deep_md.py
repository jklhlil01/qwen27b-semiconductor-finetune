#!/usr/bin/env python3
"""
Agent H: Deep English Semiconductor Manufacturing Markdown Encyclopedia Builder.

Builds:
  1. ./data/05_fab_wikis_markdown/wikipedia_semiconductor_md/
     - Expands to 600-1,000 unique structured .md articles via English Wikipedia MediaWiki API
       (prop=extracts, explaintext=1, exsectionformat=wiki, exlimit=20, batch_size=10,
       full `continue` pagination).
  2. ./data/05_fab_wikis_markdown/cleanroom_process_md/
     - Fetches semiconductor/microfabrication/cleanroom technical pages from:
       * English Wikibooks (en.wikibooks.org/w/api.php)
       * English Wikiversity (en.wikiversity.org/w/api.php)
       * Halbleiter.org Semiconductor Technology from A to Z (halbleiter.org/en/)
       * BYU Integrated Microfabrication Laboratory Process Manual (cleanroom.byu.edu)
       * LithoGuru Lithography Basics (lithoguru.com)
  3. ./data/05_fab_wikis_markdown/_agentH_report.json

Does NOT touch ucsb_nanofab_wiki/ or any other data folders.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import re
import threading
import time
import urllib.parse
from collections import defaultdict
from pathlib import Path
from typing import Any

import requests
from bs4 import BeautifulSoup, NavigableString, Tag
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_DIR = Path(r"./data\05_fab_wikis_markdown")
WIKI_OUT_DIR = BASE_DIR / "wikipedia_semiconductor_md"
CLEANROOM_OUT_DIR = BASE_DIR / "cleanroom_process_md"
REPORT_PATH = BASE_DIR / "_agentH_report.json"

USER_AGENT = (
    "SemiconductorFabEncyclopediaBuilder/2.0 "
    "(https://github.com/semiconductor-rag; contact@semiconductor-rag.org)"
)

MIN_CONTENT_CHARS = 600
TARGET_WIKI_TOTAL = 900  # Target 600-1,000 unique .md files in wikipedia_semiconductor_md
WIKI_BATCH_SIZE = 10
WIKI_EXLIMIT = 20

# 12 core semiconductor manufacturing & engineering domains
WIKI_DOMAIN_CATEGORIES: dict[str, list[str]] = {
    "semiconductor_fabrication": [
        "Category:Semiconductor_device_fabrication",
        "Category:Semiconductor_manufacturing_equipment",
        "Category:Integrated_circuit_packaging",
        "Category:Wafer_fabrication",
        "Category:Ion_implantation",
    ],
    "photolithography": [
        "Category:Photolithography",
        "Category:Nanolithography",
        "Category:Lithography_(microfabrication)",
        "Category:Extreme_ultraviolet_lithography",
    ],
    "etching": [
        "Category:Etching_(microfabrication)",
        "Category:Plasma_processing",
    ],
    "thin_film_deposition": [
        "Category:Thin-film_deposition",
        "Category:Chemical_vapor_deposition",
        "Category:Physical_vapor_deposition",
        "Category:Epitaxy",
        "Category:Thin_films",
    ],
    "vacuum_technology": [
        "Category:Vacuum_technology",
        "Category:Vacuum_pumps",
        "Category:Vacuum_systems",
    ],
    "cleanroom_technology": [
        "Category:Cleanroom_technology",
        "Category:Contamination_control",
        "Category:Air_filtration",
    ],
    "cmos": [
        "Category:CMOS",
        "Category:MOSFETs",
        "Category:Integrated_circuits",
        "Category:Semiconductor_memory",
    ],
    "transistors": [
        "Category:Transistors",
        "Category:Field-effect_transistors",
        "Category:Bipolar_transistors",
        "Category:Semiconductor_devices",
        "Category:Power_semiconductor_devices",
    ],
    "mems": [
        "Category:Microelectromechanical_systems",
        "Category:Microtechnology",
        "Category:Nanofabrication",
        "Category:Microfluidics",
    ],
    "semiconductor_materials": [
        "Category:Semiconductor_materials",
        "Category:Silicon",
        "Category:Compound_semiconductors",
        "Category:III-V_semiconductors",
        "Category:Wide-bandgap_semiconductors",
        "Category:Crystal_growth",
        "Category:Dielectrics",
    ],
    "semiconductor_metrology_analysis": [
        "Category:Semiconductor_analysis",
        "Category:Electron_microscopy",
        "Category:Surface_science",
        "Category:Failure_analysis",
        "Category:X-ray_spectroscopy",
        "Category:Scanning_probe_microscopy",
    ],
    "eda": [
        "Category:Electronic_design_automation",
        "Category:Integrated_circuit_design",
        "Category:Hardware_description_languages",
        "Category:VLSI",
        "Category:Electronic_design",
    ],
}

EXCLUDE_SUBCAT_RE = re.compile(
    r"(?i)(companies|manufacturers|people|engineers|scientists|inventors|"
    r"lists of|stubs|organizations|awards|journals|conferences|brands|"
    r"products|video games|television|films|music|albums|fictional|"
    r"biographies|founders|executives|politics|economy|factories by country|"
    r"software companies|cpu sockets|microprocessors by|smartphones|"
    r"mobile phones|personal computers|consumer electronics|consoles|"
    r"arcade|cameras|audio|radio|broadcasting|history of companies|"
    r"discontinued|commercial|marketing|stock market|lawsuits|patents|"
    r"vacuum cleaners|domestic|household|appliances|weapons|military)"
)

EXCLUDE_TITLE_RE = re.compile(
    r"(?i)^(list of |index of |outline of |timeline of |category:|portal:|"
    r"template:|wikipedia:|file:|help:|book:|draft:|module:|"
    r"vacuum cleaner|hoover|dyson)"
)

BOILERPLATE_SECTIONS = {
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "sources",
    "citations",
    "works cited",
    "footnotes",
    "notes and references",
}

_thread_local = threading.local()


def get_session() -> requests.Session:
    if not hasattr(_thread_local, "session"):
        s = requests.Session()
        s.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
        adapter = HTTPAdapter(max_retries=0, pool_connections=16, pool_maxsize=16)
        s.mount("https://", adapter)
        s.mount("http://", adapter)
        _thread_local.session = s
    return _thread_local.session


def fetch_json(url: str, params: dict[str, Any], timeout: int = 18, attempts: int = 5) -> dict[str, Any] | None:
    for attempt in range(attempts):
        try:
            s = get_session()
            r = s.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else 2.5 * (attempt + 1)
                time.sleep(min(wait, 15.0))
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def fetch_html(url: str, timeout: int = 18, attempts: int = 4) -> tuple[str, str] | None:
    """Returns (final_url, html_text) or None."""
    for attempt in range(attempts):
        try:
            s = get_session()
            r = s.get(url, timeout=timeout, allow_redirects=True)
            if r.status_code == 200:
                ct = r.headers.get("Content-Type", "").lower()
                if "html" in ct or "text" in ct or not ct:
                    r.encoding = r.apparent_encoding or "utf-8"
                    return r.url, r.text
                return None
            if r.status_code == 429:
                ra = r.headers.get("Retry-After")
                wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else 2.5 * (attempt + 1)
                time.sleep(min(wait, 15.0))
                continue
            if r.status_code in (500, 502, 503, 504):
                time.sleep(1.0 * (attempt + 1))
                continue
            return None
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def normalize_title(title: str) -> str:
    return re.sub(r"\s+", " ", title.strip().lower())


def content_hash(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip()).encode("utf-8", "ignore")
    return hashlib.sha256(norm).hexdigest()


def safe_filename(title: str, prefix: str = "") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", title).strip("_")
    if prefix:
        cleaned = f"{prefix}_{cleaned}"
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return (cleaned[:95] or "article") + ".md"


def format_frontmatter(title: str, category: str, source: str, url: str) -> str:
    # JSON-encoded strings are valid YAML 1.2 double-quoted scalars and safely escape quotes/colons.
    return (
        "---\n"
        f"title: {json.dumps(title, ensure_ascii=False)}\n"
        f"category: {json.dumps(category, ensure_ascii=False)}\n"
        f"source: {json.dumps(source, ensure_ascii=False)}\n"
        f"url: {json.dumps(url, ensure_ascii=False)}\n"
        "---\n\n"
    )


def clean_wiki_extract_to_md_body(extract: str) -> str:
    """Convert MediaWiki explaintext + exsectionformat=wiki extract to clean Markdown body."""
    lines = extract.replace("\r\n", "\n").split("\n")
    out_lines: list[str] = []
    skip_section_level: int | None = None

    heading_re = re.compile(r"^(={2,6})\s*(.+?)\s*\1\s*$")
    for line in lines:
        m = heading_re.match(line.strip())
        if m:
            level = len(m.group(1))
            heading_text = m.group(2).strip()
            norm_heading = heading_text.lower()
            if skip_section_level is not None and level <= skip_section_level:
                skip_section_level = None
            if norm_heading in BOILERPLATE_SECTIONS:
                skip_section_level = level
                continue
            if skip_section_level is None:
                out_lines.append("")
                out_lines.append(f"{'#' * level} {heading_text}")
                out_lines.append("")
            continue
        if skip_section_level is not None:
            continue
        out_lines.append(line.rstrip())

    body = "\n".join(out_lines).strip()
    # Remove trailing empty "See also" section if it has nothing after it
    body = re.sub(r"\n+##\s+See also\s*$", "", body, flags=re.I)
    body = re.sub(r"\n{3,}", "\n\n", body)
    return body.strip()


def clean_wikitext_to_md_body(wikitext: str) -> str:
    """Fallback converter from raw MediaWiki wikitext (for Wikibooks/Wikiversity pages with short extracts)."""
    text = wikitext.replace("\r\n", "\n")
    # Remove HTML comments, ref tags, math/gallery/noinclude wrappers
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S | re.I)
    text = re.sub(r"<ref[^/>]*/>", "", text, flags=re.I)
    text = re.sub(r"</?(?:noinclude|includeonly|onlyinclude|div|span|center|small|big|font|br)[^>]*>", "\n", text, flags=re.I)
    # Remove categories and file/image links
    text = re.sub(r"\[\[(?:Category|File|Image):[^\]]+\]\]", "", text, flags=re.I)
    # Strip simple templates {{...}} iteratively (up to 3 nesting levels)
    for _ in range(3):
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    # Remove wiki tables markup lightly or flatten
    text = re.sub(r"\{\|.*?\|\}", "", text, flags=re.S)
    # Convert external links [https://... Label] -> Label
    text = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", text)
    text = re.sub(r"\[https?://\S+\]", "", text)
    # Convert internal links [[Target|Label]] -> Label, [[Target]] -> Target
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # Bold & italic
    text = text.replace("'''", "**").replace("''", "*")
    # Bullet & numbered lists
    text = re.sub(r"(?m)^\*\*\*\s*", "    - ", text)
    text = re.sub(r"(?m)^\*\*\s*", "  - ", text)
    text = re.sub(r"(?m)^\*\s*", "- ", text)
    text = re.sub(r"(?m)^#\s*", "1. ", text)
    # Headings via the same helper (which also strips boilerplate sections)
    return clean_wiki_extract_to_md_body(text)


def load_existing_index(directory: Path) -> tuple[set[str], set[str], set[str], int, int]:
    """
    Scan existing .md files to build deduplication sets:
      - existing_titles (normalized lowercase)
      - existing_hashes (body SHA-256 + full file SHA-256)
      - existing_filenames (lowercase filename)
    Returns (titles, hashes, filenames, file_count, total_bytes).
    """
    titles: set[str] = set()
    hashes: set[str] = set()
    filenames: set[str] = set()
    file_count = 0
    total_bytes = 0

    if not directory.exists():
        return titles, hashes, filenames, 0, 0

    for p in directory.glob("*.md"):
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
            sz = p.stat().st_size
        except Exception:
            continue
        file_count += 1
        total_bytes += sz
        filenames.add(p.name.lower())
        hashes.add(content_hash(raw))

        # Parse YAML frontmatter title and body
        m = re.match(r"^---\s*\n(.*?)\n---\s*\n(.*)$", raw, flags=re.S)
        if m:
            fm, body = m.group(1), m.group(2)
            tm = re.search(r'(?m)^title:\s*["\']?(.+?)["\']?\s*$', fm)
            if tm:
                titles.add(normalize_title(tm.group(1)))
            # Strip leading H1 to normalize body hash across slightly different headers
            body_no_h1 = re.sub(r"^#\s+.+?\n+", "", body.strip(), count=1)
            hashes.add(content_hash(body))
            hashes.add(content_hash(body_no_h1))
        else:
            titles.add(normalize_title(p.stem.replace("_", " ")))
        titles.add(normalize_title(p.stem.replace("_", " ")))

    return titles, hashes, filenames, file_count, total_bytes


def choose_unique_path(out_dir: Path, title: str, existing_filenames: set[str], prefix: str = "") -> Path:
    base = safe_filename(title, prefix=prefix)
    if base.lower() not in existing_filenames and not (out_dir / base).exists():
        existing_filenames.add(base.lower())
        return out_dir / base
    short_h = hashlib.sha256(title.encode("utf-8", "ignore")).hexdigest()[:8]
    stem = Path(base).stem[:85]
    alt = f"{stem}_{short_h}.md"
    existing_filenames.add(alt.lower())
    return out_dir / alt


# =============================================================================
# PART 1: ENGLISH WIKIPEDIA DEEP SEMICONDUCTOR ENCYCLOPEDIA
# =============================================================================

def fetch_category_members(
    api: str,
    cat_title: str,
    cmtype: str = "page|subcat",
    max_pages_per_cat: int = 250,
) -> tuple[list[str], list[str]]:
    """Fetch pages (ns=0) and subcategories (ns=14) from a Wikipedia category with pagination."""
    pages: list[str] = []
    subcats: list[str] = []
    cmcontinue = None
    while len(pages) + len(subcats) < max_pages_per_cat:
        params: dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": cat_title,
            "cmtype": cmtype,
            "cmlimit": 200,
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = fetch_json(api, params)
        if not data:
            break
        for m in data.get("query", {}).get("categorymembers", []):
            t = m.get("title", "")
            ns = m.get("ns")
            if ns == 0:
                if not EXCLUDE_TITLE_RE.search(t):
                    pages.append(t)
            elif ns == 14:
                if not EXCLUDE_SUBCAT_RE.search(t):
                    subcats.append(t)
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
        time.sleep(0.08)
    return pages, subcats


def discover_wikipedia_candidates(existing_titles: set[str]) -> list[tuple[str, str]]:
    """
    Crawl all 12 domain seed categories + technical depth-1 subcategories.
    Returns balanced round-robin list of (title, domain_category).
    """
    api = "https://en.wikipedia.org/w/api.php"
    print("\n[Wiki] Phase 1: Discovering articles across 12 semiconductor domains + subcategories...")

    domain_direct: dict[str, list[str]] = defaultdict(list)
    domain_subcat_pages: dict[str, list[str]] = defaultdict(list)
    seen_global: set[str] = set(existing_titles)
    scanned_cats: set[str] = set()

    def scan_domain(domain: str, seed_cats: list[str]) -> tuple[str, list[str], list[str]]:
        local_direct: list[str] = []
        local_subcats: list[str] = []
        local_seen_cats: set[str] = set()
        for cat in seed_cats:
            if cat in local_seen_cats:
                continue
            local_seen_cats.add(cat)
            pages, subcats = fetch_category_members(api, cat, cmtype="page|subcat", max_pages_per_cat=250)
            local_direct.extend(pages)
            local_subcats.extend(subcats)
            time.sleep(0.05)

        # Deduplicate subcats and scan up to 14 technical depth-1 subcats per domain
        uniq_subcats = []
        for sc in local_subcats:
            if sc not in local_seen_cats:
                local_seen_cats.add(sc)
                uniq_subcats.append(sc)

        sub_pages: list[str] = []
        for sc in uniq_subcats[:6]:
            pages, _ = fetch_category_members(api, sc, cmtype="page", max_pages_per_cat=120)
            sub_pages.extend(pages)
            time.sleep(0.05)

        return domain, local_direct, sub_pages

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [
            ex.submit(scan_domain, domain, cats)
            for domain, cats in WIKI_DOMAIN_CATEGORIES.items()
        ]
        for fut in concurrent.futures.as_completed(futs):
            domain, direct_pages, sub_pages = fut.result()
            for t in direct_pages:
                nt = normalize_title(t)
                if nt not in seen_global:
                    seen_global.add(nt)
                    domain_direct[domain].append(t)
            for t in sub_pages:
                nt = normalize_title(t)
                if nt not in seen_global:
                    seen_global.add(nt)
                    domain_subcat_pages[domain].append(t)
            print(
                f"  [Cat] {domain}: {len(domain_direct[domain])} direct, "
                f"{len(domain_subcat_pages[domain])} subcat unique new titles"
            )

    # Interleave round-robin across domains: all direct pages first, then subcat pages
    ordered: list[tuple[str, str]] = []
    domains = list(WIKI_DOMAIN_CATEGORIES.keys())

    # Pass 1: direct seed category pages (highest relevance)
    max_d = max((len(v) for v in domain_direct.values()), default=0)
    for idx in range(max_d):
        for d in domains:
            lst = domain_direct[d]
            if idx < len(lst):
                ordered.append((lst[idx], d))

    # Pass 2: depth-1 subcategory pages
    max_s = max((len(v) for v in domain_subcat_pages.values()), default=0)
    for idx in range(max_s):
        for d in domains:
            lst = domain_subcat_pages[d]
            if idx < len(lst):
                ordered.append((lst[idx], d))

    print(f"[Wiki] Discovered {len(ordered)} unique new candidate titles across {len(domains)} domains.")
    return ordered


def fetch_mediawiki_extracts_batch(
    api: str,
    titles: list[str],
    exlimit: int = WIKI_EXLIMIT,
    fallback_revisions: bool = False,
) -> dict[str, tuple[str, str]]:
    """
    Fetch full extracts for a batch of titles (batch size 10, exlimit=20),
    properly following MediaWiki `continue` / `excontinue` tokens until complete!
    Returns {canonical_title: (extract_text, requested_title_or_canonical)}.
    """
    results: dict[str, str] = {}
    cont: dict[str, Any] = {}
    max_loops = len(titles) + 5

    for _ in range(max_loops):
        params: dict[str, Any] = {
            "action": "query",
            "prop": "extracts",
            "explaintext": 1,
            "exsectionformat": "wiki",
            "exlimit": exlimit,
            "redirects": 1,
            "titles": "|".join(titles),
            "format": "json",
        }
        params.update(cont)
        data = fetch_json(api, params, timeout=25)
        if not data:
            break
        pages = data.get("query", {}).get("pages", {})
        for _, pdata in pages.items():
            if "missing" in pdata:
                continue
            t = pdata.get("title", "")
            ext = pdata.get("extract", "")
            if t and ext and len(ext) > len(results.get(t, "")):
                results[t] = ext
        if "continue" in data:
            cont = data["continue"]
            time.sleep(0.05)
        else:
            break

    # Optional fallback to wikitext revisions (useful for Wikibooks / Wikiversity)
    if fallback_revisions:
        missing_or_short = [t for t in titles if len(results.get(t, "").strip()) < MIN_CONTENT_CHARS]
        if missing_or_short:
            params = {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "redirects": 1,
                "titles": "|".join(missing_or_short),
                "format": "json",
            }
            data = fetch_json(api, params, timeout=25)
            if data:
                for _, pdata in data.get("query", {}).get("pages", {}).items():
                    t = pdata.get("title", "")
                    revs = pdata.get("revisions", [])
                    if not revs or not t:
                        continue
                    rev0 = revs[0]
                    raw_wt = rev0.get("slots", {}).get("main", {}).get("*") or rev0.get("*", "")
                    if raw_wt:
                        converted = clean_wikitext_to_md_body(raw_wt)
                        if len(converted) > len(results.get(t, "")):
                            results[t] = "__WIKITEXT_CONVERTED__\n" + converted

    return {k: (v, k) for k, v in results.items()}


def build_wikipedia_encyclopedia() -> dict[str, Any]:
    WIKI_OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = "https://en.wikipedia.org/w/api.php"

    existing_titles, existing_hashes, existing_filenames, orig_count, orig_bytes = load_existing_index(WIKI_OUT_DIR)
    print(f"[Wiki] Existing files in wikipedia_semiconductor_md: {orig_count} ({orig_bytes/1048576:.2f} MB)")

    needed = max(0, TARGET_WIKI_TOTAL - orig_count)
    if needed == 0:
        print(f"[Wiki] Already at or above target ({orig_count} >= {TARGET_WIKI_TOTAL}).")
        return {
            "existing_before": orig_count,
            "newly_saved": 0,
            "total_files": orig_count,
            "total_bytes": orig_bytes,
            "total_mb": round(orig_bytes / 1048576, 3),
            "by_category": {},
            "skipped_short": 0,
            "skipped_dup": 0,
        }

    candidates = discover_wikipedia_candidates(existing_titles)
    # Oversample candidates by ~35% to account for short articles (<600 chars) and redirect dupes
    cand_slice = candidates[: int(needed * 1.45) + 80]

    batches: list[list[tuple[str, str]]] = [
        cand_slice[i : i + WIKI_BATCH_SIZE]
        for i in range(0, len(cand_slice), WIKI_BATCH_SIZE)
    ]
    print(
        f"[Wiki] Phase 2: Fetching up to {needed} new articles from {len(cand_slice)} candidates "
        f"({len(batches)} batches of {WIKI_BATCH_SIZE}, exlimit={WIKI_EXLIMIT})..."
    )

    lock = threading.Lock()
    newly_saved = 0
    newly_bytes = 0
    skipped_short = 0
    skipped_dup = 0
    by_category: dict[str, int] = defaultdict(int)
    stop_event = threading.Event()

    def process_batch(batch_idx: int, batch_items: list[tuple[str, str]]) -> None:
        nonlocal newly_saved, newly_bytes, skipped_short, skipped_dup
        if stop_event.is_set():
            return
        title_to_cat = {normalize_title(t): cat for t, cat in batch_items}
        batch_titles = [t for t, _ in batch_items]
        extracted = fetch_mediawiki_extracts_batch(api, batch_titles, exlimit=WIKI_EXLIMIT)

        for canon_title, (raw_ext, _) in extracted.items():
            if stop_event.is_set():
                return
            if EXCLUDE_TITLE_RE.search(canon_title):
                continue
            body = clean_wiki_extract_to_md_body(raw_ext)
            if len(body) < MIN_CONTENT_CHARS:
                with lock:
                    skipped_short += 1
                continue

            nt = normalize_title(canon_title)
            cat = title_to_cat.get(nt)
            if not cat:
                # Redirected title: fall back to first category in this batch
                cat = batch_items[0][1]

            bh = content_hash(body)
            url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(canon_title.replace(" ", "_"))
            md = format_frontmatter(canon_title, cat, "wikipedia_en", url) + f"# {canon_title}\n\n{body}\n"
            fh = content_hash(md)

            with lock:
                if orig_count + newly_saved >= TARGET_WIKI_TOTAL:
                    stop_event.set()
                    return
                if nt in existing_titles or bh in existing_hashes or fh in existing_hashes:
                    skipped_dup += 1
                    continue
                existing_titles.add(nt)
                existing_hashes.add(bh)
                existing_hashes.add(fh)
                dest = choose_unique_path(WIKI_OUT_DIR, canon_title, existing_filenames)
                dest.write_text(md, encoding="utf-8")
                sz = dest.stat().st_size
                newly_saved += 1
                newly_bytes += sz
                by_category[cat] += 1
                if newly_saved % 50 == 0:
                    print(
                        f"  [Wiki] Progress: +{newly_saved} new ({orig_count + newly_saved}/{TARGET_WIKI_TOTAL} total), "
                        f"{(orig_bytes + newly_bytes)/1048576:.2f} MB",
                        flush=True,
                    )

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(process_batch, i, b) for i, b in enumerate(batches)]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception as e:
                print(f"  [Wiki WARN] batch error: {e}")

    # Re-measure final directory state accurately
    final_files = list(WIKI_OUT_DIR.glob("*.md"))
    final_count = len(final_files)
    final_bytes = sum(p.stat().st_size for p in final_files)

    print(
        f"[Wiki DONE] Total: {final_count} unique .md files (+{newly_saved} new), "
        f"{final_bytes/1048576:.2f} MB (skipped_short={skipped_short}, skipped_dup={skipped_dup})"
    )
    return {
        "directory": str(WIKI_OUT_DIR),
        "existing_before": orig_count,
        "newly_saved": newly_saved,
        "total_files": final_count,
        "total_bytes": final_bytes,
        "total_mb": round(final_bytes / 1048576, 3),
        "by_category_new": dict(sorted(by_category.items())),
        "skipped_short": skipped_short,
        "skipped_dup": skipped_dup,
    }


# =============================================================================
# PART 2: CLEANROOM PROCESS HANDBOOKS + WIKIBOOKS + WIKIVERSITY
# =============================================================================

WIKIBOOKS_PREFIXES = [
    ("Semiconductors", "semiconductors"),
    ("Semiconductor Electronics", "semiconductor_electronics"),
    ("Microtechnology", "microfabrication"),
    ("Nanotechnology", "nanotechnology"),
    ("Microfabrication", "microfabrication"),
    ("VLSI", "vlsi"),
]

WIKIBOOKS_SEARCH_QUERIES = [
    ("Semiconductors", "semiconductors"),
    ("Microfabrication", "microfabrication"),
    ("Nanotechnology", "nanotechnology"),
    ("VLSI", "vlsi"),
    ("Photolithography", "photolithography"),
    ("Cleanroom", "cleanroom_technology"),
    ("MOSFET", "cmos"),
    ("CMOS", "cmos"),
    ("MEMS", "mems"),
    ("Chemical vapor deposition", "thin_film_deposition"),
    ("Plasma etching", "etching"),
    ("Wafer fabrication", "semiconductor_fabrication"),
]

WIKIVERSITY_SEARCH_QUERIES = [
    ("Semiconductor fabrication", "semiconductor_fabrication"),
    ("Microfabrication", "microfabrication"),
    ("Photolithography", "photolithography"),
    ("VLSI design", "vlsi"),
    ("CMOS transistor", "cmos"),
    ("MEMS microelectromechanical", "mems"),
    ("Cleanroom nanofabrication", "cleanroom_technology"),
    ("Thin film deposition", "thin_film_deposition"),
]

WIKIBOOKS_SKIP_TITLE_RE = re.compile(
    r"(?i)(/about|/back cover|/cover|/print version|/authors|/license|"
    r"/contributors|/table of contents|/glossary/stub|/exercises$|"
    r"wikijunior|cookbook:|user:|talk:|template:|category:|wikijournal|"
    r"baryonyx|male preferences|devonshire|stata|aros|linux kernel|cgroup|"
    r"boubaker|cancer treatment|phage display|structural biochemistry|"
    r"neural network|hebbian|sensory systems|space transport|trigonometry|"
    r"cordic|reed solomon|television manufacture|applied robotics|"
    r"quantum automat|marijuana|hebrew|mem fox|futurebasic|mirad lexicon|"
    r"movie making|aquatic toxicology|video games|blitzmax|c programming|"
    r"cryptography|collaborative learning|fractals|operating systems|"
    r"children's authors|guide to unix|direct radiography|3d printing)"
)

WIKIBOOKS_RELEVANT_TITLE_RE = re.compile(
    r"(?i)(semiconductor|microtechnolog|nanotechnolog|nanomaterial|microfabricat|"
    r"cleanroom|lithograph|photolithograph|etching|deposition|wafer|transistor|"
    r"mosfet|cmos|vlsi|mems|microelectromechanical|microfluid|diode|"
    r"integrated circuit|chip design|programmable logic|fpga|microprocessor design|"
    r"silicon|doping|epitax|sputter|vacuum|thin film|plasma|pn junction|"
    r"solid state|crystal|bandgap|optoelectronic|photonic|digital circuit|"
    r"digital electronic|digital design|soc design|verilog|vhdl|l-edit|"
    r"analogue electronic|^electronics|circuit idea|practical electronic|"
    r"electronic properties of materials|surface chemistry|electron beam|"
    r"atomic force|\bafm\b|superconduct|piezoelectric|piezoresist|logic gate|"
    r"logical gate|field effect|bipolar|igbt|jfet|mesfet|finfet|memory|dram|sram|"
    r"flash|packaging|interconnect|wire bond|active circuit elements|"
    r"device fabrication|optimization of devices|transducers)"
)


def html_element_to_markdown(root: Tag) -> str:
    """Convert an HTML content container cleanly into structured Markdown."""
    # Remove unwanted noisy elements
    for bad in root.select(
        "script, style, noscript, iframe, nav, footer, header, aside, form, "
        ".breadcrumb, .breadcrumbs, .nav, .navbar, .menu, .sidebar, .share, "
        ".social, .toc, .advertisement, .cookie, .pagination, .site-footer"
    ):
        bad.decompose()

    blocks: list[str] = []

    def inline_text(el: Tag) -> str:
        return re.sub(r"[ \t]+", " ", el.get_text(" ", strip=True)).strip()

    def walk(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            return
        name = (node.name or "").lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            lvl = int(name[1])
            lvl = max(2, min(6, lvl))  # Reserve H1 for document title
            txt = inline_text(node)
            if txt:
                blocks.append(f"\n{'#' * lvl} {txt}\n")
            return
        if name == "p":
            txt = inline_text(node)
            if txt:
                blocks.append(txt)
            return
        if name in ("ul", "ol"):
            items = []
            for idx, li in enumerate(node.find_all("li", recursive=False), 1):
                txt = inline_text(li)
                if txt:
                    prefix = f"{idx}. " if name == "ol" else "- "
                    items.append(prefix + txt)
            if items:
                blocks.append("\n".join(items))
            return
        if name == "pre":
            txt = node.get_text("\n").strip()
            if txt:
                blocks.append(f"```\n{txt}\n```")
            return
        if name == "blockquote":
            txt = inline_text(node)
            if txt:
                blocks.append("> " + txt)
            return
        if name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [
                    re.sub(r"\s+", " ", td.get_text(" ", strip=True)).replace("|", "\\|")
                    for td in tr.find_all(["th", "td"])
                ]
                if any(cells):
                    rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                norm_rows = [r + [""] * (ncols - len(r)) for r in rows]
                md_table = [
                    "| " + " | ".join(norm_rows[0]) + " |",
                    "| " + " | ".join(["---"] * ncols) + " |",
                ]
                for r in norm_rows[1:]:
                    md_table.append("| " + " | ".join(r) + " |")
                blocks.append("\n".join(md_table))
            return
        if name in ("dl",):
            items = []
            for child in node.children:
                if isinstance(child, Tag):
                    if child.name == "dt":
                        t = inline_text(child)
                        if t:
                            items.append(f"**{t}**")
                    elif child.name == "dd":
                        t = inline_text(child)
                        if t:
                            items.append(f": {t}")
            if items:
                blocks.append("\n".join(items))
            return

        # Recurse into container tags (div, section, article, main, etc.)
        for child in node.children:
            if isinstance(child, Tag):
                walk(child)

    walk(root)
    md = "\n\n".join(b.strip() for b in blocks if b.strip())
    md = re.sub(r"\n{3,}", "\n\n", md).strip()
    return md


def crawl_mediawiki_book_site(
    site_name: str,
    api: str,
    base_url: str,
    prefixes: list[tuple[str, str]],
    search_queries: list[tuple[str, str]],
    seen_titles: set[str],
    seen_hashes: set[str],
    existing_filenames: set[str],
    stats: dict[str, int],
) -> None:
    print(f"\n[Cleanroom] Crawling {site_name} ({api})...")
    candidates: list[tuple[str, str]] = []
    local_seen: set[str] = set()

    # 1. Prefix enumeration
    for pref, cat in prefixes:
        apcontinue = None
        for _ in range(5):
            params: dict[str, Any] = {
                "action": "query",
                "list": "allpages",
                "apprefix": pref,
                "aplimit": 100,
                "apfilterredir": "nonredirects",
                "format": "json",
            }
            if apcontinue:
                params["apcontinue"] = apcontinue
            data = fetch_json(api, params)
            if not data:
                break
            for p in data.get("query", {}).get("allpages", []):
                t = p.get("title", "")
                if t and not WIKIBOOKS_SKIP_TITLE_RE.search(t):
                    nt = normalize_title(t)
                    if nt not in local_seen:
                        local_seen.add(nt)
                        candidates.append((t, cat))
            apcontinue = data.get("continue", {}).get("apcontinue")
            if not apcontinue:
                break

    # 2. Search discovery
    for query, cat in search_queries:
        params = {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srlimit": 20,
            "srnamespace": 0,
            "format": "json",
        }
        data = fetch_json(api, params)
        if not data:
            continue
        for item in data.get("query", {}).get("search", []):
            t = item.get("title", "")
            if t and not WIKIBOOKS_SKIP_TITLE_RE.search(t) and WIKIBOOKS_RELEVANT_TITLE_RE.search(t):
                nt = normalize_title(t)
                if nt not in local_seen:
                    local_seen.add(nt)
                    candidates.append((t, cat))
        time.sleep(0.08)

    print(f"  [{site_name}] Found {len(candidates)} candidate pages, fetching full text...")
    saved_here = 0
    for i in range(0, len(candidates), WIKI_BATCH_SIZE):
        batch = candidates[i : i + WIKI_BATCH_SIZE]
        title_to_cat = {normalize_title(t): cat for t, cat in batch}
        extracted = fetch_mediawiki_extracts_batch(
            api,
            [t for t, _ in batch],
            exlimit=WIKI_EXLIMIT,
            fallback_revisions=True,
        )
        for canon_title, (raw_ext, _) in extracted.items():
            if WIKIBOOKS_SKIP_TITLE_RE.search(canon_title):
                continue
            if raw_ext.startswith("__WIKITEXT_CONVERTED__\n"):
                body = raw_ext[len("__WIKITEXT_CONVERTED__\n") :].strip()
            else:
                body = clean_wiki_extract_to_md_body(raw_ext)
            if len(body) < MIN_CONTENT_CHARS:
                continue
            nt = normalize_title(canon_title)
            bh = content_hash(body)
            cat = title_to_cat.get(nt, batch[0][1])
            url = base_url + urllib.parse.quote(canon_title.replace(" ", "_"))
            md = format_frontmatter(canon_title, cat, site_name, url) + f"# {canon_title}\n\n{body}\n"
            fh = content_hash(md)
            if nt in seen_titles or bh in seen_hashes or fh in seen_hashes:
                continue
            seen_titles.add(nt)
            seen_hashes.add(bh)
            seen_hashes.add(fh)
            dest = choose_unique_path(CLEANROOM_OUT_DIR, canon_title, existing_filenames, prefix=site_name)
            dest.write_text(md, encoding="utf-8")
            saved_here += 1
            stats[site_name] = stats.get(site_name, 0) + 1
        time.sleep(0.08)
    print(f"  [{site_name}] Saved {saved_here} .md files.")


def crawl_halbleiter_handbook(
    seen_titles: set[str],
    seen_hashes: set[str],
    existing_filenames: set[str],
    stats: dict[str, int],
    max_pages: int = 240,
) -> None:
    """Crawl Halbleiter.org 'Semiconductor Technology from A to Z' English technical handbook."""
    root_url = "https://www.halbleiter.org/en/"
    print(f"\n[Cleanroom] Crawling Halbleiter.org Semiconductor Handbook ({root_url})...")
    res = fetch_html(root_url)
    if not res:
        print("  [Halbleiter] Could not fetch index page.")
        return

    _, html = res
    soup = BeautifulSoup(html, "html.parser")
    skip_slugs = (
        "/imprint", "/privacy", "/contact", "/about", "/search",
        "/sitemap", "/cookie", "/legal", "/disclaimer", "/en/#",
    )
    urls: list[str] = []
    seen_urls: set[str] = set()
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].strip()
        if not href:
            continue
        full = urllib.parse.urljoin(root_url, href)
        parsed = urllib.parse.urlparse(full)
        if parsed.netloc != "www.halbleiter.org":
            continue
        if not parsed.path.startswith("/en/") or parsed.path == "/en/":
            continue
        if any(sk in parsed.path.lower() for sk in skip_slugs):
            continue
        if parsed.path.endswith((".pdf", ".jpg", ".png", ".svg", ".zip")):
            continue
        clean_u = f"https://www.halbleiter.org{parsed.path}"
        if clean_u not in seen_urls:
            seen_urls.add(clean_u)
            urls.append(clean_u)

    urls = urls[:max_pages]
    print(f"  [Halbleiter] Discovered {len(urls)} English semiconductor process URLs, fetching...")

    lock = threading.Lock()
    saved_here = 0

    def fetch_one(u: str) -> None:
        nonlocal saved_here
        page = fetch_html(u, timeout=20)
        if not page:
            return
        final_url, page_html = page
        psoup = BeautifulSoup(page_html, "html.parser")
        main = psoup.find("main") or psoup.find("article") or psoup.find(id="content") or psoup.body
        if not main:
            return
        h1 = main.find("h1") or psoup.find("h1")
        title_tag = psoup.find("title")
        title = (
            h1.get_text(" ", strip=True)
            if h1
            else (title_tag.get_text(" ", strip=True).split("|")[0].split("–")[0].strip() if title_tag else "")
        )
        if not title:
            title = urllib.parse.urlparse(final_url).path.strip("/").split("/")[-1].replace("-", " ").title()
        # Infer category from first path segment after /en/
        parts = [p for p in urllib.parse.urlparse(final_url).path.strip("/").split("/") if p]
        cat = parts[1].replace("-", "_") if len(parts) >= 2 else "semiconductor_fabrication"

        # Remove the main h1 so we don't duplicate it
        if h1:
            h1.decompose()
        body = html_element_to_markdown(main)
        if len(body) < MIN_CONTENT_CHARS:
            return

        nt = normalize_title(f"halbleiter {title}")
        bh = content_hash(body)
        md = format_frontmatter(title, cat, "halbleiter_org", final_url) + f"# {title}\n\n{body}\n"
        fh = content_hash(md)

        with lock:
            if nt in seen_titles or bh in seen_hashes or fh in seen_hashes:
                return
            seen_titles.add(nt)
            seen_hashes.add(bh)
            seen_hashes.add(fh)
            dest = choose_unique_path(CLEANROOM_OUT_DIR, title, existing_filenames, prefix="halbleiter")
            dest.write_text(md, encoding="utf-8")
            saved_here += 1
            stats["halbleiter_org"] = stats.get("halbleiter_org", 0) + 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, u) for u in urls]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass

    print(f"  [Halbleiter] Saved {saved_here} .md files.")


def crawl_byu_cleanroom(
    seen_titles: set[str],
    seen_hashes: set[str],
    existing_filenames: set[str],
    stats: dict[str, int],
    max_pages: int = 80,
) -> None:
    """Crawl BYU Integrated Microfabrication Laboratory open cleanroom process manual."""
    seed_urls = [
        "https://cleanroom.byu.edu/processes",
        "https://cleanroom.byu.edu/",
    ]
    print("\n[Cleanroom] Crawling BYU Cleanroom Process Manual (cleanroom.byu.edu)...")
    skip_terms = (
        "login", "auth.", "ticketing", "calendar", "reservation", "schedule",
        "contact", "people", "staff", "directory", "news", "events", "access",
        "billing", "rates", "fees", "tour", "calc", "msds", "search",
    )

    urls: list[str] = []
    seen_urls: set[str] = set()
    for su in seed_urls:
        res = fetch_html(su, timeout=20)
        if not res:
            continue
        _, html = res
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            href = a["href"].split("#")[0].strip()
            if not href:
                continue
            full = urllib.parse.urljoin(su, href)
            parsed = urllib.parse.urlparse(full)
            if parsed.netloc != "cleanroom.byu.edu":
                continue
            if parsed.path in ("", "/"):
                continue
            low = parsed.path.lower()
            if any(st in low for st in skip_terms):
                continue
            if low.endswith((".pdf", ".jpg", ".jpeg", ".png", ".gif", ".zip", ".doc", ".docx", ".xls", ".xlsx")):
                continue
            clean_u = f"https://cleanroom.byu.edu{parsed.path}"
            if clean_u not in seen_urls:
                seen_urls.add(clean_u)
                urls.append(clean_u)

    urls = urls[:max_pages]
    print(f"  [BYU Cleanroom] Discovered {len(urls)} process/safety pages, fetching...")

    lock = threading.Lock()
    saved_here = 0

    def fetch_one(u: str) -> None:
        nonlocal saved_here
        page = fetch_html(u, timeout=20)
        if not page:
            return
        final_url, page_html = page
        if "login" in final_url.lower() or "auth." in final_url.lower():
            return
        psoup = BeautifulSoup(page_html, "html.parser")
        main = (
            psoup.find("main")
            or psoup.find("article")
            or psoup.find(class_=re.compile(r"(RichText|Page-main|ArticlePage-main|content)", re.I))
            or psoup.body
        )
        if not main:
            return
        h1 = psoup.find("h1")
        title_tag = psoup.find("title")
        title = (
            h1.get_text(" ", strip=True)
            if h1 and len(h1.get_text(strip=True)) > 2
            else (title_tag.get_text(" ", strip=True).split("|")[0].strip() if title_tag else "")
        )
        if not title or "page not found" in title.lower() or "404" in title.lower():
            return
        if h1 and h1 in main.descendants:
            h1.decompose()
        body = html_element_to_markdown(main)
        if len(body) < MIN_CONTENT_CHARS:
            return

        nt = normalize_title(f"byu {title}")
        bh = content_hash(body)
        md = format_frontmatter(title, "cleanroom_process", "byu_cleanroom", final_url) + f"# {title}\n\n{body}\n"
        fh = content_hash(md)

        with lock:
            if nt in seen_titles or bh in seen_hashes or fh in seen_hashes:
                return
            seen_titles.add(nt)
            seen_hashes.add(bh)
            seen_hashes.add(fh)
            dest = choose_unique_path(CLEANROOM_OUT_DIR, title, existing_filenames, prefix="byu_cleanroom")
            dest.write_text(md, encoding="utf-8")
            saved_here += 1
            stats["byu_cleanroom"] = stats.get("byu_cleanroom", 0) + 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(fetch_one, u) for u in urls]
        for fut in concurrent.futures.as_completed(futs):
            try:
                fut.result()
            except Exception:
                pass

    print(f"  [BYU Cleanroom] Saved {saved_here} .md files.")


def crawl_lithoguru(
    seen_titles: set[str],
    seen_hashes: set[str],
    existing_filenames: set[str],
    stats: dict[str, int],
) -> None:
    """Crawl Chris Mack's public LithoGuru Photolithography Basics pages."""
    seed = "https://www.lithoguru.com/scientist/lithobasics.html"
    print(f"\n[Cleanroom] Crawling LithoGuru Photolithography Basics ({seed})...")
    res = fetch_html(seed, timeout=20)
    if not res:
        print("  [LithoGuru] Could not fetch seed page.")
        return

    _, html = res
    soup = BeautifulSoup(html, "html.parser")
    urls = [seed]
    seen_urls = {seed}
    for a in soup.find_all("a", href=True):
        href = a["href"].split("#")[0].strip()
        if not href:
            continue
        full = urllib.parse.urljoin(seed, href)
        parsed = urllib.parse.urlparse(full)
        if parsed.netloc not in ("www.lithoguru.com", "lithoguru.com"):
            continue
        if not parsed.path.endswith((".html", ".htm")):
            continue
        if "/scientist/" not in parsed.path:
            continue
        if full not in seen_urls:
            seen_urls.add(full)
            urls.append(full)

    saved_here = 0
    for u in urls[:35]:
        page = fetch_html(u, timeout=15)
        if not page:
            continue
        final_url, page_html = page
        psoup = BeautifulSoup(page_html, "html.parser")
        main = psoup.find("main") or psoup.find("article") or psoup.body
        if not main:
            continue
        h1 = psoup.find("h1") or psoup.find("h2")
        title_tag = psoup.find("title")
        title = (
            h1.get_text(" ", strip=True)
            if h1 and len(h1.get_text(strip=True)) > 3
            else (title_tag.get_text(" ", strip=True) if title_tag else "")
        )
        if not title:
            title = Path(urllib.parse.urlparse(final_url).path).stem
        body = html_element_to_markdown(main)
        if len(body) < MIN_CONTENT_CHARS:
            continue
        nt = normalize_title(f"lithoguru {title}")
        bh = content_hash(body)
        md = format_frontmatter(title, "photolithography", "lithoguru", final_url) + f"# {title}\n\n{body}\n"
        fh = content_hash(md)
        if nt in seen_titles or bh in seen_hashes or fh in seen_hashes:
            continue
        seen_titles.add(nt)
        seen_hashes.add(bh)
        seen_hashes.add(fh)
        dest = choose_unique_path(CLEANROOM_OUT_DIR, title, existing_filenames, prefix="lithoguru")
        dest.write_text(md, encoding="utf-8")
        saved_here += 1
        stats["lithoguru"] = stats.get("lithoguru", 0) + 1

    print(f"  [LithoGuru] Saved {saved_here} .md files.")


def build_cleanroom_process_corpus(wiki_hashes: set[str]) -> dict[str, Any]:
    CLEANROOM_OUT_DIR.mkdir(parents=True, exist_ok=True)
    seen_titles, seen_hashes, existing_filenames, orig_count, orig_bytes = load_existing_index(CLEANROOM_OUT_DIR)
    seen_hashes.update(wiki_hashes)

    stats: dict[str, int] = {}

    # 1. Wikibooks
    crawl_mediawiki_book_site(
        site_name="wikibooks_en",
        api="https://en.wikibooks.org/w/api.php",
        base_url="https://en.wikibooks.org/wiki/",
        prefixes=WIKIBOOKS_PREFIXES,
        search_queries=WIKIBOOKS_SEARCH_QUERIES,
        seen_titles=seen_titles,
        seen_hashes=seen_hashes,
        existing_filenames=existing_filenames,
        stats=stats,
    )

    # 2. Wikiversity
    crawl_mediawiki_book_site(
        site_name="wikiversity_en",
        api="https://en.wikiversity.org/w/api.php",
        base_url="https://en.wikiversity.org/wiki/",
        prefixes=[],
        search_queries=WIKIVERSITY_SEARCH_QUERIES,
        seen_titles=seen_titles,
        seen_hashes=seen_hashes,
        existing_filenames=existing_filenames,
        stats=stats,
    )

    # 3. Halbleiter.org English Semiconductor Technology Handbook
    crawl_halbleiter_handbook(
        seen_titles=seen_titles,
        seen_hashes=seen_hashes,
        existing_filenames=existing_filenames,
        stats=stats,
    )

    # 4. BYU Cleanroom Process Manual
    crawl_byu_cleanroom(
        seen_titles=seen_titles,
        seen_hashes=seen_hashes,
        existing_filenames=existing_filenames,
        stats=stats,
    )

    # 5. LithoGuru Basics
    crawl_lithoguru(
        seen_titles=seen_titles,
        seen_hashes=seen_hashes,
        existing_filenames=existing_filenames,
        stats=stats,
    )

    final_files = list(CLEANROOM_OUT_DIR.glob("*.md"))
    final_count = len(final_files)
    final_bytes = sum(p.stat().st_size for p in final_files)

    print(
        f"\n[Cleanroom DONE] Total: {final_count} unique .md files "
        f"(+{final_count - orig_count} new), {final_bytes/1048576:.2f} MB"
    )
    return {
        "directory": str(CLEANROOM_OUT_DIR),
        "existing_before": orig_count,
        "newly_saved": final_count - orig_count,
        "total_files": final_count,
        "total_bytes": final_bytes,
        "total_mb": round(final_bytes / 1048576, 3),
        "by_source_new": stats,
    }


def main() -> None:
    t0 = time.time()
    BASE_DIR.mkdir(parents=True, exist_ok=True)

    wiki_report = build_wikipedia_encyclopedia()
    _, wiki_hashes, _, _, _ = load_existing_index(WIKI_OUT_DIR)
    cleanroom_report = build_cleanroom_process_corpus(wiki_hashes)

    total_files = wiki_report["total_files"] + cleanroom_report["total_files"]
    total_bytes = wiki_report["total_bytes"] + cleanroom_report["total_bytes"]
    elapsed = round(time.time() - t0, 1)

    report = {
        "agent": "AgentH",
        "elapsed_seconds": elapsed,
        "wikipedia_semiconductor_md": wiki_report,
        "cleanroom_process_md": cleanroom_report,
        "combined": {
            "total_files": total_files,
            "total_bytes": total_bytes,
            "total_mb": round(total_bytes / 1048576, 3),
        },
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== AGENT H COMPLETE ({elapsed}s) ===")
    print(f"  wikipedia_semiconductor_md : {wiki_report['total_files']} files, {wiki_report['total_mb']:.2f} MB")
    print(f"  cleanroom_process_md       : {cleanroom_report['total_files']} files, {cleanroom_report['total_mb']:.2f} MB")
    print(f"  COMBINED TOTAL             : {total_files} files, {report['combined']['total_mb']:.2f} MB")
    print(f"  Report saved to            : {REPORT_PATH}")


if __name__ == "__main__":
    main()
