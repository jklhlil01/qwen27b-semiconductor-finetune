import os
import hashlib
import json
import re
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path

import pandas as pd
import requests

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
MD_OUT = BASE_DIR / "05_fab_wikis_markdown"
TXT_OUT = BASE_DIR / "04_semiconductor_text_corpus"
HEADERS = {"User-Agent": "SemiconductorFabRAGCorpus/1.0 (mailto:research@example.org)"}

WIKI_CATEGORIES = [
    "Category:Semiconductor_device_fabrication",
    "Category:Photolithography",
    "Category:Etching_(microfabrication)",
    "Category:Thin-film_deposition",
    "Category:Vacuum_technology",
    "Category:Cleanroom_technology",
    "Category:Semiconductor_analysis",
    "Category:Integrated_circuit_packaging",
    "Category:Semiconductor_manufacturing_equipment",
    "Category:Semiconductor_materials",
    "Category:CMOS",
    "Category:Transistors",
    "Category:Microelectromechanical_systems",
    "Category:Electronic_design_automation",
    "Category:Semiconductor_devices",
    "Category:Silicon",
]

# Strict semiconductor wafer fabrication regex for filtering US patents
SEMI_PATENT_RE = re.compile(
    r"\b(wafer|photolithograph|lithography|plasma\s+etch|reactive\s+ion\s+etch|chemical\s+mechanical\s+planar|"
    r"chemical\s+vapor\s+deposition|atomic\s+layer\s+deposition|physical\s+vapor\s+deposition|pecvd|lpcvd|mocvd|"
    r"semiconductor\s+substrate|semiconductor\s+device|shallow\s+trench\s+isolation|gate\s+dielectric|finfet|"
    r"copper\s+interconnect|damascene|photoresist|reticle|photomask|ion\s+implantation|epitaxial\s+layer|"
    r"wafer\s+fab|cleanroom|electrostatic\s+chuck|showerhead\s+electrode|mass\s+flow\s+controller|"
    r"integrated\s+circuit\s+fabrication|mosfet|cmos\s+transistor|sputter\s+target|wafer\s+inspection)\b",
    re.I,
)


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", "ignore")).hexdigest()


def safe_filename(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", title).strip("_")
    return (s[:85] or "page") + ".md"


def wikitext_to_md(title: str, body: str, source: str, url: str) -> str:
    text = body
    for level in (5, 4, 3, 2, 1):
        eq = "=" * level
        hashes = "#" * level
        text = re.sub(rf"(?m)^{eq}\s*(.+?)\s*{eq}\s*$", rf"{hashes} \1", text)
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = text.replace("'''", "**").replace("''", "*")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    fm = (
        f"---\n"
        f"title: \"{title.replace(chr(34), '')}\"\n"
        f"source: \"{source}\"\n"
        f"url: \"{url}\"\n"
        f"format: \"markdown\"\n"
        f"---\n\n"
        f"# {title}\n\n"
    )
    return fm + text.strip() + "\n"


def fetch_wikipedia_semiconductor_md():
    print("=== [1/3] Fetching Wikipedia Semiconductor Manufacturing Articles -> Markdown ===")
    api = "https://en.wikipedia.org/w/api.php"
    out_dir = MD_OUT / "wikipedia_semiconductor_md"
    out_dir.mkdir(parents=True, exist_ok=True)

    titles = []
    seen_titles = set()
    subcats = []
    scanned_cats = set()

    for cat in WIKI_CATEGORIES:
        if cat in scanned_cats:
            continue
        scanned_cats.add(cat)
        try:
            r = requests.get(api, params={
                "action": "query", "list": "categorymembers", "cmtitle": cat,
                "cmlimit": 250, "cmtype": "page|subcat", "format": "json"
            }, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue
            for m in r.json().get("query", {}).get("categorymembers", []):
                t = m.get("title", "")
                if m.get("ns") == 14 and len(subcats) < 55 and t not in scanned_cats:
                    subcats.append(t)
                elif m.get("ns") == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
        except Exception:
            pass
        time.sleep(0.1)

    for cat in subcats:
        try:
            r = requests.get(api, params={
                "action": "query", "list": "categorymembers", "cmtitle": cat,
                "cmlimit": 120, "cmtype": "page", "format": "json"
            }, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue
            for m in r.json().get("query", {}).get("categorymembers", []):
                t = m.get("title", "")
                if m.get("ns") == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
        except Exception:
            pass
        time.sleep(0.08)

    titles = titles[:1200]
    print(f"  Collected {len(titles)} unique Wikipedia semiconductor titles...")
    seen_hashes = set()
    saved = 0
    total_bytes = 0
    # Batch size 20 + exlimit=20 (critical!)
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        try:
            r = requests.get(api, params={
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "wiki",
                "exlimit": 20,
                "titles": "|".join(batch),
                "format": "json",
            }, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            for _, pdata in r.json().get("query", {}).get("pages", {}).items():
                title = pdata.get("title", "")
                ext = pdata.get("extract", "")
                if not ext or len(ext.strip()) < 500:
                    continue
                url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                md = wikitext_to_md(title, ext, "wikipedia_semiconductor", url)
                h = norm_hash(md)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dest = out_dir / safe_filename(title)
                dest.write_text(md, encoding="utf-8")
                saved += 1
                total_bytes += dest.stat().st_size
        except Exception as e:
            print(f"  [WARN] wiki batch {i}: {e}")
        time.sleep(0.12)
    print(f"  [OK] Wikipedia semiconductor .md: {saved} files ({total_bytes/1048576:.2f} MB)")


def fetch_more_ucsb_wiki():
    print("\n=== [2/3] Expanding UCSB Nanofab Wiki Cleanroom SOPs -> Markdown ===")
    api = "https://wiki.nanofab.ucsb.edu/api.php"
    out_dir = MD_OUT / "ucsb_nanofab_wiki"
    out_dir.mkdir(parents=True, exist_ok=True)
    existing_names = {p.name for p in out_dir.glob("*.md")}

    titles = []
    apcontinue = None
    try:
        while len(titles) < 1200:
            params = {
                "action": "query", "list": "allpages", "apnamespace": 0,
                "apfilterredir": "nonredirects", "aplimit": 100, "format": "json"
            }
            if apcontinue:
                params["apcontinue"] = apcontinue
            r = requests.get(api, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                break
            data = r.json()
            for p in data.get("query", {}).get("allpages", []):
                if safe_filename(p["title"]) not in existing_names:
                    titles.append(p["title"])
            apcontinue = data.get("continue", {}).get("apcontinue")
            if not apcontinue:
                break
    except Exception as e:
        print(f"  [WARN] UCSB list: {e}")

    print(f"  New UCSB pages to fetch: {len(titles)}")
    saved = 0
    total_bytes = 0
    for i in range(0, len(titles), 15):
        batch = titles[i:i + 15]
        try:
            r = requests.get(api, params={
                "action": "query", "prop": "revisions", "rvprop": "content",
                "rvslots": "main", "titles": "|".join(batch), "format": "json"
            }, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            for _, pdata in r.json().get("query", {}).get("pages", {}).items():
                title = pdata.get("title", "")
                revs = pdata.get("revisions", [])
                if not revs:
                    continue
                content = revs[0].get("slots", {}).get("main", {}).get("*") or revs[0].get("*", "")
                if not content or len(content.strip()) < 250:
                    continue
                url = "https://wiki.nanofab.ucsb.edu/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                md = wikitext_to_md(title, content, "ucsb_nanofab_wiki", url)
                dest = out_dir / safe_filename(title)
                dest.write_text(md, encoding="utf-8")
                saved += 1
                total_bytes += dest.stat().st_size
        except Exception:
            pass
        time.sleep(0.25)
    print(f"  [OK] UCSB Nanofab additional .md: +{saved} files (+{total_bytes/1048576:.2f} MB)")


def curl_download(url: str, dest: Path, timeout: int = 180) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "curl.exe", "-sS", "-L", "--max-redirs", "10",
        "--connect-timeout", "15", "--max-time", str(timeout),
        "-A", "SemiconductorFabRAGCorpus/1.0",
        "-w", "\n%{http_code}",
        "-o", str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 20)
        if proc.returncode != 0:
            dest.unlink(missing_ok=True)
            return False
        code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
        if not code.startswith("2") or not dest.exists() or dest.stat().st_size < 1024:
            dest.unlink(missing_ok=True)
            return False
        return True
    except Exception:
        dest.unlink(missing_ok=True)
        return False


def fetch_semiconductor_patents_txt():
    """Stream/download shards from HuggingFace patent datasets, filter strictly for semiconductor wafer fabrication, export clean deduplicated .txt shards (~350MB)."""
    print("\n=== [3/3] Building Deduplicated Semiconductor Wafer Fab Patents Corpus (.txt) ===")
    out_dir = TXT_OUT / "uspto_semiconductor_patents_txt"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = BASE_DIR / "_tmp_patents"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    target_bytes = 360 * 1024 * 1024  # ~360 MB clean semiconductor manufacturing patent .txt
    written_bytes = sum(p.stat().st_size for p in out_dir.glob("*.txt"))
    if written_bytes >= target_bytes:
        print(f"  Already have {written_bytes/1048576:.1f} MB of semiconductor patents.")
        return

    # Inspect HuggingFace repo tree for allenai/us-patents or fallback HUPD/big_patent
    candidate_repos = [
        "allenai/us-patents",
        "HUPD/hupd",
        "NortheasternUniversity/big_patent",
    ]
    chosen_repo = None
    parquet_paths = []
    for repo in candidate_repos:
        try:
            r = requests.get(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true", headers=HEADERS, timeout=25)
            if r.status_code != 200:
                print(f"  {repo}: HTTP {r.status_code}")
                continue
            entries = r.json()
            files = [
                e for e in entries
                if e.get("type") == "file"
                and e.get("path", "").lower().endswith((".parquet", ".jsonl.gz", ".jsonl", ".json.gz"))
                and 1024 * 1024 < (e.get("size") or 0) < 350 * 1024 * 1024
            ]
            # Sort newest/largest-relevant first or standard order
            files.sort(key=lambda x: x["path"], reverse=True)
            if files:
                chosen_repo = repo
                parquet_paths = [f["path"] for f in files[:20]]
                print(f"  Using HF repo: {repo} ({len(files)} shards available; scanning up to {len(parquet_paths)})")
                break
        except Exception as e:
            print(f"  {repo} err: {e}")

    if not chosen_repo:
        print("  [WARN] No open patent parquet repo found on HF.")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return

    seen_hashes = set()
    shard_idx = len(list(out_dir.glob("*.txt"))) + 1
    buf = []
    buf_bytes = 0
    shard_cap = 8 * 1024 * 1024  # ~8 MB per clean .txt file
    kept_patents = 0

    for rel_path in parquet_paths:
        if written_bytes >= target_bytes:
            break
        local_f = tmp_dir / Path(rel_path).name
        url = f"https://huggingface.co/datasets/{chosen_repo}/resolve/main/{urllib.parse.quote(rel_path)}"
        print(f"  Downloading shard {rel_path}...")
        if not curl_download(url, local_f, timeout=240):
            print(f"    [FAIL] {rel_path}")
            continue
        try:
            if local_f.suffix.lower() == ".parquet":
                df = pd.read_parquet(local_f)
                # Find main text column(s)
                cols = list(df.columns)
                print(f"    Loaded {len(df)} rows, cols={cols[:8]}")
                text_cols = [c for c in cols if any(k in c.lower() for k in ("text", "description", "abstract", "claim", "title", "body"))]
                cpc_cols = [c for c in cols if any(k in c.lower() for k in ("cpc", "ipc", "class", "code", "section"))]
                id_cols = [c for c in cols if any(k in c.lower() for k in ("id", "patent", "pub", "number"))]

                for row in df.to_dict(orient="records"):
                    if written_bytes >= target_bytes:
                        break
                    # Check CPC/IPC H01L / G03F / C23C if column exists
                    is_semi_cpc = False
                    cpc_str = ""
                    for cc in cpc_cols:
                        val = str(row.get(cc, "") or "")
                        if val:
                            cpc_str += val + " "
                        if any(code in val.upper() for code in ("H01L", "G03F", "C23C", "H10")):
                            is_semi_cpc = True

                    # Assemble text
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

                    # Require strong semiconductor fabrication match (at least 2 distinct keyword hits or H01L/G03F/C23C CPC + 1 hit)
                    hits = set(m.group(0).lower() for m in SEMI_PATENT_RE.finditer(full_txt[:8000]))
                    if not ((is_semi_cpc and len(hits) >= 1) or len(hits) >= 3):
                        continue

                    h = norm_hash(full_txt[:4000])
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    pid = ""
                    for ic in id_cols:
                        v = row.get(ic)
                        if v:
                            pid = str(v)
                            break
                    header = f"\n{'='*76}\nPATENT_ID: {pid or 'USPTO'} | CPC: {cpc_str.strip()[:60]} | KEYWORDS: {', '.join(sorted(hits)[:8])}\n{'='*76}\n"
                    block = header + full_txt[:35000] + "\n"
                    b = len(block.encode("utf-8", "ignore"))
                    if buf and buf_bytes + b > shard_cap:
                        dest = out_dir / f"uspto_semiconductor_patents_{shard_idx:03d}.txt"
                        dest.write_text("".join(buf), encoding="utf-8")
                        written_bytes += dest.stat().st_size
                        shard_idx += 1
                        buf = []
                        buf_bytes = 0
                    buf.append(block)
                    buf_bytes += b
                    kept_patents += 1
                print(f"    Kept cumulative {kept_patents} semiconductor patents ({written_bytes/1048576:.1f} MB written)")
        except Exception as e:
            print(f"    [WARN] parse {rel_path}: {e}")
        finally:
            local_f.unlink(missing_ok=True)

    if buf:
        dest = out_dir / f"uspto_semiconductor_patents_{shard_idx:03d}.txt"
        dest.write_text("".join(buf), encoding="utf-8")
        written_bytes += dest.stat().st_size

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"  [OK] Semiconductor Patents .txt: {kept_patents} unique patents, {written_bytes/1048576:.2f} MB")


def main():
    fetch_wikipedia_semiconductor_md()
    fetch_more_ucsb_wiki()
    fetch_semiconductor_patents_txt()


if __name__ == "__main__":
    main()
