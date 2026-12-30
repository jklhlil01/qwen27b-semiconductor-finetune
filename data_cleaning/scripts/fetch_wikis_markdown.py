import hashlib
import json
import re
import time
import urllib.parse
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE_DIR = Path(r"./data\05_fab_wikis_markdown")
HEADERS = {"User-Agent": "SemiconductorFabRAGBuilder/1.0 (educational research corpus)"}

# Public University Nanofab MediaWiki instances (no login required!)
NANOFAB_WIKIS = [
    {
        "name": "umich_lnf_wiki",
        "api": "https://lnf-wiki.eecs.umich.edu/w/api.php",
        "base_url": "https://lnf-wiki.eecs.umich.edu/wiki/",
        "max_pages": 350,
    },
    {
        "name": "berkeley_nanolab_wiki",
        "api": "https://nanolab.berkeley.edu/wiki/api.php",
        "base_url": "https://nanolab.berkeley.edu/wiki/index.php/",
        "max_pages": 350,
    },
    {
        "name": "ucsb_nanofab_wiki",
        "api": "https://wiki.nanofab.ucsb.edu/api.php",
        "base_url": "https://wiki.nanofab.ucsb.edu/wiki/",
        "max_pages": 350,
    },
]

# English Wikipedia semiconductor manufacturing categories (clean structured Markdown articles)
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
]


def safe_filename(title: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", title).strip("_")
    return (s[:85] or "page") + ".md"


def wikitext_to_clean_md(title: str, wikitext: str, source: str, url: str) -> str:
    text = wikitext
    # Convert MediaWiki headings == Heading == -> ## Heading
    for level in (5, 4, 3, 2, 1):
        eq = "=" * level
        hashes = "#" * level
        text = re.sub(rf"(?m)^{eq}\s*(.+?)\s*{eq}\s*$", rf"{hashes} \1", text)
    # Convert [[Link|Label]] -> Label and [[Link]] -> Link
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    # Bold/italic
    text = text.replace("'''", "**").replace("''", "*")
    # Strip HTML comments
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    frontmatter = (
        f"---\n"
        f"title: \"{title.replace(chr(34), '')}\"\n"
        f"source: \"{source}\"\n"
        f"url: \"{url}\"\n"
        f"format: \"markdown\"\n"
        f"---\n\n"
        f"# {title}\n\n"
    )
    return frontmatter + text.strip() + "\n"


def crawl_mediawiki_nanofab(cfg: dict, seen_hashes: set) -> dict:
    name = cfg["name"]
    api = cfg["api"]
    out_dir = BASE_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== Crawling {name} ({api}) ===")

    # 1. List pages via allpages
    titles = []
    apcontinue = None
    try:
        while len(titles) < cfg["max_pages"]:
            params = {
                "action": "query",
                "list": "allpages",
                "apnamespace": 0,
                "apfilterredir": "nonredirects",
                "aplimit": 50,
                "format": "json",
            }
            if apcontinue:
                params["apcontinue"] = apcontinue
            r = requests.get(api, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                print(f"  [WARN] {name} HTTP {r.status_code}")
                break
            data = r.json()
            pages = data.get("query", {}).get("allpages", [])
            for p in pages:
                titles.append(p["title"])
                if len(titles) >= cfg["max_pages"]:
                    break
            apcontinue = data.get("continue", {}).get("apcontinue")
            if not apcontinue:
                break
    except Exception as e:
        print(f"  [ERR] {name} list failed: {e}")
        return {"name": name, "saved": 0, "bytes": 0}

    print(f"  Found {len(titles)} pages on {name}, fetching revisions in batches of 20...")
    saved = 0
    total_bytes = 0
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        try:
            params = {
                "action": "query",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "titles": "|".join(batch),
                "format": "json",
            }
            r = requests.get(api, params=params, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            pages_dict = r.json().get("query", {}).get("pages", {})
            for _, pdata in pages_dict.items():
                title = pdata.get("title", "")
                revs = pdata.get("revisions", [])
                if not revs:
                    continue
                rev0 = revs[0]
                content = rev0.get("slots", {}).get("main", {}).get("*") or rev0.get("*", "")
                if not content or len(content.strip()) < 250:
                    continue
                url = cfg["base_url"] + urllib.parse.quote(title.replace(" ", "_"))
                md = wikitext_to_clean_md(title, content, name, url)
                h = hashlib.sha256(md.encode("utf-8", "ignore")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dest = out_dir / safe_filename(title)
                dest.write_text(md, encoding="utf-8")
                saved += 1
                total_bytes += dest.stat().st_size
        except Exception as e:
            print(f"  [WARN] batch {i}: {e}")
        time.sleep(0.25)

    print(f"  [OK] {name}: saved {saved} .md files ({total_bytes/1048576:.2f} MB)")
    return {"name": name, "saved": saved, "bytes": total_bytes}


def crawl_wikipedia_semiconductor(seen_hashes: set) -> dict:
    api = "https://en.wikipedia.org/w/api.php"
    out_dir = BASE_DIR / "wikipedia_semiconductor_md"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== Crawling Wikipedia Semiconductor Manufacturing Articles -> Markdown ===")

    titles = []
    seen_titles = set()
    # Collect articles from target categories + 1 level of subcategories
    cats_to_scan = list(WIKI_CATEGORIES)
    scanned_cats = set()
    subcats = []

    for cat in cats_to_scan:
        if cat in scanned_cats:
            continue
        scanned_cats.add(cat)
        try:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": 200,
                "cmtype": "page|subcat",
                "format": "json",
            }
            r = requests.get(api, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue
            for m in r.json().get("query", {}).get("categorymembers", []):
                t = m.get("title", "")
                if m.get("ns") == 14 and len(subcats) < 40 and t not in scanned_cats:
                    subcats.append(t)
                elif m.get("ns") == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
        except Exception:
            pass
        time.sleep(0.15)

    for cat in subcats:
        try:
            params = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": 100,
                "cmtype": "page",
                "format": "json",
            }
            r = requests.get(api, params=params, headers=HEADERS, timeout=20)
            if r.status_code != 200:
                continue
            for m in r.json().get("query", {}).get("categorymembers", []):
                t = m.get("title", "")
                if m.get("ns") == 0 and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
        except Exception:
            pass
        time.sleep(0.1)

    titles = titles[:1200]
    print(f"  Collected {len(titles)} unique Wikipedia semiconductor titles, fetching extracts...")
    saved = 0
    total_bytes = 0
    for i in range(0, len(titles), 20):
        batch = titles[i:i + 20]
        try:
            params = {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "wiki",
                "titles": "|".join(batch),
                "format": "json",
            }
            r = requests.get(api, params=params, headers=HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            for _, pdata in r.json().get("query", {}).get("pages", {}).items():
                title = pdata.get("title", "")
                ext = pdata.get("extract", "")
                if not ext or len(ext.strip()) < 600:
                    continue
                url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                md = wikitext_to_clean_md(title, ext, "wikipedia_semiconductor", url)
                h = hashlib.sha256(md.encode("utf-8", "ignore")).hexdigest()
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dest = out_dir / safe_filename(title)
                dest.write_text(md, encoding="utf-8")
                saved += 1
                total_bytes += dest.stat().st_size
        except Exception:
            pass
        time.sleep(0.15)

    print(f"  [OK] wikipedia_semiconductor_md: saved {saved} .md files ({total_bytes/1048576:.2f} MB)")
    return {"name": "wikipedia_semiconductor_md", "saved": saved, "bytes": total_bytes}


def main():
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    seen_hashes = set()
    summary = []
    for cfg in NANOFAB_WIKIS:
        summary.append(crawl_mediawiki_nanofab(cfg, seen_hashes))
    summary.append(crawl_wikipedia_semiconductor(seen_hashes))
    (BASE_DIR / "_wikis_report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tot_files = sum(s["saved"] for s in summary)
    tot_mb = sum(s["bytes"] for s in summary) / 1048576
    print(f"\n=== DONE MARKDOWN WIKIS: {tot_files} unique .md files, {tot_mb:.2f} MB ===")


if __name__ == "__main__":
    main()
