import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
import urllib3.util.connection as urllib3_cn

# Force IPv4 to avoid Windows IPv6 connect timeouts on Wikimedia/HF
urllib3_cn.allowed_gai_family = lambda: socket.AF_INET

# ==============================================================================
# Configuration (strictly scoped to 06_chinese_fab_knowledge)
# ==============================================================================
BASE_DIR = Path(r"./data\06_chinese_fab_knowledge")
WIKI_MD_DIR = BASE_DIR / "zh_wikipedia_semi_md"
PDF_DIR = BASE_DIR / "zh_fab_pdfs"
HF_TXT_DIR = BASE_DIR / "zh_hf_datasets_txt"
TMP_DIR = BASE_DIR / "_tmp_hf"
REPORT_PATH = BASE_DIR / "_agentC_report.json"

WIKI_HEADERS = {
    "User-Agent": "LingangFabKnowledgeBuilder/1.0 (https://github.com/lingang-semi-rag; fab-rag@example.edu)",
    "Accept-Encoding": "gzip",
}
HF_HEADERS = {
    "User-Agent": "LingangFabKnowledgeBuilder/1.0",
}
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
    "Accept": "application/pdf,application/octet-stream,*/*;q=0.8",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}

# Core 11 requested Chinese Wikipedia categories + adjacent wafer-fab categories
ZH_WIKI_SEED_CATEGORIES = [
    "Category:半导体制造",
    "Category:光刻",
    "Category:半导体",
    "Category:集成电路",
    "Category:集成电路制造",
    "Category:真空技术",
    "Category:薄膜沉积",
    "Category:微电子学",
    "Category:半导体材料",
    "Category:晶圆代工",
    "Category:半导体设备",
    "Category:半导体器件",
    "Category:晶体管",
    "Category:电子设计自动化",
    "Category:半导体物理",
    "Category:微机电系统",
    "Category:集成电路封装",
    "Category:半导体公司",
    "Category:洁净室",
]

# Supplementary zh.wikipedia search queries to guarantee 400-580 rich wafer-fab articles
ZH_WIKI_SEARCH_QUERIES = [
    "半导体制造 光刻 刻蚀",
    "晶圆代工 28nm CMOS",
    "化学机械抛光 CMP 晶圆",
    "薄膜沉积 CVD PVD ALD",
    "离子注入 热氧化 扩散 硅片",
    "半导体设备 光刻机 刻蚀机",
    "统计过程控制 SPC 良率 洁净室",
    "铜互连 大马士革 浅沟槽隔离",
]

# Curated direct-download Chinese semiconductor manufacturing PDFs (discovered via search_web)
CHINESE_FAB_PDFS = [
    # --- University Courseware & Academic Process Guides ---
    (
        "01_HIT_微电子制造科学原理与工程技术讲义.pdf",
        "https://homepage.hit.edu.cn/ueditor/jsp/upload/file/20210816/1629096728030003658.pdf",
        "university_courseware",
    ),
    (
        "02_中科院半导体所_图解半导体制造工艺教程.pdf",
        "https://bdt.semi.ac.cn/library/upload/files/2023/3/3a4d6a52ef6993e9.pdf",
        "research_institute_courseware",
    ),
    (
        "03_中科大_半导体器件原理与工艺导论.pdf",
        "http://staff.ustc.edu.cn/~xujung/Devices/Introduction.pdf",
        "university_courseware",
    ),
    (
        "04_同济大学_集成电路制造与版图设计讲义.pdf",
        "https://est.tongji.edu.cn/_upload/article/files/df/24/19dc8d1b4529a2eafdd62fa3c471/10ba27b4-8292-4403-a007-b7fefe64108a.pdf",
        "university_courseware",
    ),
    (
        "05_长江大学_CMOS集成电路制造工艺课件.pdf",
        "https://sfzx.yangtzeu.edu.cn/__local/E/EA/10/23C66E769BC2B254B8558BA4E0C_B657E825_4286AC.pdf?e=.pdf",
        "university_courseware",
    ),
    (
        "06_华北电力大学_光刻与半导体制造工艺资料.pdf",
        "https://shlx.ncepu.edu.cn/docs/2025-04/cdd1af2580da431f8ae588925637d975.pdf",
        "university_courseware",
    ),
    (
        "07_北京工业大学_光刻工艺与微纳加工论文.pdf",
        "https://journal.bjut.edu.cn/bjgydxxb/cn/article/pdf/preview/10.11936/bjutxb2023110001.pdf",
        "academic_paper",
    ),
    (
        "08_东北大学学报_等离子体刻蚀技术研究.pdf",
        "https://xuebao.neu.edu.cn/natural/CN/article/downloadArticleFile.do?attachType=PDF&id=12548",
        "academic_paper",
    ),
    (
        "09_中国激光杂志社_半导体光刻与图形转移综述.pdf",
        "https://www.researching.cn/ArticlePdf/m00002/2022/59/9/0922031.pdf",
        "academic_paper",
    ),
    (
        "10_中科院物理所_半导体光刻与刻蚀前沿技术.pdf",
        "https://wuli.iphy.ac.cn/en/article/pdf/preview/29722.pdf",
        "academic_paper",
    ),
    (
        "11_中科院物理所_半导体高能离子注入工艺.pdf",
        "http://www.wuli.ac.cn/cn/article/pdf/preview/28658.pdf",
        "academic_paper",
    ),
    (
        "12_集成电路制造与封装工艺项目教程.pdf",
        "https://www.cdp.edu.cn/__local/3/E9/25/F261EEBC536513C194760CA07C3_460C0F07_683B27.pdf",
        "university_courseware",
    ),
    # --- Domestic Equipment Vendors & Foundry Reports (28nm-55nm) ---
    (
        "13_中微公司_688012_半导体刻蚀与薄膜设备报告.pdf",
        "https://star.sse.com.cn/disclosure/listedinfo/announcement/c/new/2025-08-29/688012_20250829_BW75.pdf",
        "domestic_equipment_report",
    ),
    (
        "14_拓荆科技_688072_薄膜沉积PECVD_ALD设备报告.pdf",
        "https://pdf.dfcfw.com/pdf/H2_AN202512041793921100_1.pdf",
        "domestic_equipment_report",
    ),
    (
        "15_华海清科_688120_CMP化学机械抛光设备报告.pdf",
        "http://static.cninfo.com.cn/finalpage/2026-04-23/1225156951.PDF",
        "domestic_equipment_report",
    ),
    (
        "16_华虹公司_688347_特色工艺晶圆代工报告.pdf",
        "http://static.cninfo.com.cn/finalpage/2025-08-29/1224609533.PDF",
        "foundry_report",
    ),
    (
        "17_中芯国际_28nm与成熟先进制程晶圆代工报告.pdf",
        "https://www.hkexnews.hk/listedco/listconews/sehk/2020/0630/2020063000532_c.pdf",
        "foundry_report",
    ),
    # --- Process & Equipment Deep Technical Reports ---
    (
        "18_半导体设备深度研究_CMP化学机械平坦化工艺与设备.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202308011592975598_1.pdf",
        "industry_report",
    ),
    (
        "19_半导体设备深度研究_CMP抛光液与平坦化工艺.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202311231612207966_1.pdf",
        "industry_report",
    ),
    (
        "20_半导体前道核心设备深度报告_北方华创中微拓荆.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202502071642872454_1.pdf",
        "industry_report",
    ),
    (
        "21_半导体前道设备专题_刻蚀与薄膜沉积国产化.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202405271634718440_1.pdf",
        "industry_report",
    ),
    (
        "22_半导体干法刻蚀设备深度技术与格局报告.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202407021637461630_1.pdf",
        "industry_report",
    ),
    (
        "23_半导体湿法清洗设备与工艺深度研究报告.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202501101641889595_1.pdf",
        "industry_report",
    ),
    (
        "24_广发证券_半导体热工艺氧化扩散与清洗设备深度研究.pdf",
        "http://pdf.dfcfw.com/pdf/H3_AP202004231378449923_1.pdf",
        "industry_report",
    ),
    (
        "25_中芯国际_晶圆代工28nm与成熟制程深度研究.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202508281736007265_1.pdf",
        "foundry_report",
    ),
    (
        "26_华虹半导体_55nm特色工艺晶圆制造深度研究.pdf",
        "https://pdf.dfcfw.com/pdf/H3_AP202308111594120832_1.pdf",
        "foundry_report",
    ),
    # --- Yield / SPC / FDC / CIM / Smart Fab Whitepapers ---
    (
        "27_晶圆制造SPC统计过程控制与良率管理资料.pdf",
        "https://file.m12333.cn/upfile/download/7c362131-7fe0-2f68-71ba-a6991fe9399e.pdf",
        "spc_yield_cim",
    ),
    (
        "28_半导体晶圆厂CIM与MES智能制造方案.pdf",
        "https://13115299.s21i.faiusr.com/61/1/ABUIABA9GAAgp9PZpgYov-zNzgc.pdf",
        "spc_yield_cim",
    ),
    (
        "29_半导体FDC故障检测与良率控制技术公告.pdf",
        "http://static.cninfo.com.cn/finalpage/2025-09-19/1224669455.PDF",
        "spc_yield_cim",
    ),
    (
        "30_贝恩咨询_中国半导体产业与晶圆制造白皮书.pdf",
        "https://www.bain.cn/pdfs/202208220536478028.pdf",
        "whitepaper",
    ),
    (
        "31_毕马威_中国智能制造科技50与晶圆厂CIM报告.pdf",
        "https://assets.kpmg.com/content/dam/kpmgsites/cn/pdf/zh/2025/12/smart-manufacturing-tech-50-second.pdf.coredownload.inline.pdf",
        "whitepaper",
    ),
]

CJK_RE = re.compile(r"[\u4e00-\u9fff]")
ZH_SEMI_STRONG_RE = re.compile(
    r"(晶圆|晶圓|光刻|微影|刻蚀|蝕刻|薄膜沉积|薄膜沉積|化学机械抛光|化學機械拋光|化学机械平坦化|"
    r"离子注入|離子佈植|集成电路|積體電路|半导体制造|半導體製造|半导体设备|半導體設備|"
    r"半导体工艺|半導體製程|半导体材料|半導體材料|半导体器件|半導體元件|光刻胶|光阻|"
    r"掩膜版|掩模版|光罩|晶圆代工|晶圓代工|洁净室|無塵室|无尘室|硅片|矽晶圓|热氧化|熱氧化|"
    r"湿法清洗|濕法清洗|干法刻蚀|乾式蝕刻|反应离子刻蚀|等离子体刻蚀|電漿蝕刻|外延生长|磊晶|"
    r"双大马士革|銅互連|铜互连|芯片制造|晶片製造|光刻机|光刻機|刻蚀机|蝕刻機|"
    r"良率|制程节点|製程節點|中芯国际|中芯國際|台积电|台積電|华虹|華虹|北方华创|中微公司|拓荆科技|"
    r"华海清科|盛美上海|芯源微|应用材料|泛林|东京电子|阿斯麦|"
    r"PECVD|LPCVD|MOCVD|ALD|PVD|CMP|CMOS|MOSFET|FinFET|GAAFET|DUV|EUV|RCA清洗|SPC|FDC|CIM|MES|R2R|28nm|55nm|14nm)",
    re.I,
)


def norm_hash(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", " ", text.strip().lower()).encode("utf-8", "ignore")).hexdigest()


def safe_zh_md_filename(title: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', "_", title).strip(" ._")
    cleaned = re.sub(r"\s+", "_", cleaned)
    if not cleaned:
        cleaned = "article"
    if len(cleaned) > 70:
        h = hashlib.md5(title.encode("utf-8", "ignore")).hexdigest()[:6]
        cleaned = f"{cleaned[:62]}_{h}"
    return cleaned + ".md"


def count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text))


def zh_wikitext_to_md(title: str, body: str, url: str) -> str:
    text = body
    for level in (5, 4, 3, 2, 1):
        eq = "=" * level
        hashes = "#" * level
        text = re.sub(rf"(?m)^{eq}\s*(.+?)\s*{eq}\s*$", rf"{hashes} \1", text)
    text = re.sub(
        r"(?m)^#{2,4}\s*(参见|參見|参考资料|參考資料|参考文献|參考文獻|外部链接|外部連結|注释|注釋)\s*\n+(?=(?:#{2,4}\s|\Z))",
        "",
        text,
    )
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    safe_title = title.replace('"', "").replace("\n", " ").strip()
    fm = (
        f"---\n"
        f"title: \"{safe_title}\"\n"
        f"source: \"zh_wikipedia_semiconductor\"\n"
        f"language: \"zh-CN\"\n"
        f"url: \"{url}\"\n"
        f"format: \"markdown\"\n"
        f"---\n\n"
        f"# {safe_title}\n\n"
    )
    return fm + text + "\n"


def api_get_json(session: requests.Session, url: str, params: dict, timeout: int = 12, max_tries: int = 3):
    """Resilient JSON GET with bounded retries and polite 429 handling."""
    for attempt in range(max_tries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 429:
                ra = r.headers.get("Retry-After", "3")
                wait = min(int(ra) if ra.isdigit() else 3, 6) + attempt
                time.sleep(wait)
                continue
            return None
        except Exception:
            if attempt < max_tries - 1:
                time.sleep(1.0 + attempt * 0.8)
    return None


# ==============================================================================
# Task 2: Crawl Chinese Wikipedia Semiconductor Manufacturing Articles -> .md
# ==============================================================================
def crawl_zh_wikipedia_md(target_max: int = 550) -> dict:
    print("\n=== [1/3] Crawling Chinese Wikipedia Semiconductor Articles -> Markdown ===", flush=True)
    WIKI_MD_DIR.mkdir(parents=True, exist_ok=True)
    api = "https://zh.wikipedia.org/w/api.php"
    session = requests.Session()
    session.headers.update(WIKI_HEADERS)

    # Step 1: Resolve Simplified -> canonical Traditional/redirected category names in 1 call!
    canonical_cats = []
    seen_cats = set()
    res = api_get_json(
        session,
        api,
        {
            "action": "query",
            "titles": "|".join(ZH_WIKI_SEED_CATEGORIES),
            "converttitles": 1,
            "redirects": 1,
            "format": "json",
        },
        timeout=15,
        max_tries=4,
    )
    if res:
        for _, pinfo in res.get("query", {}).get("pages", {}).items():
            t = pinfo.get("title", "")
            if t and not pinfo.get("missing") and t not in seen_cats:
                seen_cats.add(t)
                canonical_cats.append(t)
    # Also ensure original seeds if resolution returned partial
    for c in ZH_WIKI_SEED_CATEGORIES:
        if c not in seen_cats:
            canonical_cats.append(c)
            seen_cats.add(c)

    print(f"  Resolved {len(canonical_cats)} seed categories on zh.wikipedia.", flush=True)

    titles = []
    seen_titles = set()
    scanned_cats = set()
    subcats = []

    # Step 2: Fetch categorymembers (cmlimit=500 -> 1 call per category!)
    for cat in canonical_cats:
        if cat in scanned_cats:
            continue
        scanned_cats.add(cat)
        data = api_get_json(
            session,
            api,
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": 500,
                "cmtype": "page|subcat",
                "format": "json",
            },
            timeout=14,
            max_tries=3,
        )
        if not data:
            continue
        members = data.get("query", {}).get("categorymembers", [])
        added = 0
        for m in members:
            t = m.get("title", "")
            ns = m.get("ns")
            if ns == 14 and t not in scanned_cats and len(subcats) < 55:
                if not any(bad in t for bad in ("人物", "列表", "模板", "小作品", "年", "企業家", "企业家")):
                    subcats.append(t)
            elif ns == 0 and t and t not in seen_titles:
                seen_titles.add(t)
                titles.append(t)
                added += 1
        if added > 0:
            print(f"    {cat}: +{added} pages (total {len(titles)})", flush=True)
        time.sleep(0.25)

    # Step 3: Expand 1 level of subcategories up to 750 titles
    for cat in subcats:
        if len(titles) >= 750:
            break
        if cat in scanned_cats:
            continue
        scanned_cats.add(cat)
        data = api_get_json(
            session,
            api,
            {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": cat,
                "cmlimit": 150,
                "cmtype": "page",
                "format": "json",
            },
            timeout=12,
            max_tries=2,
        )
        if not data:
            continue
        for m in data.get("query", {}).get("categorymembers", []):
            t = m.get("title", "")
            if m.get("ns") == 0 and t and t not in seen_titles:
                seen_titles.add(t)
                titles.append(t)
        time.sleep(0.2)

    # Step 4: Targeted search queries to enrich fab-specific 28nm-55nm articles if < 700 titles
    if len(titles) < 700:
        for q in ZH_WIKI_SEARCH_QUERIES:
            data = api_get_json(
                session,
                api,
                {
                    "action": "query",
                    "list": "search",
                    "srsearch": q,
                    "srlimit": 40,
                    "srnamespace": 0,
                    "format": "json",
                },
                timeout=12,
                max_tries=2,
            )
            if not data:
                continue
            for item in data.get("query", {}).get("search", []):
                t = item.get("title", "")
                if t and t not in seen_titles:
                    seen_titles.add(t)
                    titles.append(t)
            time.sleep(0.2)

    titles = titles[:780]
    print(f"  Collected {len(titles)} unique zh.wikipedia titles; fetching extracts (exlimit=20, variant=zh-cn)...", flush=True)

    seen_hashes = set()
    saved = 0
    total_bytes = 0
    skipped_short = 0

    for i in range(0, len(titles), 20):
        if saved >= target_max:
            break
        batch = titles[i : i + 20]
        data = api_get_json(
            session,
            api,
            {
                "action": "query",
                "prop": "extracts",
                "explaintext": 1,
                "exsectionformat": "wiki",
                "exlimit": 20,
                "variant": "zh-cn",
                "redirects": 1,
                "titles": "|".join(batch),
                "format": "json",
            },
            timeout=18,
            max_tries=3,
        )
        if not data:
            continue
        pages = data.get("query", {}).get("pages", {})
        for _, pdata in pages.items():
            if saved >= target_max:
                break
            title = pdata.get("title", "").strip()
            ext = pdata.get("extract", "").strip()
            if not title or not ext:
                continue
            if len(ext) < 200 or count_cjk(ext) < 90:
                skipped_short += 1
                continue
            url = "https://zh.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
            md = zh_wikitext_to_md(title, ext, url)
            h = norm_hash(ext)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            dest = WIKI_MD_DIR / safe_zh_md_filename(title)
            if dest.exists():
                dest = WIKI_MD_DIR / f"{dest.stem}_{h[:6]}.md"
            dest.write_text(md, encoding="utf-8")
            saved += 1
            total_bytes += dest.stat().st_size
        if (i // 20 + 1) % 5 == 0:
            print(f"    batch {i // 20 + 1}/{(len(titles) + 19) // 20}: saved={saved} ({total_bytes / 1048576:.2f} MB)", flush=True)
        time.sleep(0.25)

    print(
        f"  [OK] zh_wikipedia_semi_md: {saved} .md files ({total_bytes / 1048576:.2f} MB), skipped_short={skipped_short}",
        flush=True,
    )
    return {
        "dir": str(WIKI_MD_DIR),
        "candidates_found": len(titles),
        "saved_files": saved,
        "skipped_short": skipped_short,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 3),
    }


# ==============================================================================
# Task 3: Download & %PDF-Verify Chinese Semiconductor Manufacturing PDFs
# ==============================================================================
def download_one_pdf(item: tuple) -> dict:
    filename, url, category = item
    dest = PDF_DIR / filename
    tmp_dest = PDF_DIR / (filename + ".part")
    res = {
        "filename": filename,
        "url": url,
        "category": category,
        "status": "failed",
        "bytes": 0,
        "sha256": "",
        "error": "",
    }
    try:
        # Try Python requests first (OpenSSL/certifi, clean proxy & IPv4 support)
        ok = False
        last_err = ""
        try:
            r = requests.get(url, headers=BROWSER_HEADERS, timeout=(12, 60), stream=True, verify=False, allow_redirects=True)
            if r.status_code == 200:
                written = 0
                with open(tmp_dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=65536):
                        if chunk:
                            f.write(chunk)
                            written += len(chunk)
                            if written > 65 * 1024 * 1024:
                                raise ValueError("Exceeds 65MB cap")
                ok = True
            else:
                last_err = f"HTTP {r.status_code}"
        except Exception as e:
            last_err = str(e)[:100]
            tmp_dest.unlink(missing_ok=True)

        # Fallback to curl.exe --ssl-no-revoke
        if not ok:
            cmd = [
                "curl.exe",
                "--ssl-no-revoke",
                "-4",
                "-sS",
                "-L",
                "--max-redirs",
                "8",
                "--connect-timeout",
                "12",
                "--max-time",
                "75",
                "-A",
                BROWSER_HEADERS["User-Agent"],
                "-w",
                "\n%{http_code}",
                "-o",
                str(tmp_dest),
                url,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=85)
            http_code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
            if proc.returncode == 0 and http_code.startswith("2") and tmp_dest.exists():
                ok = True
            else:
                tmp_dest.unlink(missing_ok=True)
                res["error"] = f"{last_err} | curl:{http_code}"
                return res

        size = tmp_dest.stat().st_size
        if size < 15 * 1024:
            tmp_dest.unlink(missing_ok=True)
            res["error"] = f"Too small ({size} bytes)"
            return res
        if size > 65 * 1024 * 1024:
            tmp_dest.unlink(missing_ok=True)
            res["error"] = f"Exceeds 65MB ({size / 1048576:.1f} MB)"
            return res

        with open(tmp_dest, "rb") as f:
            head = f.read(1024)
        if b"%PDF-" not in head:
            tmp_dest.unlink(missing_ok=True)
            res["error"] = "Invalid PDF magic bytes (not %PDF-)"
            return res

        h = hashlib.sha256()
        with open(tmp_dest, "rb") as f:
            for chunk in iter(lambda: f.read(131072), b""):
                h.update(chunk)
        digest = h.hexdigest()

        tmp_dest.replace(dest)
        res["status"] = "ok"
        res["bytes"] = size
        res["sha256"] = digest
        return res
    except Exception as e:
        tmp_dest.unlink(missing_ok=True)
        res["error"] = str(e)[:120]
        return res


def fetch_zh_fab_pdfs() -> dict:
    print("\n=== [2/3] Downloading & %PDF-Verifying Chinese Semiconductor Fab PDFs ===", flush=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    requests.packages.urllib3.disable_warnings()

    results = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        fut_map = {ex.submit(download_one_pdf, item): item for item in CHINESE_FAB_PDFS}
        for fut in as_completed(fut_map):
            r = fut.result()
            results.append(r)
            if r["status"] == "ok":
                print(f"  [OK] {r['filename']} ({r['bytes'] / 1048576:.2f} MB)", flush=True)
            else:
                print(f"  [SKIP] {r['filename']}: {r['error']}", flush=True)

    seen_sha = {}
    dedup_removed = 0
    kept = []
    for r in sorted(results, key=lambda x: x["filename"]):
        if r["status"] != "ok":
            continue
        sha = r["sha256"]
        if sha in seen_sha:
            (PDF_DIR / r["filename"]).unlink(missing_ok=True)
            r["status"] = f"duplicate_of_{seen_sha[sha]}"
            dedup_removed += 1
        else:
            seen_sha[sha] = r["filename"]
            kept.append(r)

    total_bytes = sum(r["bytes"] for r in kept)
    print(
        f"  [DONE] zh_fab_pdfs: {len(kept)} verified unique PDFs ({total_bytes / 1048576:.2f} MB), dedup_removed={dedup_removed}",
        flush=True,
    )
    return {
        "dir": str(PDF_DIR),
        "attempted": len(CHINESE_FAB_PDFS),
        "verified_unique_pdfs": len(kept),
        "dedup_removed": dedup_removed,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 3),
        "files": [
            {"filename": r["filename"], "category": r["category"], "mb": round(r["bytes"] / 1048576, 3), "url": r["url"]}
            for r in kept
        ],
        "failed": [{"filename": r["filename"], "error": r["error"]} for r in results if r["status"] == "failed"],
    }


# ==============================================================================
# Task 4: HuggingFace Public Chinese Semiconductor / IC / Hardware Datasets -> .txt
# ==============================================================================
def download_hf_file(session: requests.Session, url: str, dest: Path, timeout: int = 120) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            r = session.get(url, timeout=(15, timeout), stream=True, allow_redirects=True)
            if r.status_code == 200:
                with open(dest, "wb") as f:
                    for chunk in r.iter_content(chunk_size=131072):
                        if chunk:
                            f.write(chunk)
                if dest.exists() and dest.stat().st_size >= 100:
                    return True
            dest.unlink(missing_ok=True)
        except Exception:
            dest.unlink(missing_ok=True)
        time.sleep(1.0 + attempt)
    return False


def row_to_clean_text(row: dict) -> str:
    for key in ("messages", "conversations", "conversation"):
        val = row.get(key)
        if isinstance(val, (list, tuple)) and len(val) > 0:
            turns = []
            for turn in val:
                if isinstance(turn, dict):
                    role = turn.get("role") or turn.get("from") or "turn"
                    content = turn.get("content") or turn.get("value") or ""
                    if content:
                        turns.append(f"[{role}] {str(content).strip()}")
            if turns:
                return "\n".join(turns)

    preferred_order = [
        "title", "category", "topic", "subject",
        "instruction", "question", "query", "prompt", "input",
        "answer", "output", "response", "completion", "pos", "positive",
        "text", "content", "desc", "description", "summary", "abstract", "body",
    ]
    parts = []
    used = set()
    for k in preferred_order:
        for rk in row.keys():
            if rk.lower() == k and rk not in used:
                used.add(rk)
                v = row.get(rk)
                if v is not None:
                    sv = str(v).strip()
                    if sv and sv.lower() not in ("none", "nan", "[]", "{}"):
                        parts.append(f"{rk}: {sv}")
    for rk, v in row.items():
        if rk in used or v is None:
            continue
        if isinstance(v, str):
            sv = v.strip()
            if len(sv) >= 15 and sv.lower() not in ("none", "nan"):
                parts.append(f"{rk}: {sv}")
    return "\n".join(parts).strip()


def fetch_zh_hf_datasets_txt() -> dict:
    print("\n=== [3/3] Checking & Exporting HuggingFace Chinese Semiconductor Datasets -> .txt ===", flush=True)
    HF_TXT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    session.headers.update(HF_HEADERS)

    # (repo_id, require_semi_filter, max_files)
    hf_targets = [
        ("jclian91/embedding_exp_semiconductor", False, 5),
        ("CTSAIyj/2000_semiconductor_241106", False, 5),
        ("mkychsu/semiconductor_small", False, 5),
        ("mkychsu/semiconductcor_preflexor_grpo_2048", False, 5),
        ("So-oming/semiconductor8process_QA", False, 5),
        ("qianqianliu/fintune-chips-data", False, 5),
        ("TingshuoDong/chinese-internet-and-ict-reports-qa-dataset", True, 5),
        ("shaowenchen/baikeqa_zh", True, 1),
        ("suolyer/baike", True, 2),
    ]

    seen_hashes = set()
    dataset_stats = []
    shard_idx = 1
    shard_cap = 4 * 1024 * 1024  # ~4 MB per clean .txt shard
    buf = []
    buf_bytes = 0
    total_records = 0
    total_bytes = 0

    def flush_shard():
        nonlocal shard_idx, buf, buf_bytes, total_bytes
        if not buf:
            return
        dest = HF_TXT_DIR / f"zh_hf_semiconductor_shard_{shard_idx:03d}.txt"
        dest.write_text("".join(buf), encoding="utf-8")
        total_bytes += dest.stat().st_size
        shard_idx += 1
        buf = []
        buf_bytes = 0

    for repo, require_semi_filter, max_files in hf_targets:
        print(f"  Checking HF repo: {repo} (strict_semi_filter={require_semi_filter})", flush=True)
        stat = {"repo": repo, "files_scanned": 0, "rows_scanned": 0, "zh_records_kept": 0, "status": "checked"}
        entries = api_get_json(
            session,
            f"https://huggingface.co/api/datasets/{repo}/tree/main",
            {"recursive": "true"},
            timeout=15,
            max_tries=3,
        )
        if not isinstance(entries, list):
            stat["status"] = "tree_fetch_failed"
            dataset_stats.append(stat)
            continue

        data_files = [
            e
            for e in entries
            if e.get("type") == "file"
            and e.get("path", "").lower().endswith((".parquet", ".jsonl", ".json", ".csv"))
            and not e.get("path", "").lower().endswith(("dataset_infos.json", "dataset_dict.json"))
            and 500 <= (e.get("size") or 0) <= 85 * 1024 * 1024
        ]
        data_files.sort(key=lambda x: x.get("size") or 0)
        data_files = data_files[:max_files]
        if not data_files:
            stat["status"] = "no_eligible_data_files"
            dataset_stats.append(stat)
            continue

        for fentry in data_files:
            rel_path = fentry["path"]
            url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(rel_path)}"
            local_f = TMP_DIR / (repo.replace("/", "_") + "_" + Path(rel_path).name)
            print(f"    Downloading {rel_path} ({(fentry.get('size') or 0)/1048576:.2f} MB)...", flush=True)
            if not download_hf_file(session, url, local_f, timeout=120):
                print(f"    [WARN] Failed to download {rel_path}", flush=True)
                continue
            stat["files_scanned"] += 1
            try:
                ext = local_f.suffix.lower()
                rows = []
                if ext == ".parquet":
                    df = pd.read_parquet(local_f)
                    rows = df.to_dict(orient="records")
                elif ext == ".csv":
                    df = pd.read_csv(local_f)
                    rows = df.to_dict(orient="records")
                elif ext == ".jsonl":
                    with open(local_f, "r", encoding="utf-8", errors="ignore") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                try:
                                    obj = json.loads(line)
                                    if isinstance(obj, dict):
                                        rows.append(obj)
                                except Exception:
                                    pass
                elif ext == ".json":
                    raw = local_f.read_text(encoding="utf-8", errors="ignore").strip()
                    if raw.startswith("["):
                        data = json.loads(raw)
                        if isinstance(data, list):
                            rows = [x for x in data if isinstance(x, dict)]
                    else:
                        for line in raw.splitlines():
                            line = line.strip()
                            if line:
                                try:
                                    obj = json.loads(line)
                                    if isinstance(obj, dict):
                                        rows.append(obj)
                                except Exception:
                                    pass

                stat["rows_scanned"] += len(rows)
                kept_this_file = 0
                for row in rows:
                    txt = row_to_clean_text(row)
                    if len(txt) < 30:
                        continue
                    if count_cjk(txt) < 15:
                        continue
                    if require_semi_filter:
                        hits = set(m.group(0).lower() for m in ZH_SEMI_STRONG_RE.finditer(txt))
                        if len(hits) < 2:
                            continue
                    h = norm_hash(txt[:3000])
                    if h in seen_hashes:
                        continue
                    seen_hashes.add(h)

                    block = (
                        f"\n{'=' * 72}\n"
                        f"SOURCE: huggingface/{repo} | FILE: {rel_path}\n"
                        f"{'=' * 72}\n"
                        f"{txt[:25000]}\n"
                    )
                    b = len(block.encode("utf-8", "ignore"))
                    if buf and buf_bytes + b > shard_cap:
                        flush_shard()
                    buf.append(block)
                    buf_bytes += b
                    stat["zh_records_kept"] += 1
                    kept_this_file += 1
                    total_records += 1
                print(f"    -> scanned {len(rows)} rows, kept {kept_this_file} Chinese semi records", flush=True)
            except Exception as e:
                print(f"    [WARN] parse {rel_path}: {e}", flush=True)
            finally:
                # Immediately delete temporary raw parquet/json after conversion
                local_f.unlink(missing_ok=True)
        stat["status"] = "ok"
        dataset_stats.append(stat)
        time.sleep(0.25)

    flush_shard()
    shutil.rmtree(TMP_DIR, ignore_errors=True)

    shard_files = sorted(p.name for p in HF_TXT_DIR.glob("*.txt"))
    print(
        f"  [OK] zh_hf_datasets_txt: {len(shard_files)} .txt shards, {total_records} unique Chinese records ({total_bytes / 1048576:.2f} MB)",
        flush=True,
    )
    return {
        "dir": str(HF_TXT_DIR),
        "shard_files": len(shard_files),
        "unique_records": total_records,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 3),
        "datasets": dataset_stats,
    }


def main():
    t0 = time.time()
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    WIKI_MD_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    HF_TXT_DIR.mkdir(parents=True, exist_ok=True)

    wiki_rep = crawl_zh_wikipedia_md(target_max=550)
    pdf_rep = fetch_zh_fab_pdfs()
    hf_rep = fetch_zh_hf_datasets_txt()

    md_files = list(WIKI_MD_DIR.glob("*.md"))
    pdf_files = list(PDF_DIR.glob("*.pdf"))
    txt_files = list(HF_TXT_DIR.glob("*.txt"))

    md_bytes = sum(p.stat().st_size for p in md_files)
    pdf_bytes = sum(p.stat().st_size for p in pdf_files)
    txt_bytes = sum(p.stat().st_size for p in txt_files)
    grand_bytes = md_bytes + pdf_bytes + txt_bytes

    report = {
        "base_dir": str(BASE_DIR),
        "elapsed_seconds": round(time.time() - t0, 1),
        "totals": {
            "md_files": len(md_files),
            "md_mb": round(md_bytes / 1048576, 3),
            "pdf_files": len(pdf_files),
            "pdf_mb": round(pdf_bytes / 1048576, 3),
            "txt_files": len(txt_files),
            "txt_mb": round(txt_bytes / 1048576, 3),
            "total_files": len(md_files) + len(pdf_files) + len(txt_files),
            "total_mb": round(grand_bytes / 1048576, 3),
        },
        "zh_wikipedia_semi_md": wiki_rep,
        "zh_fab_pdfs": pdf_rep,
        "zh_hf_datasets_txt": hf_rep,
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 72, flush=True)
    print(f"DONE AGENT C CHINESE FAB KNOWLEDGE BASE ({report['elapsed_seconds']}s)", flush=True)
    print(f"  MD  (zh_wikipedia_semi_md): {len(md_files)} files, {md_bytes/1048576:.2f} MB", flush=True)
    print(f"  PDF (zh_fab_pdfs):          {len(pdf_files)} files, {pdf_bytes/1048576:.2f} MB", flush=True)
    print(f"  TXT (zh_hf_datasets_txt):   {len(txt_files)} files, {txt_bytes/1048576:.2f} MB", flush=True)
    print(f"  GRAND TOTAL:                {report['totals']['total_files']} files, {grand_bytes/1048576:.2f} MB", flush=True)
    print(f"  Report saved: {REPORT_PATH}", flush=True)
    print("=" * 72, flush=True)


if __name__ == "__main__":
    main()
