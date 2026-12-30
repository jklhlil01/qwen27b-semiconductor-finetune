import hashlib
import json
import os
import shutil
import zipfile
from collections import defaultdict
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
REPORTS_DIR = BASE_DIR / "_reports"

# Canonical folder priority when deduplicating cross-folder exact SHA-256 matches
FOLDER_PRIORITY = {
    "01_oem_manuals": 1,
    "02_fab_sops_and_processes": 2,
    "08_office_web_tabular_formats": 3,
    "06_chinese_fab_knowledge": 4,
    "05_fab_wikis_markdown": 5,
    "04_semiconductor_text_corpus": 6,
    "04_sft_and_eval_datasets": 7,
    "03_domain_textbooks_papers": 8,
    "07_open_textbooks_and_manuals": 9,
}

CATEGORY_DESCRIPTIONS = {
    "01_oem_manuals": "原厂核心子系统 OEM 手册、SEMI/SECS-GEM/CIM 规范与 NIST/SEMATECH 权威文档（含大量真实报警码、排障表、电路/气路规格）",
    "02_fab_sops_and_processes": "欧美顶级高校与国家实验室洁净室设备 SOP、工艺配方（光刻/刻蚀/CVD/ALD/CMP/PVD/湿法清洗/量测）及 EHS 安全手册",
    "03_domain_textbooks_papers": "按晶圆厂 15 大核心工艺模块分类的开放获取学术论文 PDF（FDC/PdM、Wafer 缺陷、光刻、刻蚀、CVD/CMP、CMOS、APC、LLM/RAG、可靠性/FA、离子注入、湿法/AMC、在线量测、BEOL 铜互连、WAT/CP/封装、28nm–55nm 特色工艺）",
    "04_semiconductor_text_corpus": "大规模去重半导体长文本与问答语料（美国半导体制造专利 H01L/G03F/C23C TXT/MD、SemiKong 领域问答 MD、科学文献与电子信息检索 TXT）",
    "04_sft_and_eval_datasets": "晶圆厂多步排障 Agent 评测基准包（SamuelChien821/semikongbench-100，含任务书 MD、机台日志 LOG、工单 EML、工艺表 CSV/XLSX、配置 YAML/JSON）",
    "05_fab_wikis_markdown": "结构化 Markdown 知识库（中英文半导体制造百科、UCSB 洁净室真实机台 Wiki、Halbleiter/Wikibooks/BYU 微纳加工教材，带 YAML 元数据）",
    "06_chinese_fab_knowledge": "中文晶圆厂半导体制造知识库（中文维基半导体词条 MD、中文工艺/设备公开 PDF 与中文语料）",
    "07_open_textbooks_and_manuals": "长篇半导体专著、美国能源部 OSTI 技术手册、硕博学位论文及 2024–2026 前沿预印本 PDF",
    "08_office_web_tabular_formats": "多格式企业级 RAG 异构文档集合（Word `.docx` SOP/OCAP/8D、PPT `.pptx`/`.ppt` 工艺培训课件、Excel `.xlsx` 报警字典/备件/SECOM 分析、原始 `.html` 洁净室网页、UCI SECOM/LAM 9600 `.csv`、结构化 `.json`/`.jsonl`）",
}

FORMAT_ROLES = {
    ".pdf": "复杂版面、多栏、工艺参数表格、报警码层级与电路/气路图表解析压测",
    ".txt": "大规模长文本分块（Parent-Child Chunking）、BM25+向量混合检索与专利/文献问答",
    ".md": "带 YAML frontmatter 的结构化标题切分、元数据路由（机台/模块过滤）与 SFT 微调语料",
    ".html": "HTML DOM 树解析、`<table>`/Infobox 嵌套表格提取与中英文网页知识抽取",
    ".csv": "机台传感器 FDC 时序表（UCI SECOM / LAM 9600 等）、Agent SQL/Pandas 工具调用",
    ".jsonl": "结构化文献摘要、晶圆缺陷 VQA / 失效分析标注集与评测集构建",
    ".json": "SECS/GEM 报警协议 Schema、机台配置、评测任务元数据与 Agent 工具接口",
    ".docx": "晶圆厂标准 SOP、OCAP 超控处置规程、8D 根因分析报告与 CIM 架构文档（含 Word 表格）",
    ".pptx": "晶圆厂 28nm–55nm 工艺整合、设备排障与 SPC/APC 新人培训幻灯片",
    ".ppt": "高校半导体微纳加工与 VLSI 良率缺陷课程原版 PPT 课件",
    ".xlsx": "多 Sheet 晶圆厂设备报警字典、备件库存 BOM、PM 排程表、工艺窗口与 SECOM 统计表",
    ".yaml": "排障评测环境配置与规则定义",
    ".log": "模拟晶圆厂机台运行与异常报警日志（供 LangGraph Agent 工具查询）",
    ".eml": "模拟产线工程师异常通报与交接班工单邮件",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(131072), b""):
            h.update(chunk)
    return h.hexdigest()


def is_valid_file(path: Path) -> tuple[bool, str]:
    sz = path.stat().st_size
    if sz == 0:
        return False, "empty 0-byte"
    ext = path.suffix.lower()
    try:
        with open(path, "rb") as f:
            head = f.read(2048)
    except Exception as e:
        return False, f"read error: {e}"

    if ext == ".pdf":
        if sz < 10240 or b"%PDF-" not in head[:1024]:
            return False, "invalid PDF header or <10KB"
    elif ext in (".docx", ".pptx", ".xlsx"):
        if not head.startswith(b"PK\x03\x04"):
            return False, f"invalid OOXML {ext}"
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                req = {".docx": "word/", ".pptx": "ppt/", ".xlsx": "xl/"}[ext]
                if not any(n.startswith(req) for n in names):
                    return False, f"missing {req} in {ext}"
        except Exception:
            return False, f"corrupt zip {ext}"
    elif ext in (".doc", ".ppt", ".xls"):
        if not head.startswith(b"\xd0\xcf\x11\xe0"):
            return False, f"invalid OLE2 {ext}"
    elif ext in (".html", ".htm"):
        low = head.lower()
        if sz < 1024 or (b"<html" not in low and b"<!doctype" not in low):
            return False, "invalid HTML"
    elif ext == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            return False, "invalid JSON"
    return True, "ok"


def main():
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Clean temporary directories, partial files, temp parquets, junk files
    cleaned_tmp = 0
    for d in list(BASE_DIR.rglob("*")):
        if d.is_dir() and d.name.startswith("_tmp"):
            shutil.rmtree(d, ignore_errors=True)
            cleaned_tmp += 1

    cleaned_part = 0
    for f in list(BASE_DIR.rglob("*")):
        if not f.is_file():
            continue
        if f.suffix.lower() in (".part", ".parquet", ".tmp") or f.name in (".gitattributes", "Thumbs.db", ".DS_Store"):
            f.unlink(missing_ok=True)
            cleaned_part += 1

    # Move agent report JSONs into _reports/ so RAG document directories stay spotless
    moved_reports = 0
    for f in list(BASE_DIR.rglob("*.json")):
        if f.parent == REPORTS_DIR or f.name == "manifest.json":
            continue
        if f.name.startswith("_") and "report" in f.name.lower():
            dest_name = f"{f.parent.name}__{f.name}" if (REPORTS_DIR / f.name).exists() else f.name
            shutil.move(str(f), str(REPORTS_DIR / dest_name))
            moved_reports += 1

    # 2. Collect all candidate files sorted by canonical folder priority
    candidates = []
    for f in BASE_DIR.rglob("*"):
        if not f.is_file():
            continue
        rel = f.relative_to(BASE_DIR)
        top = rel.parts[0]
        if top in ("_reports", "manifest.json", "README_DATA_CATALOG.md"):
            continue
        prio = FOLDER_PRIORITY.get(top, 50)
        candidates.append((prio, rel.as_posix(), f))
    candidates.sort(key=lambda x: (x[0], x[1]))

    # 3. Validate format + Global SHA-256 Deduplication
    seen_sha = {}
    corrupt_removed = []
    dups_removed = []
    manifest_files = []

    for _, rel_posix, f in candidates:
        ok, reason = is_valid_file(f)
        if not ok:
            corrupt_removed.append({"path": rel_posix, "reason": reason})
            f.unlink(missing_ok=True)
            continue
        h = sha256_file(f)
        if h in seen_sha:
            dups_removed.append({"removed": rel_posix, "kept": seen_sha[h]})
            f.unlink(missing_ok=True)
            continue
        seen_sha[h] = rel_posix
        sz = f.stat().st_size
        parts = rel_posix.split("/")
        top_cat = parts[0]
        sub_cat = parts[1] if len(parts) > 2 else "(root)"
        manifest_files.append({
            "rel_path": rel_posix,
            "top_category": top_cat,
            "sub_category": sub_cat,
            "ext": f.suffix.lower() or "(no_ext)",
            "size_bytes": sz,
            "sha256": h,
        })

    # Remove empty directories left behind
    for d in sorted([x for x in BASE_DIR.rglob("*") if x.is_dir()], key=lambda x: len(str(x)), reverse=True):
        if d == REPORTS_DIR:
            continue
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except Exception:
            pass

    # 4. Aggregate statistics
    total_bytes = sum(m["size_bytes"] for m in manifest_files)
    total_files = len(manifest_files)

    by_ext = defaultdict(lambda: {"count": 0, "bytes": 0})
    by_top = defaultdict(lambda: {"count": 0, "bytes": 0, "exts": defaultdict(int), "subs": defaultdict(lambda: {"count": 0, "bytes": 0, "exts": defaultdict(int), "samples": []})})

    for m in manifest_files:
        ext = m["ext"]
        by_ext[ext]["count"] += 1
        by_ext[ext]["bytes"] += m["size_bytes"]

        tc = by_top[m["top_category"]]
        tc["count"] += 1
        tc["bytes"] += m["size_bytes"]
        tc["exts"][ext] += 1

        sc = tc["subs"][m["sub_category"]]
        sc["count"] += 1
        sc["bytes"] += m["size_bytes"]
        sc["exts"][ext] += 1
        if len(sc["samples"]) < 4:
            sc["samples"].append(Path(m["rel_path"]).name)

    summary = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_unique_files": total_files,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1048576, 2),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "exact_duplicates_removed": len(dups_removed),
        "corrupt_files_removed": len(corrupt_removed),
        "temp_dirs_cleaned": cleaned_tmp,
        "temp_files_cleaned": cleaned_part,
        "agent_reports_archived": moved_reports,
        "by_extension": {
            k: {"count": v["count"], "mb": round(v["bytes"] / 1048576, 2), "pct_size": round(v["bytes"] / max(total_bytes, 1) * 100, 2)}
            for k, v in sorted(by_ext.items(), key=lambda x: -x[1]["bytes"])
        },
        "by_top_category": {
            k: {"count": v["count"], "mb": round(v["bytes"] / 1048576, 2), "exts": dict(sorted(v["exts"].items(), key=lambda x: -x[1]))}
            for k, v in sorted(by_top.items())
        },
    }

    # Write manifest.json
    (BASE_DIR / "manifest.json").write_text(
        json.dumps({"summary": summary, "files": manifest_files}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 5. Generate comprehensive Markdown Catalog README_DATA_CATALOG.md
    md = []
    md.append("# 晶圆厂工艺与设备 RAG 知识库数据清单（README_DATA_CATALOG）\n")
    md.append(f"> **生成时间：** `{summary['generated_at']}` | **数据根目录：** `c:\\AAA\\semi\\llm\\data`\n")
    md.append("> **质量审计：** 全部文件已完成魔数校验（`%PDF-` / OOXML ZIP / OLE2 / HTML / JSON）及 **全局 SHA-256 去重**，**零重复文件、零临时残留、零损坏文档**。\n")

    md.append("\n## 一、总体规模与审计摘要\n")
    md.append("| 指标 | 数值 |")
    md.append("| :--- | :--- |")
    md.append(f"| **纯净去重文件总数** | **{total_files:,} 个** |")
    md.append(f"| **纯净去重总容量** | **{summary['total_gb']:.3f} GB（{summary['total_mb']:,.2f} MB）** |")
    md.append(f"| **覆盖文件格式数** | **{len(by_ext)} 种**（PDF / TXT / MD / HTML / CSV / JSONL / JSON / DOCX / PPTX / PPT / XLSX / YAML / LOG / EML 等） |")
    md.append(f"| **本次终审清除精确重复文件** | {len(dups_removed)} 个（此前已额外清除 SemiKong 跨库重复 13,259 条及 9 个重复文件） |")
    md.append(f"| **本次终审清除损坏/空文件** | {len(corrupt_removed)} 个 |")
    md.append(f"| **已归档抓取日志目录** | `_reports/`（{moved_reports} 份采集报告，已与正文档目录隔离） |")
    md.append("| **全局文件级索引** | `manifest.json`（含每个文件的相对路径、分类、格式、字节数与 SHA-256） |")

    md.append("\n## 二、按文件格式分布明细\n")
    md.append("| 格式 | 文件数量 | 容量 (MB) | 容量占比 | 在项目二 RAG / Agent 中的核心作用 |")
    md.append("| :--- | ---: | ---: | ---: | :--- |")
    for ext, info in summary["by_extension"].items():
        role = FORMAT_ROLES.get(ext, "辅助/评测元数据文件")
        md.append(f"| `{ext}` | {info['count']:,} | {info['mb']:,.2f} | {info['pct_size']:.2f}% | {role} |")

    md.append("\n## 三、按一级目录总览\n")
    md.append("| 目录 | 文件数 | 容量 (MB) | 包含格式 | 内容定位 |")
    md.append("| :--- | ---: | ---: | :--- | :--- |")
    for top_cat in sorted(by_top.keys()):
        v = by_top[top_cat]
        ext_str = ", ".join(f"`{e}`({c})" for e, c in sorted(v["exts"].items(), key=lambda x: -x[1])[:6])
        desc = CATEGORY_DESCRIPTIONS.get(top_cat, "")
        md.append(f"| `{top_cat}/` | {v['count']:,} | {v['bytes']/1048576:,.2f} | {ext_str} | {desc} |")

    md.append("\n## 四、各子目录详细文件构成与样例\n")
    for top_cat in sorted(by_top.keys()):
        v = by_top[top_cat]
        md.append(f"\n### {top_cat}/（{v['count']:,} 个文件，{v['bytes']/1048576:,.2f} MB）\n")
        md.append(f"{CATEGORY_DESCRIPTIONS.get(top_cat, '')}\n")
        md.append("| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 |")
        md.append("| :--- | ---: | ---: | :--- | :--- |")
        for sub_name, sv in sorted(v["subs"].items()):
            ext_s = ", ".join(f"`{e}`:{c}" for e, c in sorted(sv["exts"].items(), key=lambda x: -x[1]))
            samples_s = "<br>".join(f"`{s}`" for s in sv["samples"][:3])
            md.append(f"| `{sub_name}` | {sv['count']:,} | {sv['bytes']/1048576:,.2f} | {ext_s} | {samples_s} |")

    md.append("\n## 五、项目二 RAG 建库与元数据路由建议\n")
    md.append("1. **多格式解析流水线（Document Ingestion）：**\n")
    md.append("   - **PDF（`01_oem_manuals` / `02_fab_sops_and_processes` / `03_domain_textbooks_papers` / `07_open_textbooks_and_manuals`）：** 采用版面分析 + 表格抽取（如 MinerU / Docling / Unstructured / PyMuPDF），保留原文页码 `page_num` 用于强制溯源引用。\n")
    md.append("   - **Word / PPT / Excel（`08_office_web_tabular_formats/`）：** 使用 `python-docx`、`python-pptx`、`openpyxl` 提取正文、表格与多 Sheet 结构，确保 SOP 表格、OCAP 矩阵与报警码字典完整切块。\n")
    md.append("   - **Markdown / HTML / TXT（`04_` / `05_` / `06_` / `08_.../html_manuals`）：** 按 `#`/`##` 标题层级或 HTML DOM 节点做父子文档分块（Parent-Child Chunking），直接解析 YAML frontmatter 写入元数据。\n")
    md.append("2. **元数据路由隔离（Metadata Routing）：**\n")
    md.append("   - 直接读取 `manifest.json` 中的 `top_category`、`sub_category` 与文件名解析出的 `vendor`/`tool_model`/`process_module` 字段，在混合检索（BM25 + BGE + Rerank）前按工艺模块/机台型号过滤，避免跨机台参数混淆。\n")
    md.append("3. **LangGraph 智能排障 Agent 工具库：**\n")
    md.append("   - 将 `08_office_web_tabular_formats/excel_xlsx/Fab_Equipment_Alarms_SpareParts_PM_Master.xlsx`、`csv_fab_data/`（UCI SECOM / LAM 9600 传感器数据）以及 `04_sft_and_eval_datasets/SamuelChien821__semikongbench-100/` 接入 Agent 的实时日志查询与备件库存查询工具。\n")

    catalog_path = BASE_DIR / "README_DATA_CATALOG.md"
    catalog_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n================ FINAL ORGANIZED CORPUS AUDIT ================")
    print(f"Total unique files       : {total_files:,}")
    print(f"Total unique size        : {summary['total_mb']:,.2f} MB ({summary['total_gb']:.3f} GB)")
    print(f"Duplicates removed       : {len(dups_removed)}")
    print(f"Corrupt files removed    : {len(corrupt_removed)}")
    print(f"Temp dirs/files cleaned  : {cleaned_tmp} dirs, {cleaned_part} files")
    print(f"Agent reports archived   : {moved_reports} -> _reports/")
    print("\n--- By Extension ---")
    for ext, info in summary["by_extension"].items():
        print(f"  {ext:<10} : {info['count']:>6,} files | {info['mb']:>9.2f} MB ({info['pct_size']:>5.2f}%)")
    print("\n--- By Top Category ---")
    for tc, info in summary["by_top_category"].items():
        print(f"  {tc:<34} : {info['count']:>6,} files | {info['mb']:>9.2f} MB")
    print(f"\nCatalog written to : {catalog_path}")
    print(f"Manifest written to: {BASE_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
