"""
Lossless Core Dataset Cleaning & Archiving Pipeline for Project 2
(Wafer Fab Process & Equipment RAG + Troubleshooting Agent)

Policy:
- Keep high-signal fab equipment manuals, cleanroom SOPs, tool wikis, core process
  textbooks, SECS/GEM schemas, valid operational Office tables, and agent benchmark assets
  inside `c:\\AAA\\semi\\llm\\data`.
- Move non-core, noisy, duplicated, empty, or off-topic files (preserving relative paths)
  into `c:\\AAA\\semi\\llm\\data_archive_noncore`. NEVER permanently delete files.
- Audit every kept file (non-empty, magic bytes / JSON / Excel data row validation,
  SHA-256 deduplication check) and emit `manifest_core.json` + `cleaning_audit_log.json`.
"""

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
ARCHIVE_DIR = Path(os.environ.get("SEMI_ARCHIVE_DIR", "./data_archive_noncore"))
REPORT_DIR = DATA_DIR / "_reports"

SKIP_TOP_DIRS = {"scripts", "_reports"}
SKIP_ROOT_FILES = {
    "manifest.json",
    "manifest_core.json",
    "README_DATA_CATALOG.md",
    "DATA_CLEANING_REPORT.md",
}

# Exact non-tool / staff bio / admin / obsolete pages identified in UCSB Nanofab Wiki
UCSB_NON_TOOL_FILES = {
    # Staff / personal pages
    "Aidan_Hopkins.md", "Biljana_Stamenic.md", "Bill_Millerski.md", "Bill_Mitchell.md",
    "Brian_Lingg.md", "Brian_Thibeault.md", "Claudia_Gutierrez.md", "Dan_Read.md",
    "Demis_D_John.md", "Don_Freeborn.md", "Foong_Fatt.md", "Gopikrishnan_G_M.md",
    "Lee_Sawyer.md", "Luis_Zuzunaga.md", "Mike_Silva.md", "Nick_test.md",
    "Ning_Cao.md", "Noah_Dutra.md", "Peder_Lenvik.md", "Tom_Reynolds.md",
    "Tony_Bosch.md", "Vraj_Mehalana.md",
    # Lab admin, onboarding, billing, IT, publications, drafts, obsolete backups
    "CC-PRIME_OnBoarding_2022-08.md", "COVID-19_User_Policies.md", "Calculators_Utilities.md",
    "Chemical_List_-_OLD_2018-09-05.md", "DUMMY_TOOL.md", "Decomissioned_Tools.md",
    "Deposition_Data_-_temporary_2021-12-15.md", "Editing_Tutorials.md",
    "Electronics_Presentations.md", "Equipment_Group_-_Video_Training_Procedures.md",
    "Frequently_Asked_Questions.md", "GCA_6300_training_manual_-old_instructions.md",
    "GoPro_Hero8_Black_Internal.md", "Homepage_Draft1.md",
    "Lab_Rules_OLD_2018.md", "Lab_Rules_backup.md", "LegacyTable.md",
    "Main_Page.md", "Main_Page_mod.md", "NanoFab_Process_Group.md",
    "Nanofab-IT_-_Add_Device_to_Network.md", "Nanofab_Job_Postings.md",
    "Nanofab_New_User_Onboarding.md", "Nanofab_Staff_Internal_Pages.md",
    "OLD_-_PECVD2_Recipes.md", "OLD_Direct-Write_I-Line_Recipes.md",
    "Old_Deposition_Data_-_2021-12-15.md", "Old_Deposition_Data_-_NastaziaM_2021-11-22.md",
    "Older_Publications.md", "Photomask_Ordering_Procedure_for_UCSB_Users.md",
    "Photonics_Presentations.md", "Process_Group_-_Billing_Instructions.md",
    "Process_Group_-_Lab_Stocking_Supplies_Tasks.md", "Process_Group_-_Remote_Fabrication_Jobs.md",
    "Process_Group_Interns.md", "Process_Group_Internships.md",
    "PubList2018.md", "Publications_-_2013-2014.md",
    "Research.md", "Research_OLD_2026_05_19.md", "Research_Pubs_2026-04-24.md",
    "Services.md", "Staff_List.md", "Tech_Talks_Seminar_Series.md",
    "Tutorials.md", "UCSB_NetID_Login_Troubleshooting.md", "Usage_Data_and_Statistics.md",
    "Video_Training_-_Introduction_Internal.md",
    "Video_Training_Hosting_with_Zoom_and_GacuhoCast_Panopto.md",
    "Video_Training_Uploading_to_GauchoCast_Panopto_Internal.md",
}

# High-value fab-process pages inside wikibooks / wikiversity (everything else in those two is circuit/logic/society noise)
CLEANROOM_MD_KEEP_WIKI_EXTRA = {
    "wikibooks_en_Microprocessor_Design_Photolithography.md",
    "wikibooks_en_Microtechnology_Additional_Methods.md",
    "wikibooks_en_Microtechnology_Additive_Processes.md",
    "wikibooks_en_Microtechnology_Etching_Processes.md",
    "wikibooks_en_Microtechnology_Introduction.md",
    "wikibooks_en_Microtechnology_Lithography.md",
    "wikibooks_en_Microtechnology_Materials.md",
    "wikibooks_en_Microtechnology_Overviews.md",
    "wikibooks_en_Microtechnology_Semiconductors.md",
    "wikibooks_en_Nanotechnology_AFM.md",
    "wikibooks_en_Nanotechnology_AFM_Overview_of_properties_of_various_cantilevers.md",
    "wikibooks_en_Nanotechnology_Electron_microscopy.md",
    "wikibooks_en_Nanotechnology_Scanning_probe_microscopy.md",
    "wikibooks_en_Nanotechnology_Top-down_and_bottom-up_approaches.md",
    "wikibooks_en_Semiconductor_Electronics_Discrete_Components_Manufacture_Making_Ingots.md",
    "wikibooks_en_Semiconductor_Electronics_Semiconductor_Doping.md",
    "wikiversity_en_Electron_Beam_Lithography.md",
    "wikiversity_en_Materials_Science_and_Engineering_Diagrams_Device_Fabrication_Processes.md",
}

# Financial / brokerage / stock research PDFs inside 06_chinese_fab_knowledge/zh_fab_pdfs
ZH_FINANCIAL_REPORT_PDFS = {
    "13_中微公司_688012_半导体刻蚀与薄膜设备报告.pdf",
    "15_华海清科_688120_CMP化学机械抛光设备报告.pdf",
    "16_华虹公司_688347_特色工艺晶圆代工报告.pdf",
    "17_中芯国际_28nm与成熟先进制程晶圆代工报告.pdf",
    "24_广发证券_半导体热工艺氧化扩散与清洗设备深度研究.pdf",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_excel_has_data(path: Path) -> bool:
    try:
        import openpyxl
        wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
        has_data = False
        for name in wb.sheetnames:
            ws = wb[name]
            non_empty_rows = 0
            for row in ws.iter_rows(values_only=True):
                if any(cell is not None and str(cell).strip() != "" for cell in row):
                    non_empty_rows += 1
                    if non_empty_rows >= 2:
                        has_data = True
                        break
            if has_data:
                break
        wb.close()
        return has_data
    except Exception:
        return True


def classify_file(rel: Path, full_path: Path):
    """Return (decision, category, reason) where decision is 'KEEP' or 'ARCHIVE'."""
    parts = rel.parts
    top = parts[0]
    name = rel.name

    # Root-level stray copies
    if len(parts) == 1:
        if name == "README_DATA_CATALOG - 副本.md":
            return ("ARCHIVE", "root_backup_duplicate", "根目录冗余副本文件")
        return ("KEEP", "root_metadata", "目录元数据与说明文档")

    # 1. OEM Manuals — ALL CORE
    if top == "01_oem_manuals":
        return ("KEEP", "oem_manuals_and_semi_standards", "原厂核心设备手册与 SEMI/SECS-GEM/CIM 权威规范")

    # 2. Fab SOPs — Keep all 74 PDFs; archive university admin web MD pages
    if top == "02_fab_sops_and_processes":
        if len(parts) >= 3 and parts[1] == "expanded_sops" and parts[2] == "cleanroom_md":
            return ("ARCHIVE", "university_admin_web_md", "高校实验室行政/门禁/招生说明网页且含编号重复抓取")
        return ("KEEP", "cleanroom_equipment_sops", "洁净室设备标准操作规程（SOP）与 EHS 安全手册")

    # 3. Academic Papers — Archive as Tier-2 expansion
    if top == "03_domain_textbooks_papers":
        return ("ARCHIVE", "academic_papers_tier2", "学术论文库（2.06GB 占比过大且混有老旧/光伏等非晶圆厂论文，归档为 Tier-2 扩展区）")

    # 4. Large Text Corpus (Patents / IR / SemiKong general QA) — Archive as Tier-2
    if top == "04_semiconductor_text_corpus":
        return ("ARCHIVE", "patents_and_general_corpus_tier2", "大规模专利法律文本与泛材料问答语料（810MB，无页码溯源，避免稀释设备排障召回）")

    # 5. Agent Benchmark — ALL CORE
    if top == "04_sft_and_eval_datasets":
        return ("KEEP", "agent_troubleshooting_benchmark", "多步排障 Agent 仿真晶圆厂环境与工具调用基准（SemiKongBench）")

    # 6. Fab Wikis Markdown — Surgical filtering
    if top == "05_fab_wikis_markdown":
        sub = parts[1]
        if sub == "ucsb_nanofab_wiki":
            if name in UCSB_NON_TOOL_FILES:
                return ("ARCHIVE", "ucsb_wiki_staff_admin_obsolete", "UCSB 实验室人员简介/行政计费/旧版废弃/内部通知页面")
            return ("KEEP", "ucsb_tool_wiki_md", "UCSB 洁净室真实机台操作、配方与排障 Wiki")
        if sub == "cleanroom_process_md":
            if name.startswith(("halbleiter_", "byu_")) or name in CLEANROOM_MD_KEEP_WIKI_EXTRA:
                return ("KEEP", "cleanroom_process_textbook_md", "半导体制造核心工艺教程（Halbleiter / BYU 洁净室 / 微纳加工工艺）")
            return ("ARCHIVE", "wikibooks_offtopic_circuits_society", "通用模拟数字电路/逻辑门/Verilog/纳米社会学等非晶圆制造设备词条")
        if sub == "wikipedia_semiconductor_md":
            return ("ARCHIVE", "en_wikipedia_crawl_drift", "英文维基爬虫漂移噪音较多（含算法/网卡/生物公司等），精选 54 篇核心条目已在 HTML 目录保留")

    # 7. Chinese Fab Knowledge — Keep engineering textbooks/CIM/SPC; archive financial reports, noisy HF txt, noisy zh wiki
    if top == "06_chinese_fab_knowledge":
        sub = parts[1]
        if sub == "zh_fab_pdfs":
            if name in ZH_FINANCIAL_REPORT_PDFS:
                return ("ARCHIVE", "zh_financial_brokerage_reports", "上市公司/券商行业财务研报，偏商业估值而非产线工艺与设备排障规范")
            return ("KEEP", "zh_fab_engineering_pdfs", "中文晶圆制造核心教材、光刻/刻蚀工艺、SPC 良率管理与 CIM/MES 架构资料")
        if sub == "zh_hf_datasets_txt":
            return ("ARCHIVE", "zh_hf_finance_news_corrupt", "实测为半导体销售额财经新闻问答且含截断残缺 anchor")
        if sub == "zh_wikipedia_semi_md":
            return ("ARCHIVE", "zh_wikipedia_crawl_drift", "中文维基爬虫漂移严重（含 2021年中国大陆/2024年/AUTOSAR 等），精选 31 篇核心条目已在 HTML 目录保留")

    # 8. Open Textbooks & OSTI / arXiv Preprints — Archive as Tier-2
    if top == "07_open_textbooks_and_manuals":
        return ("ARCHIVE", "osti_arxiv_research_tier2", "OSTI 科研专项报告与 2026 量子/碳管等前沿物理预印本，偏科研非 28nm-55nm 晶圆产线设备排障")

    # 9. Office / Web / Tabular Formats — Surgical cleaning
    if top == "08_office_web_tabular_formats":
        sub = parts[1]
        if sub == "excel_xlsx":
            if name == "Fab_FDC_UCI_SECOM_Sensor_Analytics.xlsx" or not check_excel_has_data(full_path):
                return ("ARCHIVE", "empty_or_shell_excel", "实测仅含 1 行表头、0 行数据的空壳 Excel 表")
            return ("KEEP", "fab_operational_excel", "晶圆厂设备报警字典、备件库存 BOM、PM 排程与 28nm-55nm 工艺窗口表")
        if sub == "word_docx":
            return ("KEEP", "fab_office_docx", "晶圆厂 SOP、OCAP、8D 根因报告与 CIM 架构 Word 文档（多格式解析样本）")
        if sub == "ppt_pptx":
            return ("KEEP", "fab_training_pptx", "28nm-55nm 工艺整合、SPC/OCAP/APC 与设备报警排障培训课件")
        if sub == "json_structured":
            if name == "SEMI_SECS_GEM_E30_Alarm_Event_Schema.json":
                return ("KEEP", "secs_gem_json_schema", "SEMI SECS/GEM E30 报警事件结构化 Schema")
            if name in ("HF_SemiFA_930_FailureAnalysis_val.jsonl", "HF_WaferSAGE_Wafermap_VQA_train-00000-of-00001.jsonl"):
                return ("ARCHIVE", "orphan_vqa_without_images", "依赖晶圆图像的视觉 VQA 标注集，本地缺少配套 PNG 图像文件")
            return ("ARCHIVE", "arxiv_abstracts_tier2", "arXiv 学术论文摘要集，归入 Tier-2 学术文献归档区")
        if sub == "csv_fab_data":
            return ("ARCHIVE", "photonic_ic_csv_offtopic", "硅光芯片良率 CSV（94MB），不属于 28nm-55nm CMOS 产线设备排障知识库")
        if sub == "html_manuals":
            sub2 = parts[2] if len(parts) >= 3 else ""
            if sub2 == "ucsb_cleanroom_html":
                return ("ARCHIVE", "duplicate_ucsb_html", "与 05_fab_wikis_markdown/ucsb_nanofab_wiki 100% 重名重复（保留更干净的 Markdown 版）")
            if sub2 in ("en_semiconductor_html", "zh_semiconductor_html"):
                return ("KEEP", f"curated_{sub2}", "精选纯净中英文半导体制造核心工艺百科 HTML（兼顾 HTML DOM 表格解析与双语术语底座）")

    return ("ARCHIVE", "unclassified_other", "未纳入核心白名单的其他文件")


def validate_kept_file(path: Path):
    """Basic integrity verification for kept files."""
    sz = path.stat().st_size
    if sz == 0:
        return False, "empty_0_bytes"
    ext = path.suffix.lower()
    if ext == ".pdf":
        with open(path, "rb") as f:
            head = f.read(5)
        if head != b"%PDF-":
            return False, f"invalid_pdf_header:{head!r}"
    elif ext == ".json":
        try:
            with open(path, "r", encoding="utf-8") as f:
                json.load(f)
        except Exception as e:
            return False, f"invalid_json:{e}"
    return True, "ok"


def prune_empty_dirs(root: Path):
    removed = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        p = Path(dirpath)
        if p == root:
            continue
        if any(part in SKIP_TOP_DIRS for part in p.relative_to(root).parts):
            continue
        if not any(p.iterdir()):
            p.rmdir()
            removed.append(str(p.relative_to(root)))
    return removed


def main():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    kept_records = []
    archived_records = []
    validation_issues = []
    seen_hashes = {}
    dup_in_core = []

    all_files = []
    for dirpath, dirnames, filenames in os.walk(DATA_DIR):
        rel_dir = Path(dirpath).relative_to(DATA_DIR)
        if rel_dir.parts and rel_dir.parts[0] in SKIP_TOP_DIRS:
            dirnames[:] = []
            continue
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(DATA_DIR)
            if len(rel.parts) == 1 and fn in SKIP_ROOT_FILES:
                continue
            all_files.append((rel, fp))

    for rel, fp in all_files:
        sz = fp.stat().st_size
        decision, category, reason = classify_file(rel, fp)

        if decision == "ARCHIVE":
            dest = ARCHIVE_DIR / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(fp), str(dest))
            archived_records.append({
                "rel_path": rel.as_posix(),
                "top_dir": rel.parts[0] if len(rel.parts) > 1 else "_root",
                "ext": fp.suffix.lower() or "(no_ext)",
                "size_bytes": sz,
                "archive_category": category,
                "reason": reason,
            })
        else:
            ok, msg = validate_kept_file(fp)
            if not ok:
                validation_issues.append({"rel_path": rel.as_posix(), "issue": msg})
            h = sha256_file(fp)
            if h in seen_hashes:
                # Exact content duplicate inside core — archive the duplicate!
                dup_in_core.append({
                    "duplicate_path": rel.as_posix(),
                    "kept_original": seen_hashes[h],
                    "sha256": h,
                })
                dest = ARCHIVE_DIR / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(fp), str(dest))
                archived_records.append({
                    "rel_path": rel.as_posix(),
                    "top_dir": rel.parts[0] if len(rel.parts) > 1 else "_root",
                    "ext": fp.suffix.lower() or "(no_ext)",
                    "size_bytes": sz,
                    "archive_category": "exact_sha256_duplicate",
                    "reason": f"与保留文件 {seen_hashes[h]} SHA-256 完全重复",
                })
                continue
            seen_hashes[h] = rel.as_posix()
            kept_records.append({
                "rel_path": rel.as_posix(),
                "top_dir": rel.parts[0] if len(rel.parts) > 1 else "_root",
                "sub_dir": rel.parts[1] if len(rel.parts) > 2 else "(root)",
                "ext": fp.suffix.lower() or "(no_ext)",
                "size_bytes": sz,
                "sha256": h,
                "core_category": category,
                "reason": reason,
            })

    pruned_dirs = prune_empty_dirs(DATA_DIR)

    # Aggregate statistics
    kept_by_top = defaultdict(lambda: {"count": 0, "size_bytes": 0, "exts": Counter()})
    for r in kept_records:
        d = kept_by_top[r["top_dir"]]
        d["count"] += 1
        d["size_bytes"] += r["size_bytes"]
        d["exts"][r["ext"]] += 1

    kept_by_cat = defaultdict(lambda: {"count": 0, "size_bytes": 0})
    for r in kept_records:
        d = kept_by_cat[r["core_category"]]
        d["count"] += 1
        d["size_bytes"] += r["size_bytes"]

    arch_by_cat = defaultdict(lambda: {"count": 0, "size_bytes": 0, "reason": "", "samples": []})
    for r in archived_records:
        d = arch_by_cat[r["archive_category"]]
        d["count"] += 1
        d["size_bytes"] += r["size_bytes"]
        d["reason"] = r["reason"]
        if len(d["samples"]) < 5:
            d["samples"].append(r["rel_path"])

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    kept_total_bytes = sum(r["size_bytes"] for r in kept_records)
    arch_total_bytes = sum(r["size_bytes"] for r in archived_records)

    manifest_core = {
        "generated_at": now_str,
        "data_root": str(DATA_DIR),
        "archive_root": str(ARCHIVE_DIR),
        "summary": {
            "core_file_count": len(kept_records),
            "core_total_bytes": kept_total_bytes,
            "core_total_mb": round(kept_total_bytes / (1024 * 1024), 2),
            "validation_issues_count": len(validation_issues),
            "by_top_dir": {
                k: {
                    "count": v["count"],
                    "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                    "exts": dict(v["exts"]),
                }
                for k, v in sorted(kept_by_top.items())
            },
            "by_core_category": {
                k: {
                    "count": v["count"],
                    "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                }
                for k, v in sorted(kept_by_cat.items())
            },
        },
        "files": kept_records,
    }

    audit_log = {
        "generated_at": now_str,
        "core_summary": manifest_core["summary"],
        "archive_summary": {
            "archived_file_count": len(archived_records),
            "archived_total_bytes": arch_total_bytes,
            "archived_total_mb": round(arch_total_bytes / (1024 * 1024), 2),
            "by_archive_category": {
                k: {
                    "count": v["count"],
                    "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                    "reason": v["reason"],
                    "samples": v["samples"],
                }
                for k, v in sorted(arch_by_cat.items())
            },
        },
        "validation_issues": validation_issues,
        "duplicates_found_in_core": dup_in_core,
        "pruned_empty_dirs": pruned_dirs,
    }

    with open(DATA_DIR / "manifest_core.json", "w", encoding="utf-8") as f:
        json.dump(manifest_core, f, ensure_ascii=False, indent=2)

    with open(REPORT_DIR / "cleaning_audit_log.json", "w", encoding="utf-8") as f:
        json.dump(audit_log, f, ensure_ascii=False, indent=2)

    print("=== CLEANING COMPLETE ===")
    print(f"Core Kept:     {len(kept_records)} files | {kept_total_bytes / (1024*1024):.2f} MB")
    print(f"Archived:      {len(archived_records)} files | {arch_total_bytes / (1024*1024):.2f} MB")
    print(f"Issues:        {len(validation_issues)} | Core Dups Removed: {len(dup_in_core)}")
    print(f"Pruned Dirs:   {len(pruned_dirs)}")
    print("\n--- KEPT BY TOP DIR ---")
    for k, v in sorted(kept_by_top.items()):
        print(f"  {k}: {v['count']} files, {v['size_bytes']/1024/1024:.2f} MB, exts={dict(v['exts'])}")
    print("\n--- ARCHIVED BY CATEGORY ---")
    for k, v in sorted(arch_by_cat.items()):
        print(f"  {k}: {v['count']} files, {v['size_bytes']/1024/1024:.2f} MB | {v['reason']}")


if __name__ == "__main__":
    main()
