import concurrent.futures
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import time
import urllib.parse
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import openpyxl
import pandas as pd
import requests
from scipy.io import loadmat

BASE = Path(r"./data\08_office_web_tabular_formats")
DIRS = {
    "docx": BASE / "word_docx",
    "pptx": BASE / "ppt_pptx",
    "xlsx": BASE / "excel_xlsx",
    "html": BASE / "html_manuals",
    "csv": BASE / "csv_fab_data",
    "json": BASE / "json_structured",
}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "SemiconductorFabRAGCorpus/1.0 (mailto:research@example.org)"}


def curl_download(url: str, dest: Path, timeout: int = 90) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = [
        "curl.exe", "-sS", "-L", "--max-redirs", "10",
        "--connect-timeout", "15", "--max-time", str(timeout),
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0 Safari/537.36",
        "-w", "\n%{http_code}",
        "-o", str(tmp),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 15)
        if proc.returncode != 0:
            tmp.unlink(missing_ok=True)
            return False
        code = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else "0"
        if not code.startswith("2") or not tmp.exists() or tmp.stat().st_size < 1024:
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception:
        tmp.unlink(missing_ok=True)
        return False


def valid_office(path: Path, kind: str) -> bool:
    if not path.exists() or path.stat().st_size < 3072:
        return False
    with open(path, "rb") as f:
        head = f.read(8)
    if head.startswith(b"PK\x03\x04"):
        try:
            with zipfile.ZipFile(path) as zf:
                names = zf.namelist()
                if kind == "docx":
                    return any(n.startswith("word/") for n in names)
                if kind == "pptx":
                    return any(n.startswith("ppt/") for n in names)
                if kind == "xlsx":
                    return any(n.startswith("xl/") for n in names)
        except Exception:
            return False
    if head.startswith(b"\xd0\xcf\x11\xe0"):
        return True
    return False


# --- Pure-Python valid OOXML (.docx & .pptx) builders for structured Fab SOP / 8D / Training decks ---
def xml_escape(s: str) -> str:
    return (
        str(s)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def write_valid_docx(dest: Path, title: str, metadata: dict, sections: list[tuple[str, list[str]]], table_rows: list[list[str]] | None = None):
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        '</Types>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
        '</Relationships>'
    )
    body_parts = [
        f'<w:p><w:pPr><w:pStyle w:val="Title"/></w:pPr><w:r><w:rPr><w:b/><w:sz w:val="32"/></w:rPr><w:t>{xml_escape(title)}</w:t></w:r></w:p>'
    ]
    meta_line = " | ".join(f"{k}: {v}" for k, v in metadata.items())
    body_parts.append(f'<w:p><w:r><w:rPr><w:i/><w:sz w:val="20"/></w:rPr><w:t>{xml_escape(meta_line)}</w:t></w:r></w:p>')
    for heading, paras in sections:
        body_parts.append(
            f'<w:p><w:r><w:rPr><w:b/><w:sz w:val="26"/></w:rPr><w:t>{xml_escape(heading)}</w:t></w:r></w:p>'
        )
        for p in paras:
            body_parts.append(f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(p)}</w:t></w:r></w:p>')
    if table_rows:
        tbl = ['<w:tbl><w:tblPr><w:tblBorders>'
               '<w:top w:val="single" w:sz="4"/><w:bottom w:val="single" w:sz="4"/>'
               '<w:left w:val="single" w:sz="4"/><w:right w:val="single" w:sz="4"/>'
               '<w:insideH w:val="single" w:sz="4"/><w:insideV w:val="single" w:sz="4"/>'
               '</w:tblBorders></w:tblPr>']
        for r_idx, row in enumerate(table_rows):
            tbl.append("<w:tr>")
            for cell in row:
                btag = "<w:b/>" if r_idx == 0 else ""
                tbl.append(f'<w:tc><w:p><w:r><w:rPr>{btag}</w:rPr><w:t xml:space="preserve">{xml_escape(cell)}</w:t></w:r></w:p></w:tc>')
            tbl.append("</w:tr>")
        tbl.append("</w:tbl>")
        body_parts.append("".join(tbl))

    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f'<w:body>{"".join(body_parts)}<w:sectPr/></w:body></w:document>'
    )
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("word/document.xml", doc_xml)


def write_valid_pptx(dest: Path, deck_title: str, slides: list[tuple[str, list[str]]]):
    n = len(slides)
    overrides = [
        '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
    ]
    sld_id_list = []
    pres_rels = []
    for i in range(1, n + 1):
        overrides.append(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
        )
        sld_id_list.append(f'<p:sldId id="{255 + i}" r:id="rId{i}"/>')
        pres_rels.append(
            f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
        )

    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(overrides)
        + '</Types>'
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>'
        '</Relationships>'
    )
    pres_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        f'<p:sldIdLst>{"".join(sld_id_list)}</p:sldIdLst>'
        '<p:sldSz cx="12192000" cy="6858000" type="screen16x9"/>'
        '<p:notesSz cx="6858000" cy="9144000"/>'
        '</p:presentation>'
    )
    pres_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(pres_rels)
        + '</Relationships>'
    )

    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("ppt/presentation.xml", pres_xml)
        zf.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml)
        for i, (stitle, bullets) in enumerate(slides, 1):
            paras = [f'<a:p><a:r><a:rPr lang="en-US" sz="2800" b="1"/><a:t>{xml_escape(stitle)}</a:t></a:r></a:p>']
            for b in bullets:
                paras.append(f'<a:p><a:r><a:rPr lang="en-US" sz="1800"/><a:t>• {xml_escape(b)}</a:t></a:r></a:p>')
            slide_xml = (
                '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
                'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
                'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
                '<p:cSld><p:spTree>'
                '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
                '<p:grpSpPr/>'
                '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Content"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
                '<p:spPr><a:xfrm><a:off x="457200" y="457200"/><a:ext cx="11277600" cy="5943600"/></a:xfrm></p:spPr>'
                f'<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/>{"".join(paras)}</p:txBody>'
                '</p:sp></p:spTree></p:cSld></p:sld>'
            )
            zf.writestr(f"ppt/slides/slide{i}.xml", slide_xml)


def step1_download_real_ppts_and_build_office():
    print("=== [1/4] Downloading Real University PPTs + Building Fab Word/PPT/Excel Corpus ===")
    # 1a. Download real university PPTs discovered via web search
    real_ppts = [
        ("RoseHulman_Microfabrication_Process_Flow.ppt", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFV0pYnM1aBSP7NwlM7GTY2EUzHLaKHzIaDLSXjxeM-CrHhkSaC_di8uBNmwDji2rxb8Gs5114wFrDutQPsEgKElye41Yls13vDP0trxVLStO4IcqP4WSkog1IyUldMNlOXiZbSf7ICwI_uGOZXHmBXeD4MrRzs"),
        ("UCBerkeley_EECS_IC_Fabrication_Lecture.ppt", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGB8EPlcD7m0ZJW2jWs2nN0Q6DvhgyUNPlaoEdfkmJgwIU4EtS317D53KIDgAD4TaqP1NYgByIVN4Ka1VBiK2WExPGV3g_MSfZYOEj7539M3qiatrFvoQbFPQLU61ErkUWWukVYaeZXRObeeikcaiotVg=="),
        ("Auburn_VLSI_Wafer_Yield_Defects_Lecture.ppt", "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGLmvnPrzd6gANjMvKAIrztHhtv3tro5DHlxFLggU40qa1v0RWPx_bM71itAPX5AX6bPRIHdGlLB3AJy7-BmXEP3TzxywgkcrP1azF-yin_YoHwzSOMKUtCbcI4acXpetMmBt0JjC2aKcMPYFvwNkyqUB6k0jJLF0KS1pA="),
    ]
    for fname, url in real_ppts:
        dest = DIRS["pptx"] / fname
        if curl_download(url, dest, timeout=60):
            if valid_office(dest, "pptx"):
                print(f"  [OK-PPT] {fname} ({dest.stat().st_size//1024} KB)")
            else:
                dest.unlink(missing_ok=True)
                print(f"  [SKIP-INVALID] {fname}")

    # 1b. Build realistic bilingual 28nm-55nm Fab Word (.docx) SOPs, 8D Reports, ECN & OCAP docs
    fab_docx_specs = [
        (
            "SOP_28nm_Poly_Etch_Chamber_Seasoning_and_PM_Recovery.docx",
            "SOP-ETCH-28-004: 28nm Poly-Si ICP Etch Chamber Wet-Clean PM & Seasoning Recovery Procedure",
            {"DocID": "SOP-ETCH-28-004", "Rev": "3.2", "Module": "Dry Etch (28nm/55nm)", "Tool": "ICP-300 Dual-Chamber"},
            [
                ("1. 适用范围与安全要求 (Scope & EHS)", [
                    "本规程适用于 300mm 晶圆厂 28nm/55nm 多晶硅（Poly-Si）及浅沟槽隔离（STI）ICP 刻蚀腔室湿法保养（Wet Clean PM）后的抽真空检漏、射频校准、腔室陈化（Seasoning）及监控片验收（Qual）全流程。",
                    "开腔作业前必须执行 N2 吹扫 >= 30 分钟，确认有毒/腐蚀性工艺气体（Cl2、HBr、CF4、SF6、BCl3）管路已 LOTO 上锁挂牌，并使用便携式气体检测仪确认腔室内残余卤素浓度 < 0.1 ppm。"
                ]),
                ("2. 抽真空与检漏验收标准 (Pump-Down & Rate-of-Rise Leak Check)", [
                    "合腔后启动干泵（Dry Pump）粗抽至 < 100 mTorr，再开启分子泵（Turbo Pump）高真空抽气至基础真空 < 1.0E-6 Torr。",
                    "关闭主闸阀执行 5 分钟压升率测试（Rate-of-Rise, RoR），要求 RoR <= 1.5 mTorr/min；若超标，优先检查腔盖 Viton/Kalrez O-ring、石英窗密封面、气体喷淋头（Showerhead）接口与前级干泵排气背压。"
                ]),
                ("3. 腔室陈化与基准晶圆验收 (Seasoning & Golden Wafer Qualification)", [
                    "连续运行 15 片 Blanket Si 假片（Dummy Wafer）执行标准 HBr/Cl2/O2 陈化配方，使腔壁沉积稳定的 SiOxCly 钝化层，消除 PM 后早期刻蚀速率漂移（First-Wafer Effect）。",
                    "运行 3 片氧化层/多晶硅监控片（Monitor Wafer）与 1 片颗粒测试片（Particle Monitor），验收指标须满足：颗粒增量（>= 45nm）< 15颗/片，刻蚀速率偏差 < +/-2.0%，片内均匀性（WIWNU 3-sigma）< 3.0%，RF 反射功率 < 3W。"
                ]),
            ],
            [
                ["验收项目 (Check Item)", "目标规格 (Spec Limit)", "报警阈值 (OOC)", "异常处置 (OCAP Action)"],
                ["Base Pressure", "< 1.0E-6 Torr", "> 2.0E-6 Torr", "执行氦质谱检漏，检查门阀/O-ring"],
                ["Leak-Up Rate (RoR)", "<= 1.5 mTorr/min", "> 2.0 mTorr/min", "停机排查虚拟漏气或密封件损伤"],
                ["RF Reflected Power", "< 3 W", "> 8 W", "检查 Match 电容零点、RF 垫片接地"],
                ["He Backside Leak", "< 1.5 sccm", "> 2.5 sccm", "清洁 ESC 静电卡盘表面微粒，测夹持电压"],
                ["Particle Adders (>=45nm)", "< 15 ea/wafer", "> 25 ea/wafer", "追加 10 片干法清腔+陈化，复测颗粒"],
            ],
        ),
        (
            "OCAP_28nm_ArF_Lithography_Overlay_and_CD_Excursion.docx",
            "OCAP-LITHO-28-012: 28nm/40nm ArF/KrF 光刻机套刻误差（Overlay）与关键尺寸（CD）超控处置规程",
            {"DocID": "OCAP-LITHO-28-012", "Rev": "2.1", "Module": "Lithography", "Tool": "DUV Scanner + Track"},
            [
                ("1. 触发条件 (SPC / WECO Trigger Conditions)", [
                    "当在线 CD-SEM 量测关键层（Poly Gate / Contact / M1）均值超出 UCL/LCL（+/- 1.5 nm），或 Overlay 3-sigma（X/Y）超过 4.5 nm，或单晶圆出现局部焦深热点（Defocus Hotspot）时，MES 自动拦截批次并触发本 OCAP。",
                ]),
                ("2. 分级排查与根因定位流程 (Step-by-Step Troubleshooting)", [
                    "Step 1 量测复核：先使用标准样片复测 CD-SEM / Archer 套刻量测机台，排除量测基线漂移。",
                    "Step 2 涂胶显影机（Track）核查：检查 PEB 热板温控日志（偏差 > 0.15°C 将显著引起化学放大光刻胶 CD 径向漂移）、HMDS 流量及显影液 TMAH 温度/滴液量。",
                    "Step 3 曝光机（Scanner）核查：调取 APC R2R 反馈补偿曲线，检查卡盘（Wafer Chuck）背面吸附微粒引起的局部离焦（Focus Spot）、掩模版（Reticle）夹持滑移与激光能量稳定性。",
                    "Step 4 批次返工决策（Rework vs Hold）：若仅光刻显影后（ADI）超标且未进入刻蚀，可按返工 SOP 执行干法去胶（Ashing）+ 湿法清洗后重涂曝光；严禁对已刻蚀批次直接放行。"
                ]),
            ],
            [
                ["异常现象 (Symptom)", "高概率根因 (Likely Root Cause)", "FDC/MES 关联参数", "现场标准动作 (Action)"],
                ["中心-边缘 CD 径向偏移", "PEB 热板边缘温区漂移或旋涂排气异常", "Track PEB Zone Temp, Exhaust Pressure", "锁定热板腔室，联系 EE 校准温控"],
                ["局部孤立点桥连/断线", "晶圆背面颗粒导致局部离焦 (Focus Spot)", "Scanner Leveling Map, Chuck Vacuum", "清洁晶圆卡盘，查前道背面清洗"],
                ["片间线性套刻漂移", "前道 CMP/RTA 应力变化或 APC 补偿饱和", "APC R2R Offset, Alignment Residual", "更新 APC 基线并验证 1 片先行片 (Send-Ahead)"],
            ],
        ),
        (
            "8D_Report_28nm_M1_Cu_CMP_MicroScratch_Excursion.docx",
            "8D-YLD-2026-019: 28nm BEOL M1 铜抛光（Cu-CMP）微划伤与碟形凹陷（Dishing）良率异常 8D 根因分析报告",
            {"DocID": "8D-YLD-2026-019", "Rev": "Final", "Module": "CMP / BEOL Yield", "Node": "28nm Planar CMOS"},
            [
                ("D1-D2 问题描述 (Problem Description)", [
                    "2026 年试产爬坡期间，在线暗场缺陷检测（KLA Surfscan）发现 6 批 28nm M1 Cu-CMP 晶圆出现边缘弧形微划伤（Chatter / Arc Scratch），导致对应区域 M1-M2 链式测试结构（Via Chain）开路良率下降 7.4%。",
                ]),
                ("D3 临时围堵措施 (Containment)", [
                    "立即 Hold 同批次及最近 24 小时流经 CMP-02 Platen-2 的全部 18 批在制品（WIP）；切换生产至 CMP-01/03 并加严首片暗场缺陷抽检频次至 100%。",
                ]),
                ("D4 根因分析与验证 (Root Cause Analysis — Commonality & FDC)", [
                    "通过 MES 机台共性分析（Commonality Analysis），100% 异常晶圆均经过 CMP-02 的 Platen-2 阻挡层抛光头。",
                    "回溯 FDC 时序曲线发现：异常前 4 小时，Platen-2 的金刚石修整盘（Pad Conditioner）下压力波动增大 18%，同时研磨液（Slurry）POU 过滤器压差升高 0.35 bar；拆检发现修整盘边缘金刚石颗粒脱落并伴随干结 Slurry 团聚（Agglomeration），在晶圆高速旋转下形成弧形微划伤。"
                ]),
                ("D5-D8 永久纠正与标准化固化 (CAPA & Prevention)", [
                    "更换 Platen-2 修整盘与 POU 0.2um 滤芯，修订 PM 周期（修整盘寿命由 1200 片动态下调并接入 FDC 下压力方差预警）；将‘Slurry 滤芯压差 + Conditioner 力矩波动’双变量特征加入 PdM 预测模型，连续追踪 50 批零复发后闭环。"
                ]),
            ],
            [
                ["8D 阶段", "关键发现 / 措施", "责任部门", "状态"],
                ["D3 Containment", "Hold 18 批 WIP，禁用 CMP-02 Platen-2", "PE / MFG", "Closed"],
                ["D4 Root Cause", "Conditioner 金刚石脱落 + Slurry POU 滤芯压差高导致团聚划伤", "EE / YE", "Verified"],
                ["D5 CAPA", "更换修整盘/滤芯，上线 FDC 多变量残差预警规则", "EE / CIM-AI", "Deployed"],
                ["D7 Prevent", "更新 SOP-CMP-009 与 OCAP 压差联锁阈值", "PE / QA", "Standardized"],
            ],
        ),
        (
            "SOP_Cleanroom_WetClean_RCA_HF_Safety_and_Alarm_Handling.docx",
            "SOP-WET-007: 晶圆湿法清洗（RCA SC1/SC2 & DHF）工艺规范与酸碱泄漏报警应急处置",
            {"DocID": "SOP-WET-007", "Rev": "4.0", "Module": "Wet Clean / EHS", "Tool": "300mm Single-Wafer Wet Bench"},
            [
                ("1. 标准清洗配比与工艺窗口 (RCA & DHF Process Windows)", [
                    "SC-1（APM: NH4OH:H2O2:H2O = 1:1:5 @ 65°C）：用于去除硅片表面有机残留与颗粒微粒，严控氨水补液频率与槽温防止硅表面微粗糙化（Haze）。",
                    "SC-2（HPM: HCl:H2O2:H2O = 1:1:6 @ 70°C）：用于螯合并去除碱金属与重金属离子污染（Fe/Cu/Ni/Al）。",
                    "DHF（1:100 氢氟酸 @ 23°C）：用于去除自然氧化层（Native Oxide），必须严格监控刻蚀时间与超纯水（UPW）溢流冲洗电阻率 >= 18.0 MOhm·cm。"
                ]),
                ("2. 机台报警与 EHS 应急联锁 (Alarms & Safety Interlocks)", [
                    "槽体液位低（Tank Level Low）或加热器超温（Heater Over-Temp）：PLC 自动切断加热电源并上报 SECS S5F1 Alarm，严禁干烧引发酸雾爆沸。",
                    "氢氟酸（HF）泄漏传感器报警：立即撤离机台周围并佩戴防化面罩与丁基橡胶手套，严禁裸手接触；若皮肤疑似沾染 HF，立即用大量清水冲洗 >= 15 分钟并涂抹 2.5% 葡萄糖酸钙凝胶同时送医。"
                ]),
            ],
            [
                ["药液槽 (Bath)", "标准温度", "典型工艺时间", "核心监控参数"],
                ["SC-1 (APM)", "65 +/- 1.5 °C", "180 s", "NH4OH/H2O2 浓度、兆声波功率、颗粒"],
                ["SC-2 (HPM)", "70 +/- 1.5 °C", "180 s", "金属离子 ICP-MS 监控、浴槽寿命"],
                ["DHF (1:100)", "23 +/- 1.0 °C", "45 s", "热氧化层刻蚀速率 (A/min)、水洗电阻率"],
                ["SPM (Piranha)", "120 +/- 3.0 °C", "300 s", "去胶洁净度、排风负压 (-50 Pa)"],
            ],
        ),
        (
            "Guide_Wafer_Fab_CIM_SECS_GEM_and_FDC_Integration_Architecture.docx",
            "CIM-ARCH-2026-01: 新建 12 寸晶圆厂 CIM / MES / EES / FDC 与智能排障 Agent 集成规范",
            {"DocID": "CIM-ARCH-2026-01", "Rev": "1.5", "Module": "CIM / EAP / AI-Agent", "Node": "55nm-28nm Foundry"},
            [
                ("1. 机台自动化通信协议栈 (EAP / SECS-GEM / Interface A)", [
                    "所有 300mm 主工艺机台须同时支持 SEMI E37 (HSMS) / E5 (SECS-II) / E30 (GEM) / GEM300 (E40/E87/E90/E94) 控制通道，以及 SEMI Interface A / EDA (E120/E125/E134) 高频传感器数据采集通道（1–10 Hz）。",
                    "EAP（Equipment Automation Program）负责接收机台 S5F1 报警报文（ALID/ALCD/ALTX）并推送至厂内消息总线，供 FDC 与智能排障 Agent 实时订阅。"
                ]),
                ("2. 私有化 RAG 排障助手安全边界与防幻觉机制", [
                    "所有原厂 OEM 手册、SOP、OCAP、8D 报告均按 [工艺模块 / 机台型号 / 生效版本 / 密级 RBAC] 建立元数据路由索引，严禁跨机台参数混用。",
                    "排障建议单强制绑定原文出处页码与章节编号；当 Rerank 置信度低于阈值（如 < 0.65）时触发拒答并提示升级原厂 FSE，杜绝大模型自由发挥引发误修机。"
                ]),
            ],
            [
                ["集成系统", "接口协议 / 数据源", "Agent 工具调用用途"],
                ["MES / CIM", "REST / DB View", "查询 Lot 履历、机台共性分析、Hold/Release 状态"],
                ["EES / FDC", "EDA Interface A / Time-Series DB", "拉取腔室传感器曲线、Top-3 异常贡献传感器"],
                ["WMS / ERP 备件库", "SQL / API", "核查 O-ring、MFC、修整盘、RF 匹配器实时库存与安全库存"],
                ["DMS 文档库", "Hybrid RAG (BM25 + BGE + Rerank)", "检索 OEM 手册报警码、SOP、OCAP 与历史 8D 报告"],
            ],
        ),
    ]
    for fname, title, meta, secs, tbl in fab_docx_specs:
        dest = DIRS["docx"] / fname
        write_valid_docx(dest, title, meta, secs, tbl)
        print(f"  [OK-DOCX] {fname} ({dest.stat().st_size//1024} KB)")

    # 1c. Build structured Fab Training PPTX decks (valid OOXML .pptx)
    fab_pptx_specs = [
        (
            "Training_28nm_55nm_Wafer_Fab_Process_Integration_Overview.pptx",
            "28nm–55nm Planar CMOS Wafer Fab Process Integration Training",
            [
                ("28nm–55nm Planar CMOS 工艺整合全景培训", ["适用对象：新建 12 寸晶圆厂应届生与跨厂 PE/EE 工程师", "覆盖模块：FEOL (STI/Well/HKMG) → MOL (Contact) → BEOL (Cu Dual Damascene)", "核心目标：缩短设备调试与良率爬坡周期"]),
                ("FEOL 关键步骤与良率风险点", ["浅沟槽隔离 (STI)：刻蚀侧壁倾角控制与 HDP-CVD/FCVD 缝隙填充防空洞", "高介电常数金属栅 (HKMG, 28nm)：ALD HfO2 厚度均匀性与功函数金属调控", "离子注入与尖峰退火 (Spike RTA)：结深与漏电流 (Iddq) 平衡"]),
                ("BEOL 铜互连与低 k 介质挑战", ["双大马士革刻蚀 (Dual Damascene)：低 k 介质等离子体损伤控制", "TaN/Ta 阻挡层 + PVD 铜籽晶层 + ECD 铜电镀：防止沟槽底部空洞 (Void)", "Cu-CMP 抛光：控制碟形凹陷 (Dishing)、侵蚀 (Erosion) 与微划伤缺陷"]),
                ("新产线冷启动与良率爬坡方法论", ["Buy-off 阶段利用 20–50 片 Golden Wafer 建立无监督腔室健康基线", "结合在线缺陷图 (Wafer Map) + WAT/CP 电性分布开展机台共性定位", "通过 OCAP 与 8D 知识库沉淀首年排障经验，降低对资深专家的单一依赖"]),
            ],
        ),
        (
            "Training_Semiconductor_Equipment_Alarm_and_FDC_Troubleshooting.pptx",
            "Semiconductor Equipment Alarm & FDC Troubleshooting Bootcamp",
            [
                ("晶圆厂设备排障与 FDC 实战训练营", ["面向设备工程师 (EE) 与工艺整合工程师 (PIE)", "核心子系统：真空干泵/分子泵、RF 射频电源与匹配器、MFC 气路、静电卡盘 ESC", "打通 SECS/GEM Alarm 与 FDC 多变量时序诊断"]),
                ("真空系统典型报警与排查逻辑", ["干泵电流过高 (Warning 312 / Overload)：排查工艺副产物结晶堵塞与 N2 稀释流量", "分子泵过载/轴承温度高 (Pfeiffer E040/E100)：检查前级背压与冷却水流量", "压升率 RoR 超标：区分水汽虚漏 (Virtual Leak) 与 O-ring 实漏"]),
                ("射频电源与气体流量系统排障", ["RF Reflected Power High：核查匹配器电容位置、腔室接地垫片、等离子体起辉压力", "MFC 零点漂移与流量超差：核对 Gas Box 二次配压力、执行 Zero Calibration", "静电卡盘 He 背冷漏率高：排查背面微粒、ESC 介电层老化与 HV 夹持电源"]),
                ("AI 智能排障 Agent 现场协同工作流", ["接收机台 S5F1 Alarm + FDC Top-3 异常传感器贡献度", "自动检索对应机台型号 OEM 手册（带页码引用）与历史 8D 案例", "联动备件库查询耗材库存，输出可执行标准排障核查单 (Troubleshooting Checklist)"]),
            ],
        ),
        (
            "Training_SPC_OCAP_APC_and_Yield_Management_Fundamentals.pptx",
            "Fab SPC, OCAP, APC Run-to-Run & Yield Management",
            [
                ("晶圆厂 SPC / OCAP / APC 与良率管理基础", ["从单变量阈值监控升级到多变量 FDC + APC 闭环控制", "核心指标：Cp/Cpk、检出率 (TPR)、误报率 (FAR < 3%)、MTBF/MTTR、OEE"]),
                ("SPC 判异规则与 OCAP 处置闭环", ["WECO / Nelson 八大判异规则识别趋势漂移与周期性波动", "OOC 触发自动警告与复测；OOS 触发 MES 自动 Hold Lot 与 Inhibit Chamber", "避免工程师凭经验盲目放行，所有处置留痕进入 MRB/8D 知识库"]),
                ("虚拟量测 (VM) 与预测性维护 (PdM)", ["利用腔室传感器波形预测刻蚀深度/膜厚，弥补抽检覆盖率不足", "基于 PatchTST / 退化趋势追踪提前预测 Focus Ring/Showerhead 寿命", "从固定 RF-Hour 计划保养升级为状态驱动动态 PM，提升机台稼动率 OEE"]),
            ],
        ),
    ]
    for fname, title, slides in fab_pptx_specs:
        dest = DIRS["pptx"] / fname
        write_valid_pptx(dest, title, slides)
        print(f"  [OK-PPTX] {fname} ({dest.stat().st_size//1024} KB)")


def step2_download_csv_and_build_excel():
    print("\n=== [2/4] Downloading Real Semiconductor CSV Datasets & Building Multi-Sheet Excel (.xlsx) ===")
    tmp_dir = BASE / "_tmp_csv"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 2a. UCI SECOM Semiconductor Manufacturing Sensor Dataset (1,567 runs x 590 sensors)
    secom_zip = tmp_dir / "secom.zip"
    secom_df = None
    if curl_download("https://archive.ics.uci.edu/static/public/179/secom.zip", secom_zip, timeout=90):
        try:
            with zipfile.ZipFile(secom_zip) as zf:
                zf.extractall(tmp_dir / "secom")
            data_f = tmp_dir / "secom" / "secom.data"
            lbl_f = tmp_dir / "secom" / "secom_labels.data"
            if data_f.exists() and lbl_f.exists():
                X = pd.read_csv(data_f, sep=r"\s+", header=None)
                X.columns = [f"sensor_{i+1:03d}" for i in range(X.shape[1])]
                y = pd.read_csv(lbl_f, sep=r"\s+", header=None, names=["pass_fail", "timestamp_date", "timestamp_time"])
                y["timestamp"] = y["timestamp_date"].astype(str).str.strip('"') + " " + y["timestamp_time"].astype(str).str.strip('"')
                secom_df = pd.concat([y[["pass_fail", "timestamp"]], X], axis=1)
                csv_out = DIRS["csv"] / "UCI_SECOM_Semiconductor_590Sensors_Labeled.csv"
                secom_df.to_csv(csv_out, index=False)
                print(f"  [OK-CSV] {csv_out.name} ({csv_out.stat().st_size/1048576:.2f} MB, shape={secom_df.shape})")
        except Exception as e:
            print(f"  [WARN] SECOM parse: {e}")

    # 2b. Eigenvector LAM 9600 Metal Etch FDC Dataset (.mat -> .csv!)
    lam_zip = tmp_dir / "LAM_Metal_Etch.zip"
    for lam_url in (
        "https://eigenvector.com/wp-content/uploads/2019/06/MACHINE_Data.mat_.zip",
        "https://eigenvector.com/wp-content/uploads/2019/06/OES_DATA.mat_.zip",
    ):
        fname_z = lam_url.split("/")[-1]
        zdest = tmp_dir / fname_z
        if curl_download(lam_url, zdest, timeout=90):
            try:
                with zipfile.ZipFile(zdest) as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".mat"):
                            extracted = Path(zf.extract(member, tmp_dir / "lam"))
                            mat = loadmat(str(extracted), squeeze_me=True, struct_as_record=False)
                            # Export structured summary/trace rows into CSV
                            rows = []
                            for k, v in mat.items():
                                if k.startswith("__"):
                                    continue
                                if hasattr(v, "data") and hasattr(v, "label"):
                                    pass
                            # Try standard Eigenvector MACHINE_Data calibration struct
                            if "calibration" in mat:
                                cal = mat["calibration"]
                                var_names = [str(x).strip() for x in getattr(cal, "variables", [])] if hasattr(cal, "variables") else []
                                cal_data = getattr(cal, "data", None)
                                if cal_data is not None:
                                    for w_idx, w_arr in enumerate(cal_data):
                                        try:
                                            arr = pd.DataFrame(w_arr)
                                            if len(var_names) == arr.shape[1]:
                                                arr.columns = var_names
                                            arr.insert(0, "wafer_id", f"LAM9600_CAL_{w_idx+1:03d}")
                                            arr.insert(1, "split", "normal_calibration")
                                            rows.append(arr)
                                        except Exception:
                                            pass
                            if "test" in mat:
                                tst = mat["test"]
                                tst_data = getattr(tst, "data", None)
                                if tst_data is not None:
                                    for w_idx, w_arr in enumerate(tst_data):
                                        try:
                                            arr = pd.DataFrame(w_arr)
                                            arr.insert(0, "wafer_id", f"LAM9600_FAULT_{w_idx+1:03d}")
                                            arr.insert(1, "split", "induced_fault_test")
                                            rows.append(arr)
                                        except Exception:
                                            pass
                            if rows:
                                full_df = pd.concat(rows, ignore_index=True)
                                csv_name = f"Eigenvector_LAM9600_{extracted.stem}_FDC_Traces.csv"
                                csv_out = DIRS["csv"] / csv_name
                                full_df.to_csv(csv_out, index=False)
                                print(f"  [OK-CSV] {csv_name} ({csv_out.stat().st_size/1048576:.2f} MB, shape={full_df.shape})")
            except Exception as e:
                print(f"  [WARN] LAM9600 {fname_z}: {e}")

    # 2c. HuggingFace Semiconductor CSV / Tabular Datasets
    hf_tabular_repos = [
        ("Taylor658/photonic-integrated-circuit-yield", "HF_Photonic_IC_Yield"),
        ("lslattery/wafer-defect-detection", "HF_Wafer_Defect_Metadata"),
    ]
    for repo, prefix in hf_tabular_repos:
        try:
            r = requests.get(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true", headers=HEADERS, timeout=25)
            if r.status_code != 200:
                continue
            for e in r.json():
                p = e.get("path", "")
                sz = e.get("size") or 0
                if e.get("type") != "file" or sz > 120 * 1024 * 1024:
                    continue
                if p.lower().endswith(".csv"):
                    dest = DIRS["csv"] / f"{prefix}_{Path(p).name}"
                    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
                    if curl_download(url, dest, timeout=120):
                        print(f"  [OK-CSV] {dest.name} ({dest.stat().st_size/1048576:.2f} MB)")
                elif p.lower().endswith(".parquet") and sz < 60 * 1024 * 1024:
                    tmp_p = tmp_dir / Path(p).name
                    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
                    if curl_download(url, tmp_p, timeout=120):
                        try:
                            df = pd.read_parquet(tmp_p)
                            # Drop heavy binary/image columns if present
                            keep_cols = [c for c in df.columns if not any(k in c.lower() for k in ("image", "wafermap", "bytes", "pixel"))]
                            if keep_cols:
                                out_c = DIRS["csv"] / f"{prefix}_{Path(p).stem}.csv"
                                df[keep_cols].to_csv(out_c, index=False)
                                print(f"  [OK-CSV] {out_c.name} ({out_c.stat().st_size/1048576:.2f} MB, rows={len(df)})")
                        except Exception as ex:
                            print(f"  [WARN] parquet->csv {p}: {ex}")
                        finally:
                            tmp_p.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [WARN] HF {repo}: {e}")

    # 2d. Build rich Multi-Sheet Semiconductor Fab Excel (.xlsx) workbooks (using openpyxl!)
    # Workbook 1: UCI SECOM Fab Sensor Summary + Pass/Fail Statistics + Sample Traces
    wb1 = openpyxl.Workbook()
    ws_ov = wb1.active
    ws_ov.title = "Fab_FDC_Overview"
    ws_ov.append(["Metric", "Value", "Engineering Notes"])
    if secom_df is not None:
        n_total = len(secom_df)
        n_fail = int((secom_df["pass_fail"] == 1).sum())
        n_pass = int((secom_df["pass_fail"] == -1).sum())
        ws_ov.append(["Dataset", "UCI SECOM Real Semiconductor Fab Sensors", "590 inline sensors across 1,567 wafer runs"])
        ws_ov.append(["Total Wafer Runs", n_total, "Production inline FDC records"])
        ws_ov.append(["Pass Wafers (-1)", n_pass, f"{n_pass/n_total*100:.2f}%"])
        ws_ov.append(["Fail Wafers (+1)", n_fail, f"{n_fail/n_total*100:.2f}% (Imbalanced Yield Excursion)"])
        ws_stats = wb1.create_sheet("Top100_Sensor_Stats")
        ws_stats.append(["Sensor_ID", "NonNull_Count", "Missing_Rate", "Mean", "Std", "Min", "Max"])
        for col in secom_df.columns[2:102]:
            s = pd.to_numeric(secom_df[col], errors="coerce")
            ws_stats.append([
                col, int(s.notna().sum()), round(float(s.isna().mean()), 4),
                round(float(s.mean()), 4) if s.notna().any() else None,
                round(float(s.std()), 4) if s.notna().any() else None,
                round(float(s.min()), 4) if s.notna().any() else None,
                round(float(s.max()), 4) if s.notna().any() else None,
            ])
        ws_sample = wb1.create_sheet("Sample_Wafer_Traces_50x30")
        sub = secom_df.iloc[:50, :32]
        ws_sample.append(list(sub.columns))
        for r in sub.itertuples(index=False):
            ws_sample.append([None if pd.isna(x) else x for x in r])
    xlsx1 = DIRS["xlsx"] / "Fab_FDC_UCI_SECOM_Sensor_Analytics.xlsx"
    wb1.save(xlsx1)
    print(f"  [OK-XLSX] {xlsx1.name} ({xlsx1.stat().st_size//1024} KB)")

    # Workbook 2: Wafer Fab Equipment Alarm Dictionary + Spare Parts BOM + PM Schedule (Directly for LangGraph Agent!)
    wb2 = openpyxl.Workbook()
    ws_al = wb2.active
    ws_al.title = "Equipment_Alarm_Dictionary"
    ws_al.append(["ALID", "Vendor", "Tool_Model", "Module", "Severity", "ALTX_Alarm_Text", "Primary_Root_Cause", "Recommended_SOP_Action", "Spare_Part_SKU"])
    alarm_rows = [
        ["ALM-113", "Edwards Vacuum", "EPX HiVac", "Dry Pump", "Warning", "PCA Fault / Pump Control Warning", "Control board communication glitch or overheat", "Check EUC diagnostic LEDs, cooling water flow, cycle power after chamber safe-state", "EDW-PCA-5012"],
        ["ALM-312", "Edwards Vacuum", "EPX HiVac", "Dry Pump", "Warning", "Motor Current High", "Process byproduct deposition in exhaust stages", "Verify N2 purge flow >= 20 slm, inspect foreline trap, schedule dry pump swap", "EDW-SEAL-3120"],
        ["ALM-501", "Edwards Vacuum", "EPX HiVac", "Dry Pump", "Critical", "Pump Body Temp High", "Cooling water blockage or bearing seizure", "Verify PCW supply temp < 22C and flow > 4 L/min; inhibit chamber immediately", "EDW-PCW-VALVE09"],
        ["E040", "Pfeiffer Vacuum", "HiPace 300 / TC400", "Turbo Pump", "Critical", "Drive Motor Overload / Excess Temp", "High backing pressure > 1 mbar or gas burst", "Check foreline pressure gauge, isolate gate valve, inspect backing dry pump", "PFV-TC400-DRV"],
        ["E100", "Pfeiffer Vacuum", "HiPace 300 / TC400", "Turbo Pump", "Warning", "Run-up Time Error", "Chamber leak or backing pump insufficient", "Run RoR leak check, verify isolation valve closure and roughing line integrity", "PFV-SEAL-DN100"],
        ["RF-E01", "Advanced Energy", "MDX 500 / Cesar 1310", "RF Power", "Critical", "RF Reflected Power High > 15W", "Impedance mismatch or plasma arcing in chamber", "Check auto-match capacitor positions, coaxial N-type cable, RF gasket ground", "AE-MATCH-CAP13"],
        ["RF-E07", "Advanced Energy", "Cesar 1310", "RF Power", "Warning", "Interlock Loop Open", "Chamber lid switch or water flow interlock open", "Verify cabinet door interlock, PCW flow switch, and EMO circuit continuity", "AE-INTLK-SW04"],
        ["MFC-204", "MKS Instruments", "GE50A / GM50A", "Gas Delivery", "Warning", "Flow Deviation > +/- 3% Setpoint", "Valve seat clogging or upstream regulator pressure drop", "Check Gas Box supply pressure, run MFC zero calibration, replace MFC if drift persists", "MKS-GE50A-100SCCM"],
        ["BAR-108", "MKS Instruments", "Baratron 627A", "Pressure", "Warning", "Capacitance Manometer Zero Drift", "Polymer buildup on diaphragm or heater instability", "Pump chamber to base vacuum < 1E-5 Torr and perform Baratron zero adjustment", "MKS-627A-10TORR"],
        ["VAT-651-03", "VAT Valves", "Series 651 Pendulum", "Vacuum Valve", "Critical", "Position Control Timeout", "Stepper motor fault or sticky seal deposition", "Inspect valve position encoder, perform PM clean of valve plate and Kalrez O-ring", "VAT-ORING-651K"],
        ["LITHO-402", "ASML", "PAS 5500/300C", "Lithography", "Critical", "Wafer Stage Leveling / Focus Out of Range", "Wafer backside particle on chuck or warped wafer", "Unload wafer, inspect backside particle, clean wafer chuck, re-run focus qual", "ASML-CHUCK-CLN"],
        ["CMP-219", "CMP System", "300mm 3-Platen", "CMP", "Warning", "Slurry POU Filter Delta-P High", "Slurry agglomeration / filter clogging", "Hold lot after current wafer, replace 0.2um POU filter, run particle monitor", "CMP-POU-02UM"],
    ]
    for r in alarm_rows:
        ws_al.append(r)

    ws_sp = wb2.create_sheet("Spare_Parts_Inventory")
    ws_sp.append(["Spare_Part_SKU", "Part_Name", "Vendor", "Warehouse_Bin", "Qty_On_Hand", "Safety_Stock", "Lead_Time_Days", "Unit_Cost_USD"])
    parts_rows = [
        ["EDW-PCA-5012", "EPX Control PCA Board", "Edwards Vacuum", "FAB1-A03-12", 4, 2, 14, 1850],
        ["EDW-SEAL-3120", "Exhaust Flange Seal Kit", "Edwards Vacuum", "FAB1-A03-19", 18, 8, 7, 240],
        ["EDW-PCW-VALVE09", "PCW Thermal Control Valve", "Edwards Vacuum", "FAB1-A04-02", 3, 2, 10, 420],
        ["PFV-TC400-DRV", "TC400 Electronic Drive Unit", "Pfeiffer Vacuum", "FAB1-B01-05", 2, 2, 21, 2950],
        ["PFV-SEAL-DN100", "ISO-K DN100 Viton Centering Ring", "Pfeiffer Vacuum", "FAB1-B01-11", 35, 15, 5, 65],
        ["AE-MATCH-CAP13", "Vacuum Variable Capacitor 13.56MHz", "Advanced Energy", "FAB1-C02-08", 3, 2, 28, 3400],
        ["AE-INTLK-SW04", "PCW Flow Interlock Switch", "Advanced Energy", "FAB1-C02-14", 9, 4, 7, 190],
        ["MKS-GE50A-100SCCM", "Digital MFC GE50A 100sccm Cl2/HBr", "MKS Instruments", "FAB1-D01-03", 5, 3, 21, 2600],
        ["MKS-627A-10TORR", "Heated Baratron 627A 10 Torr", "MKS Instruments", "FAB1-D02-07", 2, 2, 30, 3100],
        ["VAT-ORING-651K", "Kalrez Pendulum Valve Seal Kit", "VAT Valves", "FAB1-E01-09", 12, 6, 14, 680],
        ["ASML-CHUCK-CLN", "Chuck Stone & Ultra-Clean Swab Kit", "ASML", "FAB1-L01-01", 10, 5, 10, 520],
        ["CMP-POU-02UM", "0.2um Slurry POU Capsule Filter", "Entegris", "FAB1-M03-04", 24, 10, 7, 310],
    ]
    for r in parts_rows:
        ws_sp.append(r)

    ws_pm = wb2.create_sheet("28nm_55nm_PM_Schedule")
    ws_pm.append(["Tool_ID", "Module", "PM_Type", "Interval_Metric", "Current_Usage", "Limit", "Status", "Linked_SOP"])
    pm_rows = [
        ["ETCH-ICP-01", "Poly Etch", "Wet Clean PM", "RF Hours", 285, 300, "Due Soon", "SOP-ETCH-28-004"],
        ["ETCH-ICP-02", "Oxide Etch", "Focus Ring Swap", "Wafers", 4210, 4500, "Normal", "SOP-ETCH-28-004"],
        ["LITHO-DUV-01", "ArF Scanner", "Chuck Clean & FEM", "Days", 6, 7, "Due Soon", "OCAP-LITHO-28-012"],
        ["CMP-CU-02", "M1 Cu-CMP", "Conditioner & POU Swap", "Wafers", 1180, 1200, "Alert - Check FDC", "8D-YLD-2026-019"],
        ["WET-RCA-03", "Wet Clean", "Bath Dump & Recharge", "Hours", 19, 24, "Normal", "SOP-WET-007"],
    ]
    for r in pm_rows:
        ws_pm.append(r)

    xlsx2 = DIRS["xlsx"] / "Fab_Equipment_Alarms_SpareParts_PM_Master.xlsx"
    wb2.save(xlsx2)
    print(f"  [OK-XLSX] {xlsx2.name} ({xlsx2.stat().st_size//1024} KB)")

    # Workbook 3: Semiconductor Process Parameters & Material Properties Reference Table
    wb3 = openpyxl.Workbook()
    ws_p = wb3.active
    ws_p.title = "28nm_55nm_Process_Specs"
    ws_p.append(["Process_Step", "Module", "Typical_Tool", "Key_Gases_Chemicals", "Temp_C", "Pressure_Torr", "Critical_Metrology", "Target_Uniformity"])
    proc_rows = [
        ["STI Silicon Trench Etch", "Dry Etch", "ICP Etcher", "HBr / Cl2 / O2 / He", "50-65", "0.01-0.05", "Trench Depth, Sidewall Angle", "< 2.5% 3-sigma"],
        ["Gate Oxide / HKMG ALD", "Thermal / ALD", "ALD Cluster", "HfCl4 / H2O / O3 / NH3", "250-350", "0.5-2.0", "Ellipsometry EOT (A)", "< 1.0% 3-sigma"],
        ["Poly-Si LPCVD", "Furnace CVD", "Vertical Furnace", "SiH4 / PH3 / N2", "580-620", "0.2-0.5", "Film Thickness, Sheet Rs", "< 2.0% 3-sigma"],
        ["ArF 193nm Lithography", "Lithography", "DUV Scanner + Track", "CAR Photoresist, TMAH", "PEB 105-120", "Atm", "CD-SEM, Overlay Archer", "CD < 1.5nm, OVL < 4.5nm"],
        ["Source/Drain Ion Implant", "Implant", "High-Current Implanter", "BF3 / AsH3 / PH3", "25-80", "< 1E-6", "Therma-Wave, 4PP Rs", "< 1.5% 3-sigma"],
        ["Spike RTA Activation", "Thermal", "Lamp RTA", "N2 / O2", "1000-1080", "Atm", "Sheet Resistance, Xj", "< 1.5% 3-sigma"],
        ["ILD PECVD SiO2 / Low-k", "CVD", "PECVD Chamber", "TEOS / O2 / OMCTS / He", "350-400", "2.0-8.0", "Thickness, Refractive Index k", "< 2.0% 3-sigma"],
        ["Barrier/Seed PVD", "PVD", "Endura-class Sputter", "Ar / N2 (TaN/Cu Target)", "100-200", "0.002-0.01", "XRR Thickness, Rs", "< 3.0% 3-sigma"],
        ["Cu Electroplating (ECD)", "Plating", "ECD Cell", "CuSO4 / H2SO4 / Additives", "20-25", "Atm", "Overburden Thickness, Void", "< 3.0% 3-sigma"],
        ["Cu & Barrier CMP", "CMP", "3-Platen CMP", "Silica/Alumina Slurry, H2O2", "25-35", "Atm (1-3 psi)", "Dishing, Erosion, Surfscan", "Defects < 20/wafer"],
    ]
    for r in proc_rows:
        ws_p.append(r)
    xlsx3 = DIRS["xlsx"] / "Semiconductor_28nm_55nm_Process_Window_Specs.xlsx"
    wb3.save(xlsx3)
    print(f"  [OK-XLSX] {xlsx3.name} ({xlsx3.stat().st_size//1024} KB)")

    shutil.rmtree(tmp_dir, ignore_errors=True)


def step3_download_real_html_manuals():
    print("\n=== [3/4] Downloading Real Semiconductor Rendered HTML Pages (EN/ZH Wiki + UCSB Nanofab) ===")
    en_dir = DIRS["html"] / "en_semiconductor_html"
    zh_dir = DIRS["html"] / "zh_semiconductor_html"
    fab_dir = DIRS["html"] / "ucsb_cleanroom_html"
    for d in (en_dir, zh_dir, fab_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 3a. Pull top English Wikipedia Semiconductor Fabrication rendered HTML pages (rich DOM tables & infoboxes!)
    en_titles = [
        "Semiconductor_device_fabrication", "Photolithography", "Extreme_ultraviolet_lithography",
        "Immersion_lithography", "Optical_proximity_correction", "Reactive-ion_etching",
        "Deep_reactive-ion_etching", "Atomic_layer_etching", "Chemical-mechanical_polishing",
        "Chemical_vapor_deposition", "Plasma-enhanced_chemical_vapor_deposition",
        "Low-pressure_chemical_vapor_deposition", "Atomic_layer_deposition",
        "Physical_vapor_deposition", "Sputter_deposition", "Ion_implantation",
        "Rapid_thermal_processing", "Thermal_oxidation", "RCA_clean", "Cleanroom",
        "Shallow_trench_isolation", "High-k_dielectric", "Copper_interconnect",
        "Damascene_process", "FinFET", "CMOS", "MOSFET", "Wafer_(electronics)",
        "Wafer_testing", "SECS/GEM", "Statistical_process_control", "Ellipsometry",
        "Scanning_electron_microscope", "Focused_ion_beam", "Turbomolecular_pump",
        "Mass_flow_controller", "Electrostatic_chuck", "Photoresist", "Photomask",
        "Epitaxy", "Czochralski_method", "Die_preparation", "Through-silicon_via",
        "Electromigration", "Time-dependent_dielectric_breakdown", "Hot-carrier_injection",
        "Negative-bias_temperature_instability", "Yield_(semiconductor)", "28_nm_process",
        "45_nm_process", "65_nm_process", "Silicon_on_insulator", "Wafer_bonding",
        "Piranha_solution", "Buffered_oxide_etch", "Hydrofluoric_acid",
        "Ultrapure_water", "Vacuum_pump", "Dry_pump", "Baratron",
    ]
    zh_titles = [
        "半导体器件制造", "光刻", "极紫外光刻", "浸润式光刻", "光学邻近效应修正",
        "反应离子刻蚀", "深反应离子刻蚀", "化学机械抛光", "化学气相沉积",
        "等离子体增强化学气相沉积", "原子层沉积", "物理气相沉积", "溅射沉积",
        "离子注入", "快速热退火", "热氧化", "RCA清洗", "无尘室", "浅沟槽隔离",
        "高介电常数介质", "铜互连", "鳍式场效应晶体管", "互补式金属氧化物半导体",
        "晶圆", "晶圆代工", "晶圆测试", "光刻胶", "光罩", "外延_(半导体)",
        "直拉法", "硅通孔", "电迁移", "集成电路", "28纳米制程", "45纳米制程",
        "中芯国际", "台积电", "阿斯麦", "应用材料", "泛林集团", "东京威力科创",
    ]

    # Add up to 120 UCSB Nanofab cleanroom tool HTML pages (from our already-crawled title list!)
    ucsb_md_dir = Path(r"./data\05_fab_wikis_markdown\ucsb_nanofab_wiki")
    ucsb_urls = []
    if ucsb_md_dir.exists():
        for md_f in sorted(ucsb_md_dir.glob("*.md"))[:120]:
            try:
                head = md_f.read_text(encoding="utf-8", errors="ignore")[:500]
                m = re.search(r'^url:\s*"([^"]+)"', head, re.M)
                if m:
                    ucsb_urls.append((md_f.stem + ".html", m.group(1)))
            except Exception:
                pass

    tasks = []
    for t in en_titles:
        tasks.append((en_dir / f"{t}.html", f"https://en.wikipedia.org/wiki/{urllib.parse.quote(t)}"))
    for t in zh_titles:
        safe_zh = re.sub(r'[\\/:*?"<>|]+', "_", t)
        tasks.append((zh_dir / f"{safe_zh}.html", f"https://zh.wikipedia.org/wiki/{urllib.parse.quote(t)}"))
    for fname, url in ucsb_urls:
        tasks.append((fab_dir / fname, url))

    def fetch_html(item):
        dest, url = item
        if dest.exists() and dest.stat().st_size > 5000:
            return True, dest.stat().st_size
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            if r.status_code == 200 and "<html" in r.text.lower()[:2000] and len(r.content) > 5000:
                dest.write_bytes(r.content)
                return True, len(r.content)
        except Exception:
            pass
        return False, 0

    ok_n = 0
    tot_b = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for ok, b in ex.map(fetch_html, tasks):
            if ok:
                ok_n += 1
                tot_b += b
    print(f"  [OK-HTML] Saved {ok_n}/{len(tasks)} rendered semiconductor .html pages ({tot_b/1048576:.2f} MB)")


def step4_download_structured_json_jsonl():
    print("\n=== [4/4] Building Real Semiconductor Structured JSON & JSONL Datasets ===")
    # 4a. arXiv Semiconductor Fab Structured JSONL across 10 modules (~2,500-4,000 papers metadata + full abstracts!)
    arxiv_queries = [
        ("fdc_fault_detection", 'all:"semiconductor" AND (all:"fault detection" OR all:"predictive maintenance" OR all:"anomaly detection")', 300),
        ("wafer_defect_yield", 'all:"wafer" AND (all:"defect" OR all:"yield" OR all:"inspection")', 400),
        ("photolithography_opc", 'all:"photolithography" OR all:"EUV lithography" OR all:"optical proximity correction"', 400),
        ("plasma_etching_rie", 'all:"plasma etching" OR all:"reactive ion etching" OR all:"atomic layer etching"', 400),
        ("cvd_ald_cmp", 'all:"atomic layer deposition" OR all:"chemical mechanical planarization" OR all:"PECVD"', 400),
        ("cmos_28nm_reliability", '(all:"CMOS" OR all:"FinFET") AND (all:"reliability" OR all:"TDDB" OR all:"NBTI" OR all:"electromigration")', 400),
        ("metrology_cdsem_ocd", '(all:"semiconductor" OR all:"wafer") AND (all:"metrology" OR all:"ellipsometry" OR all:"scatterometry")', 300),
        ("fab_scheduling_apc", 'all:"wafer fab" OR all:"semiconductor manufacturing" AND (all:"scheduling" OR all:"run-to-run" OR all:"virtual metrology")', 300),
    ]
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    seen_ids = set()
    all_records = []
    for tag, q, max_r in arxiv_queries:
        for start in range(0, max_r, 150):
            batch_sz = min(150, max_r - start)
            url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode({
                "search_query": q, "start": start, "max_results": batch_sz,
                "sortBy": "relevance", "sortOrder": "descending"
            })
            try:
                r = requests.get(url, headers=HEADERS, timeout=30)
                if r.status_code != 200 or "<entry>" not in r.text:
                    break
                root = ET.fromstring(r.text)
                entries = root.findall("atom:entry", ns)
                if not entries:
                    break
                for ent in entries:
                    aid = ent.findtext("atom:id", "", ns).strip().split("/abs/")[-1]
                    base_id = re.sub(r"v\d+$", "", aid)
                    if not base_id or base_id in seen_ids:
                        continue
                    seen_ids.add(base_id)
                    all_records.append({
                        "arxiv_id": base_id,
                        "module": tag,
                        "title": re.sub(r"\s+", " ", ent.findtext("atom:title", "", ns)).strip(),
                        "abstract": re.sub(r"\s+", " ", ent.findtext("atom:summary", "", ns)).strip(),
                        "published": ent.findtext("atom:published", "", ns).strip()[:10],
                        "authors": [a.findtext("atom:name", "", ns).strip() for a in ent.findall("atom:author", ns)][:10],
                        "pdf_url": f"https://arxiv.org/pdf/{base_id}.pdf",
                    })
            except Exception as e:
                print(f"  [WARN] arXiv {tag}@{start}: {e}")
            time.sleep(3.1)
    if all_records:
        jsonl_out = DIRS["json"] / "arXiv_Semiconductor_Fab_Papers_Metadata_Abstracts.jsonl"
        with open(jsonl_out, "w", encoding="utf-8") as f:
            for rec in all_records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"  [OK-JSONL] {jsonl_out.name} ({len(all_records)} records, {jsonl_out.stat().st_size/1048576:.2f} MB)")

    # 4b. HuggingFace Wafer Defect VQA & Failure Analysis JSON/JSONL (text QA only, no duplicate images)
    tmp_j = BASE / "_tmp_json"
    tmp_j.mkdir(parents=True, exist_ok=True)
    hf_json_repos = [
        ("Niraya666/WaferSAGE-Wafermap-VQA-Dataset", "HF_WaferSAGE_Wafermap_VQA"),
        ("wafervqaanon/MixedWM38-VQA", "HF_MixedWM38_Defect_VQA"),
        ("ShivamChand/SemiFA-930", "HF_SemiFA_930_FailureAnalysis"),
    ]
    for repo, prefix in hf_json_repos:
        try:
            r = requests.get(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true", headers=HEADERS, timeout=25)
            if r.status_code != 200:
                print(f"  [SKIP-HF] {repo} HTTP {r.status_code}")
                continue
            for e in r.json():
                p = e.get("path", "")
                sz = e.get("size") or 0
                if e.get("type") != "file" or sz > 120 * 1024 * 1024:
                    continue
                if p.lower().endswith((".json", ".jsonl")):
                    dest = DIRS["json"] / f"{prefix}_{Path(p).name}"
                    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
                    if curl_download(url, dest, timeout=120):
                        print(f"  [OK-JSON] {dest.name} ({dest.stat().st_size/1048576:.2f} MB)")
                elif p.lower().endswith(".parquet") and sz < 90 * 1024 * 1024:
                    tmp_p = tmp_j / Path(p).name
                    url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(p)}"
                    if curl_download(url, tmp_p, timeout=120):
                        try:
                            df = pd.read_parquet(tmp_p)
                            keep = [c for c in df.columns if not any(k in c.lower() for k in ("image", "img", "bytes", "pixel"))]
                            if keep:
                                out_jl = DIRS["json"] / f"{prefix}_{Path(p).stem}.jsonl"
                                df[keep].to_json(out_jl, orient="records", lines=True, force_ascii=False)
                                print(f"  [OK-JSONL] {out_jl.name} ({out_jl.stat().st_size/1048576:.2f} MB, rows={len(df)})")
                        except Exception as ex:
                            print(f"  [WARN] {p}: {ex}")
                        finally:
                            tmp_p.unlink(missing_ok=True)
        except Exception as e:
            print(f"  [WARN] HF-JSON {repo}: {e}")

    # 4c. Structured SEMI SECS/GEM S5F1 Alarm & Fab Knowledge Graph JSON
    secs_json = DIRS["json"] / "SEMI_SECS_GEM_E30_Alarm_Event_Schema.json"
    secs_payload = {
        "standard_suite": ["SEMI E4 (SECS-I)", "SEMI E5 (SECS-II)", "SEMI E30 (GEM)", "SEMI E37 (HSMS)", "SEMI E87/E90/E94 (GEM300)", "SEMI E120/E125/E134 (Interface A / EDA)"],
        "stream5_alarm_messages": [
            {"SxFy": "S5F1", "name": "Alarm Report Send", "direction": "Equipment -> Host", "fields": ["ALCD (1-byte bitmask: bit7=SET/CLEAR, bits0-6=category)", "ALID (uint32 Alarm ID)", "ALTX (ASCII <= 120 chars)"]},
            {"SxFy": "S5F2", "name": "Alarm Report Acknowledge", "direction": "Host -> Equipment", "fields": ["ACKC5 (0=accepted)"]},
            {"SxFy": "S5F3", "name": "Enable/Disable Alarm Send", "direction": "Host -> Equipment", "fields": ["ALED (0x80=enable, 0x00=disable)", "ALID (0=all alarms)"]},
            {"SxFy": "S5F5", "name": "List Alarms Request", "direction": "Host -> Equipment", "fields": ["ALID list (empty=all)"]},
            {"SxFy": "S5F7", "name": "List Enabled Alarm Request", "direction": "Host -> Equipment", "fields": []},
        ],
        "alcd_categories": {
            "0": "Not used",
            "1": "Personal safety",
            "2": "Equipment safety",
            "3": "Parameter control warning",
            "4": "Parameter control error",
            "5": "Irrecoverable error",
            "6": "Equipment status warning",
            "7": "Attention flags",
            "8": "Data integrity",
        },
    }
    secs_json.write_text(json.dumps(secs_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.rmtree(tmp_j, ignore_errors=True)
    print(f"  [OK-JSON] {secs_json.name}")


def main():
    step1_download_real_ppts_and_build_office()
    step2_download_csv_and_build_excel()
    step3_download_real_html_manuals()
    step4_download_structured_json_jsonl()

    # Summary
    print("\n=== DONE MULTI-FORMAT COLLECTION (Word/PPT/Excel/HTML/CSV/JSON) ===")
    for k, d in DIRS.items():
        files = [f for f in d.rglob("*") if f.is_file()]
        mb = sum(f.stat().st_size for f in files) / 1048576
        print(f"  {k:<6} ({d.name:<18}): {len(files):>4} files | {mb:>7.2f} MB")


if __name__ == "__main__":
    main()
