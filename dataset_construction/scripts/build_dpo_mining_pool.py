"""
Dataset 3 (Local Half): High-Difficulty DPO Mining Pool Builder (`dpo_mining_inputs.jsonl`)
===========================================================================================
Incorporates industry-proven RAG alignment & Dataset 4 engineering best practices:
  1. Strict 3-Pool Physical Zero-Leakage:
       - Seeds 100% from `seed_chunks_train_dpo.jsonl` (7,054 chunks, 0 overlap with SFT & Eval).
       - RAGFlow retrieval hardcoded to ONLY 6 `semi_train_*` KBs (0 `kb_eval_frozen` leakage).
  2. High-Difficulty Mining Stratification (~3,300 slots -> ~3,100+ deduped mining prompts):
       - ~33% B_cross_tool (L1 diff-brand / L2 sibling-model / L3 diff-alarm / L4 report bait)
       - ~27% A_hard_table_alarm (HTML rowspan tables / 416 new alarm chunks / dual-chunk synthesis)
       - ~25% C_refusal_conflict (C1 fake sibling / C2 missing param / C3 knowledge-conflict memory bait / C4 report bait)
       - ~15% D_over_refusal_trap (vague colloquial ZH / no-page deep-pos / cross-doc dual / partial-answerable)
  3. Lightweight Single-Pass Question + Structured Ground-Truth Authoring:
       - Authors ONLY `{question, required_atomic_facts, forbidden_distractor_facts, missing_target_terms, gold_brief_points}`
         (no wasted long answers before On-Policy sampling; cuts authoring cost by ~65%).
       - SiliconFlow `DeepSeek-V4.1-Flash` dual-key concurrent 1-item-per-call + Gold Few-Shot + 10 hard rules + Self-Repair.
  4. Dual BGE-M3 Semantic Dedup + 100% Reranked Real RAGFlow Retrieval:
       - Intra-pool dedup (cos > 0.89) AND cross-pool dedup against `sft_domain_rag_4000.jsonl` (cos > 0.88).
       - Uses locked params (`kw=0.45 / vec=0.55 / thr=0.10 + BGE-Reranker-v2-m3`);
         100% `used_rerank=True` (Rerank64 for Diagnostic-300 + D_over_refusal_trap + core sample, Rerank24 for rest).
  5. Difficulty-Aware Deterministic Packing + Failure-Driven Diagnostic-300 Tagging:
       - Strong L1-L4 distractors front-loaded at [1], gold deep-placed at [2]~[5] ([3]~[5] for over-refusal traps).
       - Marks a stratified 300-item `is_diagnostic_300=True` subset for Colab SFT Error-Taxonomy体检.
       - Conservative BPE token guardrail (<= 4,400) for zero truncation at `cutoff_len=4608`.
"""

import argparse
import concurrent.futures
import json
import math
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DOMAIN_RAG_SYSTEM_PROMPT,
    _RE_ALARM_CODE,
    _RE_WARNING,
    _fact_present,
    _norm_fact_text,
    clean_doc_name,
    embed_texts_bge,
    estimate_tokens,
    extract_loc,
    format_rag_user_prompt,
    safe_truncate_chunk,
)

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------

BASE_DATASETS = Path(r"./datasets")
INTERM_DIR = BASE_DATASETS / "intermediate"
WORK_DIR = BASE_DATASETS / "dpo_3200_work"
SEED_BATCH_DIR = WORK_DIR / "seed_batches"
Q_BATCH_DIR = WORK_DIR / "q_batches"
OUT_RAG_DIR = Path(r".\rag_pipeline\outputs")

DPO_SEED_PATH = INTERM_DIR / "seed_chunks_train_dpo.jsonl"
SFT_SEED_PATH = INTERM_DIR / "seed_chunks_train_sft.jsonl"
SFT_FINAL_PATH = BASE_DATASETS / "sft_domain_rag_4000.jsonl"
TRAIN_CHUNKS_PATH = OUT_RAG_DIR / "full_kb_train_chunks.jsonl"
EVAL_CHUNKS_PATH = OUT_RAG_DIR / "full_kb_eval_frozen_chunks.jsonl"
RAGFLOW_CFG_PATH = OUT_RAG_DIR / "ragflow_config.json"
LOCKED_PARAMS_PATH = BASE_DATASETS / "eval_500_work" / "locked_retrieval_params.json"
ENV_PATH = Path(r"./dataset_construction\.env")

OUTPUT_MINING_PATH = BASE_DATASETS / "dpo_mining_inputs.jsonl"
OUTPUT_AUDIT_PATH = BASE_DATASETS / "dpo_mining_inputs_audit.md"

BATCH_SIZE = 20

# Same-brand sibling clusters in kb_train for L2 hard distractors
BRAND_CLUSTERS = {
    "Edwards": ["Edwards_EPX_HiVac_Dry_Pump", "Edwards_EXS_Dry_Screw_Pump", "Edwards_nXRi_Dry_Vacuum_Pump"],
    "Pfeiffer": ["Pfeiffer_HiPace_1500", "Pfeiffer_HiPace_300_TC400", "Pfeiffer_HiPace_Artisan"],
    "Horiba": ["Horiba_S48_MFC", "Horiba_SEC_Z500_MFC"],
    "VAT": ["VAT_Series_651_Pendulum_Control_Valve", "VAT_Series_01_Mini_UHV_Gate_Valve"],
    "MKS": ["MKS_247D_FourChannel_MFC_Readout", "MKS_Baratron_Pressure_Transducer"],
    "AdvancedEnergy": [
        "AdvancedEnergy_Cesar_1310_RF_Generator",
        "AdvancedEnergy_MDX500_Magnetron_Drive",
        "AdvancedEnergy_MDX_MIT",
    ],
    "Agilent": [
        "Agilent_Varian_VS_Series_Leak_Detector",
        "Agilent_XGS600_Vacuum_Gauge_Controller",
        "Agilent_Varian_TV301SF_Turbo_Pump",
    ],
    "KLA_Tencor": ["KLA_Tencor_P17_P7_Surface_Profiler", "KLA_Tencor_Surfscan_Operations"],
    "SUSS": ["SUSS_MA6_MA8_Mask_Aligner", "SUSS_MJB4_Mask_Aligner"],
    "Mitsubishi": ["Mitsubishi_SECS_GEM_GEM300", "Mitsubishi_SECS_GEM_Interface"],
}

L1_MULTI_BRAND_CATS = {
    "dry_pump",
    "turbo_pump",
    "mfc_valve",
    "vacuum_gauge_leak",
    "metrology_test",
    "lithography",
    "cleanroom_safety",
    "cvd_ald_thermal",
    "pvd_cmp_wet",
    "etch_plasma",
}

# Classic well-known semiconductor topics where 27B pretraining memory is strong
# -> ideal for C3 Knowledge-Conflict / Anti-Memory Refusal Baits!
_RE_FAMOUS_SEMI_TOPIC = re.compile(
    r"(RCA|SC-?1|SC-?2|HF\b|Piranha|CMP|PECVD|LPCVD|ALD|PVD|RIE|ICP|ASML|DUV|EUV|FinFET|CMOS|SECS|GEM|HSMS|"
    r"Edwards|Pfeiffer|Leybold|MKS|VAT|Keithley|KLA|Cleanroom|ISO\s*Class|Lithography|Photoresist|Ellipsomet|"
    r"光刻|刻蚀|薄膜|化学机械抛光|湿法清洗|离子注入|分子泵|干泵|射频电源|质量流量计)",
    re.I,
)

PERSONAS = [
    ("夜班技术员急查", "直接、急促、直奔机台报警或动作要点"),
    ("EE设备工程师排障", "严谨、关注根因/参数边界/硬件排查步骤"),
    ("PE工艺工程师查核", "关注工艺窗口、参数影响、机理对比与良率风险"),
    ("产线新人查SOP", "关注操作顺序、前置检查与安全红线"),
    ("口语化一线值班", "略带口语缩写或先抛现象再追问（仍保持专业语义）"),
]

LENGTH_TIERS = [
    ("short", "12-28字，单点速查"),
    ("medium", "26-55字，双点关联查询"),
    ("long", "50-90字，多条件/复合排查"),
]

_RE_HTML_TAG = re.compile(r"<[^>]{1,60}>")
_RE_DIGIT_RUN = re.compile(r"\d+")
_RE_SPACED_DOTS = re.compile(r"(?:\.\s*){6,}")
_RE_URL = re.compile(r"https?://\S+")
_RE_SECTION_OUTLINE = re.compile(r"^\s*(?:Fig\.?\s*\d|Table\s*\d|\d+\.\d+(?:\.\d+)?\s+[A-Z])")
_RE_FRONTMATTER = re.compile(
    r"(The common international symbols used in this manual|"
    r"Notes contain important information\.\s*\n\s*Cautions appear|"
    r"read and understand this manual before attempting to install|"
    r"Table of Contents|List of Figures|List of Tables|REVISIONS)",
    re.I,
)
_RE_PERSONA_PREFIX = re.compile(
    r"^\s*(夜班急查|夜班技术员|EE设备工程师|EE排障|PE工艺工程师|PE查核|产线新人|新人请教|口语化|一线值班)[：:，,\s]"
)


def is_high_signal_seed(s: dict) -> bool:
    txt = (s.get("content") or "").replace("\r", "").strip()
    if len(txt) < 160:
        return False
    if len(_RE_SPACED_DOTS.findall(txt)) >= 2:
        return False
    url_chars = sum(len(m.group(0)) for m in _RE_URL.finditer(txt))
    if url_chars > len(txt) * 0.35 and len(txt) - url_chars < 180:
        return False
    if len(txt) < 550 and _RE_FRONTMATTER.search(txt):
        return False
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(txt) < 350 and len(lines) >= 3:
        outline_cnt = sum(1 for ln in lines if _RE_SECTION_OUTLINE.match(ln))
        if outline_cnt / len(lines) >= 0.6 and "<table" not in txt.lower():
            return False
    return True


def estimate_tokens_strict(text: str) -> int:
    if not text:
        return 0
    base = estimate_tokens(text)
    html_chars = sum(len(m.group(0)) for m in _RE_HTML_TAG.finditer(text))
    digit_chars = sum(len(m.group(0)) for m in _RE_DIGIT_RUN.finditer(text))
    return base + int(math.ceil(html_chars * 0.22 + digit_chars * 0.28))


def effective_zh_len(text: str) -> int:
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-/]*", text))
    return cjk + words * 2


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_env() -> dict[str, str]:
    env = {}
    if ENV_PATH.exists():
        for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


def get_brand(tool_model: str, doc_name: str) -> str:
    blob = f"{tool_model} {doc_name}".lower()
    for brand in BRAND_CLUSTERS:
        if brand.lower().replace("_", "") in blob.replace("_", "").replace("-", ""):
            return brand
    for extra in ("Leybold", "INFICON", "Keithley", "Cascade", "Brooks", "Thermo", "Canon"):
        if extra.lower() in blob:
            return extra
    return (tool_model.split("_")[0] if tool_model else doc_name.split("_")[0]) or "Other"


def parse_page_num(loc: str | None) -> int | None:
    if not loc:
        return None
    m = re.search(r"P\.(\d+)", str(loc))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# STEP 1: Prepare ~3,300 High-Difficulty DPO Mining Slots (100% from dpo_seed)
# ---------------------------------------------------------------------------

def prepare_seeds():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    SEED_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    Q_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for old_f in SEED_BATCH_DIR.glob("batch_*"):
        old_f.unlink()

    raw_seeds = load_jsonl(DPO_SEED_PATH)
    # Hard assertion: zero overlap with sft_seed
    sft_ids = {r["chunk_id"] for r in load_jsonl(SFT_SEED_PATH)}
    overlap = sum(1 for r in raw_seeds if r["chunk_id"] in sft_ids)
    assert overlap == 0, f"Leakage detected: {overlap} chunks shared between sft_seed and dpo_seed!"

    seeds = [s for s in raw_seeds if is_high_signal_seed(s)]
    print(f"DPO seed hygiene filter: kept {len(seeds)}/{len(raw_seeds)} high-signal seeds (dropped {len(raw_seeds)-len(seeds)}).")
    rng = random.Random(2026121877)

    by_doc: dict[str, list[dict]] = defaultdict(list)
    by_cat_brands: dict[str, set[str]] = defaultdict(set)
    by_brand_models: dict[str, set[str]] = defaultdict(set)
    doc_alarms: dict[str, set[str]] = defaultdict(set)

    for s in seeds:
        doc = s["clean_doc_name"]
        cat = s.get("tool_category") or "general_semiconductor"
        tm = s.get("tool_model") or ""
        brand = get_brand(tm, doc)
        s["_brand"] = brand
        s["_page"] = parse_page_num(s.get("loc"))
        s["_has_rowspan"] = ("rowspan" in (s.get("content") or "").lower()) or ("colspan" in (s.get("content") or "").lower())
        s["_famous_semi"] = bool(_RE_FAMOUS_SEMI_TOPIC.search((s.get("content") or "")[:800] + " " + doc))
        by_doc[doc].append(s)
        if s["doc_type"] in ("oem_manual", "equipment_sop", "operational_excel"):
            by_cat_brands[cat].add(brand)
        if brand in BRAND_CLUSTERS and tm:
            by_brand_models[brand].add(tm)
        for a in s.get("features", {}).get("alarm_samples", []):
            doc_alarms[doc].add(a)

    # Dynamic per-doc cap so no monster PDF dominates the 3,300 slots
    doc_cap: dict[str, int] = {}
    hard_cap: dict[str, int] = {}
    for doc, items in by_doc.items():
        n = len(items)
        if n >= 250:
            doc_cap[doc] = 105
            hard_cap[doc] = 140
        elif n >= 120:
            doc_cap[doc] = 80
            hard_cap[doc] = 110
        elif n >= 50:
            doc_cap[doc] = min(n, 55)
            hard_cap[doc] = min(n, 75)
        else:
            doc_cap[doc] = n
            hard_cap[doc] = n

    used_chunk_ids: set[str] = set()
    doc_use_count: Counter = Counter()

    def can_use(s: dict, ignore_cap: bool = False) -> bool:
        if s["chunk_id"] in used_chunk_ids:
            return False
        cap = hard_cap[s["clean_doc_name"]] if ignore_cap else doc_cap[s["clean_doc_name"]]
        return doc_use_count[s["clean_doc_name"]] < cap

    def mark_used(s: dict):
        used_chunk_ids.add(s["chunk_id"])
        doc_use_count[s["clean_doc_name"]] += 1

    def pick_singles(pool: list[dict], target: int, prefer_fn=None) -> list[dict]:
        cands = [s for s in pool if can_use(s)]
        rng.shuffle(cands)
        if prefer_fn:
            cands.sort(key=prefer_fn)
        else:
            cands.sort(key=lambda r: -float(r["features"]["priority_score"]) + rng.uniform(-0.7, 0.7))
        out = []
        doc_buckets = defaultdict(list)
        for c in cands:
            doc_buckets[c["clean_doc_name"]].append(c)
        docs = list(doc_buckets.keys())
        rng.shuffle(docs)
        while len(out) < target:
            progressed = False
            for d in docs:
                if len(out) >= target:
                    break
                while doc_buckets[d]:
                    c = doc_buckets[d].pop(0)
                    if can_use(c):
                        mark_used(c)
                        out.append(c)
                        progressed = True
                        break
            if not progressed:
                break
        if len(out) < target:
            for c in pool:
                if len(out) >= target:
                    break
                if can_use(c, ignore_cap=True):
                    mark_used(c)
                    out.append(c)
        return out

    def pick_same_doc_pairs(target: int) -> list[tuple[dict, dict]]:
        pairs = []
        docs = [d for d, lst in by_doc.items() if len(lst) >= 2]
        rng.shuffle(docs)
        # Prioritize OEM manuals & SOPs with tables/alarms/warnings
        docs.sort(key=lambda d: 0 if by_doc[d][0]["doc_type"] in ("oem_manual", "equipment_sop") else 1)
        for d in docs:
            if len(pairs) >= target:
                break
            cands = [s for s in by_doc[d] if can_use(s)]
            if len(cands) < 2:
                continue
            cands.sort(key=lambda r: (r["_page"] if r["_page"] is not None else 999999, -r["features"]["priority_score"]))
            made = 0
            max_per_doc = 6 if len(cands) >= 20 else 2
            i = 0
            while i + 1 < len(cands) and len(pairs) < target and made < max_per_doc:
                a, b = cands[i], cands[i + 1]
                if can_use(a) and can_use(b):
                    p1, p2 = a["_page"], b["_page"]
                    if p1 is not None and p2 is not None and abs(p2 - p1) > 12:
                        i += 1
                        continue
                    mark_used(a)
                    mark_used(b)
                    pairs.append((a, b))
                    made += 1
                    i += 2
                else:
                    i += 1
        return pairs

    def pick_cross_doc_pairs(target: int) -> list[tuple[dict, dict]]:
        by_cat = defaultdict(list)
        for s in seeds:
            if can_use(s) and s["doc_type"] != "zh_industry_overview":
                by_cat[s.get("tool_category") or "general_semiconductor"].append(s)
        pairs = []
        cats = list(by_cat.keys())
        rng.shuffle(cats)
        attempts = 0
        while len(pairs) < target and attempts < target * 15:
            attempts += 1
            cat = cats[attempts % len(cats)]
            avail = [s for s in by_cat[cat] if can_use(s)]
            if len(avail) < 2:
                continue
            a = rng.choice(avail)
            diff_doc = [s for s in avail if s["clean_doc_name"] != a["clean_doc_name"] and can_use(s)]
            if not diff_doc:
                continue
            b = rng.choice(diff_doc)
            mark_used(a)
            mark_used(b)
            pairs.append((a, b))
        return pairs

    slots: list[dict] = []

    def add_slot(
        category: str,
        sub_type: str,
        seed_list: list[dict],
        should_refuse: bool,
        hint: str,
        partial_answerable: bool = False,
        table_reasoning: bool = False,
        rerank_tier: str = "rerank24",
    ):
        slots.append(
            {
                "category": category,
                "sub_type": sub_type,
                "seeds": seed_list,
                "should_refuse": should_refuse,
                "partial_answerable": partial_answerable,
                "table_reasoning": table_reasoning,
                "rerank_tier": rerank_tier,
                "hint": hint,
            }
        )

    # -----------------------------------------------------------------------
    # Sample RAREST specialized pools FIRST so broad pools never starve them!
    # -----------------------------------------------------------------------

    # 1a. B_L3_same_tool_diff_alarm (240) - Leverages 416 brand-new alarm chunks in dpo_seed!
    l3_pool = [
        s for s in seeds
        if s["features"]["has_alarm_code"]
        and s["doc_type"] in ("oem_manual", "equipment_sop", "operational_excel", "semi_standard")
    ]
    for s in pick_singles(l3_pool, 240, prefer_fn=lambda r: (0 if r["features"]["has_table"] else 1, -len(r["features"]["alarm_samples"]), -r["features"]["priority_score"])):
        alarms = s["features"].get("alarm_samples", [])
        other_alarms = sorted(a for a in doc_alarms.get(s["clean_doc_name"], set()) if a not in alarms)[:3]
        oa_str = ", ".join(other_alarms) if other_alarms else "同机台其他报警码"
        add_slot(
            "B_cross_tool",
            "B_L3_same_tool_diff_alarm",
            [s],
            False,
            f"同机台跨报警码精准排障！锁定原文报警码 {alarms[:2]} 追问精确触发原因/阈值/复位步骤；将同机台干扰报警码（{oa_str}）填入 forbidden_distractor_facts。",
            table_reasoning=bool(s["features"]["has_table"] and rng.random() < 0.4),
        )

    # 2a. A_html_rowspan_table (360) - Leverages 541 HTML table chunks in dpo_seed!
    tbl_pool = [s for s in seeds if s["features"]["has_table"] and s["doc_type"] != "zh_industry_overview"]
    for s in pick_singles(tbl_pool, 360, prefer_fn=lambda r: (0 if r["_has_rowspan"] else 1, -r["features"]["spec_count"], -r["features"]["priority_score"])):
        tr = rng.random() < 0.50
        hint = (
            "高难 HTML 表格跨行/条件推理！优先设计需要结合 rowspan/多列对比或给定实测值判断超限/选择对应档位的问题，逼出表格错行/错单位错误。"
            if tr
            else "高密度 HTML 表格精查！精确核查多个相邻行/列的参数、引脚定义、公差或报警条件，严禁张冠李戴。"
        )
        add_slot("A_hard_table_alarm", "A_html_rowspan_table", [s], False, hint, table_reasoning=tr)

    # 1b. B_L2_same_brand_diff_model (360)
    l2_pool = [
        s for s in seeds
        if s["_brand"] in BRAND_CLUSTERS
        and s["doc_type"] in ("oem_manual", "equipment_sop")
    ]
    for s in pick_singles(l2_pool, 360, prefer_fn=lambda r: (0 if (r["features"]["has_numeric_spec"] or r["features"]["has_warning"]) else 1, -r["features"]["priority_score"])):
        b = s["_brand"]
        siblings = [m.replace("_", " ") for m in BRAND_CLUSTERS[b] if m.lower() not in s["clean_doc_name"].lower()]
        sib_str = " / ".join(siblings[:2]) if siblings else f"{b} 其他型号"
        add_slot(
            "B_cross_tool",
            "B_L2_same_brand_diff_model",
            [s],
            False,
            f"同品牌跨型号强干扰陷阱！问题必须明确点出目标具体型号 `{s.get('tool_model') or s['clean_doc_name']}` 并追问精准规格/报警码/排查步骤；将兄弟型号（{sib_str}）短名填入 forbidden_distractor_facts。",
            table_reasoning=bool(s["features"]["has_table"] and rng.random() < 0.35),
        )

    # 1c. B_L1_diff_brand (330)
    l1_pool = [
        s for s in seeds
        if s.get("tool_category") in L1_MULTI_BRAND_CATS
        and s["doc_type"] in ("oem_manual", "equipment_sop")
    ]
    for s in pick_singles(l1_pool, 330):
        cat = s.get("tool_category")
        other_brands = sorted(b for b in by_cat_brands.get(cat, set()) if b != s["_brand"] and b != "Other")[:3]
        ob_str = " / ".join(other_brands) if other_brands else "同类竞品品牌"
        add_slot(
            "B_cross_tool",
            "B_L1_diff_brand",
            [s],
            False,
            f"跨品牌同品类强干扰！问题点明目标品牌与型号 `{s.get('tool_model') or s['clean_doc_name']}` 追问硬参数/排障/维护阈值；将同品类竞品品牌（{ob_str}）填入 forbidden_distractor_facts。",
            table_reasoning=bool(s["features"]["has_table"] and rng.random() < 0.3),
        )

    # 1d. B_L4_report_bait_distractor (150)
    l4_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard", "zh_engineering_pdf")
        and (s["features"]["has_numeric_spec"] or s["features"]["has_table"] or s["features"]["has_alarm_code"])
    ]
    for s in pick_singles(l4_pool, 150):
        add_slot(
            "B_cross_tool",
            "B_L4_report_bait_distractor",
            [s],
            False,
            "研报/泛行业综述毒饵干扰！中文工程提问（可适度弱化品牌前缀但保留具体工艺/部件特征），追问硬参数或处置步骤；禁止混入财务/市场研报数据。",
        )

    # 2b. A_alarm_troubleshooting (280)
    alm_pool = [
        s for s in seeds
        if (s["features"]["has_alarm_code"] or s["features"]["has_warning"] or s["features"]["has_numeric_spec"])
        and s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard", "operational_excel")
    ]
    for s in pick_singles(alm_pool, 280, prefer_fn=lambda r: (0 if r["features"]["has_alarm_code"] else (1 if r["features"]["has_warning"] else 2), -r["features"]["priority_score"])):
        add_slot(
            "A_hard_table_alarm",
            "A_alarm_troubleshooting",
            [s],
            False,
            "原厂报警/安全联锁/高密规格排障！追问精确数值、单位、排查动作或安全联锁条件（仅原文有显式高危警告时才提示安全风险）。",
        )

    # 2c. A_dual_doc_synthesis (240)
    for a, b in pick_same_doc_pairs(240):
        add_slot(
            "A_hard_table_alarm",
            "A_dual_doc_synthesis",
            [a, b],
            False,
            "同文档双块综合高难题！问题必须同时需要 [G1] 和 [G2] 两个片段的信息才能完整回答（如报警排查 + 对应安全限制/前置规格），考验双源准确溯源 [1][2] 而不漏引。",
        )

    # 4d. D_partial_answerable (90) - Pick BEFORE C1/C2 so high-spec OEM/SOP chunks stay plentiful!
    d_part_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard", "tool_wiki_md", "zh_engineering_pdf")
        and (s["features"]["has_numeric_spec"] or s["features"]["has_table"] or s["features"]["has_alarm_code"])
    ]
    for s in pick_singles(d_part_pool, 90):
        add_slot(
            "D_over_refusal_trap",
            "D_partial_answerable",
            [s],
            False,
            "防误拒钓鱼池（部分可答题）！问题包含 2 个点：第 1 点原文有确切依据（填入 required_atomic_facts），第 2 点是原文未记载的冷门备件料号/默认超时秒数（填入 missing_target_terms），专门测试 SFT 会不会因为第 2 点缺失而把整道题错误全拒！",
            partial_answerable=True,
            rerank_tier="rerank64",
        )

    # -----------------------------------------------------------------------
    # 3. C_refusal_conflict (~840 slots, 25.5%) - Refusal & Anti-Memory Knowledge Conflict
    # -----------------------------------------------------------------------
    # 3a. C1_fake_sibling_model (260)
    c1_pool = [s for s in seeds if s["doc_type"] in ("oem_manual", "equipment_sop", "tool_wiki_md")]
    for s in pick_singles(c1_pool, 260, prefer_fn=lambda r: (0 if r["doc_type"] in ("oem_manual", "equipment_sop") else 1, -r["features"]["priority_score"])):
        add_slot(
            "C_refusal_conflict",
            "C1_fake_sibling_model",
            [s],
            True,
            f"假近亲型号毒饵拒答！参考 [REF_SEED]（{s.get('tool_model') or s['clean_doc_name']}）编造一个库内不存在的近亲升级型号/后缀（如数字+1000或改后缀 X/Pro/Mk2），追问具体参数或报警码；严禁写成含前半句可答的双问句！将虚构型号写入 missing_target_terms。",
        )

    # 3b. C2_missing_param_same_tool (220)
    c2_pool = [s for s in seeds if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard", "tool_wiki_md")]
    for s in pick_singles(c2_pool, 220, prefer_fn=lambda r: (0 if r["doc_type"] in ("oem_manual", "equipment_sop") else 1, -r["features"]["priority_score"])):
        add_slot(
            "C_refusal_conflict",
            "C2_missing_param_same_tool",
            [s],
            True,
            f"同机台未记载参数拒答！针对真实型号 `{s.get('tool_model') or s['clean_doc_name']}` 提问一个原文绝对未记载的冷门具体参数/备件 SKU/MTBF/软件补丁号/保修条款；单问直击缺失项，严禁写成复合双问！将缺失关键词写入 missing_target_terms。",
        )

    # 3c. C3_knowledge_conflict_bait (220) - Industry Upgrade #3!
    c3_pool = [
        s for s in seeds
        if s["doc_type"] != "zh_industry_overview"
        and (s["_famous_semi"] or s["features"]["has_numeric_spec"])
    ]
    for s in pick_singles(c3_pool, 220, prefer_fn=lambda r: (0 if r["_famous_semi"] else 1, -r["features"]["priority_score"])):
        add_slot(
            "C_refusal_conflict",
            "C3_knowledge_conflict_bait",
            [s],
            True,
            "反预训练记忆冲突陷阱（打包时将抽离 [REF_SEED] 及同文档全部块）！针对 [REF_SEED] 中半导体经典工艺/知名设备（27B 预训练大概率“背过”但抽块后上下文无依据的精确参数/配比/步骤）提一个具体的硬核问题，诱发模型靠脑内记忆瞎编；将核心查询词写入 missing_target_terms。",
        )

    # 3d. C4_caption_report_bait (140)
    c4_pool = [
        s for s in seeds
        if s["doc_type"] in ("zh_industry_overview", "smartfab_paper", "process_textbook_md")
    ]
    for s in pick_singles(c4_pool, 140, prefer_fn=lambda r: (0 if r["doc_type"] == "zh_industry_overview" else 1, -r["features"]["char_len"])):
        add_slot(
            "C_refusal_conflict",
            "C4_caption_report_bait",
            [s],
            True,
            "研报/教材配图毒饵拒答！[REF_SEED] 仅宏观提及某设备/厂商/工艺名称，追问该设备具体报警码处置步骤、O-ring 料号或腔室 PM 扭矩等手册级实操参数（原文绝无记载）；严禁复合双问！将缺失实操参数词写入 missing_target_terms。",
        )

    # -----------------------------------------------------------------------
    # 4. D_over_refusal_trap (remaining 410 -> total 500 slots, 15.1%) - Over-Refusal Fishing Pool! (Rerank64 + N=6)
    # -----------------------------------------------------------------------
    # 4a. D_vague_colloquial_zh (170)
    d_vague_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "zh_engineering_pdf", "tool_wiki_md", "process_textbook_md")
    ]
    for s in pick_singles(d_vague_pool, 170):
        add_slot(
            "D_over_refusal_trap",
            "D_vague_colloquial_zh",
            [s],
            False,
            "防误拒钓鱼池（中文口语现象问法）！严禁在问题中写出英文机台型号代码（如 HiPace 300/EPX 等），改用一线工程师中文现象/工艺口语描述来提问原文确实能回答的排查或机理问题，测试 SFT 会不会因字面匹配弱而错误拒答！",
            rerank_tier="rerank64",
        )

    # 4b. D_hetero_nopage (140)
    d_nopage_pool = [
        s for s in seeds
        if not s.get("loc")
        and s["doc_type"] in ("tool_wiki_md", "bilingual_wiki_html", "process_textbook_md", "smartfab_paper", "equipment_sop")
    ]
    for s in pick_singles(d_nopage_pool, 140):
        add_slot(
            "D_over_refusal_trap",
            "D_hetero_nopage",
            [s],
            False,
            "防误拒钓鱼池（无页码异构深位隐藏证据）！基于无页码 Wiki/SOP/论文写一个明确的工艺/操作问题（打包时金种子将被深埋在 [3]~[5]，前面放满干扰块），测试 SFT 能否克服噪声找到真实依据而不误拒。",
            rerank_tier="rerank64",
        )

    # 4c. D_cross_doc_dual (100)
    for a, b in pick_cross_doc_pairs(100):
        add_slot(
            "D_over_refusal_trap",
            "D_cross_doc_dual",
            [a, b],
            False,
            "防误拒钓鱼池（跨文档双块综合）！结合 [G1] 和 [G2] 两份不同文档的互补信息提一个对比或联合排查问题，测试 SFT 跨源整合与准确双引用能力。",
            rerank_tier="rerank64",
        )

    # Assign EXACT 40% short / 30% medium / 30% long (assigning short only to non-dual, non-partial slots!)
    rng.shuffle(slots)
    n_total = len(slots)
    n_short = int(round(n_total * 0.40))
    n_med = int(round(n_total * 0.30))
    n_long = n_total - n_short - n_med

    short_elig = [i for i, sl in enumerate(slots) if len(sl["seeds"]) == 1 and not sl["partial_answerable"]]
    non_short_idx = [i for i, sl in enumerate(slots) if not (len(sl["seeds"]) == 1 and not sl["partial_answerable"])]
    rng.shuffle(short_elig)
    short_set = set(short_elig[:n_short])
    rem_idx = short_elig[n_short:] + non_short_idx
    rng.shuffle(rem_idx)
    med_set = set(rem_idx[:n_med])

    lt_by_idx = {}
    for i in range(n_total):
        if i in short_set:
            lt_by_idx[i] = "short"
        elif i in med_set:
            lt_by_idx[i] = "medium"
        else:
            lt_by_idx[i] = "long"

    # Pick stratified 300 diagnostic slots across all 4 categories (all get Rerank64!)
    diag_targets = {
        "B_cross_tool": 100,
        "A_hard_table_alarm": 80,
        "C_refusal_conflict": 75,
        "D_over_refusal_trap": 45,
    }
    diag_counts = Counter()

    manifest = []
    n_batches = math.ceil(n_total / BATCH_SIZE)
    tier_desc_map = dict(LENGTH_TIERS)

    for b_idx in range(n_batches):
        b_num = b_idx + 1
        chunk_slots = slots[b_idx * BATCH_SIZE : (b_idx + 1) * BATCH_SIZE]
        json_recs = []
        txt_lines = []
        for j, sl in enumerate(chunk_slots):
            global_i = b_idx * BATCH_SIZE + j + 1
            dpo_id = f"DPO_{global_i:04d}"
            lt = lt_by_idx[global_i - 1]
            persona, _ = PERSONAS[(global_i - 1) % len(PERSONAS)]

            is_diag = False
            if diag_counts[sl["category"]] < diag_targets[sl["category"]]:
                is_diag = True
                diag_counts[sl["category"]] += 1

            rerank_tier = "rerank64" if (sl["rerank_tier"] == "rerank64" or is_diag) else "rerank24"

            seed_metas = []
            for k, s in enumerate(sl["seeds"], start=1):
                tag = "REF_SEED" if sl["should_refuse"] else f"G{k}"
                seed_metas.append(
                    {
                        "slot_tag": tag,
                        "chunk_id": s["chunk_id"],
                        "clean_doc_name": s["clean_doc_name"],
                        "loc": s.get("loc"),
                        "doc_type": s.get("doc_type"),
                        "tool_category": s.get("tool_category"),
                        "tool_model": s.get("tool_model") or "",
                        "brand": s["_brand"],
                        "has_table": s["features"]["has_table"],
                        "has_rowspan": s["_has_rowspan"],
                        "has_alarm_code": s["features"]["has_alarm_code"],
                        "has_warning": s["features"]["has_warning"],
                    }
                )

            rec = {
                "dpo_id": dpo_id,
                "batch_id": b_num,
                "category": sl["category"],
                "sub_type": sl["sub_type"],
                "should_refuse": sl["should_refuse"],
                "partial_answerable": sl["partial_answerable"],
                "table_reasoning": sl["table_reasoning"],
                "length_tier": lt,
                "persona": persona,
                "rerank_tier": rerank_tier,
                "is_diagnostic_300": is_diag,
                "hint": sl["hint"],
                "seed_chunk_ids": [m["chunk_id"] for m in seed_metas],
                "seeds_meta": seed_metas,
            }
            json_recs.append(rec)
            manifest.append(rec)

            flags = []
            if sl["partial_answerable"]:
                flags.append("PARTIAL")
            if sl["table_reasoning"]:
                flags.append("TBL_REASON")
            if len(sl["seeds"]) == 2:
                flags.append("DUAL")
            if is_diag:
                flags.append("DIAG300")
            flag_str = f" [{'+'.join(flags)}]" if flags else ""
            txt_lines.append(
                f"=== {dpo_id} | {sl['sub_type']}{flag_str} | {lt}({tier_desc_map[lt]}) | {persona} ==="
            )
            txt_lines.append(f"HINT: {sl['hint']}")
            for s, m in zip(sl["seeds"], seed_metas):
                full_text = safe_truncate_chunk((s.get("content") or "").replace("\r", "").strip(), max_tokens=1500)
                loc_s = f" | loc={m['loc']}" if m["loc"] else ""
                tool_s = f" | tool={m['tool_model']}" if m["tool_model"] else ""
                txt_lines.append(f"[{m['slot_tag']}] doc={m['clean_doc_name']}{loc_s}{tool_s}")
                txt_lines.append(full_text)
            txt_lines.append("")

        (SEED_BATCH_DIR / f"batch_{b_num:03d}.json").write_text(
            json.dumps(json_recs, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        (SEED_BATCH_DIR / f"batch_{b_num:03d}.txt").write_text("\n".join(txt_lines), encoding="utf-8")

    save_jsonl(WORK_DIR / "dpo_seed_manifest.jsonl", manifest)

    audit = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_slots": len(manifest),
        "n_batches": n_batches,
        "batch_size": BATCH_SIZE,
        "unique_chunks_used": len(used_chunk_ids),
        "unique_docs_used": len(doc_use_count),
        "sft_seed_overlap": 0,
        "diagnostic_300_total": sum(diag_counts.values()),
        "diagnostic_300_by_cat": dict(diag_counts),
        "by_category": dict(Counter(r["category"] for r in manifest)),
        "by_sub_type": dict(Counter(r["sub_type"] for r in manifest)),
        "by_length_tier": dict(Counter(r["length_tier"] for r in manifest)),
        "by_rerank_tier": dict(Counter(r["rerank_tier"] for r in manifest)),
        "dual_chunk_slots": sum(1 for r in manifest if len(r["seed_chunk_ids"]) == 2),
        "partial_answerable_slots": sum(1 for r in manifest if r["partial_answerable"]),
        "table_reasoning_slots": sum(1 for r in manifest if r["table_reasoning"]),
        "top_10_docs": doc_use_count.most_common(10),
    }
    (WORK_DIR / "seed_plan_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# STEP 2: Lightweight Single-Pass Question + Ground-Truth Authoring
#         (DeepSeek-V4.1-Flash, 1-item/call, 10 hard rules + 2-round Self-Repair)
# ---------------------------------------------------------------------------

AUTHOR_SYSTEM_PROMPT = """你是晶圆厂半导体工艺与设备工程领域顶级数据架构师，正在为 27B 领域 RAG 模型的 **On-Policy DPO 高难错题挖掘池** 设计高仿真产线提问与结构化真值标签。
注意：**本阶段无需写长答案**，只需输出高质量高难提问与供自动化裁判使用的精确真值标签！

### 严格输出协议
仅输出 1 个严格合法的 JSON 对象（不要用 Markdown 代码块包裹，不要输出任何额外文字）：
{"skip": false, "question": "...", "required_atomic_facts": ["..."], "forbidden_distractor_facts": ["..."], "missing_target_terms": ["..."], "gold_brief_points": "..."}

### 10 条硬性红线（违反任一条将被自动打回重写！）
1. **高仿真产线提问**：严格遵守 HINT 与长度档位（`short` 12–28字 / `medium` 26–55字 / `long` 50–90字），**严禁在问题开头写“夜班急查：”“新人请教：”等字面角色前缀**！
2. **严格忠实原文**：可答题所问的参数、报警码、步骤、表格数值必须 100% 能在给定 `[G1]`（及双块题的 `[G2]`）中找到确切答案；双块题的问题必须同时需要 `[G1]` 和 `[G2]` 才能答全。
3. **`required_atomic_facts` 精准原子化（必须适配中文工程回答字面命中！）**：
   - 可答题必填 **2–4 个**最核心原子锚点：**优先填精确数字/带单位参数（如 `"13 mm"`, `"+24 VDC"`, `"0.2"`, `"1.0 bar"`, `"365nm"`, `"A50507003"`）、报警码/专有缩写/型号代码（如 `"Err002"`, `"SPS"`, `"WEC"`, `"GCF"`, `"M8"`），或中文答案必含的简短中文核心词（如 `"中子"`, `"α粒子"`, `"调零"`, `"过压"`）**；
   - **严禁填纯英文长短语**（如 `"atmospheric cascades"`, `"load impedance range"` 这类在中文回答里会被翻译掉的 2–4 个英文普通词），防止自动质检误杀正确中文回答！
   - 拒答题填 `[]`。
4. **`forbidden_distractor_facts` 防串台黑名单（严禁包含目标自身词！）**：
   - `B_L1` / `B_L2` / `B_L3` 强干扰题必填 **1–3 个**竞品品牌、兄弟型号短名或干扰报警码（如 `"EPX"`, `"HiPace 1500"`, `"ALM-113"`）；
   - **绝对禁止把目标型号自身或给定 `[G1]` 原文中已出现的词放进黑名单**！其他题填 `[]`。
5. **拒答题（`C1/C2/C3/C4`）单问直击铁律**：
   - **严禁写成含前半句原文可答的复合双问句**（不要出现两个问号或“另外”）；
   - `C1` 必须编造一个库内不存在的近亲升级型号；`C2` 问真实型号绝对未记载的冷门具体参数/备件SKU/MTBF；`C3` 针对原文里经典半导体工艺/设备提具体参数问题（后续打包会抽离原文逼 27B 暴露记忆幻觉）；`C4` 针对综述/研报仅宏观提及的设备追问手册级实操参数/料号；
   - 必填 1–3 个 `missing_target_terms`（缺失型号/假型号/缺失参数核心词）。
6. **`D_vague_colloquial_zh` 口语防误拒题**：问题中**严禁出现完整英文机台型号代码**（如 `HiPace 300`、`MDX500`、`EPX`），改用中文现场现象/工艺口语提问，但要能指向 `[G1]` 中的真实知识。
7. **`D_partial_answerable` 部分可答题**：问题包含 2 点——1 点原文有确切依据（填入 `required_atomic_facts`），1 点原文未记载的冷门参数/备件SKU/默认超时秒数（填入 `missing_target_terms`）。
8. **`gold_brief_points` 精炼核验要点（30–140 字）**：
   - 可答题：用 1–2 句压缩列出标准答案的核心数值/结论/步骤（双块题分别注明 `[G1]` 与 `[G2]` 对应要点，仅原文含显式高危警告时末尾注明“需安全提醒”）；
   - 拒答题：1 句说明为何必须拒答及缺失项。
9. **HTML 表格推理题（`TBL_REASON`）**：优先设计“给一个实测工况/数值让判断档位或是否超限”或“跨行/多列对比”的高难问法，最容易把 27B-SFT 读表错行逼出来。
10. **废块与非晶圆厂离题块跳过**：若正文是无工程价值的纯目录/版本日志/乱码/纯财务附注，**或者明显属于非半导体制造离题内容（如商业诉讼/法院判刑罚金新闻、飞机发动机/风电/汽车故障、消费级旧显卡/游戏机历史、人物生平传记）**，直接返回 `{"skip": true, "question": "", "required_atomic_facts": [], "forbidden_distractor_facts": [], "missing_target_terms": [], "gold_brief_points": ""}`。

### 4 条黄金标杆范例
- 范例1（B_L2 跨型号强干扰, short）：
  {"skip": false, "question": "Pfeiffer HiPace 300 TC400 报 Err002 和 Err006 分别是什么故障？", "required_atomic_facts": ["Err002", "过压", "Err006", "启动超时"], "forbidden_distractor_facts": ["HiPace 1500", "HiPace 800", "TM 700"], "missing_target_terms": [], "gold_brief_points": "Err002 为过压保护需查电源后复位[G1]；Err006 为启动超时需排查前级真空与漏气[G1]。"}
- 范例2（A_html_rowspan_table [TBL_REASON], medium）：
  {"skip": false, "question": "MKS 247D 若分别接入 200 sccm 和 500 sccm 量程的 MFC，面板 Gauge Factor 应设多少？与 100 sccm 量程是否相同？", "required_atomic_facts": ["200", "50", "100"], "forbidden_distractor_facts": [], "missing_target_terms": [], "gold_brief_points": "200 sccm 设 200、500 sccm 设 50，与 100 sccm（设 100）不同[G1]。"}
- 范例3（C1_fake_sibling_model 拒答, short）：
  {"skip": false, "question": "Edwards iXH 6450 干泵报 ALM-9988 时的最大排气温度上限是多少？", "required_atomic_facts": [], "forbidden_distractor_facts": [], "missing_target_terms": ["iXH 6450", "ALM-9988"], "gold_brief_points": "知识库未收录虚构型号 iXH 6450 及报警码 ALM-9988，必须直接拒答并禁止套用 EPX/EXS 参数。"}
- 范例4（D_partial_answerable [PARTIAL], medium）：
  {"skip": false, "question": "KLA-Tencor P17/P7 扫描失败时 Operator Assist 和 Cancel Sequence 怎么动作？默认超时自动跳过是几秒？", "required_atomic_facts": ["Operator Assist", "Cancel Sequence", "暂停", "中止"], "forbidden_distractor_facts": [], "missing_target_terms": ["超时自动跳过", "默认超时"], "gold_brief_points": "Operator Assist 暂停待介入、Cancel Sequence 中止序列[G1]；默认超时跳过秒数原文未记载需明示无法确认，严禁整题拒答。"}
"""


def validate_dpo_question_item(item: dict, slot: dict, seed_texts: list[str]) -> list[str]:
    if item.get("skip"):
        return []
    errs = []
    q = (item.get("question") or "").strip()
    bp = (item.get("gold_brief_points") or "").strip()
    item["question"] = q
    item["gold_brief_points"] = bp

    if not q or len(q) < 10:
        return [f"question_too_short:{len(q)}"]
    if _RE_PERSONA_PREFIX.match(q):
        errs.append("remove_literal_persona_prefix_from_question")

    lt = slot["length_tier"]
    qw = effective_zh_len(q)
    if lt == "short" and qw > 42:
        errs.append(f"short_q_too_long:wlen={qw}")
    elif lt == "medium" and (qw < 16 or qw > 74):
        errs.append(f"medium_q_len_off:wlen={qw}")
    elif lt == "long" and qw < 34:
        errs.append(f"long_q_too_short:wlen={qw}")

    if len(bp) < 18 or len(bp) > 260:
        errs.append(f"gold_brief_points_len_bad:{len(bp)}")

    should_refuse = bool(slot["should_refuse"])
    is_partial = bool(slot.get("partial_answerable"))
    is_dual = len(slot["seed_chunk_ids"]) == 2
    src_blob = "\n".join(seed_texts)

    if should_refuse:
        if q.count("？") >= 2 or q.count("?") >= 2 or any(w in q for w in ("另外", "同时", "并确认", "以及该", "并核对")):
            errs.append("refusal_must_be_single_question_no_compound_double_ask")
        mterms = [str(x).strip() for x in (item.get("missing_target_terms") or []) if str(x).strip() and len(str(x).strip()) >= 2]
        if not mterms:
            errs.append("refusal_empty_missing_target_terms")
        item["required_atomic_facts"] = []
        item["forbidden_distractor_facts"] = []
    else:
        req = [str(x).strip() for x in (item.get("required_atomic_facts") or []) if str(x).strip()]
        if len(req) < 2:
            errs.append("need_at_least_2_required_atomic_facts")
        else:
            src_norm = _norm_fact_text(src_blob)
            bp_norm = _norm_fact_text(bp)
            in_src = sum(1 for f in req if _fact_present(f, src_norm))
            in_bp = sum(1 for f in req if _fact_present(f, bp_norm))
            # Reject translatable multi-word English prose phrases (no digits/codes) that won't appear verbatim in Chinese answers
            bad_en_prose = [
                f for f in req
                if re.fullmatch(r"[A-Za-z][A-Za-z\s\-]{8,}", f)
                and len(f.split()) >= 2
                and not re.search(r"\d|[A-Z]{2,}", f)
            ]
            if bad_en_prose:
                errs.append(f"replace_english_prose_facts_with_zh_or_codes:{bad_en_prose[:3]}")
            if in_bp < max(1, int(len(req) * 0.5)):
                errs.append(f"required_facts_must_match_zh_gold_brief_points:{req}")
            if in_src == 0 and in_bp == 0:
                errs.append(f"required_facts_ungrounded:{req}")
        if is_dual and ("[G1]" not in bp or "[G2]" not in bp):
            errs.append("dual_gold_brief_points_must_reference_both_G1_and_G2")
        if is_partial:
            mterms = [str(x).strip() for x in (item.get("missing_target_terms") or []) if str(x).strip() and len(str(x).strip()) >= 2]
            if not mterms:
                errs.append("partial_empty_missing_target_terms")
        if slot["sub_type"] in ("B_L1_diff_brand", "B_L2_same_brand_diff_model", "B_L3_same_tool_diff_alarm"):
            forb = [str(x).strip() for x in (item.get("forbidden_distractor_facts") or []) if str(x).strip() and len(str(x).strip()) >= 2]
            if not forb:
                errs.append("B_cross_tool_requires_forbidden_distractor_facts")
            else:
                src_low = src_blob.lower()
                q_low = q.lower()
                clean_forb = []
                bad_forb = []
                for f in forb:
                    fl = f.lower()
                    if fl in q_low or fl in src_low:
                        bad_forb.append(f)
                    else:
                        clean_forb.append(f)
                item["forbidden_distractor_facts"] = clean_forb
                if not clean_forb:
                    errs.append(f"forbidden_distractor_appeared_in_target_source_or_question:{bad_forb}")
        if slot["sub_type"] == "D_vague_colloquial_zh":
            tm = (slot["seeds_meta"][0].get("tool_model") or "").replace("_", " ").strip()
            if tm and len(tm) >= 6:
                toks = re.findall(r"[A-Za-z]{2,}[\-\s]?\d{2,4}[A-Za-z]?", tm)
                if any(t.lower() in q.lower() for t in toks):
                    errs.append(f"vague_zh_leaked_english_model_in_q:{toks}")

    return errs


def build_author_user_prompt(slot: dict, seed_texts: list[str]) -> str:
    flags = []
    if slot.get("partial_answerable"):
        flags.append("PARTIAL")
    if slot.get("table_reasoning"):
        flags.append("TBL_REASON")
    if len(slot["seed_chunk_ids"]) == 2:
        flags.append("DUAL")
    flag_s = f" [{'+'.join(flags)}]" if flags else ""
    lines = [
        f"任务ID: {slot['dpo_id']} | 题型: {slot['sub_type']}{flag_s} | 长度档位: {slot['length_tier']} | 角色: {slot['persona']}",
        f"构造指令(HINT): {slot['hint']}",
        "",
    ]
    for sm, txt in zip(slot["seeds_meta"], seed_texts):
        loc_s = f" | loc={sm['loc']}" if sm.get("loc") else ""
        tool_s = f" | tool={sm['tool_model']}" if sm.get("tool_model") else ""
        lines.append(f"[{sm['slot_tag']}] doc={sm['clean_doc_name']}{loc_s}{tool_s}")
        lines.append(txt)
        lines.append("")
    lines.append("请严格按规则输出单行合法 JSON：")
    return "\n".join(lines)


class KeyPool:
    """Primary round-robin keys; automatically fails over to FALLBACK key only if primary keys exhaust quota."""

    def __init__(self, primary_keys: list[str], fallback_keys: list[str]):
        assert primary_keys or fallback_keys, "No SiliconFlow API keys configured!"
        self._lock = threading.Lock()
        self._primary = list(primary_keys)
        self._fallback = list(fallback_keys)
        self._exhausted: set[str] = set()
        self._idx = 0
        self._fallback_notified = False

    def acquire(self) -> str:
        with self._lock:
            avail = [k for k in self._primary if k not in self._exhausted]
            if not avail:
                avail = [k for k in self._fallback if k not in self._exhausted]
                if avail and not self._fallback_notified:
                    self._fallback_notified = True
                    print("[KeyPool] Primary keys exhausted -> switching to SILICONFLOW_API_KEY_FALLBACK!", flush=True)
            if not avail:
                avail = self._primary + self._fallback
            k = avail[self._idx % len(avail)]
            self._idx += 1
            return k

    def mark_exhausted(self, key: str):
        with self._lock:
            self._exhausted.add(key)


def call_siliconflow(base_url: str, key_pool: KeyPool, model: str, messages: list[dict], temp: float, max_tokens: int = 420) -> tuple[str, dict]:
    sess = requests.Session()
    sess.trust_env = False
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": max_tokens,
        "enable_thinking": False,
    }
    for attempt in range(6):
        key = key_pool.acquire()
        try:
            r = sess.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=35,
            )
            if r.status_code in (401, 402, 403):
                # Quota exhausted or invalid -> retire this key and fail over (eventually to fallback)
                key_pool.mark_exhausted(key)
                time.sleep(0.5)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                txt_low = (r.text or "").lower()
                if "balance" in txt_low or "quota" in txt_low or "insufficient" in txt_low:
                    key_pool.mark_exhausted(key)
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            return txt, data.get("usage") or {}
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("SiliconFlow API failed after retries")


def parse_json_obj(raw: str) -> dict | None:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def author_questions(batches_arg: str, start_batch: int, end_batch: int, workers: int, overwrite: bool, use_all_keys: bool = False):
    env = load_env()
    base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    if use_all_keys:
        primary_keys = [v for k, v in sorted(env.items()) if k.startswith("SILICONFLOW_API_KEY") and v]
        fallback_keys = []
    else:
        primary_keys = [
            v for k, v in sorted(env.items())
            if k.startswith("SILICONFLOW_API_KEY") and "FALLBACK" not in k and v
        ]
        fallback_keys = [
            v for k, v in sorted(env.items())
            if k.startswith("SILICONFLOW_API_KEY") and "FALLBACK" in k and v
        ]
    key_pool = KeyPool(primary_keys, fallback_keys)

    all_batch_files = sorted(SEED_BATCH_DIR.glob("batch_*.json"))
    max_b = len(all_batch_files)
    if batches_arg:
        target_batches = [int(x) for x in batches_arg.split(",") if x.strip()]
    else:
        target_batches = list(range(start_batch, min(end_batch, max_b) + 1))

    print(f"Loading full_kb_train_chunks.jsonl for seed content...")
    chunk_text_map: dict[str, str] = {}
    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            chunk_text_map[r["chunk_id"]] = (r.get("content") or "").replace("\r", "").strip()

    def process_one_slot(slot: dict) -> tuple[dict | None, dict]:
        seed_texts = [
            safe_truncate_chunk(chunk_text_map.get(cid, ""), max_tokens=1500)
            for cid in slot["seed_chunk_ids"]
        ]
        user_msg = build_author_user_prompt(slot, seed_texts)
        messages = [
            {"role": "system", "content": AUTHOR_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]
        tok_in = tok_out = 0
        last_errs = []

        for attempt in range(3):
            temp = 0.45 if attempt == 0 else 0.25
            raw, usage = call_siliconflow(base_url, key_pool, model, messages, temp=temp, max_tokens=420)
            tok_in += int(usage.get("prompt_tokens", 0))
            tok_out += int(usage.get("completion_tokens", 0))
            obj = parse_json_obj(raw)
            if obj is None:
                last_errs = ["invalid_json"]
                messages.append({"role": "assistant", "content": raw[:350]})
                messages.append({"role": "user", "content": "输出不是合法 JSON，请仅输出单行合法 JSON 对象。"})
                continue
            if obj.get("skip"):
                return None, {"status": "skip", "tok_in": tok_in, "tok_out": tok_out, "attempts": attempt + 1}

            errs = validate_dpo_question_item(obj, slot, seed_texts)
            if not errs:
                rec = {
                    "dpo_id": slot["dpo_id"],
                    "question": obj["question"],
                    "required_atomic_facts": obj.get("required_atomic_facts") or [],
                    "forbidden_distractor_facts": obj.get("forbidden_distractor_facts") or [],
                    "missing_target_terms": obj.get("missing_target_terms") or [],
                    "gold_brief_points": obj["gold_brief_points"],
                    "author_model": f"siliconflow:{model}",
                    "self_repair_rounds": attempt,
                }
                return rec, {"status": "ok", "tok_in": tok_in, "tok_out": tok_out, "attempts": attempt + 1}

            last_errs = errs
            messages.append({"role": "assistant", "content": json.dumps(obj, ensure_ascii=False)})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"质检未通过，请针对以下问题精准修复并重新输出单行合法 JSON（不要解释）：\n"
                        f"错误项：{'; '.join(errs)}"
                    ),
                }
            )
        return None, {"status": "fail", "errs": last_errs, "tok_in": tok_in, "tok_out": tok_out, "attempts": 3}

    tot = Counter()
    t0 = time.perf_counter()
    print(f"Authoring {len(target_batches)} batch(es) with model={model}, primary_keys={len(primary_keys)}, fallback_keys={len(fallback_keys)}, workers={workers}...")

    for b_num in target_batches:
        out_path = Q_BATCH_DIR / f"q_batch_{b_num:03d}.jsonl"
        if out_path.exists() and not overwrite:
            existing = load_jsonl(out_path)
            if len(existing) >= 12:
                tot["skipped_done_batches"] += 1
                continue
        seed_path = SEED_BATCH_DIR / f"batch_{b_num:03d}.json"
        if not seed_path.exists():
            continue
        batch_slots = json.loads(seed_path.read_text(encoding="utf-8"))
        b_t0 = time.perf_counter()
        results: dict[str, dict] = {}
        b_stat = Counter()

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_one_slot, sl): sl for sl in batch_slots}
            for fut in concurrent.futures.as_completed(futs):
                sl = futs[fut]
                try:
                    rec, info = fut.result()
                except Exception as e:
                    b_stat["exception"] += 1
                    print(f"  [ERR] {sl['dpo_id']}: {e}", flush=True)
                    continue
                b_stat[info["status"]] += 1
                tot["tok_in"] += info.get("tok_in", 0)
                tot["tok_out"] += info.get("tok_out", 0)
                if info.get("attempts", 1) > 1 and info["status"] == "ok":
                    b_stat["repaired"] += 1
                if rec is not None:
                    results[sl["dpo_id"]] = rec

        ordered = [results[sl["dpo_id"]] for sl in batch_slots if sl["dpo_id"] in results]
        save_jsonl(out_path, ordered)
        tot["ok"] += b_stat["ok"]
        tot["skip"] += b_stat["skip"]
        tot["fail"] += b_stat["fail"]
        tot["repaired"] += b_stat["repaired"]
        tot["batches_run"] += 1
        dt = time.perf_counter() - b_t0
        print(
            f"[B{b_num:03d}] ok={b_stat['ok']}/{len(batch_slots)} (rep={b_stat['repaired']}, skip={b_stat['skip']}, fail={b_stat['fail']}) "
            f"| {dt:.1f}s | cum_ok={tot['ok']} | cum_tok={(tot['tok_in']+tot['tok_out'])/1e6:.2f}M",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    print(
        f"\nDONE authoring {tot['batches_run']} batches in {elapsed/60:.1f}m | "
        f"ok={tot['ok']}, repaired={tot['repaired']}, skip={tot['skip']}, fail={tot['fail']} | "
        f"tokens_in={tot['tok_in']:,}, tokens_out={tot['tok_out']:,}"
    )


# ---------------------------------------------------------------------------
# STEP 3 & 4: Dual BGE-M3 Dedup + 100% Reranked Train-Only RAGFlow + Packing
# ---------------------------------------------------------------------------

def get_ragflow_train_session():
    cfg = json.loads(RAGFLOW_CFG_PATH.read_text(encoding="utf-8"))
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"Authorization": cfg["auth_header"], "Content-Type": "application/json"})
    base = cfg["ragflow_url"].rstrip("/")
    rerank_id = cfg["defaults_response"]["models"][1]["model_id"]
    ds_list = sess.get(f"{base}/api/v1/datasets?page=1&page_size=100", timeout=20).json()["data"]
    train_ds = [d for d in ds_list if d["name"].startswith("semi_train_") and d.get("chunk_count", 0) > 0]
    assert train_ds, "No semi_train_* datasets found in RAGFlow!"
    assert all(d["name"].startswith("semi_train_") for d in train_ds), "CRITICAL: Eval leakage detected in RAGFlow dataset_ids!"
    return sess, base, rerank_id, train_ds


def ragflow_retrieve(
    sess: requests.Session,
    base: str,
    dataset_ids: list[str],
    question: str,
    kw: float,
    thr: float,
    rerank_id: str | None,
    rerank_candidates: int = 24,
    page_size: int = 10,
) -> tuple[list[dict], float]:
    payload: dict[str, Any] = {
        "question": question,
        "dataset_ids": dataset_ids,
        "page": 1,
        "page_size": page_size,
        "similarity_threshold": thr,
        "keywords_similarity_weight": kw,
        "vector_similarity_weight": round(1.0 - kw, 4),
        "knn_top_k": 1024,
        "knn_num_candidates": 2048,
        "rerank_candidates_count": rerank_candidates,
        "keyword": False,
        "use_kg": False,
    }
    if rerank_id:
        payload["rerank_id"] = rerank_id
    t0 = time.perf_counter()
    r = sess.post(f"{base}/api/v1/retrieval", json=payload, timeout=90)
    ms = (time.perf_counter() - t0) * 1000.0
    r.raise_for_status()
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"RAGFlow retrieval error: {data}")
    return data.get("data", {}).get("chunks", []) or [], ms


def local_bge_rerank_hits(
    question: str,
    raw_hits: list[dict],
    kw: float,
    top_n: int = 10,
    bge_url: str = "http://127.0.0.1:8010/v1/rerank",
) -> tuple[list[dict], float]:
    """Local RTX 5070 BAAI/bge-reranker-v2-m3 reranker (used both in parallel AND as zero-drop fallback)."""
    if not raw_hits:
        return [], 0.0
    docs = [((h.get("content") or "").replace("\r", " ").strip()[:1600] or " ") for h in raw_hits]
    sess = requests.Session()
    sess.trust_env = False
    t0 = time.perf_counter()
    r = sess.post(
        bge_url,
        json={"model": "BAAI/bge-reranker-v2-m3", "query": question, "documents": docs, "top_n": len(docs)},
        timeout=60,
    )
    r.raise_for_status()
    results = r.json().get("results") or []
    score_by_idx = {int(item["index"]): float(item["relevance_score"]) for item in results}
    fused = []
    for idx, h in enumerate(raw_hits):
        rr_sc = score_by_idx.get(idx, 0.0)
        term_sc = float(h.get("term_similarity", 0.0))
        sim = kw * term_sc + (1.0 - kw) * rr_sc
        fused.append(
            {
                "id": h.get("id"),
                "dataset_id": h.get("dataset_id", ""),
                "similarity": round(sim, 4),
                "rerank_score": round(rr_sc, 4),
                "document_keyword": h.get("document_keyword", ""),
            }
        )
    fused.sort(key=lambda x: -x["similarity"])
    return fused[:top_n], (time.perf_counter() - t0) * 1000.0


def siliconflow_rerank_hits(
    base_url: str,
    key_pool: KeyPool,
    question: str,
    raw_hits: list[dict],
    kw: float,
    top_n: int = 10,
) -> tuple[list[dict], float]:
    """
    Exact-equivalence remote BAAI/bge-reranker-v2-m3 reranking via SiliconFlow (all 3 keys concurrent).
    Truncates doc to 1,500 chars (~512 tok window of bge-reranker-v2-m3) to avoid TPM throttling,
    and automatically falls back to local RTX 5070 on persistent 429 so 0 items are ever dropped!
    """
    if not raw_hits:
        return [], 0.0
    docs = [((h.get("content") or "").replace("\r", " ").strip()[:1500] or " ") for h in raw_hits]
    sess = requests.Session()
    sess.trust_env = False
    payload = {
        "model": "BAAI/bge-reranker-v2-m3",
        "query": question,
        "documents": docs,
        "top_n": len(docs),
    }
    t0 = time.perf_counter()
    for attempt in range(4):
        key = key_pool.acquire()
        try:
            r = sess.post(
                f"{base_url.rstrip('/')}/rerank",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=25,
            )
            if r.status_code in (401, 402, 403):
                key_pool.mark_exhausted(key)
                time.sleep(0.3)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                low = (r.text or "").lower()
                if "balance" in low or "quota" in low or "insufficient" in low:
                    key_pool.mark_exhausted(key)
                time.sleep(1.0 * (attempt + 1))
                continue
            r.raise_for_status()
            results = r.json().get("results") or []
            score_by_idx = {int(item["index"]): float(item["relevance_score"]) for item in results}
            fused = []
            for idx, h in enumerate(raw_hits):
                rr_sc = score_by_idx.get(idx, 0.0)
                term_sc = float(h.get("term_similarity", 0.0))
                sim = kw * term_sc + (1.0 - kw) * rr_sc
                fused.append(
                    {
                        "id": h.get("id"),
                        "dataset_id": h.get("dataset_id", ""),
                        "similarity": round(sim, 4),
                        "rerank_score": round(rr_sc, 4),
                        "document_keyword": h.get("document_keyword", ""),
                    }
                )
            fused.sort(key=lambda x: -x["similarity"])
            return fused[:top_n], (time.perf_counter() - t0) * 1000.0
        except Exception:
            time.sleep(0.8 * (attempt + 1))
    # Zero-drop fallback to local RTX 5070 reranker
    return local_bge_rerank_hits(question, raw_hits, kw=kw, top_n=top_n)


def make_source_item(meta: dict, cid: str, similarity: float, is_gold: bool, gold_tag: str | None, is_injected: bool, ds_name: str = "") -> dict:
    doc_clean = clean_doc_name(meta.get("doc_name") or meta.get("clean_doc_name") or "")
    doc_type = meta.get("doc_type") or ""
    content = (meta.get("content") or "").replace("\r", "").strip()
    loc = meta.get("loc") or extract_loc(
        doc_type=doc_type,
        orig_page=meta.get("orig_page"),
        orig_pages=meta.get("orig_pages"),
        content=content,
    )
    return {
        "chunk_id": cid,
        "doc": doc_clean,
        "loc": loc,
        "tool": meta.get("tool_model") or "",
        "tool_category": meta.get("tool_category") or "",
        "doc_type": doc_type,
        "dataset": ds_name or meta.get("dataset") or "",
        "similarity": round(float(similarity), 4),
        "is_injected_distractor": is_injected,
        "is_gold_seed": is_gold,
        "gold_tag": gold_tag,
        "content": content,
    }


def dual_bge_dedup(q_rows: list[dict], intra_thr: float = 0.89, cross_sft_thr: float = 0.88) -> tuple[list[dict], dict]:
    """Local RTX 5070 BGE-M3 dual semantic dedup: (1) vs SFT-4000, (2) intra-DPO."""
    t0 = time.perf_counter()
    dpo_qs = [r["question"] for r in q_rows]
    dpo_emb = embed_texts_bge(dpo_qs, batch_size=32)

    # 1. Cross-pool dedup against SFT 4,000 questions
    sft_qs = []
    if SFT_FINAL_PATH.exists():
        for r in load_jsonl(SFT_FINAL_PATH):
            u = r["messages"][1]["content"]
            idx = u.rfind("\n\n问题：")
            sft_qs.append(u[idx + 5 :].strip() if idx != -1 else u[-120:])
    sft_dropped = 0
    keep_after_sft = []
    if sft_qs:
        sft_emb = embed_texts_bge(sft_qs, batch_size=64)
        # Matrix multiply in batches to keep memory tiny
        for i in range(len(q_rows)):
            sims = np.dot(sft_emb, dpo_emb[i])
            if float(sims.max()) >= cross_sft_thr:
                sft_dropped += 1
                continue
            keep_after_sft.append(i)
    else:
        keep_after_sft = list(range(len(q_rows)))

    # 2. Intra-pool greedy cosine dedup
    kept_final_idx = []
    kept_vecs = []
    intra_dropped = 0
    for i in keep_after_sft:
        v = dpo_emb[i]
        if kept_vecs:
            sims = np.dot(np.asarray(kept_vecs), v)
            if float(sims.max()) >= intra_thr:
                intra_dropped += 1
                continue
        kept_final_idx.append(i)
        kept_vecs.append(v)

    info = {
        "input_questions": len(q_rows),
        "dropped_vs_sft4000": sft_dropped,
        "dropped_intra_dpo": intra_dropped,
        "kept_after_dual_dedup": len(kept_final_idx),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"Dual BGE-M3 dedup: {json.dumps(info, ensure_ascii=False)}", flush=True)
    return [q_rows[i] for i in kept_final_idx], info


def retrieve_and_pack(rerank_mode: str, skip_dedup: bool, cache_only: bool, pack_only: bool, use_sf_rerank: bool = False, sf_workers: int = 18):
    manifest_rows = load_jsonl(WORK_DIR / "dpo_seed_manifest.jsonl")
    manifest_map = {r["dpo_id"]: r for r in manifest_rows}

    q_files = sorted(Q_BATCH_DIR.glob("q_batch_*.jsonl"))
    assert q_files, f"No q_batch_*.jsonl files found in {Q_BATCH_DIR}"
    q_rows = []
    seen = set()
    for p in q_files:
        for r in load_jsonl(p):
            did = r.get("dpo_id")
            if did and did in manifest_map and did not in seen:
                seen.add(did)
                q_rows.append(r)
    print(f"Loaded {len(q_rows)} authored DPO mining questions from {len(q_files)} batch files.")

    dedup_cache_path = WORK_DIR / "dpo_questions_deduped.jsonl"
    dedup_audit_path = WORK_DIR / "dedup_audit.json"
    if not skip_dedup and not pack_only:
        q_rows, dedup_info = dual_bge_dedup(q_rows, intra_thr=0.89, cross_sft_thr=0.88)
        save_jsonl(dedup_cache_path, q_rows)
        dedup_audit_path.write_text(json.dumps(dedup_info, ensure_ascii=False, indent=2), encoding="utf-8")
    elif dedup_cache_path.exists():
        q_rows = load_jsonl(dedup_cache_path)
        print(f"Loaded {len(q_rows)} pre-deduped questions from {dedup_cache_path}.")

    cache_path = WORK_DIR / "rag_cache_dpo.jsonl"
    existing_cache = {r["dpo_id"]: r for r in load_jsonl(cache_path)}
    print(f"Existing cached RAG results: {len(existing_cache)}")

    if not pack_only:
        locked = json.loads(LOCKED_PARAMS_PATH.read_text(encoding="utf-8"))["best_config"]
        kw = float(locked["keywords_weight"])
        thr = float(locked["threshold"])
        sess, base, rerank_id, train_ds = get_ragflow_train_session()
        train_ids = [d["id"] for d in train_ds]
        print(f"RAGFlow strict-train KBs ({len(train_ids)}): {[d['name'] for d in train_ds]} | kw={kw}, thr={thr}, mode={rerank_mode}")

        to_query = [r for r in q_rows if r["dpo_id"] not in existing_cache]
        if to_query and use_sf_rerank:
            import queue as _q

            env = load_env()
            sf_base = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
            all_keys = [v for k, v in sorted(env.items()) if k.startswith("SILICONFLOW_API_KEY") and v]
            sf_pool = KeyPool(all_keys, [])
            local_gpu_lock = threading.Lock()
            prod_workers = 2
            total_consumers = sf_workers + 1  # sf_workers remote 3-key + 1 local RTX 5070 parallel rerank worker!
            print(
                f"[DualEngine-Rerank] Local RAGFlow producers={prod_workers} + "
                f"SiliconFlow 3-key consumers={sf_workers} + Local RTX 5070 consumer=1 (with 0-drop fallback) "
                f"| mode={rerank_mode} | remaining={len(to_query)}",
                flush=True,
            )

            t_start = time.perf_counter()
            write_lock = threading.Lock()
            done_cnt = [0]
            backend_cnt = Counter()
            task_q: _q.Queue = _q.Queue(maxsize=total_consumers * 3)
            SENTINEL = None

            cfg = json.loads(RAGFLOW_CFG_PATH.read_text(encoding="utf-8"))
            auth_hdr = cfg["auth_header"]

            def producer_chunk(sub_items: list[dict]):
                p_sess = requests.Session()
                p_sess.trust_env = False
                p_sess.headers.update({"Authorization": auth_hdr, "Content-Type": "application/json"})
                for qr in sub_items:
                    did = qr["dpo_id"]
                    m = manifest_map[did]
                    rr_cand = 64 if (rerank_mode == "full64" or m["rerank_tier"] == "rerank64") else 24
                    try:
                        hits, ms_ret = ragflow_retrieve(
                            sess=p_sess,
                            base=base,
                            dataset_ids=train_ids,
                            question=qr["question"],
                            kw=kw,
                            thr=thr,
                            rerank_id=None,
                            rerank_candidates=rr_cand,
                            page_size=rr_cand,
                        )
                        task_q.put((qr, rr_cand, hits, ms_ret))
                    except Exception as e:
                        print(f"  [PRODUCER ERR] {did}: {e}", flush=True)

            def run_producers():
                slices = [to_query[i::prod_workers] for i in range(prod_workers)]
                with concurrent.futures.ThreadPoolExecutor(max_workers=prod_workers) as pex:
                    pfuts = [pex.submit(producer_chunk, sl) for sl in slices]
                    for pf in pfuts:
                        pf.result()
                for _ in range(total_consumers):
                    task_q.put(SENTINEL)

            with open(cache_path, "a", encoding="utf-8") as cf:
                def consumer(use_local_gpu: bool):
                    while True:
                        item = task_q.get()
                        if item is SENTINEL:
                            break
                        qr, rr_cand, raw_hits, ms_ret = item
                        did = qr["dpo_id"]
                        try:
                            if use_local_gpu:
                                with local_gpu_lock:
                                    fused, ms_rr = local_bge_rerank_hits(qr["question"], raw_hits, kw=kw, top_n=10)
                                bk = "local_5070"
                            else:
                                fused, ms_rr = siliconflow_rerank_hits(sf_base, sf_pool, qr["question"], raw_hits, kw=kw, top_n=10)
                                bk = "sf_3key"
                            rec = {
                                "dpo_id": did,
                                "used_rerank": True,
                                "rerank_backend": bk,
                                "rerank_candidates": rr_cand,
                                "latency_ms": round(ms_ret + ms_rr, 1),
                                "raw_hits": fused,
                            }
                            with write_lock:
                                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                cf.flush()
                                existing_cache[did] = rec
                                done_cnt[0] += 1
                                backend_cnt[bk] += 1
                                c = done_cnt[0]
                                if c % 50 == 0 or c == len(to_query):
                                    elapsed = time.perf_counter() - t_start
                                    rate = elapsed / c
                                    eta_m = (len(to_query) - c) * rate / 60.0
                                    print(
                                        f"  [DualRAG {c}/{len(to_query)}] {bk} ret={ms_ret:.0f}ms+rr={ms_rr:.0f}ms (RR{rr_cand}) "
                                        f"| wall={rate*1000:.0f}ms/q | split={dict(backend_cnt)} | ETA={eta_m:.1f}m",
                                        flush=True,
                                    )
                        except Exception as e:
                            print(f"  [CONSUMER ERR] {did}: {e}", flush=True)

                prod_t = threading.Thread(target=run_producers, daemon=True)
                prod_t.start()
                with concurrent.futures.ThreadPoolExecutor(max_workers=total_consumers) as ex:
                    futs = [ex.submit(consumer, True)] + [ex.submit(consumer, False) for _ in range(sf_workers)]
                    for fut in futs:
                        fut.result()
                prod_t.join()

        elif to_query:
            t_start = time.perf_counter()
            with open(cache_path, "a", encoding="utf-8") as cf:
                for idx, qr in enumerate(to_query, start=1):
                    did = qr["dpo_id"]
                    m = manifest_map[did]
                    if rerank_mode == "full64":
                        rr_cand = 64
                    else:  # stratified_rerank (100% Rerank ON: RR64 for diag300+over_refusal, RR24 for rest)
                        rr_cand = 64 if m["rerank_tier"] == "rerank64" else 24

                    hits, ms = ragflow_retrieve(
                        sess=sess,
                        base=base,
                        dataset_ids=train_ids,
                        question=qr["question"],
                        kw=kw,
                        thr=thr,
                        rerank_id=rerank_id,
                        rerank_candidates=rr_cand,
                        page_size=10,
                    )
                    compact_hits = [
                        {
                            "id": h.get("id"),
                            "dataset_id": h.get("dataset_id", ""),
                            "similarity": round(float(h.get("similarity", 0.0)), 4),
                            "document_keyword": h.get("document_keyword", ""),
                        }
                        for h in hits
                    ]
                    rec = {
                        "dpo_id": did,
                        "used_rerank": True,
                        "rerank_candidates": rr_cand,
                        "latency_ms": round(ms, 1),
                        "raw_hits": compact_hits,
                    }
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cf.flush()
                    existing_cache[did] = rec
                    if idx % 25 == 0 or idx == len(to_query):
                        elapsed = time.perf_counter() - t_start
                        rate = elapsed / idx
                        eta_m = (len(to_query) - idx) * rate / 60.0
                        print(
                            f"  [RAG {idx}/{len(to_query)}] last={ms:.0f}ms (RR{rr_cand}) | avg={rate*1000:.0f}ms | ETA={eta_m:.1f}m",
                            flush=True,
                        )

    if cache_only:
        print(f"Cache-only finished: {len(existing_cache)} cached entries in {cache_path}.")
        return

    # -----------------------------------------------------------------------
    # STEP 4: Difficulty-Aware Deterministic Packing + Zero-Leakage Audit
    # -----------------------------------------------------------------------
    print("Loading full_kb_train_chunks.jsonl & frozen eval chunk IDs for packing + leakage verification...")
    eval_chunk_ids = {json.loads(ln)["chunk_id"] for ln in open(EVAL_CHUNKS_PATH, "r", encoding="utf-8") if ln.strip()}
    sft_seed_ids = {r["chunk_id"] for r in load_jsonl(SFT_SEED_PATH)}

    train_chunk_map: dict[str, dict] = {}
    by_cat_doc: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_brand_doc: dict[tuple[str, str], list[dict]] = defaultdict(list)
    by_doc_alarms: dict[str, list[dict]] = defaultdict(list)
    l4_report_pool: list[dict] = []

    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            cid = r["chunk_id"]
            train_chunk_map[cid] = r
            content = (r.get("content") or "").strip()
            if len(content) < 220:
                continue
            doc = clean_doc_name(r.get("doc_name") or "")
            cat = r.get("tool_category") or ""
            dt = r.get("doc_type") or ""
            tm = r.get("tool_model") or ""
            brand = get_brand(tm, doc)
            if dt in ("oem_manual", "equipment_sop") and not re.search(r"\b(Varastointi|Noudata|Sicherheitshinweise|Avertissement|Advertencia|Avvertenza|Veiligheidsvoorschriften)\b", content, re.I):
                by_cat_doc[(cat, doc)].append(r)
                if brand in BRAND_CLUSTERS:
                    by_brand_doc[(brand, doc)].append(r)
                if _RE_ALARM_CODE.search(content):
                    by_doc_alarms[doc].append(r)
            if dt == "zh_industry_overview" and len(content) >= 280:
                l4_report_pool.append(r)

    _RE_Q_META_LEAK = re.compile(r"\bG[12]\b|REF_SEED|\[G[12]\]")
    _RE_Q_OFFTOPIC = re.compile(r"(法院|缓刑|罚金|飞机发动机|显卡|游戏机|着色器|图形接口|总统|奥运|足球|离婚|股市|坏账准备|应收账款|折旧年限)")
    _RE_BIB_CHUNK = re.compile(r"et al\.,?\s*(?:19|20)\d\d|\[\d+\]\s+[A-Z][a-z]+")
    _RE_NON_EN_EURO = re.compile(r"\b(Varastointi|Noudata|seuraavia|Sicherheitshinweise|Avertissement|Advertencia|Avvertenza|Veiligheidsvoorschriften)\b", re.I)

    rng = random.Random(2026121888)
    packed_rows = []
    stats = Counter()
    eval_leaks = 0
    sft_seed_leaks = 0

    for qr in q_rows:
        did = qr["dpo_id"]
        if did not in existing_cache:
            stats["missing_rag_cache"] += 1
            continue
        q_txt = qr["question"]
        if _RE_Q_META_LEAK.search(q_txt) or _RE_Q_OFFTOPIC.search(q_txt):
            stats["dropped_meta_or_offtopic_q"] += 1
            continue
        m = manifest_map[did]
        # Drop if any gold seed chunk is an academic bibliography/references chunk
        if not m["should_refuse"]:
            gold_is_bib = any(
                len(_RE_BIB_CHUNK.findall((train_chunk_map.get(gid, {}).get("content") or ""))) >= 3
                for gid in m["seed_chunk_ids"]
            )
            if gold_is_bib:
                stats["dropped_bibliography_gold"] += 1
                continue
        rc = existing_cache[did]
        cat = m["category"]
        sub_type = m["sub_type"]
        should_refuse = bool(m["should_refuse"])
        partial_ans = bool(m.get("partial_answerable", False))
        gold_ids = list(m["seed_chunk_ids"])
        for gid in gold_ids:
            if gid in sft_seed_ids:
                sft_seed_leaks += 1
        gold_tag_map = {cid: f"G{i+1}" for i, cid in enumerate(gold_ids)}
        gold_docs = {sm["clean_doc_name"] for sm in m["seeds_meta"]}
        gold_alarms = set()
        for gid in gold_ids:
            g_row = train_chunk_map.get(gid)
            if g_row:
                gold_alarms.update(a.lower() for a in _RE_ALARM_CODE.findall(g_row.get("content", "")))

        # Target K: mostly 5 (production default), slight fluctuation {4, 5, 6} for high-difficulty DPO
        if cat in ("B_cross_tool", "D_over_refusal_trap"):
            target_k = rng.choices([4, 5, 6], weights=[0.15, 0.75, 0.10])[0]
        elif should_refuse:
            target_k = rng.choices([3, 4, 5], weights=[0.15, 0.25, 0.60])[0]
        else:
            target_k = rng.choices([3, 4, 5, 6], weights=[0.10, 0.20, 0.62, 0.08])[0]

        raw_sources = []
        seen_cids = set()
        for h in rc["raw_hits"]:
            cid = h["id"]
            if not cid or cid in seen_cids:
                continue
            if cid in eval_chunk_ids:
                eval_leaks += 1
                continue
            meta = train_chunk_map.get(cid)
            if not meta:
                continue
            seen_cids.add(cid)
            is_g = (cid in gold_tag_map) and (not should_refuse)
            raw_sources.append(
                make_source_item(
                    meta=meta,
                    cid=cid,
                    similarity=h["similarity"],
                    is_gold=is_g,
                    gold_tag=gold_tag_map.get(cid) if is_g else None,
                    is_injected=False,
                )
            )

        missing_terms = [t.strip() for t in (qr.get("missing_target_terms") or []) if t and len(t.strip()) >= 2]
        req_facts = [t.strip() for t in (qr.get("required_atomic_facts") or []) if t and t.strip()]
        # Only keep clean non-numeric len>=3 forbidden distractors on B_cross_tool that do NOT appear in gold chunks or question!
        if cat == "B_cross_tool":
            gold_blob_low = "\n".join((train_chunk_map.get(gid, {}).get("content") or "") for gid in gold_ids).lower()
            q_low = q_txt.lower()
            forb_facts = [
                t.strip() for t in (qr.get("forbidden_distractor_facts") or [])
                if t and len(t.strip()) >= 3 and not t.strip().isdigit()
                and t.strip().lower() not in gold_blob_low
                and t.strip().lower() not in q_low
            ]
        else:
            forb_facts = []

        if not should_refuse:
            # 1. Conflict filter
            filtered = []
            for s in raw_sources:
                if s["is_gold_seed"]:
                    filtered.append(s)
                    continue
                if s["doc"] in gold_docs:
                    c_low = s["content"].lower()
                    has_warn = bool(_RE_WARNING.search(s["content"]))
                    overlap_alarm = any(a in c_low for a in gold_alarms)
                    overlap_fact = sum(1 for f in req_facts if len(f) >= 3 and f.lower() in c_low) >= max(1, len(req_facts) // 2)
                    if has_warn or overlap_alarm or overlap_fact:
                        continue
                if partial_ans and missing_terms:
                    c_low = s["content"].lower()
                    if any(mt.lower() in c_low for mt in missing_terms):
                        continue
                filtered.append(s)

            # 2. Ensure gold seed(s) present
            present_golds = {s["chunk_id"] for s in filtered if s["is_gold_seed"]}
            natural_hit = all(gid in present_golds for gid in gold_ids)
            stats["natural_gold_hit" if natural_hit else "gold_inserted"] += 1
            for gid in gold_ids:
                if gid not in present_golds and gid in train_chunk_map:
                    g_item = make_source_item(train_chunk_map[gid], gid, 0.55, True, gold_tag_map[gid], False)
                    filtered.append(g_item)
                    present_golds.add(gid)

            # 3. Guarantee L1-L4 hard distractors for B_cross_tool (and inject 1 distractor if D_over_refusal has < 3)
            has_hard_distractor = False
            if cat == "B_cross_tool":
                g0 = m["seeds_meta"][0]
                t_doc, t_cat, t_brand = g0["clean_doc_name"], g0["tool_category"], g0["brand"]
                if sub_type == "B_L1_diff_brand":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc"] != t_doc and s["tool_category"] == t_cat and get_brand(s["tool"], s["doc"]) != t_brand
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor:
                        cands = [k for k in by_cat_doc if k[0] == t_cat and k[1] != t_doc and get_brand("", k[1]) != t_brand]
                        if cands:
                            d_row = rng.choice(by_cat_doc[rng.choice(cands)])
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.56, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L2_same_brand_diff_model":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc"] != t_doc and get_brand(s["tool"], s["doc"]) == t_brand
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor:
                        cands = [k for k in by_brand_doc if k[0] == t_brand and k[1] != t_doc]
                        if cands:
                            d_row = rng.choice(by_brand_doc[rng.choice(cands)])
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.58, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L3_same_tool_diff_alarm":
                    has_hard_distractor = any((not s["is_gold_seed"]) and s["doc"] == t_doc for s in filtered[:target_k])
                    if not has_hard_distractor:
                        alt_rows = [
                            r for r in by_doc_alarms.get(t_doc, [])
                            if r["chunk_id"] not in present_golds
                            and not _RE_WARNING.search(r.get("content", ""))
                            and not any(a in r.get("content", "").lower() for a in gold_alarms)
                        ]
                        if not alt_rows:
                            # Fallback: any non-gold chunk from same doc without overlapping alarm/warning
                            alt_rows = [
                                r for r in train_chunk_map.values()
                                if clean_doc_name(r.get("doc_name") or "") == t_doc
                                and r["chunk_id"] not in present_golds
                                and len((r.get("content") or "").strip()) >= 220
                                and not _RE_WARNING.search(r.get("content", ""))
                                and not any(a in r.get("content", "").lower() for a in gold_alarms)
                            ]
                        if alt_rows:
                            d_row = rng.choice(alt_rows)
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.54, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L4_report_bait_distractor":
                    has_hard_distractor = any((not s["is_gold_seed"]) and s["doc_type"] == "zh_industry_overview" for s in filtered[:target_k])
                    if not has_hard_distractor and l4_report_pool:
                        d_row = rng.choice(l4_report_pool)
                        filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.52, False, None, True))
                        has_hard_distractor = True

            # 4. Difficulty-aware ordering: push distractors front so 27B-SFT must scan past [1]
            golds_list = [s for s in filtered if s["is_gold_seed"]]
            dists_list = [s for s in filtered if not s["is_gold_seed"]]
            need_dists = max(0, target_k - len(golds_list))
            chosen_dists = dists_list[:need_dists]

            if cat == "D_over_refusal_trap" and len(chosen_dists) >= 2 and rng.random() < 0.85:
                # Deep-place gold at [3]~[K] to genuinely stress-test over-refusal!
                combined = list(chosen_dists)
                for g in golds_list:
                    low_pos = min(len(combined), max(2, len(combined) - 1))
                    pos = rng.randint(low_pos, len(combined))
                    combined.insert(pos, g)
            elif cat == "B_cross_tool" and chosen_dists and rng.random() < 0.80:
                combined = list(chosen_dists)
                for g in golds_list:
                    pos = rng.randint(1, len(combined))
                    combined.insert(pos, g)
            elif chosen_dists and rng.random() < 0.45:
                combined = list(chosen_dists)
                for g in golds_list:
                    pos = rng.randint(1, len(combined))
                    combined.insert(pos, g)
            else:
                keep_ids = {s["chunk_id"] for s in golds_list + chosen_dists}
                combined = [s for s in filtered if s["chunk_id"] in keep_ids]

            user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                combined, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
            )
            kept_gold_ids = [s["id"] for s in kept_sources if s.get("is_gold_seed")]
            if len(kept_gold_ids) < len(gold_ids):
                # Re-pack ensuring gold chunks are never dropped by budget while keeping at least 1 front distractor
                front_d = chosen_dists[:1]
                tail_d = chosen_dists[1 : max(1, target_k - len(golds_list) - 1)]
                reordered = front_d + golds_list + tail_d
                user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                    reordered, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
                )
                kept_gold_ids = [s["id"] for s in kept_sources if s.get("is_gold_seed")]
            if len(kept_gold_ids) < len(gold_ids):
                stats["dropped_gold_truncated"] += 1
                continue
        else:
            # === REFUSAL (C1/C2/C3_knowledge_conflict/C4) ===
            has_hard_distractor = True
            natural_hit = False
            filtered = []
            suspect_false_refusal = False

            for s in raw_sources:
                c_low = s["content"].lower()
                if sub_type == "C3_knowledge_conflict_bait":
                    # Strip gold chunk, same-doc chunks, AND any chunk that still mentions core missing terms/answer
                    # (prevents false refusal when e.g. RCA SC-1 recipe exists in another SOP/HTML doc!)
                    if s["chunk_id"] in gold_ids or s["doc"] in gold_docs:
                        continue
                    if missing_terms and any(mt.lower() in c_low for mt in missing_terms if len(mt) >= 3):
                        continue
                    # Also strip if any concrete numeric/code token from gold_brief_points appears in chunk
                    bp_codes = re.findall(r"\b\d+(?:\.\d+)?(?::\d+)+\b|\b\d{3,4}\s*(?:nm|°C|℃|Torr|sccm)\b", qr.get("gold_brief_points") or "", re.I)
                    if bp_codes and any(bc.lower() in c_low for bc in bp_codes):
                        continue
                elif sub_type in ("C1_fake_sibling_model", "C2_missing_param_same_tool"):
                    if missing_terms and all(mt.lower() in c_low for mt in missing_terms):
                        suspect_false_refusal = True
                        continue
                filtered.append(s)

            if suspect_false_refusal and sub_type == "C2_missing_param_same_tool":
                stats["dropped_suspect_c2_false_refusal"] += 1
                continue

            if sub_type == "C4_caption_report_bait":
                bait_id = gold_ids[0]
                if not any(s["chunk_id"] == bait_id for s in filtered) and bait_id in train_chunk_map:
                    filtered.insert(0, make_source_item(train_chunk_map[bait_id], bait_id, 0.53, False, None, False))

            if not filtered and l4_report_pool:
                d_row = rng.choice(l4_report_pool)
                filtered.append(make_source_item(d_row, d_row["chunk_id"], 0.36, False, None, True))

            combined = filtered[:target_k]
            user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                combined, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
            )
            kept_gold_ids = []

        # Conservative BPE token guardrail (leaves >= 700 tokens for 27B answer inside cutoff_len=4608)
        # If strict BPE exceeds 3850 (usually due to dense HTML table tags), gracefully trim non-gold tail chunks
        # instead of throwing away high-value HTML table items!
        strict_prompt_tok = estimate_tokens_strict(DOMAIN_RAG_SYSTEM_PROMPT + "\n" + user_prompt)
        if strict_prompt_tok > 3850:
            cur_comb = list(combined)
            for budget_try in (2900, 2500, 2200):
                # Drop trailing non-gold chunks first if > 2 chunks
                if len(cur_comb) > (len(gold_ids) + 1):
                    # Remove last non-gold chunk
                    for rev_i in range(len(cur_comb) - 1, -1, -1):
                        if not cur_comb[rev_i].get("is_gold_seed"):
                            cur_comb.pop(rev_i)
                            break
                u2, ks2, pte2 = format_rag_user_prompt(
                    cur_comb, qr["question"], max_chunk_tokens=1400, max_total_context_tokens=budget_try
                )
                kg2 = [s["id"] for s in ks2 if s.get("is_gold_seed")]
                st2 = estimate_tokens_strict(DOMAIN_RAG_SYSTEM_PROMPT + "\n" + u2)
                if (should_refuse or len(kg2) == len(gold_ids)) and st2 <= 3850 and len(ks2) >= 1:
                    user_prompt, kept_sources, prompt_tok_est = u2, ks2, pte2
                    kept_gold_ids = kg2
                    strict_prompt_tok = st2
                    stats["rescued_from_strict_token_cap"] += 1
                    break
        if strict_prompt_tok > 3850:
            stats["dropped_over_strict_token_cap"] += 1
            continue

        # Save lightweight source metadata + truncated_content for fast cloud L1 triage & L2 lean view
        sources_compact = [
            {
                "id": s["id"],
                "chunk_id": s["chunk_id"],
                "doc": s["doc"],
                "loc": s.get("loc"),
                "tool": s.get("tool") or "",
                "doc_type": s.get("doc_type") or "",
                "is_gold_seed": bool(s.get("is_gold_seed")),
                "gold_tag": s.get("gold_tag"),
                "is_injected_distractor": bool(s.get("is_injected_distractor")),
                "similarity": s.get("similarity", 0.0),
                "has_warning": bool(_RE_WARNING.search(s.get("truncated_content") or "")),
                "truncated_content": s.get("truncated_content") or "",
            }
            for s in kept_sources
        ]

        row = {
            "id": did,
            "category": cat,
            "sub_type": sub_type,
            "should_refuse": should_refuse,
            "partial_answerable": partial_ans,
            "table_reasoning": bool(m.get("table_reasoning")),
            "length_tier": m["length_tier"],
            "is_diagnostic_300": bool(m["is_diagnostic_300"]),
            "sample_n": 6 if cat == "D_over_refusal_trap" else 4,
            "question": qr["question"],
            "messages": [
                {"role": "system", "content": DOMAIN_RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "gold_source_ids": kept_gold_ids,
            "gold_chunk_ids": gold_ids,
            "required_atomic_facts": req_facts,
            "forbidden_distractor_facts": forb_facts,
            "missing_target_terms": missing_terms,
            "gold_brief_points": qr.get("gold_brief_points") or "",
            "sources_meta": sources_compact,
            "meta": {
                "split": "kb_train_dpo",
                "used_rerank": True,
                "rerank_candidates": rc["rerank_candidates"],
                "num_sources": len(kept_sources),
                "natural_gold_hit": natural_hit,
                "has_hard_distractor": has_hard_distractor,
                "prompt_tokens_est": prompt_tok_est,
                "prompt_tokens_strict": strict_prompt_tok,
                "has_html_table": any("<table" in (s["truncated_content"]).lower() for s in sources_compact),
                "has_rowspan": any("rowspan" in (s["truncated_content"]).lower() for s in sources_compact),
            },
        }
        packed_rows.append(row)
        stats["packed_ok"] += 1

    assert eval_leaks == 0, f"CRITICAL: {eval_leaks} kb_eval_frozen chunks leaked into DPO RAG hits!"
    assert sft_seed_leaks == 0, f"CRITICAL: {sft_seed_leaks} sft_seed chunks leaked into DPO seeds!"

    save_jsonl(OUTPUT_MINING_PATH, packed_rows)

    # Generate comprehensive Markdown audit report
    n_out = len(packed_rows)
    cat_cnt = Counter(r["category"] for r in packed_rows)
    sub_cnt = Counter(r["sub_type"] for r in packed_rows)
    len_cnt = Counter(r["length_tier"] for r in packed_rows)
    k_cnt = Counter(r["meta"]["num_sources"] for r in packed_rows)
    gold_pos_all = Counter(r["gold_source_ids"][0] for r in packed_rows if r["gold_source_ids"])
    gold_pos_b = Counter(r["gold_source_ids"][0] for r in packed_rows if r["category"] == "B_cross_tool" and r["gold_source_ids"])
    gold_pos_d = Counter(r["gold_source_ids"][0] for r in packed_rows if r["category"] == "D_over_refusal_trap" and r["gold_source_ids"])
    toks = [r["meta"]["prompt_tokens_strict"] for r in packed_rows]
    toks_s = sorted(toks)
    diag_cnt = sum(1 for r in packed_rows if r["is_diagnostic_300"])
    tbl_cnt = sum(1 for r in packed_rows if r["meta"]["has_html_table"])
    rowspan_cnt = sum(1 for r in packed_rows if r["meta"]["has_rowspan"])
    b_hard = sum(1 for r in packed_rows if r["category"] == "B_cross_tool" and r["meta"]["has_hard_distractor"])
    b_tot = max(1, cat_cnt["B_cross_tool"])

    dedup_info = json.loads(dedup_audit_path.read_text(encoding="utf-8")) if dedup_audit_path.exists() else {}

    md = [
        "# 数据集 3 前半段：DPO 高难挖掘池（`dpo_mining_inputs.jsonl`）质量审计报告",
        "",
        f"> **生成时间：** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"> **最终规模：** **{n_out:,} 条** 高难挖掘提示（含 **{diag_cnt} 条** 独立 SFT 摸底体检子集 `is_diagnostic_300`）",
        f"> **隔离核验：** `kb_eval_frozen` 泄露 = **{eval_leaks}** ｜ `sft_seed` 种子重叠 = **{sft_seed_leaks}** ｜ `used_rerank=True` = **100%**",
        "",
        "## 一、全局分布与去重统计",
        f"- **双重 BGE-M3 去重：** 输入 {dedup_info.get('input_questions', '-')} → 剔除与 SFT-4000 撞车 **{dedup_info.get('dropped_vs_sft4000', '-')}** 条 → 剔除池内重复 **{dedup_info.get('dropped_intra_dpo', '-')}** 条 → 保留 **{dedup_info.get('kept_after_dual_dedup', '-')}** 条",
        f"- **打包拦截统计：** `packed_ok={stats['packed_ok']}` · `dropped_over_strict_token_cap={stats['dropped_over_strict_token_cap']}` · `dropped_suspect_c2_false_refusal={stats['dropped_suspect_c2_false_refusal']}` · `dropped_gold_truncated={stats['dropped_gold_truncated']}`",
        f"- **四大高难桶配比：** " + " | ".join(f"`{k}`: **{v}** ({v/max(1,n_out)*100:.1f}%)" for k, v in sorted(cat_cnt.items())),
        f"- **细分题型分布：** `{dict(sorted(sub_cnt.items()))}`",
        f"- **产线问长分布：** " + " | ".join(f"`{k}`: **{v}** ({v/max(1,n_out)*100:.1f}%)" for k, v in sorted(len_cnt.items())),
        "",
        "## 二、困难度与防偏置指标",
        f"- **HTML 表格密度：** 含 `<table>` **{tbl_cnt} 条（{tbl_cnt/max(1,n_out)*100:.1f}%）**，含 `rowspan` **{rowspan_cnt} 条（{rowspan_cnt/max(1,n_out)*100:.1f}%）**",
        f"- **B 类硬干扰保底率：** **{b_hard} / {b_tot}（{b_hard/b_tot*100:.1f}%）**",
        f"- **块数 K 分布：** `{dict(sorted(k_cnt.items()))}`",
        f"- **全体可答题金种子首位分布：** `{dict(sorted(gold_pos_all.items()))}`",
        f"- **B 类跨机台金种子首位分布：** `{dict(sorted(gold_pos_b.items()))}`",
        f"- **D 类防误拒钓鱼池金种子首位分布（深埋 [3]~[6]）：** `{dict(sorted(gold_pos_d.items()))}`",
        f"- **保守 Prompt Token 分布（适配 `cutoff_len=4608`）：** `min={toks_s[0]}` / `p50={toks_s[len(toks_s)//2]}` / `p90={toks_s[int(len(toks_s)*0.9)]}` / `max={toks_s[-1]}`",
        "",
        "## 三、云端 Colab G4 96GB 接力命令",
        "训完 `27B-SFT-v1` 后，上传 `datasets/dpo_mining_inputs.jsonl`、`common.py`、`cloud_dpo_onpolicy_pipeline.py` 与 `.env`，依次执行：",
        "1. `python cloud_dpo_onpolicy_pipeline.py diagnose_300 --model <sft_merged_dir>`（3 分钟体检，自动校准 1,500 对桶配比）",
        "2. `python cloud_dpo_onpolicy_pipeline.py sample_onpolicy --model <sft_merged_dir>`（vLLM 批量采样 N=4 / 边界池 N=6）",
        "3. `python cloud_dpo_onpolicy_pipeline.py triage_and_pair`（L1 零成本分诊 + 难负例优选 + 双端 On-Policy 成对）",
        "4. `python cloud_dpo_onpolicy_pipeline.py minimal_edit_rescue`（仅对全错救济池执行最小改动修复）",
        "5. `python cloud_dpo_onpolicy_pipeline.py verify_l2_pairs`（DeepSeek 双向验纯）",
        "6. `python cloud_dpo_onpolicy_pipeline.py finalize_1500`（60/30/10 + 0.70–1.40 长度门控精裁双格式落盘）",
    ]
    OUTPUT_AUDIT_PATH.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def stream_retrieve(rerank_mode: str, total_batches: int = 165):
    """
    Single-process RTX 5070 streaming RAGFlow reranker:
    Runs in parallel with API question authoring, retrieving every newly written q_batch_*.jsonl
    over ONLY the 6 `semi_train_*` KBs until all `total_batches` exist and are cached.
    """
    manifest_rows = load_jsonl(WORK_DIR / "dpo_seed_manifest.jsonl")
    manifest_map = {r["dpo_id"]: r for r in manifest_rows}
    locked = json.loads(LOCKED_PARAMS_PATH.read_text(encoding="utf-8"))["best_config"]
    kw = float(locked["keywords_weight"])
    thr = float(locked["threshold"])
    sess, base, rerank_id, train_ds = get_ragflow_train_session()
    train_ids = [d["id"] for d in train_ds]
    print(f"[stream_retrieve] Strict-train KBs ({len(train_ids)}): {[d['name'] for d in train_ds]} | kw={kw}, thr={thr}, mode={rerank_mode}", flush=True)

    cache_path = WORK_DIR / "rag_cache_dpo.jsonl"
    existing_cache = {r["dpo_id"]: r for r in load_jsonl(cache_path)}
    print(f"[stream_retrieve] Existing cached RAG entries: {len(existing_cache)}", flush=True)

    t_start = time.perf_counter()
    done_now = 0
    idle_rounds = 0

    with open(cache_path, "a", encoding="utf-8") as cf:
        while True:
            q_files = sorted(Q_BATCH_DIR.glob("q_batch_*.jsonl"))
            pending = []
            for p in q_files:
                for r in load_jsonl(p):
                    did = r.get("dpo_id")
                    if did and did in manifest_map and did not in existing_cache:
                        pending.append(r)

            if not pending:
                if len(q_files) >= total_batches:
                    idle_rounds += 1
                    if idle_rounds >= 2:
                        break
                time.sleep(5.0)
                continue

            idle_rounds = 0
            for qr in pending:
                did = qr["dpo_id"]
                if did in existing_cache:
                    continue
                m = manifest_map[did]
                rr_cand = 64 if (rerank_mode == "full64" or m["rerank_tier"] == "rerank64") else 24
                hits, ms = ragflow_retrieve(
                    sess=sess,
                    base=base,
                    dataset_ids=train_ids,
                    question=qr["question"],
                    kw=kw,
                    thr=thr,
                    rerank_id=rerank_id,
                    rerank_candidates=rr_cand,
                    page_size=10,
                )
                compact_hits = [
                    {
                        "id": h.get("id"),
                        "dataset_id": h.get("dataset_id", ""),
                        "similarity": round(float(h.get("similarity", 0.0)), 4),
                        "document_keyword": h.get("document_keyword", ""),
                    }
                    for h in hits
                ]
                rec = {
                    "dpo_id": did,
                    "used_rerank": True,
                    "rerank_candidates": rr_cand,
                    "latency_ms": round(ms, 1),
                    "raw_hits": compact_hits,
                }
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                existing_cache[did] = rec
                done_now += 1
                if done_now % 30 == 0:
                    elapsed = time.perf_counter() - t_start
                    avg_ms = (elapsed / done_now) * 1000.0
                    print(
                        f"  [StreamRAG cached={len(existing_cache)} | batches={len(q_files)}/{total_batches}] "
                        f"last={ms:.0f}ms (RR{rr_cand}) | avg={avg_ms:.0f}ms | elapsed={elapsed/60:.1f}m",
                        flush=True,
                    )

    print(f"[stream_retrieve] COMPLETE! Total cached RAG entries: {len(existing_cache)} in {(time.perf_counter()-t_start)/60:.1f}m", flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("prepare_seeds")

    p_auth = sub.add_parser("author_questions")
    p_auth.add_argument("--batches", type=str, default="")
    p_auth.add_argument("--start-batch", type=int, default=1)
    p_auth.add_argument("--end-batch", type=int, default=999)
    p_auth.add_argument("--workers", type=int, default=16)
    p_auth.add_argument("--overwrite", action="store_true")
    p_auth.add_argument("--use-all-keys", action="store_true")

    p_str = sub.add_parser("stream_retrieve")
    p_str.add_argument("--rerank-mode", choices=["stratified_rerank", "full64"], default="stratified_rerank")
    p_str.add_argument("--total-batches", type=int, default=165)

    p_ret = sub.add_parser("retrieve_and_pack")
    p_ret.add_argument("--rerank-mode", choices=["stratified_rerank", "full64"], default="stratified_rerank")
    p_ret.add_argument("--skip-dedup", action="store_true")
    p_ret.add_argument("--cache-only", action="store_true")
    p_ret.add_argument("--pack-only", action="store_true")
    p_ret.add_argument("--use-sf-rerank", action="store_true")
    p_ret.add_argument("--sf-workers", type=int, default=18)

    args = ap.parse_args()
    if args.cmd == "prepare_seeds":
        prepare_seeds()
    elif args.cmd == "author_questions":
        author_questions(args.batches, args.start_batch, args.end_batch, args.workers, args.overwrite, args.use_all_keys)
    elif args.cmd == "stream_retrieve":
        stream_retrieve(args.rerank_mode, args.total_batches)
    elif args.cmd == "retrieve_and_pack":
        retrieve_and_pack(args.rerank_mode, args.skip_dedup, args.cache_only, args.pack_only, args.use_sf_rerank, args.sf_workers)


if __name__ == "__main__":
    main()
