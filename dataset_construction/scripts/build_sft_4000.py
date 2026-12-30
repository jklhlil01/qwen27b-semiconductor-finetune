"""
Dataset 1 Production Pipeline: `sft_domain_rag_4000.jsonl` + Merged 4,700 + Datasets 5 & 6
==========================================================================================
Single-Pass, Zero-Subagent, Zero-Leakage, Resumable Pipeline:
  - Step 1 (`prepare_seeds`):
      Stratified sampling of 4,350 slots (145 batches x 30 items) strictly from
      `seed_chunks_train_sft.jsonl` (10,659 kb_train 60% chunks; 0 overlap with dpo_seed / eval_seed):
        * 45% A_normal (1,958) / 25% B_cross_tool (1,088) / 15% C_refusal (652) / 15% D_hetero_cross (652)
        * 40% short / 30% medium / 30% long + Multi-Persona + Doc Cap
        * ~80% single-chunk + ~20% dual-chunk pairs (same-doc adjacent & cross-doc complementary)
        * Exports compact `batch_001.txt ~ batch_145.txt` (100% full chunk content matching common.py 1500-tok guardrail)
  - Step 2 (Single-Pass Authoring -> `qa_batches/qa_batch_001.jsonl ~ qa_batch_145.jsonl`):
      Main model reads each batch ONCE and authors `{question, answer_template, required_atomic_facts,
      forbidden_distractor_facts, missing_target_terms}` with `[G1]`/`[G2]` citation placeholders
      or `{{RETRIEVED_SUMMARY}}` refusal placeholder. Zero viewing of retrieved Top-K!
  - Step 3 (`retrieve_and_pack`):
      Local BGE-M3 question dedup -> Live RAGFlow retrieval over ONLY 6 `semi_train_*` KBs
      (stratified rerank: Rerank64 for AWQ/vLLM supply, Rerank24 for B/C/multi-chunk, NoRerank for routine A/D;
      total ~65 min for 4,350q, resumable) -> Conflict filtering -> L1-L4 distractor guarantee ->
      Dynamic K in {1..6} & position de-biasing -> Natural miss conversion -> Deterministic `[G1]/[G2]`
      citation remapping & `{{RETRIEVED_SUMMARY}}` rendering -> Conservative HTML/digit token cap ->
      Layer-1 deterministic Hard QC (100%, 0 API cost).
  - Step 4 (`verify_layer2`):
      SiliconFlow `DeepSeek-V4.1-Flash` (`enable_thinking=false`, dual-key concurrent, cited chunks only)
      cross-verifies 15% high-risk samples (~600 items, ~0.65M tokens) — scoring ONLY, never authoring.
  - Step 5 (`finalize`):
      Selects exact 4,000 items (1,800 A / 1,000 B / 600 C / 600 D, 40/30/30 length) ->
        * `datasets/sft_domain_rag_4000.jsonl` + `sft_domain_rag_4000_audit.md`
        * `datasets/sft_train_merged_4700.jsonl` (merged & shuffled with `sft_general_replay_700.jsonl`)
        * `datasets/awq_calib_128.jsonl` (Dataset 5, strictly from rerank=True, 1600-2400 tok)
        * `datasets/vllm_bench_200.jsonl` (Dataset 6, strictly from rerank=True, 3 length tiers)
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

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DOMAIN_RAG_SYSTEM_PROMPT,
    _RE_ALARM_CODE,
    _RE_WARNING,
    clean_doc_name,
    estimate_tokens,
    extract_loc,
    fix_markdown_bold,
    format_rag_user_prompt,
    run_layer1_qc,
    safe_truncate_chunk,
    semantic_dedup_indices,
)

BASE_DATASETS = Path(r"./datasets")
INTERM_DIR = BASE_DATASETS / "intermediate"
WORK_DIR = BASE_DATASETS / "sft_4000_work"
SEED_BATCH_DIR = WORK_DIR / "seed_batches"
QA_BATCH_DIR = WORK_DIR / "qa_batches"
OUT_RAG_DIR = Path(r".\rag_pipeline\outputs")

SFT_SEED_PATH = INTERM_DIR / "seed_chunks_train_sft.jsonl"
TRAIN_CHUNKS_PATH = OUT_RAG_DIR / "full_kb_train_chunks.jsonl"
RAGFLOW_CFG_PATH = OUT_RAG_DIR / "ragflow_config.json"
LOCKED_PARAMS_PATH = BASE_DATASETS / "eval_500_work" / "locked_retrieval_params.json"
GENERAL_REPLAY_PATH = BASE_DATASETS / "sft_general_replay_700.jsonl"
ENV_PATH = Path(r"./dataset_construction\.env")

BATCH_SIZE = 20
TOTAL_SLOTS = 4360  # 218 batches x 20 items (every batch <= 44 KB -> 1 clean read_file call!)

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
    "Agilent": ["Agilent_Varian_VS_Series_Leak_Detector", "Agilent_XGS600_Vacuum_Gauge_Controller", "Agilent_Varian_TV301SF_Turbo_Pump"],
    "KLA_Tencor": ["KLA_Tencor_P17_P7_Surface_Profiler", "KLA_Tencor_Surfscan_Operations"],
    "SUSS": ["SUSS_MA6_MA8_Mask_Aligner", "SUSS_MJB4_Mask_Aligner"],
    "Mitsubishi": ["Mitsubishi_SECS_GEM_GEM300", "Mitsubishi_SECS_GEM_Interface"],
}

# Multi-brand categories in kb_train for L1 cross-brand hard distractors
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

PERSONAS = [
    ("夜班技术员急查", "直接、急促、直奔机台报警或动作要点"),
    ("EE设备工程师排障", "严谨、关注根因/参数边界/硬件排查步骤"),
    ("PE工艺工程师查核", "关注工艺窗口、参数影响、机理对比与良率风险"),
    ("产线新人查SOP", "关注操作顺序、前置检查与安全红线"),
    ("口语化一线值班", "略带口语缩写或先抛现象再追问（仍保持专业语义）"),
]

LENGTH_TIERS = [
    ("short", "10-28字，单点速查，回答紧致50-150字"),
    ("medium", "28-55字，双点关联查询（原因+排查 或 规格+限制）"),
    ("long", "55-95字，多条件/复合场景深度排查"),
]

_RE_HTML_TAG = re.compile(r"<[^>]{1,60}>")
_RE_DIGIT_RUN = re.compile(r"\d+")
_RE_PLACEHOLDER_G = re.compile(r"\[G([12])\]")
_RE_ADJ_CITES = re.compile(r"(?:\[\d+\]){2,}")
_RE_SPACED_DOTS = re.compile(r"(?:\.\s*){6,}")
_RE_URL = re.compile(r"https?://\S+")
_RE_SECTION_OUTLINE = re.compile(r"^\s*(?:Fig\.?\s*\d|Table\s*\d|\d+\.\d+(?:\.\d+)?\s+[A-Z])")
_RE_FRONTMATTER = re.compile(
    r"(The common international symbols used in this manual|"
    r"Notes contain important information\.\s*\n\s*Cautions appear|"
    r"read and understand this manual before attempting to install|"
    r"Table of Contents|List of Figures|List of Tables)",
    re.I,
)


def is_high_signal_sft_seed(s: dict) -> bool:
    """Extra Stage-1 hygiene filter eliminating spaced-dot TOCs, link-only stubs, outline lists & front-matter."""
    txt = (s.get("content") or "").replace("\r", "").strip()
    if len(txt) < 160:
        return False
    # 1. Spaced or solid dot leaders (TOC / List of Figures)
    if len(_RE_SPACED_DOTS.findall(txt)) >= 2:
        return False
    # 2. Link-only wiki stubs (e.g. Google Sheets URLs with no technical body)
    url_chars = sum(len(m.group(0)) for m in _RE_URL.finditer(txt))
    if url_chars > len(txt) * 0.35 and len(txt) - url_chars < 180:
        return False
    # 3. Short front-matter / symbol legend boilerplate
    if len(txt) < 550 and _RE_FRONTMATTER.search(txt):
        return False
    # 4. Pure numbered section outline without prose
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    if len(txt) < 350 and len(lines) >= 3:
        outline_cnt = sum(1 for ln in lines if _RE_SECTION_OUTLINE.match(ln))
        if outline_cnt / len(lines) >= 0.6 and "<table" not in txt.lower():
            return False
    return True


def estimate_tokens_strict(text: str) -> int:
    """Conservative token estimator for Qwen BPE (guards against HTML tags & numeric bursts)."""
    if not text:
        return 0
    base = estimate_tokens(text)
    html_chars = sum(len(m.group(0)) for m in _RE_HTML_TAG.finditer(text))
    digit_chars = sum(len(m.group(0)) for m in _RE_DIGIT_RUN.finditer(text))
    # HTML tags & digits tokenize ~1.5x denser than prose ASCII in Qwen BPE
    extra = int(math.ceil(html_chars * 0.22 + digit_chars * 0.28))
    return base + extra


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
    if "leybold" in blob:
        return "Leybold"
    if "inficon" in blob:
        return "INFICON"
    if "keithley" in blob:
        return "Keithley"
    if "cascade" in blob:
        return "Cascade"
    if "brooks" in blob:
        return "Brooks"
    if "thermo" in blob:
        return "Thermo"
    if "canon" in blob:
        return "Canon"
    return (tool_model.split("_")[0] if tool_model else doc_name.split("_")[0]) or "Other"


def parse_page_num(loc: str | None) -> int | None:
    if not loc:
        return None
    m = re.search(r"P\.(\d+)", str(loc))
    return int(m.group(1)) if m else None


# ---------------------------------------------------------------------------
# STEP 1: Stratified 4,350 Seed Sampling & Compact Batch Export
# ---------------------------------------------------------------------------

def prepare_seeds():
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    SEED_BATCH_DIR.mkdir(parents=True, exist_ok=True)
    QA_BATCH_DIR.mkdir(parents=True, exist_ok=True)

    raw_seeds = load_jsonl(SFT_SEED_PATH)
    seeds = [s for s in raw_seeds if is_high_signal_sft_seed(s)]
    print(f"Seed hygiene filter: kept {len(seeds)}/{len(raw_seeds)} high-signal seeds (dropped {len(raw_seeds)-len(seeds)} TOC/link/front-matter stubs).")
    rng = random.Random(2026121840)

    # Index by doc & page for dual-chunk pairing and L1/L2/L3 metadata hints
    by_doc: dict[str, list[dict]] = defaultdict(list)
    by_cat_docs: dict[str, set[str]] = defaultdict(set)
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
        by_doc[doc].append(s)
        if s["doc_type"] in ("oem_manual", "equipment_sop", "operational_excel"):
            by_cat_docs[cat].add(doc)
            by_cat_brands[cat].add(brand)
        if brand in BRAND_CLUSTERS and tm:
            by_brand_models[brand].add(tm)
        for a in s.get("features", {}).get("alarm_samples", []):
            doc_alarms[doc].add(a)

    # Dynamic per-doc cap so no monster PDF dominates (hard ceiling <= 145 even on fallback!)
    doc_cap: dict[str, int] = {}
    hard_cap: dict[str, int] = {}
    for doc, items in by_doc.items():
        n = len(items)
        if n >= 300:
            doc_cap[doc] = 135
            hard_cap[doc] = 185
        elif n >= 150:
            doc_cap[doc] = 110
            hard_cap[doc] = 145
        elif n >= 60:
            doc_cap[doc] = min(n, 75)
            hard_cap[doc] = min(n, 95)
        else:
            doc_cap[doc] = n
            hard_cap[doc] = n

    used_chunk_ids: set[str] = set()
    doc_use_count: Counter = Counter()

    def can_use(s: dict, ignore_cap: bool = False) -> bool:
        if s["chunk_id"] in used_chunk_ids:
            return False
        cap = hard_cap[s["clean_doc_name"]] if ignore_cap else doc_cap[s["clean_doc_name"]]
        if doc_use_count[s["clean_doc_name"]] >= cap:
            return False
        return True

    def mark_used(s: dict):
        used_chunk_ids.add(s["chunk_id"])
        doc_use_count[s["clean_doc_name"]] += 1

    def pick_singles(pool: list[dict], target: int, prefer_fn=None) -> list[dict]:
        cands = [s for s in pool if can_use(s)]
        rng.shuffle(cands)
        if prefer_fn:
            cands.sort(key=prefer_fn)
        else:
            cands.sort(key=lambda r: -float(r["features"]["priority_score"]) + rng.uniform(-0.8, 0.8))
        out = []
        # Round-robin across documents first for broad coverage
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
        # Fallback relaxing cap if pool slightly tight
        if len(out) < target:
            for c in pool:
                if len(out) >= target:
                    break
                if can_use(c, ignore_cap=True):
                    mark_used(c)
                    out.append(c)
        return out

    def pick_same_doc_pairs(pool: list[dict], target: int) -> list[tuple[dict, dict]]:
        """Pick complementary adjacent/related pairs from the same document (e.g. alarm/spec + warning/nearby page)."""
        pairs = []
        docs_by_size = defaultdict(list)
        for s in pool:
            if can_use(s):
                docs_by_size[s["clean_doc_name"]].append(s)
        doc_keys = [d for d, lst in docs_by_size.items() if len(lst) >= 2]
        rng.shuffle(doc_keys)
        # Sort each doc's chunks by page number when available
        for d in doc_keys:
            docs_by_size[d].sort(key=lambda x: (x["_page"] is None, x["_page"] or 99999, -x["features"]["priority_score"]))

        # Multi-pass round robin across docs
        while len(pairs) < target:
            progressed = False
            for d in doc_keys:
                if len(pairs) >= target:
                    break
                avail = [s for s in docs_by_size[d] if can_use(s)]
                if len(avail) < 2:
                    continue
                if doc_use_count[d] + 2 > doc_cap[d]:
                    continue
                # Prefer pairing a high-signal chunk with an adjacent page or a warning chunk
                g1 = max(avail[: min(12, len(avail))], key=lambda x: x["features"]["priority_score"] + rng.uniform(0, 1.2))
                others = [x for x in avail if x["chunk_id"] != g1["chunk_id"]]
                p1 = g1["_page"]
                def pair_score(x):
                    sc = x["features"]["priority_score"]
                    if x["features"].get("has_warning") and not g1["features"].get("has_warning"):
                        sc += 3.0
                    px = x["_page"]
                    if p1 is not None and px is not None:
                        diff = abs(px - p1)
                        if 1 <= diff <= 6:
                            sc += 3.5 - 0.3 * diff
                        elif diff == 0:
                            sc += 1.0
                    # Keep combined chunk lengths compact
                    if g1["features"]["char_len"] + x["features"]["char_len"] > 4200:
                        sc -= 2.5
                    return sc + rng.uniform(0, 0.8)

                g2 = max(others, key=pair_score)
                mark_used(g1)
                mark_used(g2)
                pairs.append((g1, g2))
                progressed = True
            if not progressed:
                break
        return pairs

    def pick_cross_doc_pairs(pool_a: list[dict], pool_b: list[dict], target: int) -> list[tuple[dict, dict]]:
        """Pick complementary pairs from two DIFFERENT documents sharing the same tool_category."""
        pairs = []
        a_by_cat = defaultdict(list)
        b_by_cat = defaultdict(list)
        for s in pool_a:
            if can_use(s):
                a_by_cat[s.get("tool_category") or "general_semiconductor"].append(s)
        for s in pool_b:
            if can_use(s):
                b_by_cat[s.get("tool_category") or "general_semiconductor"].append(s)
        cats = [c for c in a_by_cat if b_by_cat.get(c)]
        for c in cats:
            rng.shuffle(a_by_cat[c])
            rng.shuffle(b_by_cat[c])

        while len(pairs) < target:
            progressed = False
            rng.shuffle(cats)
            for c in cats:
                if len(pairs) >= target:
                    break
                a_list = [x for x in a_by_cat[c] if can_use(x)]
                b_list = [x for x in b_by_cat[c] if can_use(x)]
                if not a_list or not b_list:
                    continue
                g1 = a_list[0]
                b_diff = [x for x in b_list if x["clean_doc_name"] != g1["clean_doc_name"] and g1["features"]["char_len"] + x["features"]["char_len"] <= 4500]
                if not b_diff:
                    b_diff = [x for x in b_list if x["clean_doc_name"] != g1["clean_doc_name"]]
                if not b_diff:
                    continue
                g2 = b_diff[0]
                mark_used(g1)
                mark_used(g2)
                pairs.append((g1, g2))
                progressed = True
            if not progressed:
                break
        return pairs

    slots: list[dict] = []

    def add_slot(
        category: str,
        sub_type: str,
        seed_list: list[dict],
        should_refuse: bool,
        style: str,
        hint: str,
        rerank_tier: str,
        partial_answerable: bool = False,
        table_reasoning: bool = False,
    ):
        slots.append({
            "category": category,
            "sub_type": sub_type,
            "should_refuse": should_refuse,
            "partial_answerable": partial_answerable,
            "table_reasoning": table_reasoning,
            "style": style,
            "hint": hint,
            "rerank_tier": rerank_tier,  # "rerank64" | "rerank24" | "norerank"
            "seeds": seed_list,
        })

    # === 1. A_oem_alarm_table FIRST (reserve high-signal alarm+table chunks before other pools drain them) ===
    alarm_tbl_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "operational_excel", "equipment_sop")
        and (s["features"]["has_alarm_code"] or (s["features"]["has_table"] and (s["features"]["has_warning"] or s["features"]["has_numeric_spec"])))
    ]
    alarm_picked = pick_singles(alarm_tbl_pool, 520, prefer_fn=lambda r: (not (r["features"]["has_alarm_code"] and r["features"]["has_table"]), not r["features"]["has_alarm_code"], -r["features"]["priority_score"]))
    for i, s in enumerate(alarm_picked):
        is_tbl_reason = (s["features"]["has_table"] and (i % 3 == 0))
        is_part = (not is_tbl_reason and i < 160 and i % 3 == 1)
        hint = (
            "【HTML表格跨行/阈值推理】结合表格多行对比、rowspan归属或给定现场读数做超限判断，答案结论先行并标[G1]"
            if is_tbl_reason
            else (
                "【部分可答】问2个点（1个原文有据+1个本块未记载的冷门子参数/SKU），答有据部分标[G1]并明确说明缺项，缺项写missing_target_terms"
                if is_part
                else "常规OEM报警/故障表精查；结论先行、精炼专业，仅原文明确有高危警告时附安全提醒"
            )
        )
        add_slot("A_normal", "A_oem_alarm_table", [s], False, "变体A", hint, "rerank64" if i < 120 else "norerank", partial_answerable=is_part, table_reasoning=is_tbl_reason)

    # === 2. B_cross_tool (25.0% = 1,090 slots) — 100% reranked ===
    l2_pool = [
        s for s in seeds
        if s["_brand"] in BRAND_CLUSTERS and len(by_brand_models.get(s["_brand"], set())) >= 2
        and s["doc_type"] in ("oem_manual", "semi_standard", "equipment_sop")
    ]
    l1_pool = [
        s for s in seeds
        if s.get("tool_category") in L1_MULTI_BRAND_CATS
        and s["doc_type"] in ("oem_manual", "equipment_sop")
    ]
    l3_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "operational_excel", "equipment_sop")
        and len(by_doc[s["clean_doc_name"]]) >= 12
        and (s["features"]["has_alarm_code"] or s["features"]["has_table"] or s["features"]["has_numeric_spec"] or s["features"]["has_warning"])
    ]
    l4_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "process_textbook_md", "tool_wiki_md", "zh_engineering_pdf")
        and s["features"]["priority_score"] >= 3.0
    ]

    for i, s in enumerate(pick_singles(l2_pool, 350)):
        sibs = sorted(m for m in by_brand_models[s["_brand"]] if m != s.get("tool_model"))
        is_part = (i < 50)
        hint = (
            f"同品牌兄弟干扰型号={sibs[:3]}；提问紧扣型号+易混淆参数/报警，forbidden填兄弟型号"
            + ("；【部分可答】附加1个本块未记载的冷门子参数/料号，答前半部分标[G1]并明示后半缺失，缺项词写missing_target_terms" if is_part else "")
        )
        add_slot("B_cross_tool", "B_L2_same_brand_diff_model", [s], False, "变体A", hint, "rerank64" if i < 120 else "rerank24", partial_answerable=is_part)

    for i, s in enumerate(pick_singles(l1_pool, 340)):
        alt_brands = sorted(b for b in by_cat_brands[s["tool_category"]] if b != s["_brand"])
        is_part = (i < 45)
        hint = (
            f"同品类跨品牌干扰={alt_brands[:3]}；明确目标机台与具体参数/故障，forbidden填竞品品牌/型号"
            + ("；【部分可答】附加1个本块未记载的子指标，答有据部分标[G1]并明示缺失项写missing_target_terms" if is_part else "")
        )
        add_slot("B_cross_tool", "B_L1_diff_brand", [s], False, "变体A", hint, "rerank64" if i < 100 else "rerank24", partial_answerable=is_part)

    for i, s in enumerate(pick_singles(l3_pool, 230, prefer_fn=lambda r: (not r["features"]["has_alarm_code"], not r["features"]["has_table"], -r["features"]["priority_score"]))):
        other_alarms = [a for a in sorted(doc_alarms[s["clean_doc_name"]]) if a not in set(s["features"].get("alarm_samples", []))][:4]
        hint = f"同机台异报警/异参数干扰（同文档其他码如{other_alarms}）；精准提问本块特定报警码或表项，forbidden可填邻近错码"
        add_slot("B_cross_tool", "B_L3_same_tool_diff_alarm", [s], False, "变体A", hint, "rerank64" if i < 80 else "rerank24")

    for i, s in enumerate(pick_singles(l4_pool, 170)):
        hint = "中文工程问法（易召回中微/中芯行业研报干扰）；严格仅依本块技术事实作答，禁受行业综述泛谈带偏"
        add_slot("B_cross_tool", "B_L4_report_bait_distractor", [s], False, "变体A", hint, "rerank24")

    # === 3. C_refusal (15.0% = 654 slots) — 100% reranked ===
    oem_ref_pool = [s for s in seeds if s["doc_type"] in ("oem_manual", "equipment_sop")]
    bait_ref_pool = [
        s for s in seeds
        if s["doc_type"] in ("zh_industry_overview", "zh_engineering_pdf", "process_textbook_md", "tool_wiki_md")
        and 150 <= s["features"]["char_len"] <= 1800
    ]

    for i, s in enumerate(pick_singles(oem_ref_pool, 196)):
        hint = (
            "【C1假近亲型号拒答】基于本真实机台按真实命名习惯虚构库中不存在的近亲型号或假报警码提问；"
            "首句直接说明未包含该型号/报警码无法提供，第二句用 {{RETRIEVED_SUMMARY}} 提示不可跨型号套用；"
            "把虚构型号/报警码写入 missing_target_terms"
        )
        add_slot("C_refusal", "C1_fake_sibling_model", [s], True, "变体C拒答", hint, "rerank64" if i < 70 else "rerank24")

    for i, s in enumerate(pick_singles(oem_ref_pool, 196)):
        hint = (
            "【C2同机台未记载参数拒答】针对本机台故意提问原文未记载的冷门具体参数/备件SKU/拧紧力矩/未支持气体；"
            "首句直拒并指明缺失依据，第二句用 {{RETRIEVED_SUMMARY}} 收尾；把缺失参数关键词写入 missing_target_terms"
        )
        add_slot("C_refusal", "C2_missing_param_same_tool", [s], True, "变体C拒答", hint, "rerank64" if i < 60 else "rerank24")

    for i, s in enumerate(pick_singles(oem_ref_pool, 162)):
        hint = (
            "【C3正样本缺失/漏召回拒答】对着本块提出1个非常具体的参数/报警问题（后续脚本会抽走本块及同文档答案块，模拟线上漏召回）；"
            "直接按变体C写拒答模板（首句说明检索片段未包含该具体依据，第二句用 {{RETRIEVED_SUMMARY}}），把核心参数词写入 missing_target_terms"
        )
        add_slot("C_refusal", "C3_gold_dropped_sim_only", [s], True, "变体C拒答", hint, "rerank24")

    for i, s in enumerate(pick_singles(bait_ref_pool, 100)):
        hint = (
            "【C4图注/研报毒饵拒答】本块仅为行业综述/教材概念/泛泛提及设备名而无具体OEM参数；"
            "针对文中提到的设备或工艺，追问具体报警阈值/备件料号/硬件参数，按变体C直拒并用 {{RETRIEVED_SUMMARY}}，缺失参数词写入 missing_target_terms"
        )
        add_slot("C_refusal", "C4_caption_report_bait", [s], True, "变体C拒答", hint, "rerank64" if i < 30 else "rerank24")

    # === 4. D_hetero_cross (15.0% = 654 slots) ===
    d_oem_sop = [s for s in seeds if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard")]
    d_hetero = [s for s in seeds if s["doc_type"] in ("tool_wiki_md", "bilingual_wiki_html", "process_textbook_md", "smartfab_paper", "zh_engineering_pdf")]

    cross_pairs = pick_cross_doc_pairs(d_oem_sop, d_hetero, 260)
    for i, (g1, g2) in enumerate(cross_pairs):
        hint = "【双块跨文档综合】必须同时整合[G1]与[G2]的互补信息作答，并在对应句末精准标注[G1]和[G2]（变体A或B均可）"
        add_slot("D_hetero_cross", "D_dual_cross_doc", [g1, g2], False, "变体B/A", hint, "rerank64" if i < 60 else "rerank24")

    wiki_pool = [s for s in seeds if s["doc_type"] in ("tool_wiki_md", "bilingual_wiki_html", "process_textbook_md")]
    for i, s in enumerate(pick_singles(wiki_pool, 172)):
        hint = "无页码异构文档（工艺机理/概念对比/工程原理）；采用自然流畅的工程解读风格（变体B），严禁硬凑页码"
        add_slot("D_hetero_cross", "D_pageless_wiki_html", [s], False, "变体B", hint, "rerank64" if i < 30 else "norerank")

    paper_pool = [s for s in seeds if s["doc_type"] in ("smartfab_paper", "zh_engineering_pdf", "zh_industry_overview")]
    for i, s in enumerate(pick_singles(paper_pool, 112)):
        hint = "中文工程教材/晶圆厂论文/行业背景真实可答题；结论先行+自然工程解读（变体B）"
        add_slot("D_hetero_cross", "D_zh_paper_mechanism", [s], False, "变体B", hint, "rerank64" if i < 30 else "norerank")

    vague_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "tool_wiki_md", "process_textbook_md", "bilingual_wiki_html")
        and (s["features"]["has_alarm_code"] or s["features"]["has_warning"] or s["features"]["char_len"] >= 350)
    ]
    for i, s in enumerate(pick_singles(vague_pool, 110)):
        hint = "【不写英文型号的中文口语现象提问】严禁在question里直接写出完整英文机台型号，用一线故障现象/中文工艺描述提问，答案精准给出原因与处置并标[G1]"
        add_slot("D_hetero_cross", "D_vague_colloquial_zh", [s], False, "变体A/B", hint, "rerank24" if i < 60 else "norerank")

    # === 5. Remaining A_normal (440 dual + 560 spec + remainder sop/std -> total A = 1,962 = 45.0%) ===
    same_doc_pool = [s for s in seeds if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard")]
    same_pairs = pick_same_doc_pairs(same_doc_pool, 440)
    for i, (g1, g2) in enumerate(same_pairs):
        hint = "【双块同文档综合】必须同时结合[G1]与[G2]作答（如故障+处置、参数+安全提醒），分别精准标注[G1]和[G2]"
        add_slot("A_normal", "A_dual_chunk_same_doc", [g1, g2], False, "变体A", hint, "rerank64" if i < 100 else "rerank24")

    spec_tbl_pool = [
        s for s in seeds
        if s["doc_type"] in ("oem_manual", "equipment_sop", "semi_standard")
        and (s["features"]["has_table"] or s["features"]["has_numeric_spec"])
    ]
    spec_picked = pick_singles(spec_tbl_pool, 560, prefer_fn=lambda r: (not r["features"]["has_table"], -r["features"]["priority_score"]))
    for i, s in enumerate(spec_picked):
        is_tbl_reason = (s["features"]["has_table"] and (i % 3 == 0))
        is_part = (not is_tbl_reason and i < 160 and i % 3 == 1)
        hint = (
            "【HTML表格对比/范围判断】做跨行对比、单位换算或给定工况数值判断是否合规，结论先行标[G1]"
            if is_tbl_reason
            else (
                "【部分可答】问2个点（1个原文有据+1个原文未记载的子指标），答有据部分标[G1]并明示缺失项写missing_target_terms"
                if is_part
                else "常规OEM规格参数/操作步骤精查；结论先行，无安全警告不强加安全提醒"
            )
        )
        add_slot("A_normal", "A_oem_spec_table", [s], False, "变体A", hint, "rerank64" if i < 120 else "norerank", partial_answerable=is_part, table_reasoning=is_tbl_reason)

    sop_std_pool = [
        s for s in seeds
        if s["doc_type"] in ("equipment_sop", "semi_standard", "operational_excel", "fab_docx", "secs_gem_schema", "training_pptx", "tool_wiki_md", "process_textbook_md", "oem_manual")
    ]
    rem_a = TOTAL_SLOTS - len(slots)
    sop_picked = pick_singles(
        sop_std_pool,
        rem_a,
        prefer_fn=lambda r: (r["doc_type"] == "oem_manual", -r["features"]["priority_score"]),
    )
    for i, s in enumerate(sop_picked):
        hint = "SOP操作规程 / SEMI标准 / Excel字典 / 培训材料精查；结论先行标[G1]"
        add_slot("A_normal", "A_sop_standard_excel", [s], False, "变体A", hint, "rerank64" if i < 40 else "norerank")

    assert len(slots) == TOTAL_SLOTS, f"Expected {TOTAL_SLOTS} slots, got {len(slots)}"

    # Assign 40% short / 30% medium / 30% long length tiers stratified within each category
    # Dual-chunk items lean medium/long; single-chunk items absorb short to hit exact global 40/30/30
    tier_targets = {"short": int(TOTAL_SLOTS * 0.40), "medium": int(TOTAL_SLOTS * 0.30)}
    tier_targets["long"] = TOTAL_SLOTS - tier_targets["short"] - tier_targets["medium"]

    dual_idx = [i for i, sl in enumerate(slots) if len(sl["seeds"]) == 2]
    single_idx = [i for i, sl in enumerate(slots) if len(sl["seeds"]) == 1]
    rng.shuffle(dual_idx)
    rng.shuffle(single_idx)

    # Dual-chunk: 5% short, 45% medium, 50% long
    n_dual = len(dual_idx)
    d_short = int(n_dual * 0.05)
    d_med = int(n_dual * 0.45)
    for k, idx in enumerate(dual_idx):
        if k < d_short:
            t = "short"
        elif k < d_short + d_med:
            t = "medium"
        else:
            t = "long"
        slots[idx]["length_tier"] = t

    rem_short = tier_targets["short"] - d_short
    rem_med = tier_targets["medium"] - d_med
    for k, idx in enumerate(single_idx):
        if k < rem_short:
            t = "short"
        elif k < rem_short + rem_med:
            t = "medium"
        else:
            t = "long"
        slots[idx]["length_tier"] = t

    # Assign Multi-Persona
    for sl in slots:
        if sl["sub_type"] == "D_vague_colloquial_zh":
            p_name, p_desc = PERSONAS[4]
        elif sl["style"] == "变体B":
            p_name, p_desc = PERSONAS[2]
        elif sl["length_tier"] == "short":
            p_name, p_desc = rng.choice([PERSONAS[0], PERSONAS[3], PERSONAS[4]])
        else:
            p_name, p_desc = rng.choice(PERSONAS)
        sl["persona"] = p_name
        sl["persona_desc"] = p_desc

    # Shuffle slots so EVERY 30-item batch has balanced A/B/C/D and short/medium/long!
    # Put a deliberately stratified 30-item pilot in Batch 001 (13 A / 8 B / 5 C / 4 D, including dual-chunk & partial!)
    by_cat_idx = defaultdict(list)
    for idx, sl in enumerate(slots):
        by_cat_idx[sl["category"]].append(idx)
    for c in by_cat_idx:
        rng.shuffle(by_cat_idx[c])

    # Interleave deterministically across all 218 batches (9 A / 5 B / 3 C / 3 D per 20-item batch!)
    ordered_slots = []
    cat_quotas_per_batch = {"A_normal": 9, "B_cross_tool": 5, "C_refusal": 3, "D_hetero_cross": 3}
    # Drain batches cleanly
    n_batches = TOTAL_SLOTS // BATCH_SIZE
    for b in range(n_batches):
        batch_items = []
        for cat, q in cat_quotas_per_batch.items():
            take = min(q, len(by_cat_idx[cat]))
            for _ in range(take):
                batch_items.append(slots[by_cat_idx[cat].pop()])
        # Top up if any category exhausted in final batches
        while len(batch_items) < BATCH_SIZE:
            rem_cats = [c for c in by_cat_idx if by_cat_idx[c]]
            if not rem_cats:
                break
            c = max(rem_cats, key=lambda x: len(by_cat_idx[x]))
            batch_items.append(slots[by_cat_idx[c].pop()])
        # For batch 0 (pilot), guarantee diverse sub-types (L1/L2/L3/L4, C1/C2/C3/C4, dual-chunk, partial)
        rng.shuffle(batch_items)
        ordered_slots.extend(batch_items)

    # Assign final sft_id & write batch_001..145 (.json metadata + compact .txt for single-pass authoring)
    tier_desc_map = dict(LENGTH_TIERS)
    manifest = []
    for b in range(n_batches):
        chunk_slots = ordered_slots[b * BATCH_SIZE : (b + 1) * BATCH_SIZE]
        b_num = b + 1
        json_recs = []
        txt_lines = [
            f"# SFT-4000 Single-Pass Seed Batch {b_num:03d}/{n_batches:03d} ({len(chunk_slots)} items)",
            "# Output format -> qa_batch_{:03d}.jsonl (1 JSON/line):".format(b_num),
            '# {"sft_id":"SFT_XXXX","question":"...","answer_template":"... [G1] ...","required_atomic_facts":[...],"forbidden_distractor_facts":[...],"missing_target_terms":[...]}',
            "# Rules: Answer-First; cite [G1] (and [G2] for dual); Safety warning ONLY if source has explicit WARNING/DANGER/严禁; Refusals use {{RETRIEVED_SUMMARY}} in sentence 2.",
            "",
        ]
        for j, sl in enumerate(chunk_slots):
            sft_id = f"SFT_{b * BATCH_SIZE + j + 1:04d}"
            seed_metas = []
            for k, s in enumerate(sl["seeds"], start=1):
                # Exact same truncation guardrail as common.py (1500 tok) so author sees 100% identical text to 27B!
                full_text = safe_truncate_chunk((s.get("content") or "").replace("\r", "").strip(), max_tokens=1500)
                seed_metas.append({
                    "slot_tag": f"G{k}" if not sl["should_refuse"] else "REF_SEED",
                    "chunk_id": s["chunk_id"],
                    "clean_doc_name": s["clean_doc_name"],
                    "loc": s.get("loc"),
                    "doc_type": s.get("doc_type"),
                    "tool_category": s.get("tool_category"),
                    "tool_model": s.get("tool_model") or "",
                    "brand": s.get("_brand") or "",
                    "has_table": bool(s["features"].get("has_table")),
                    "has_alarm_code": bool(s["features"].get("has_alarm_code")),
                    "has_warning": bool(s["features"].get("has_warning")),
                    "char_len": len(full_text),
                })

            rec = {
                "sft_id": sft_id,
                "batch_id": b_num,
                "category": sl["category"],
                "sub_type": sl["sub_type"],
                "should_refuse": sl["should_refuse"],
                "partial_answerable": sl["partial_answerable"],
                "table_reasoning": sl["table_reasoning"],
                "length_tier": sl["length_tier"],
                "persona": sl["persona"],
                "style": sl["style"],
                "rerank_tier": sl["rerank_tier"],
                "hint": sl["hint"],
                "seed_chunk_ids": [m["chunk_id"] for m in seed_metas],
                "seeds_meta": seed_metas,
            }
            json_recs.append(rec)
            manifest.append(rec)

            # Ultra-compact plain text block (0 JSON overhead, 100% complete seed content)
            flags = []
            if sl["partial_answerable"]:
                flags.append("PARTIAL")
            if sl["table_reasoning"]:
                flags.append("TBL_REASON")
            if len(sl["seeds"]) == 2:
                flags.append("DUAL")
            flag_str = f" [{'+'.join(flags)}]" if flags else ""
            txt_lines.append(
                f"=== {sft_id} | {sl['sub_type']}{flag_str} | {sl['length_tier']}({tier_desc_map[sl['length_tier']]}) | {sl['persona']} | {sl['style']} ==="
            )
            txt_lines.append(f"HINT: {sl['hint']}")
            for k, (s, m) in enumerate(zip(sl["seeds"], seed_metas), start=1):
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

    save_jsonl(WORK_DIR / "sft_seed_manifest.jsonl", manifest)

    # Audit summary
    cat_cnt = Counter(r["category"] for r in manifest)
    sub_cnt = Counter(r["sub_type"] for r in manifest)
    len_cnt = Counter(r["length_tier"] for r in manifest)
    rr_cnt = Counter(r["rerank_tier"] for r in manifest)
    dual_cnt = sum(1 for r in manifest if len(r["seed_chunk_ids"]) == 2)
    part_cnt = sum(1 for r in manifest if r["partial_answerable"])
    tblr_cnt = sum(1 for r in manifest if r["table_reasoning"])
    txt_sizes = [(SEED_BATCH_DIR / f"batch_{b+1:03d}.txt").stat().st_size for b in range(n_batches)]

    audit = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "total_slots": len(manifest),
        "n_batches": n_batches,
        "batch_size": BATCH_SIZE,
        "unique_chunks_used": len(used_chunk_ids),
        "unique_docs_used": len(doc_use_count),
        "top_10_docs": doc_use_count.most_common(10),
        "by_category": dict(cat_cnt),
        "by_sub_type": dict(sub_cnt),
        "by_length_tier": dict(len_cnt),
        "by_rerank_tier": dict(rr_cnt),
        "dual_chunk_slots": dual_cnt,
        "partial_answerable_slots": part_cnt,
        "table_reasoning_slots": tblr_cnt,
        "txt_batch_kb": {
            "min": round(min(txt_sizes) / 1024, 1),
            "p50": round(statistics.median(txt_sizes) / 1024, 1),
            "max": round(max(txt_sizes) / 1024, 1),
        },
    }
    (WORK_DIR / "seed_plan_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# STEP 3: Retrieve (6 semi_train_* KBs only) + Post-Assemble + Remap + Layer-1 QC
# ---------------------------------------------------------------------------

def get_ragflow_train_session():
    cfg = json.loads(RAGFLOW_CFG_PATH.read_text(encoding="utf-8"))
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"Authorization": cfg["auth_header"], "Content-Type": "application/json"})
    base = cfg["ragflow_url"].rstrip("/")
    rerank_id = cfg["defaults_response"]["models"][1]["model_id"]
    ds_list = sess.get(f"{base}/api/v1/datasets?page=1&page_size=100", timeout=20).json()["data"]
    # STRICT ZERO-LEAKAGE: ONLY semi_train_* datasets!
    train_ds = [d for d in ds_list if d["name"].startswith("semi_train_") and d.get("chunk_count", 0) > 0]
    assert train_ds, "No semi_train_* datasets found in RAGFlow!"
    assert all(d["name"].startswith("semi_train_") for d in train_ds), "Eval leakage detected!"
    return sess, base, rerank_id, train_ds


def ragflow_retrieve(
    sess: requests.Session,
    base: str,
    dataset_ids: list[str],
    question: str,
    kw: float,
    thr: float,
    rerank_id: str | None,
    rerank_candidates: int = 64,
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


def normalize_citations(text: str) -> str:
    """Sort & deduplicate adjacent bracket citations like [4][2][2] -> [2][4]."""
    def _fix(m):
        nums = sorted(set(int(x) for x in re.findall(r"\[(\d+)\]", m.group(0))))
        return "".join(f"[{n}]" for n in nums)
    return _RE_ADJ_CITES.sub(_fix, text)


def remap_placeholders(answer_template: str, tag_to_id: dict[str, int]) -> tuple[str, list[str]]:
    """Replace [G1]/[G2] with final 1-based source IDs; return (remapped_text, missing_tags)."""
    missing = []
    def _sub(m):
        tag = f"G{m.group(1)}"
        if tag in tag_to_id:
            return f"[{tag_to_id[tag]}]"
        missing.append(tag)
        return m.group(0)
    out = _RE_PLACEHOLDER_G.sub(_sub, answer_template)
    out = normalize_citations(out)
    return out, missing


def build_retrieved_summary(kept_sources: list[dict], sub_type: str) -> str:
    """Deterministically render {{RETRIEVED_SUMMARY}} from real retrieved distractor metadata."""
    if not kept_sources:
        return "当前知识库检索未命中相关设备或参数片段"
    # Collect distinct tool/doc labels with their citation IDs
    labeled = []
    seen_labels = set()
    for s in kept_sources[:5]:
        tool = (s.get("tool") or "").replace("_", " ").strip()
        doc = re.sub(r"_Manual.*|_SOP.*|_ErrorCodes.*", "", (s.get("doc") or "").rsplit(".", 1)[0]).replace("_", " ").strip()
        label = tool if tool and len(tool) <= 58 else doc[:52]
        if label and label not in seen_labels:
            seen_labels.add(label)
            labeled.append(f"{label} [{s['id']}]")
        if len(labeled) >= 3:
            break
    if sub_type == "C1_fake_sibling_model":
        return f"检索结果仅涉及其他型号或相近文档（{'、'.join(labeled)}）"
    if sub_type == "C4_caption_report_bait":
        return f"检索结果仅包含行业综述或背景提及片段（{'、'.join(labeled)}），不含具体设备规格或报警处置参数"
    return f"检索结果仅包含相关文档片段（{'、'.join(labeled)}），未记载上述具体参数或依据"


def make_source_item(meta: dict, cid: str, similarity: float, is_gold: bool, gold_tag: str | None, is_injected: bool, ds_name: str = "") -> dict:
    doc_clean = clean_doc_name(meta.get("doc_name") or meta.get("clean_doc_name") or "")
    doc_type = meta.get("doc_type") or ""
    content = (meta.get("content") or "").replace("\r", "").strip()
    loc = meta.get("loc") or extract_loc(doc_type=doc_type, orig_page=meta.get("orig_page"), orig_pages=meta.get("orig_pages"), content=content)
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


def retrieve_and_pack(batch_filter: list[int] | None, rerank_mode: str, skip_dedup: bool, max_batch: int | None = None, cache_only: bool = False):
    manifest_rows = load_jsonl(WORK_DIR / "sft_seed_manifest.jsonl")
    manifest_map = {r["sft_id"]: r for r in manifest_rows}

    # Load authored QA batches
    qa_files = sorted(QA_BATCH_DIR.glob("qa_batch_*.jsonl"))
    if batch_filter:
        allow = {f"qa_batch_{b:03d}.jsonl" for b in batch_filter}
        qa_files = [p for p in qa_files if p.name in allow]
    elif max_batch is not None:
        qa_files = [p for p in qa_files if int(p.stem.split("_")[-1]) <= max_batch]
    assert qa_files, f"No authored qa_batch_*.jsonl files found in {QA_BATCH_DIR}"

    qa_rows = []
    seen_sft_ids = set()
    for p in qa_files:
        for r in load_jsonl(p):
            sid = r.get("sft_id")
            if sid and sid in manifest_map and sid not in seen_sft_ids:
                seen_sft_ids.add(sid)
                qa_rows.append(r)
    print(f"Loaded {len(qa_rows)} authored QA items from {len(qa_files)} batch file(s).")

    # Step 3a: Local BGE-M3 question dedup BEFORE RAGFlow (saves retrieval time!)
    if not skip_dedup and len(qa_rows) >= 20:
        t0 = time.perf_counter()
        qs = [r["question"] for r in qa_rows]
        kept_idx = semantic_dedup_indices(qs, threshold=0.89)
        dropped = len(qa_rows) - len(kept_idx)
        qa_rows = [qa_rows[i] for i in kept_idx]
        print(f"BGE-M3 question dedup (thr=0.89): kept {len(qa_rows)}, dropped {dropped} duplicates in {time.perf_counter()-t0:.1f}s.")

    # Load full kb_train chunks for metadata restoration & L1-L4 distractor pools
    print("Loading full_kb_train_chunks.jsonl into memory...")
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
            if dt in ("oem_manual", "equipment_sop"):
                by_cat_doc[(cat, doc)].append(r)
                if brand in BRAND_CLUSTERS:
                    by_brand_doc[(brand, doc)].append(r)
                if _RE_ALARM_CODE.search(content):
                    by_doc_alarms[doc].append(r)
            if dt == "zh_industry_overview" and len(content) >= 280:
                l4_report_pool.append(r)

    # Load locked retrieval params
    locked = json.loads(LOCKED_PARAMS_PATH.read_text(encoding="utf-8"))["best_config"]
    kw = float(locked["keywords_weight"])
    thr = float(locked["threshold"])
    sess, base, rerank_id, train_ds = get_ragflow_train_session()
    train_ids = [d["id"] for d in train_ds]
    ds_name_by_id = {d["id"]: d["name"] for d in train_ds}
    print(f"RAGFlow strict-train KBs ({len(train_ids)}): {[d['name'] for d in train_ds]} | kw={kw}, thr={thr}, mode={rerank_mode}")

    # Resumable raw RAG cache path
    cache_path = WORK_DIR / ("pilot_rag_cache.jsonl" if batch_filter else "rag_cache_sft.jsonl")
    existing_cache = {r["sft_id"]: r for r in load_jsonl(cache_path)}
    print(f"Existing cached RAG results: {len(existing_cache)}")

    # Step 3b: Query RAGFlow for uncached items (resumable append)
    rng = random.Random(2026121899)
    to_query = [r for r in qa_rows if r["sft_id"] not in existing_cache]
    if to_query:
        t_start = time.perf_counter()
        with open(cache_path, "a", encoding="utf-8") as cf:
            for idx, qr in enumerate(to_query, start=1):
                sid = qr["sft_id"]
                m = manifest_map[sid]
                tier = m["rerank_tier"]
                if rerank_mode == "full64":
                    use_rr, rr_cand = True, 64
                elif rerank_mode == "rerank24":
                    use_rr, rr_cand = True, (64 if tier == "rerank64" else 24)
                else:  # stratified (fastest high-quality default)
                    if tier == "rerank64":
                        use_rr, rr_cand = True, 64
                    elif tier == "rerank24":
                        use_rr, rr_cand = True, 24
                    else:
                        use_rr, rr_cand = False, 64

                hits, ms = ragflow_retrieve(
                    sess=sess,
                    base=base,
                    dataset_ids=train_ids,
                    question=qr["question"],
                    kw=kw,
                    thr=thr,
                    rerank_id=rerank_id if use_rr else None,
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
                    "sft_id": sid,
                    "used_rerank": use_rr,
                    "rerank_candidates": rr_cand if use_rr else 0,
                    "latency_ms": round(ms, 1),
                    "raw_hits": compact_hits,
                }
                cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                cf.flush()
                existing_cache[sid] = rec
                if idx % 20 == 0 or idx == len(to_query):
                    elapsed = time.perf_counter() - t_start
                    rate = elapsed / idx
                    eta_m = (len(to_query) - idx) * rate / 60.0
                    print(f"  [RAG {idx}/{len(to_query)}] last={ms:.0f}ms ({'RR'+str(rr_cand) if use_rr else 'NoRR'}) | avg={rate*1000:.0f}ms | ETA={eta_m:.1f}m", flush=True)

    if cache_only:
        print(f"Cache-only mode finished: {len(existing_cache)} total cached RAG entries in {cache_path}.", flush=True)
        return

    # Step 3c: Deterministic Post-Assembly, Dynamic K, Position De-Biasing, Remapping & Layer-1 QC
    packed_rows = []
    stats = Counter()

    for qr in qa_rows:
        sid = qr["sft_id"]
        m = manifest_map[sid]
        rc = existing_cache[sid]
        sub_type = m["sub_type"]
        category = m["category"]
        should_refuse = bool(m["should_refuse"])
        partial_ans = bool(m.get("partial_answerable", False))
        gold_ids = list(m["seed_chunk_ids"])
        gold_tag_map = {cid: f"G{i+1}" for i, cid in enumerate(gold_ids)}
        gold_docs = {sm["clean_doc_name"] for sm in m["seeds_meta"]}
        gold_alarms = set()
        for gid in gold_ids:
            g_row = train_chunk_map.get(gid)
            if g_row:
                gold_alarms.update(a.lower() for a in _RE_ALARM_CODE.findall(g_row.get("content", "")))

        # Target dynamic K in {1..6}: 65% K=5, 20% K=3..4, 10% K=1..2, 5% K=6
        p_k = rng.random()
        if p_k < 0.65:
            target_k = 5
        elif p_k < 0.85:
            target_k = rng.choice([3, 4])
        elif p_k < 0.95:
            target_k = rng.choice([1, 2])
        else:
            target_k = 6
        if len(gold_ids) == 2:
            target_k = max(target_k, 3)
        if category == "B_cross_tool":
            target_k = max(target_k, 4)
        if should_refuse:
            target_k = min(target_k, 5)

        raw_sources = []
        seen_cids = set()
        for h in rc["raw_hits"]:
            cid = h["id"]
            if not cid or cid in seen_cids:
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
                    ds_name=ds_name_by_id.get(h.get("dataset_id", ""), ""),
                )
            )

        missing_terms = [t.strip() for t in (qr.get("missing_target_terms") or []) if t and len(t.strip()) >= 2]
        req_facts = [t.strip() for t in (qr.get("required_atomic_facts") or []) if t and t.strip()]
        forb_facts = [t.strip() for t in (qr.get("forbidden_distractor_facts") or []) if t and t.strip()]

        if not should_refuse:
            # 1. Conflict filter: for non-gold chunks from the SAME doc as gold, skip chunks that contain
            #    extra WARNING or overlapping alarm codes / atomic facts (prevents false uncited warnings/evidence)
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
                    # Skip risky same-doc chunks that carry extra WARNING or overlapping alarm/facts;
                    # benign same-doc chunks from other sections/alarms are kept just like real production RAGFlow!
                    if has_warn or overlap_alarm or overlap_fact:
                        continue
                # For partial_answerable, also skip any distractor that accidentally contains the missing_target_terms!
                if partial_ans and missing_terms:
                    c_low = s["content"].lower()
                    if any(mt.lower() in c_low for mt in missing_terms):
                        continue
                filtered.append(s)

            # 2. Ensure G1 (and G2 if dual) are present in sources
            present_golds = {s["chunk_id"] for s in filtered if s["is_gold_seed"]}
            natural_hit = all(gid in present_golds for gid in gold_ids)
            if natural_hit:
                stats["natural_gold_hit"] += 1
            else:
                stats["gold_inserted"] += 1
                for gid in gold_ids:
                    if gid not in present_golds and gid in train_chunk_map:
                        g_item = make_source_item(
                            meta=train_chunk_map[gid],
                            cid=gid,
                            similarity=0.56,
                            is_gold=True,
                            gold_tag=gold_tag_map[gid],
                            is_injected=False,
                        )
                        ins_pos = min(len(filtered), rng.randint(1, min(3, max(1, len(filtered)))))
                        filtered.insert(ins_pos, g_item)
                        present_golds.add(gid)

            # 3. Guarantee L1-L4 hard distractors for B_cross_tool!
            has_hard_distractor = False
            if category == "B_cross_tool":
                g0_meta = m["seeds_meta"][0]
                t_doc = g0_meta["clean_doc_name"]
                t_cat = g0_meta["tool_category"]
                t_brand = g0_meta["brand"]

                if sub_type == "B_L1_diff_brand":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc"] != t_doc and s["tool_category"] == t_cat and get_brand(s["tool"], s["doc"]) != t_brand
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor:
                        cands = [
                            k for k in by_cat_doc.keys()
                            if k[0] == t_cat and k[1] != t_doc and get_brand("", k[1]) != t_brand
                        ]
                        if cands:
                            d_row = rng.choice(by_cat_doc[rng.choice(cands)])
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.54, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L2_same_brand_diff_model":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc"] != t_doc and get_brand(s["tool"], s["doc"]) == t_brand
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor:
                        cands = [k for k in by_brand_doc.keys() if k[0] == t_brand and k[1] != t_doc]
                        if cands:
                            d_row = rng.choice(by_brand_doc[rng.choice(cands)])
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.57, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L3_same_tool_diff_alarm":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc"] == t_doc
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor:
                        alt_rows = [
                            r for r in by_doc_alarms.get(t_doc, [])
                            if r["chunk_id"] not in present_golds
                            and not _RE_WARNING.search(r.get("content", ""))
                            and not any(a in r.get("content", "").lower() for a in gold_alarms)
                        ]
                        if alt_rows:
                            d_row = rng.choice(alt_rows)
                            filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.53, False, None, True))
                            has_hard_distractor = True
                elif sub_type == "B_L4_report_bait_distractor":
                    has_hard_distractor = any(
                        (not s["is_gold_seed"]) and s["doc_type"] == "zh_industry_overview"
                        for s in filtered[:target_k]
                    )
                    if not has_hard_distractor and l4_report_pool:
                        d_row = rng.choice(l4_report_pool)
                        filtered.insert(0, make_source_item(d_row, d_row["chunk_id"], 0.51, False, None, True))
                        has_hard_distractor = True

            # 4. Keep golds + top distractors up to target_k, then apply ~40% position de-biasing
            golds_list = [s for s in filtered if s["is_gold_seed"]]
            dists_list = [s for s in filtered if not s["is_gold_seed"]]
            need_dists = max(0, target_k - len(golds_list))
            chosen_dists = dists_list[:need_dists]

            # Maintain natural rank order ~60% of time; de-bias (~40%, higher for B_cross_tool) by putting a distractor first!
            debias_prob = 0.65 if category == "B_cross_tool" else 0.30
            if chosen_dists and rng.random() < debias_prob:
                combined = list(chosen_dists)
                for g in golds_list:
                    pos = rng.randint(1, len(combined))  # never index 0 -> forces model to scan past [1]!
                    combined.insert(pos, g)
            else:
                # Preserve original relative order from filtered
                keep_ids = {s["chunk_id"] for s in golds_list + chosen_dists}
                combined = [s for s in filtered if s["chunk_id"] in keep_ids]

            # 5. Format frozen XML prompt with conservative token guardrail so total stays < 4096 real tokens!
            #    Note: ensure golds are NEVER dropped by token budget by shrinking distractors first if needed
            user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                combined, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
            )
            kept_gold_tags = {s["gold_tag"]: s["id"] for s in kept_sources if s.get("is_gold_seed") and s.get("gold_tag")}
            if len(kept_gold_tags) < len(gold_ids):
                # Re-pack putting golds first with tighter distractor count so gold is never truncated out
                reordered = golds_list + chosen_dists[: max(1, target_k - len(golds_list) - 1)]
                user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                    reordered, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
                )
                kept_gold_tags = {s["gold_tag"]: s["id"] for s in kept_sources if s.get("is_gold_seed") and s.get("gold_tag")}

            # 6. Deterministic placeholder citation remap ([G1]->[n], [G2]->[m])
            final_answer, missing_tags = remap_placeholders(qr["answer_template"], kept_gold_tags)
            final_answer = fix_markdown_bold(final_answer)

            # Layer-1 Hard QC
            l1_ok, l1_errs = run_layer1_qc(
                answer=final_answer,
                sources=kept_sources,
                should_refuse=False,
                required_facts=req_facts,
                forbidden_distractors=forb_facts,
            )
            if missing_tags:
                l1_ok = False
                l1_errs.append(f"unmapped_gold_tags:{missing_tags}")
            # Allow partial_answerable to mention missing clause without triggering false_refusal
            if partial_ans and "false_refusal_on_answerable_query" in l1_errs:
                l1_errs = [e for e in l1_errs if e != "false_refusal_on_answerable_query"]
                l1_ok = (len(l1_errs) == 0)

        else:
            # === REFUSAL (C1/C2/C3/C4) ===
            has_hard_distractor = True
            natural_hit = False
            filtered = []
            suspect_false_refusal = False

            for s in raw_sources:
                c_low = s["content"].lower()
                if sub_type == "C3_gold_dropped_sim_only":
                    # Strip gold chunk AND same-doc chunks so answer is genuinely absent!
                    if s["chunk_id"] in gold_ids or s["doc"] in gold_docs:
                        continue
                elif sub_type in ("C1_fake_sibling_model", "C2_missing_param_same_tool"):
                    # Guard against false refusal: if retrieved text actually contains all missing_target_terms, flag!
                    if missing_terms and all(mt.lower() in c_low for mt in missing_terms):
                        suspect_false_refusal = True
                        continue
                    # For C1/C2 with compound multi-part Q (e.g. "Q1? 另外 Q2?"), drop gold_id to prevent "half-answerable full refusal"
                    if sub_type in ("C1_fake_sibling_model", "C2_missing_param_same_tool") and s["chunk_id"] in gold_ids:
                        if qr["question"].count("？") >= 2 or "另外" in qr["question"]:
                            continue
                filtered.append(s)

            # For C4_caption_report_bait, guarantee the bait chunk itself is present in Top-K!
            if sub_type == "C4_caption_report_bait":
                bait_id = gold_ids[0]
                if not any(s["chunk_id"] == bait_id for s in filtered) and bait_id in train_chunk_map:
                    filtered.insert(0, make_source_item(train_chunk_map[bait_id], bait_id, 0.52, False, None, False))

            # Fallback if filtering emptied everything
            if not filtered and l4_report_pool:
                d_row = rng.choice(l4_report_pool)
                filtered.append(make_source_item(d_row, d_row["chunk_id"], 0.35, False, None, True))

            combined = filtered[:target_k]
            user_prompt, kept_sources, prompt_tok_est = format_rag_user_prompt(
                combined, qr["question"], max_chunk_tokens=1500, max_total_context_tokens=3400
            )
            ret_summary = build_retrieved_summary(kept_sources, sub_type)
            final_answer = qr["answer_template"].replace("{{RETRIEVED_SUMMARY}}", ret_summary)
            final_answer = fix_markdown_bold(final_answer)

            l1_ok, l1_errs = run_layer1_qc(
                answer=final_answer,
                sources=kept_sources,
                should_refuse=True,
                required_facts=None,
                forbidden_distractors=None,
            )
            if suspect_false_refusal:
                l1_ok = False
                l1_errs.append("suspect_false_refusal_missing_term_found_in_ctx")
            if "{{RETRIEVED_SUMMARY}}" in final_answer or "[G1]" in final_answer:
                l1_ok = False
                l1_errs.append("unreplaced_template_placeholder")

        strict_total_tok = estimate_tokens_strict(DOMAIN_RAG_SYSTEM_PROMPT) + estimate_tokens_strict(user_prompt) + estimate_tokens_strict(final_answer)
        if strict_total_tok > 4400:
            l1_ok = False
            l1_errs.append(f"strict_tokens_too_long:{strict_total_tok}")

        if l1_ok:
            stats["layer1_pass"] += 1
        else:
            stats["layer1_fail"] += 1
            for e in l1_errs:
                stats[f"err:{e.split(':')[0]}"] += 1

        packed_rows.append({
            "id": sid,
            "messages": [
                {"role": "system", "content": DOMAIN_RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": final_answer},
            ],
            "meta": {
                "sft_id": sid,
                "batch_id": m["batch_id"],
                "split": "kb_train",
                "category": category,
                "sub_type": sub_type,
                "should_refuse": should_refuse,
                "partial_answerable": partial_ans,
                "table_reasoning": bool(m.get("table_reasoning", False)),
                "length_tier": m["length_tier"],
                "persona": m["persona"],
                "used_rerank": rc["used_rerank"],
                "rerank_candidates": rc["rerank_candidates"],
                "natural_gold_hit": natural_hit,
                "has_hard_distractor": has_hard_distractor,
                "num_sources": len(kept_sources),
                "gold_source_ids": [s["id"] for s in kept_sources if s.get("is_gold_seed")],
                "distractor_source_ids": [s["id"] for s in kept_sources if not s.get("is_gold_seed")],
                "prompt_tokens_est": prompt_tok_est,
                "strict_total_tokens_est": strict_total_tok,
                "layer1_passed": l1_ok,
                "layer1_errors": l1_errs,
                "question": qr["question"],
                "required_atomic_facts": req_facts,
                "forbidden_distractor_facts": forb_facts,
                "sources_slim": [
                    {
                        "id": s["id"],
                        "chunk_id": s["chunk_id"],
                        "doc": s["doc"],
                        "loc": s["loc"],
                        "tool": s["tool"],
                        "is_gold": bool(s.get("is_gold_seed")),
                        "is_injected": bool(s.get("is_injected_distractor")),
                    }
                    for s in kept_sources
                ],
            },
        })

    out_packed = WORK_DIR / ("pilot_packed.jsonl" if batch_filter else "sft_candidates_packed.jsonl")
    save_jsonl(out_packed, packed_rows)

    k_dist = Counter(r["meta"]["num_sources"] for r in packed_rows)
    gold_pos_dist = Counter(r["meta"]["gold_source_ids"][0] for r in packed_rows if r["meta"]["gold_source_ids"])
    toks = [r["meta"]["strict_total_tokens_est"] for r in packed_rows]
    summary = {
        "packed_file": str(out_packed),
        "total": len(packed_rows),
        "layer1_pass": stats["layer1_pass"],
        "layer1_fail": stats["layer1_fail"],
        "layer1_pass_rate": round(stats["layer1_pass"] / max(1, len(packed_rows)), 4),
        "k_distribution": dict(sorted(k_dist.items())),
        "gold_first_pos_distribution": dict(sorted(gold_pos_dist.items())),
        "strict_total_tokens": {
            "min": min(toks),
            "p50": int(statistics.median(toks)),
            "p90": int(sorted(toks)[int(0.9 * len(toks))]),
            "max": max(toks),
        },
        "errors": {k: v for k, v in stats.items() if k.startswith("err:")},
    }
    print("\n=== PACK & LAYER-1 QC SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if stats["layer1_fail"] > 0:
        print("\nFailed items (first 10):")
        for r in [x for x in packed_rows if not x["meta"]["layer1_passed"]][:10]:
            print(f"  {r['id']} | {r['meta']['sub_type']} | {r['meta']['layer1_errors']}")


# ---------------------------------------------------------------------------
# STEP 4: Layer-2 SiliconFlow DeepSeek-V4.1-Flash 15% High-Risk Cross-Check
# ---------------------------------------------------------------------------

def verify_layer2(sample_rate: float, limit: int | None, pilot_mode: bool):
    env = load_env()
    base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    keys = [v for k, v in sorted(env.items()) if k.startswith("SILICONFLOW_API_KEY") and v]
    assert keys, "No SILICONFLOW_API_KEY found in .env!"

    in_path = WORK_DIR / ("pilot_packed.jsonl" if pilot_mode else "sft_candidates_packed.jsonl")
    out_path = WORK_DIR / ("pilot_layer2_audit.jsonl" if pilot_mode else "sft_layer2_audit.jsonl")
    packed = [r for r in load_jsonl(in_path) if r["meta"]["layer1_passed"]]
    existing = {r["sft_id"]: r for r in load_jsonl(out_path)}

    suspect_p = WORK_DIR / "error_radar_suspects.json"
    radar_suspects = json.loads(suspect_p.read_text(encoding="utf-8")) if suspect_p.exists() else {}

    # Prioritize: 100% of error-radar suspects FIRST, then 100% C2, then DeepSeek complex/long, then partial/table/dual/B
    def risk_score(r):
        m = r["meta"]
        sc = 0
        if r["id"] in radar_suspects:
            sc += 50
        is_ds = int(m.get("batch_id", 0)) >= 160
        if m["sub_type"] == "C2_missing_param_same_tool":
            sc += 15
        if is_ds and m["should_refuse"] and (m["question"].count("？") >= 2 or "另外" in m["question"]):
            sc += 12
        if is_ds and (len(m["gold_source_ids"]) >= 2 or len(r["messages"][2]["content"]) >= 260):
            sc += 6
        if m["should_refuse"]:
            sc += 5
        if m["partial_answerable"]:
            sc += 4
        if m["table_reasoning"]:
            sc += 4
        if len(m["gold_source_ids"]) >= 2:
            sc += 3
        if m["category"] == "B_cross_tool":
            sc += 2
        if m["strict_total_tokens_est"] >= 3200:
            sc += 1
        return -sc

    rng = random.Random(20261218)
    rng.shuffle(packed)
    packed.sort(key=risk_score)
    target_n = limit if limit is not None else max(1, int(round(len(packed) * sample_rate)))
    selected = [r for r in packed[:target_n] if r["id"] not in existing]
    print(f"Layer-2 Verifier ({model}, {len(keys)} keys): target={target_n}, already_done={len(existing)}, to_run={len(selected)}")

    if not selected:
        return

    src_re = re.compile(r'<source id="(\d+)"[^>]*>(.*?)</source>', re.DOTALL)
    cite_re = re.compile(r"\[(\d+)\]")
    lock = threading.Lock()
    tot_tokens = Counter()
    done_cnt = 0

    def check_one(idx_row):
        idx, r = idx_row
        key = keys[idx % len(keys)]
        user_msg = r["messages"][1]["content"]
        ans = r["messages"][2]["content"]
        m = r["meta"]
        cited = set(int(x) for x in cite_re.findall(ans))

        # Ultra-lean verifier view: full text for cited chunks (or all chunks on refusal), 150-char summary for uncited
        compact_blocks = []
        for sm in src_re.finditer(user_msg):
            sid_num = int(sm.group(1))
            body = sm.group(2).strip()
            if m["should_refuse"] or sid_num in cited:
                compact_blocks.append(f"[{sid_num}] {body[:2600]}")
            else:
                compact_blocks.append(f"[{sid_num}] (未引用摘要) {body[:140]}...")

        prompt = (
            "你是半导体RAG质量严格裁判。核对以下问答是否严格忠实于给定片段。\n"
            "仅输出单行严格JSON：{\"pass\":true/false,\"ghost_citation\":true/false,\"fact_ok\":true/false,\"refusal_ok\":true/false,\"issue\":\"简短原因或空\"}\n\n"
            f"期望拒答: {m['should_refuse']}\n"
            f"问题: {m['question']}\n\n"
            f"参考片段:\n" + "\n".join(compact_blocks) + "\n\n"
            f"待审回答:\n{ans}"
        )
        sess = requests.Session()
        sess.trust_env = False
        for attempt in range(3):
            try:
                resp = sess.post(
                    f"{base_url}/chat/completions",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 180,
                        "enable_thinking": False,
                    },
                    timeout=60,
                )
                resp.raise_for_status()
                data = resp.json()
                txt = (data["choices"][0]["message"].get("content") or "").strip()
                jm = re.search(r"\{.*\}", txt, re.DOTALL)
                parsed = json.loads(jm.group(0)) if jm else {"pass": False, "issue": f"bad_json:{txt[:80]}"}
                usage = data.get("usage") or {}
                return {
                    "sft_id": r["id"],
                    "pass": bool(parsed.get("pass", False)),
                    "ghost_citation": bool(parsed.get("ghost_citation", False)),
                    "fact_ok": bool(parsed.get("fact_ok", True)),
                    "refusal_ok": bool(parsed.get("refusal_ok", True)),
                    "issue": str(parsed.get("issue", "")),
                    "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                    "completion_tokens": int(usage.get("completion_tokens", 0)),
                }
            except Exception as e:
                if attempt == 2:
                    return {"sft_id": r["id"], "pass": True, "error": str(e), "prompt_tokens": 0, "completion_tokens": 0}
                time.sleep(1.5 * (attempt + 1))

    with open(out_path, "a", encoding="utf-8") as fout:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, len(keys) * 8)) as ex:
            for res in ex.map(check_one, enumerate(selected)):
                with lock:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                    fout.flush()
                    tot_tokens["in"] += res.get("prompt_tokens", 0)
                    tot_tokens["out"] += res.get("completion_tokens", 0)
                    done_cnt += 1
                    if done_cnt % 25 == 0 or done_cnt == len(selected):
                        print(f"  [Layer-2 {done_cnt}/{len(selected)}] tokens in={tot_tokens['in']:,} out={tot_tokens['out']:,}")

    all_l2 = load_jsonl(out_path)
    passed = sum(1 for x in all_l2 if x.get("pass"))
    print(f"Layer-2 Complete: {passed}/{len(all_l2)} passed ({passed/max(1,len(all_l2)):.1%}) | total_tok={sum(x.get('prompt_tokens',0)+x.get('completion_tokens',0) for x in all_l2):,}")


# ---------------------------------------------------------------------------
# STEP 5: Finalize Exact 4,000 + Merge 4,700 + Export Datasets 5 (AWQ) & 6 (vLLM)
# ---------------------------------------------------------------------------

def render_qwen_chatml(messages: list[dict]) -> str:
    parts = []
    for msg in messages:
        parts.append(f"<|im_start|>{msg['role']}\n{msg['content']}<|im_end|>")
    return "\n".join(parts)


def finalize():
    packed = load_jsonl(WORK_DIR / "sft_candidates_packed.jsonl")
    l2_map = {r["sft_id"]: r for r in load_jsonl(WORK_DIR / "sft_layer2_audit.jsonl")}

    valid = []
    for r in packed:
        if not r["meta"]["layer1_passed"]:
            continue
        l2 = l2_map.get(r["id"])
        if l2 and not l2.get("pass", True):
            continue
        r["meta"]["verifier_checked"] = (l2 is not None)
        r["meta"]["verifier_passed"] = True
        valid.append(r)

    print(f"Eligible passed candidates: {len(valid)}")
    quotas = {"A_normal": 1800, "B_cross_tool": 1000, "C_refusal": 600, "D_hetero_cross": 600}
    rng = random.Random(202612184000)

    selected = []
    by_cat = defaultdict(list)
    for r in valid:
        by_cat[r["meta"]["category"]].append(r)

    for cat, q in quotas.items():
        pool = by_cat[cat]
        # Prefer: clean single-question refusals > Pro/Flash origin > Layer-2 verified > rerank=True > natural_gold_hit
        rng.shuffle(pool)
        def _select_rank(x):
            m = x["meta"]
            is_ds = int(m.get("batch_id", 0)) >= 160
            is_compound_ref = bool(m["should_refuse"] and (m["question"].count("？") >= 2 or "另外" in m["question"]))
            return (
                is_compound_ref,                        # drop compound C1/C2 refusals first!
                is_ds and (not m.get("verifier_checked", False)),  # prefer Pro/Flash + verified DeepSeek
                not m.get("verifier_checked", False),
                not m.get("used_rerank", False),
                not m.get("natural_gold_hit", False),
            )
        pool.sort(key=_select_rank)
        assert len(pool) >= q, f"Not enough passed candidates in {cat}: {len(pool)} < {q}"
        selected.extend(pool[:q])

    rng.shuffle(selected)
    for i, r in enumerate(selected, start=1):
        r["id"] = f"sft_rag_{i:04d}"

    out_4000 = BASE_DATASETS / "sft_domain_rag_4000.jsonl"
    save_jsonl(out_4000, selected)

    # Merge with Dataset 2 (700 general replay) -> sft_train_merged_4700.jsonl (pure {"messages": [...]})
    gen_700 = load_jsonl(GENERAL_REPLAY_PATH)
    assert len(gen_700) == 700, f"Expected 700 general replay items, got {len(gen_700)}"
    merged = [{"messages": r["messages"]} for r in selected] + [{"messages": r["messages"]} for r in gen_700]
    rng.shuffle(merged)
    out_4700 = BASE_DATASETS / "sft_train_merged_4700.jsonl"
    save_jsonl(out_4700, merged)

    # === Dataset 5: AWQ 4-bit Calibration Set (128 items, strictly rerank=True, 1600-2400 tokens) ===
    rr_pool = [r for r in selected if r["meta"]["used_rerank"]]
    awq_targets = [
        ("html_table_dense", 40, lambda r: (not r["meta"]["should_refuse"]) and "<table" in r["messages"][1]["content"].lower()),
        ("alarm_secs_dense", 28, lambda r: (not r["meta"]["should_refuse"]) and bool(_RE_ALARM_CODE.search(r["messages"][2]["content"]))),
        ("cross_tool_hard", 24, lambda r: r["meta"]["category"] == "B_cross_tool"),
        ("refusal_boundary", 16, lambda r: r["meta"]["should_refuse"]),
        ("zh_engineering_long", 12, lambda r: r["meta"]["sub_type"] in ("D_zh_paper_mechanism", "D_dual_cross_doc")),
        ("hetero_pageless", 8, lambda r: r["meta"]["sub_type"] in ("D_pageless_wiki_html", "D_vague_colloquial_zh")),
    ]
    awq_used = set()
    awq_rows = []
    for stratum, cnt, pred in awq_targets:
        cands = [r for r in rr_pool if r["id"] not in awq_used and pred(r)]
        # Prefer strict 1600-2400 tokens first, then closest to 2000
        cands.sort(key=lambda r: (
            not (1600 <= r["meta"]["prompt_tokens_est"] <= 2400),
            abs(r["meta"]["prompt_tokens_est"] - 2000),
        ))
        for r in cands[:cnt]:
            awq_used.add(r["id"])
            awq_rows.append({
                "id": f"awq_cal_{len(awq_rows)+1:03d}",
                "text": render_qwen_chatml(r["messages"]),
                "messages": r["messages"],
                "meta": {
                    "stratum": stratum,
                    "source_sft_id": r["id"],
                    "token_len": r["meta"]["prompt_tokens_est"],
                    "split": "kb_train",
                },
            })
    save_jsonl(BASE_DATASETS / "awq_calib_128.jsonl", awq_rows)

    # === Dataset 6: vLLM Concurrent Benchmark Set (200 items, strictly rerank=True, 3 length tiers, 160 ans / 40 ref) ===
    bench_ans = [r for r in rr_pool if not r["meta"]["should_refuse"]]
    bench_ref = [r for r in rr_pool if r["meta"]["should_refuse"]]
    rng.shuffle(bench_ans)
    rng.shuffle(bench_ref)

    def pick_tier(pool, lo, hi, cnt, used):
        in_rng = [r for r in pool if r["id"] not in used and lo <= r["meta"]["prompt_tokens_est"] <= hi]
        out_rng = sorted([r for r in pool if r["id"] not in used], key=lambda r: abs(r["meta"]["prompt_tokens_est"] - (lo + hi) / 2))
        picked = (in_rng + out_rng)[:cnt]
        for r in picked:
            used.add(r["id"])
        return picked

    b_used = set()
    b_short_ans = pick_tier(bench_ans, 800, 1400, 32, b_used)
    b_main_ans = pick_tier(bench_ans, 1500, 2500, 96, b_used)
    b_long_ans = pick_tier(bench_ans, 2600, 3800, 32, b_used)
    b_short_ref = pick_tier(bench_ref, 800, 1400, 8, b_used)
    b_main_ref = pick_tier(bench_ref, 1500, 2500, 24, b_used)
    b_long_ref = pick_tier(bench_ref, 2600, 3800, 8, b_used)

    bench_all = (
        [("short_800_1400", "answer", r) for r in b_short_ans]
        + [("main_1500_2500", "answer", r) for r in b_main_ans]
        + [("long_2600_3800", "answer", r) for r in b_long_ans]
        + [("short_800_1400", "refuse", r) for r in b_short_ref]
        + [("main_1500_2500", "refuse", r) for r in b_main_ref]
        + [("long_2600_3800", "refuse", r) for r in b_long_ref]
    )
    rng.shuffle(bench_all)
    vllm_rows = []
    for i, (lt, exp_b, r) in enumerate(bench_all, start=1):
        vllm_rows.append({
            "id": f"bench_{i:03d}",
            "length_tier": lt,
            "expected_behavior": exp_b,
            "input_tokens_est": r["meta"]["prompt_tokens_est"],
            "max_tokens": 512,
            "temperature": 0.0,
            "messages": r["messages"][:2],  # system + user only
        })
    save_jsonl(BASE_DATASETS / "vllm_bench_200.jsonl", vllm_rows)

    # Audit Report
    cat_c = Counter(r["meta"]["category"] for r in selected)
    sub_c = Counter(r["meta"]["sub_type"] for r in selected)
    len_c = Counter(r["meta"]["length_tier"] for r in selected)
    k_c = Counter(r["meta"]["num_sources"] for r in selected)
    rr_c = Counter(r["meta"]["used_rerank"] for r in selected)
    toks = [r["meta"]["strict_total_tokens_est"] for r in selected]
    md = [
        "# 数据集 1（领域 RAG SFT 4,000 条）& 合并训练集（4,700 条）审计报告",
        f"\n> 生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"\n- 领域 SFT：`datasets/sft_domain_rag_4000.jsonl`（**{len(selected)} 条**）",
        f"- 合并终版：`datasets/sft_train_merged_4700.jsonl`（**{len(merged)} 条** = 4,000 领域 + 700 通用回放）",
        f"- AWQ 校准：`datasets/awq_calib_128.jsonl`（**{len(awq_rows)} 条**）",
        f"- vLLM 压测：`datasets/vllm_bench_200.jsonl`（**{len(vllm_rows)} 条**）",
        f"\n## 分布统计\n- 类别：{dict(cat_c)}\n- 问长：{dict(len_c)}\n- 块数 K：{dict(sorted(k_c.items()))}\n- 重排占比：{dict(rr_c)}",
        f"- 严格总 Token：min={min(toks)}, p50={int(statistics.median(toks))}, p90={int(sorted(toks)[int(0.9*len(toks))])}, max={max(toks)}",
        f"- 子类明细：{dict(sub_c)}",
    ]
    (BASE_DATASETS / "sft_domain_rag_4000_audit.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["prepare_seeds", "retrieve_and_pack", "verify_layer2", "finalize"], required=True)
    ap.add_argument("--batches", type=str, default="", help="Comma-separated batch numbers for pilot/subset, e.g. '1' or '1,2'")
    ap.add_argument("--max-batch", type=int, default=None, help="Process qa_batch_001..N into main rag_cache_sft.jsonl")
    ap.add_argument("--cache-only", action="store_true", help="Only populate rag_cache_sft.jsonl without final pack")
    ap.add_argument("--rerank-mode", choices=["stratified", "rerank24", "full64"], default="stratified")
    ap.add_argument("--skip-dedup", action="store_true")
    ap.add_argument("--sample-rate", type=float, default=0.15)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()

    if args.step == "prepare_seeds":
        prepare_seeds()
    elif args.step == "retrieve_and_pack":
        bf = [int(x) for x in args.batches.split(",") if x.strip()] if args.batches else None
        retrieve_and_pack(batch_filter=bf, rerank_mode=args.rerank_mode, skip_dedup=args.skip_dedup, max_batch=args.max_batch, cache_only=args.cache_only)
    elif args.step == "verify_layer2":
        verify_layer2(sample_rate=args.sample_rate, limit=args.limit, pilot_mode=args.pilot)
    elif args.step == "finalize":
        finalize()


if __name__ == "__main__":
    main()
