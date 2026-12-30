"""
Unified Data Contract, Context Formatter, Dirty-Chunk Filter & Layer-1 Hard QC Gates
=====================================================================================
Single source of truth shared across ALL 6 datasets (SFT, General Replay, On-Policy DPO,
Frozen Eval, AWQ Calibration, vLLM Benchmark) and online RAGFlow serving.

Design principles (per DATASET_CONSTRUCTION_GUIDE.md):
  - Answer-First (BLUF) outputs with compact inline bracket citations [1], [1][2]
  - XML <source id="n" doc="..." loc="..." tool="..."> context formatting
  - Safe token truncation at </tr> or paragraph boundaries (<=1500 tok/chunk, <=3800 tok total)
  - Zero-human deterministic Layer-1 QC + BGE-M3 semantic deduplication
"""

import json
import math
import re
from pathlib import Path
from typing import Any

import requests

# ---------------------------------------------------------------------------
# 1. Global System Prompts (Frozen Contract)
# ---------------------------------------------------------------------------

DOMAIN_RAG_SYSTEM_PROMPT = (
    "你是晶圆厂半导体工艺与设备工程助手。仅依据 <source> 片段作答，严禁使用外部记忆或跨机台套用参数。\n"
    "要求：\n"
    "1. 结论先行，语言精炼专业；仅引用与目标机台和问题匹配的片段，在对应句末标注角标如 [1] 或 [1][2]；\n"
    "2. 仅当原文明确包含安全/高危警告时补充“安全提醒”；\n"
    "3. 若片段不含目标型号或核心证据不足，首句直接说明无法回答并指出缺失依据，严禁推测编造。"
)

GENERAL_REPLAY_SYSTEM_PROMPT = "你是一个专业、严谨、简洁的AI助手。"

# ---------------------------------------------------------------------------
# 2. Token Estimation & Safe Truncation
# ---------------------------------------------------------------------------

_RE_CJK = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_RE_SPLIT_SUFFIX = re.compile(r"__p\d{4}_\d{4}(?=\.[^.]+$)")
_RE_TABLE_CAPTION = re.compile(r"<caption>(.*?)</caption>", re.IGNORECASE | re.DOTALL)


def estimate_tokens(text: str) -> int:
    """Fast, tokenizer-free token estimator calibrated for Qwen (CJK ~1.35 tok/char, ASCII ~0.28 tok/char)."""
    if not text:
        return 0
    cjk_cnt = len(_RE_CJK.findall(text))
    other_cnt = len(text) - cjk_cnt
    return int(math.ceil(cjk_cnt * 1.35 + other_cnt * 0.28))


def clean_doc_name(doc_name: str) -> str:
    """Strip physical split suffix like `__p0061_0096` to restore original document filename."""
    if not doc_name:
        return ""
    return _RE_SPLIT_SUFFIX.sub("", doc_name.strip())


def extract_loc(
    doc_type: str,
    orig_page: Any = None,
    orig_pages: list[int] | None = None,
    content: str = "",
) -> str | None:
    """Compute adaptive `loc` attribute: P.xx for PDFs with page, Sheet:xxx for Excel, None otherwise."""
    if doc_type == "operational_excel" or (
        content and "<table><caption>" in content[:120].lower() and orig_page == 1 and ".xlsx" in doc_type
    ):
        m = _RE_TABLE_CAPTION.search(content[:250])
        if m:
            sheet = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            if sheet:
                return f"Sheet:{sheet}"
        return "Sheet:Main"

    if orig_pages:
        pages = sorted({int(p) for p in orig_pages if p is not None and int(p) > 0})
        if len(pages) == 1:
            return f"P.{pages[0]}"
        if len(pages) > 1:
            return f"P.{pages[0]}-{pages[-1]}"

    if orig_page is not None:
        try:
            p = int(orig_page)
            if p > 0:
                if doc_type == "operational_excel":
                    m = _RE_TABLE_CAPTION.search(content[:250])
                    if m:
                        return f"Sheet:{m.group(1).strip()}"
                return f"P.{p}"
        except (ValueError, TypeError):
            pass

    return None


def safe_truncate_chunk(text: str, max_tokens: int = 1500) -> str:
    """Truncate overly long chunks (e.g., 13k-char HTML accessory tables) cleanly at </tr> or newline."""
    if estimate_tokens(text) <= max_tokens:
        return text.strip()

    # Estimate character budget proportionally
    cur_tok = max(1, estimate_tokens(text))
    char_budget = int(len(text) * (max_tokens / cur_tok) * 0.96)
    head = text[:char_budget]

    if "<table" in head.lower():
        last_tr = head.lower().rfind("</tr>")
        if last_tr > char_budget * 0.4:
            cut = head[: last_tr + 5]
            if "</table>" not in cut.lower():
                cut += "\n</table>"
            return cut.strip() + "\n...(truncated)"

    last_nl = head.rfind("\n")
    if last_nl > char_budget * 0.5:
        head = head[:last_nl]
    return head.strip() + "\n...(truncated)"


def format_rag_user_prompt(
    sources: list[dict[str, Any]],
    question: str,
    max_chunk_tokens: int = 1500,
    max_total_context_tokens: int = 3800,
) -> tuple[str, list[dict[str, Any]], int]:
    """
    Format retrieved/injected chunks into the frozen XML <source id="n" ...> User prompt.
    Returns: (formatted_user_prompt, kept_sources_with_ids, estimated_prompt_tokens)
    """
    blocks = []
    kept_sources = []
    used_tokens = 0

    for idx, src in enumerate(sources, start=1):
        raw_content = (src.get("content") or "").replace("\r", "").strip()
        if not raw_content:
            continue

        remaining = max_total_context_tokens - used_tokens
        if remaining < 180:
            break

        budget = min(max_chunk_tokens, remaining)
        content = safe_truncate_chunk(raw_content, max_tokens=budget)
        blk_tok = estimate_tokens(content) + 25

        doc = clean_doc_name(src.get("doc") or src.get("doc_name") or src.get("document_keyword") or "")
        doc_type = src.get("doc_type") or ""
        loc = src.get("loc")
        if loc is None:
            loc = extract_loc(
                doc_type=doc_type,
                orig_page=src.get("orig_page"),
                orig_pages=src.get("orig_pages"),
                content=raw_content,
            )
        tool = (src.get("tool") or src.get("tool_model") or "").strip()

        attrs = [f'id="{len(kept_sources) + 1}"', f'doc="{doc}"']
        if loc:
            attrs.append(f'loc="{loc}"')
        if tool:
            attrs.append(f'tool="{tool}"')

        block = f"<source {' '.join(attrs)}>\n{content}\n</source>"
        blocks.append(block)
        used_tokens += blk_tok

        item = dict(src)
        item["id"] = len(kept_sources) + 1
        item["doc"] = doc
        item["loc"] = loc
        item["tool"] = tool
        item["truncated_content"] = content
        kept_sources.append(item)

    prompt = "\n".join(blocks) + f"\n\n问题：{question.strip()}"
    return prompt, kept_sources, estimate_tokens(prompt)


# ---------------------------------------------------------------------------
# 3. Dirty-Chunk Classifier & Feature Extractor (for M2 Seed Pools)
# ---------------------------------------------------------------------------

_RE_TOC_DOTS = re.compile(r"(?:\.{6,}|…{4,})")
_RE_TOC_HEADER = re.compile(r"\b(table of contents|list of figures|list of tables|index)\b", re.I)
_RE_BOILERPLATE = re.compile(
    r"(ARTISAN®|Artisan Technology Group|Declaration of Conformity|All rights reserved|"
    r"Copyright\s*©|LIMITED WARRANTY|This page intentionally left blank|"
    r"Rectangle \d+\s*\n\s*Text Box \d+|Footer Placeholder \d+|"
    r"alt=screenshot (?:of|fo)\b|"
    r"soleresponsibilitt|We,\s+BOC Edwards|Summary of Changes|Change History|Revision History|"
    r"表寸記号|久一流量|对寸保证寸|"
    r"##\s*Sources and further reading|【项目考核与评价】|一、填空题|SAFE'IY)",
    re.I,
)


def fix_markdown_bold(text: str) -> str:
    """Safely trim stray inner spaces inside matched **...** bold spans without touching outer spaces."""
    parts = re.split(r"(\*\*)", text or "")
    out = []
    in_bold = False
    i = 0
    while i < len(parts):
        tok = parts[i]
        if tok == "**":
            if not in_bold and i + 2 < len(parts) and parts[i + 2] == "**" and "\n" not in parts[i + 1]:
                inner = parts[i + 1].strip()
                out.append(f"**{inner}**" if inner else "")
                i += 3
                continue
            out.append(tok)
            in_bold = not in_bold
        else:
            out.append(tok)
        i += 1
    return "".join(out).strip()
_RE_KANA = re.compile(r"[\u3040-\u30ff]")
_RE_ALARM_CODE = re.compile(
    r"\b(?:Err\d{2,4}|E\d{2,3}|W\d{2,3}|ALM[-_]?\d{2,4}|EF\d|100FT|S\d+F\d+|0x[0-9A-Fa-f]{2,4}|"
    r"ALARM\s+\d+|Fault\s+\d+|Error\s+\d+|Warning\s+\d+|P:\d{3}|L\d-\d{2})\b"
)
_RE_NUMERIC_SPEC = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:SLM|sccm|SCCM|Torr|mTorr|Pa|kPa|mbar|bar|W|kW|MHz|kHz|V|VDC|VAC|mA|A|"
    r"°C|℃|L/min|rpm|RPM|min|hrs|hours|nm|um|μm|mm|%|psi|psig)\b"
)
_RE_WARNING = re.compile(r"\b(WARNING|CAUTION|DANGER|NOTE|严禁|禁止|警告|注意|危险)\b")


def classify_seed_chunk(row: dict[str, Any]) -> tuple[bool, str, dict[str, Any]]:
    """
    Evaluate whether a chunk from `full_kb_*_chunks.jsonl` is high-signal enough to serve as a Seed Chunk.
    Returns: (is_valid_seed, reject_reason_or_ok, feature_dict)
    """
    content = (row.get("content") or "").replace("\r", "").strip()
    clen = len(content)
    doc_name = clean_doc_name(row.get("doc_name") or "")

    # 1. Too short / fragmented
    if clen < 120:
        return False, "too_short_lt120", {}

    # 2. TOC / Index pages
    if len(_RE_TOC_DOTS.findall(content)) >= 3 or (
        _RE_TOC_HEADER.search(content[:200]) and content.count("\n") >= 5 and len(_RE_TOC_DOTS.findall(content)) >= 1
    ):
        return False, "toc_or_index", {}

    # 3. Boilerplate / Reseller Ad / Copyright / PPT placeholder junk
    if _RE_BOILERPLATE.search(content):
        # Allow if it's a huge chunk with real technical content beyond a footer note
        if (
            clen < 900
            or "ARTISAN®" in content
            or "Declaration of Conformity" in content
            or "Rectangle 2" in content
            or "soleresponsibilitt" in content.lower()
            or "表寸記号" in content
            or "Change History" in content
            or "Revision History" in content
            or "Summary of Changes" in content
            or "Sources and further reading" in content
            or "项目考核与评价" in content
            or "SAFE'IY" in content
        ):
            return False, "boilerplate_or_ad_or_ppt_junk", {}

    # 4. Japanese garbled OCR tables (e.g. Horiba RoHS front sheet)
    kana_cnt = len(_RE_KANA.findall(content))
    if kana_cnt >= 8 and (kana_cnt / max(1, clen)) > 0.04:
        return False, "japanese_ocr_noise", {}

    # 4b. Vertical-rotated PDF text OCR fragmentation (lots of 1-3 char lines)
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    if len(lines) >= 25:
        short_lines = sum(1 for ln in lines if len(ln) <= 3)
        if short_lines / len(lines) >= 0.55 and "<table" not in content.lower():
            return False, "vertical_ocr_fragment_noise", {}

    # 5. Pure numeric/symbol garbage (very low alphabetic/CJK letter ratio)
    letters = len(re.findall(r"[A-Za-z\u4e00-\u9fff]", content))
    if letters / max(1, clen) < 0.28 and "<table" not in content.lower():
        return False, "low_text_ratio_noise", {}

    # 6. References / bibliography-only pages in academic papers
    if row.get("doc_type") == "smartfab_paper":
        ref_hits = len(re.findall(r"\[\d+\]\s+[A-Z][a-zA-Z\-]{1,18}[,.\s]", content))
        if ref_hits >= 3:
            return False, "paper_references_section", {}

    # Extract rich technical signal features
    has_table = "<table" in content.lower()
    alarm_matches = _RE_ALARM_CODE.findall(content)
    spec_matches = _RE_NUMERIC_SPEC.findall(content)
    has_warning = bool(_RE_WARNING.search(content))

    # Priority score for stratified high-quality sampling
    priority = 1.0
    if has_table:
        priority += 2.5
    if alarm_matches:
        priority += 2.5
    if len(spec_matches) >= 2:
        priority += 1.5
    if has_warning:
        priority += 1.0
    if row.get("doc_type") in ("oem_manual", "equipment_sop", "operational_excel"):
        priority += 1.5
    if 300 <= clen <= 3500:
        priority += 1.0

    features = {
        "has_table": has_table,
        "has_alarm_code": bool(alarm_matches),
        "alarm_samples": list(dict.fromkeys(alarm_matches))[:6],
        "has_numeric_spec": bool(spec_matches),
        "spec_count": len(spec_matches),
        "has_warning": has_warning,
        "char_len": clen,
        "est_tokens": estimate_tokens(content),
        "priority_score": round(priority, 2),
    }
    return True, "ok", features


# ---------------------------------------------------------------------------
# 4. Layer-1 Deterministic Hard QC Gates (Zero-Human)
# ---------------------------------------------------------------------------

_RE_CITATION_TAG = re.compile(r"\[(\d+)\]")
_RE_REFUSAL_CUE = re.compile(
    r"(未包含|未覆盖|无法提供|无法确认|无法回答|没有相关|未提及|未找到|无对应|不包含|不提供|缺乏.*依据|证据不足)"
)
_RE_BAD_PREFIX = re.compile(r"^\s*(【证据核验】|【来源核验】|根据参考片段\s*\d+\s*，?命中)")


def _norm_fact_text(s: str) -> str:
    """Normalize whitespace, Unicode math/unit symbols (+/- vs ±, >= vs ≥, um vs µm) for fair fact matching."""
    t = (s or "").lower()
    t = t.replace("+/-", "±").replace(">=", "≥").replace("<=", "≤").replace("μ", "u").replace("µ", "u")
    t = t.replace("℃", "°c").replace("° c", "°c")
    t = re.sub(r"\s+", "", t)
    return t


def _fact_present(fact: str, ans_norm: str) -> bool:
    """Match normalized fact directly, or match its numeric/code tokens if it's a multi-word English phrase."""
    fn = _norm_fact_text(fact)
    if not fn:
        return True
    if fn in ans_norm:
        return True
    # Extract exact code/number tokens (e.g. '17', '20', '3501', '9', '10', '100', '0.88', '-65', '200')
    nums = re.findall(r"-?\d+(?:\.\d+)?", fn)
    if nums and all(n in ans_norm for n in nums):
        return True
    return False


def run_layer1_qc(
    answer: str,
    sources: list[dict[str, Any]],
    should_refuse: bool,
    required_facts: list[str] | None = None,
    forbidden_distractors: list[str] | None = None,
) -> tuple[bool, list[str]]:
    """
    Zero-human deterministic Layer-1 QC verifier.
    Checks:
      1. Structure & length & Answer-First compliance (no verbose meta-header)
      2. Citation bracket bounds [1..K] & non-empty citation coverage
      3. Refusal / answer state consistency
      4. Key alarm-code grounding against the SPECIFIC cited source[n]
      5. Forbidden distractor contamination check (zero cross-tool leak)
      6. Required atomic facts check (when provided, normalized for units/symbols)
    """
    errors: list[str] = []
    ans = (answer or "").strip()
    if not ans:
        return False, ["empty_answer"]

    # 1. Answer-First check & length check
    if _RE_BAD_PREFIX.match(ans):
        errors.append("violates_answer_first_meta_header")
    if should_refuse:
        if len(ans) < 20 or len(ans) > 320:
            errors.append(f"refusal_length_out_of_bounds:{len(ans)}")
    else:
        if len(ans) < 25 or len(ans) > 1200:
            errors.append(f"answer_length_out_of_bounds:{len(ans)}")

    # 2. Citation bounds check
    valid_ids = {int(s["id"]) for s in sources}
    source_by_id = {int(s["id"]): (s.get("truncated_content") or s.get("content") or "") for s in sources}
    cited_ids = [int(x) for x in _RE_CITATION_TAG.findall(ans)]

    invalid_ids = [i for i in cited_ids if i not in valid_ids]
    if invalid_ids:
        errors.append(f"out_of_range_citation_ids:{sorted(set(invalid_ids))}")

    if not should_refuse and not cited_ids:
        errors.append("missing_inline_citations")

    # 3. Refusal consistency
    has_refusal_cue = bool(_RE_REFUSAL_CUE.search(ans[:160]))
    if should_refuse and not has_refusal_cue:
        errors.append("missed_refusal_in_first_sentence")
    if not should_refuse and has_refusal_cue and len(ans) < 180:
        errors.append("false_refusal_on_answerable_query")

    # 4. Alarm code backtrace against cited sources (for answerable queries)
    if not should_refuse and cited_ids:
        cited_blob = "\n".join(source_by_id.get(i, "") for i in set(cited_ids)).lower()
        all_blob = "\n".join(source_by_id.values()).lower()
        ans_alarms = set(_RE_ALARM_CODE.findall(ans))
        for code in ans_alarms:
            if code.lower() not in cited_blob:
                if code.lower() in all_blob:
                    errors.append(f"ghost_citation_alarm_in_uncited_chunk:{code}")
                else:
                    errors.append(f"hallucinated_alarm_code:{code}")

    # 5. Forbidden distractor contamination check (for answerable cross-tool queries)
    if not should_refuse and forbidden_distractors:
        ans_low = ans.lower()
        for bad in forbidden_distractors:
            if bad and bad.lower() in ans_low:
                errors.append(f"cross_tool_distractor_leak:{bad}")

    # 6. Required atomic facts check (normalized for spacing & Unicode symbols)
    if not should_refuse and required_facts:
        ans_norm = _norm_fact_text(ans)
        missing = [f for f in required_facts if f and not _fact_present(f, ans_norm)]
        if len(missing) > len(required_facts) * 0.5:
            errors.append(f"missing_required_facts:{missing[:4]}")

    return (len(errors) == 0), errors


def check_dpo_length_ratio(chosen: str, rejected: str, is_refusal_pair: bool = False) -> tuple[bool, float]:
    """Enforce length-bias gate for DPO pairs (0.70 <= ratio <= 1.40 for non-refusal pairs)."""
    lc = max(1, len(chosen.strip()))
    lr = max(1, len(rejected.strip()))
    ratio = round(lc / lr, 3)
    if is_refusal_pair:
        # Refusals are naturally concise; just prevent empty or bloated pairs
        return (0.15 <= ratio <= 1.60), ratio
    return (0.70 <= ratio <= 1.40), ratio


# ---------------------------------------------------------------------------
# 5. Local BGE-M3 Semantic Deduplication Helper (port 8010)
# ---------------------------------------------------------------------------

def embed_texts_bge(texts: list[str], bge_url: str = "http://127.0.0.1:8010/v1/embeddings", batch_size: int = 32):
    """Call local RTX 5070 BGE-M3 service to obtain L2-normalized embeddings for semantic dedup."""
    import numpy as np

    vecs = []
    sess = requests.Session()
    sess.trust_env = False
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        r = sess.post(bge_url, json={"model": "BAAI/bge-m3", "input": batch}, timeout=60)
        r.raise_for_status()
        data = r.json()["data"]
        for item in data:
            vecs.append(item["embedding"])
    arr = np.asarray(vecs, dtype="float32")
    norms = np.linalg.norm(arr, axis=1, keepdims=True) + 1e-12
    return arr / norms


def semantic_dedup_indices(texts: list[str], threshold: float = 0.90) -> list[int]:
    """Return indices of semantically unique texts (greedy cosine dedup via local BGE-M3)."""
    if not texts:
        return []
    import numpy as np

    emb = embed_texts_bge(texts)
    kept_idx: list[int] = []
    kept_vecs = []
    for i in range(len(texts)):
        v = emb[i]
        if kept_vecs:
            sims = np.dot(np.asarray(kept_vecs), v)
            if float(sims.max()) >= threshold:
                continue
        kept_idx.append(i)
        kept_vecs.append(v)
    return kept_idx
