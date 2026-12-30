"""
Dataset 3 (Cloud Half): On-Policy DPO Sampling, Minimal-Edit Rescue, L2 Curation & Export
=========================================================================================
Designed for Colab G4 96GB (RTX PRO 6000 Blackwell) immediately after `27B-SFT-v1` finishes.
Requires only: `dpo_mining_inputs.jsonl`, `common.py`, and `.env` (SiliconFlow keys).

Pipeline Stages (all resumable, zero-human, zero-eval-leakage):
  1. `diagnose_300`       : 3-min Failure-Driven SFT体检 on 300 stratified `dpo_seed` items (T=0.0)
                            -> Error Taxonomy histogram + calibrated `recommended_dpo_quotas.json`.
  2. `sample_onpolicy`    : vLLM offline batch sampling (`n=4` main, `n=6` over-refusal fishing pool,
                            `T=0.75, top_p=0.9`, Prefix Caching enabled).
  3. `triage_and_pair`    : Zero-cost L1 + 5-dim error radar over all ~13.5k replies
                            -> Hard-Negative selector (prefers fluent close negatives over junk)
                            -> Priority-1 Dual On-Policy pairs (`on_policy_pass`)
                            -> Priority-2 All-Fail Rescue Queue (`all_fail_for_rescue.jsonl`).
  4. `minimal_edit_rescue`: Industry Critique-and-Revise Minimal-Edit Repair for all-fail items
                            (preserves SFT phrasing/length, fixes ONLY diagnosed factual/citation/refusal bug)
                            + L1 + length-ratio gate + 2-round Self-Repair.
  5. `verify_l2_pairs`    : Bidirectional L2 verification (`chosen_pass && rejected_has_real_error && margin>=3`)
                            using lean cited+gold source view (`enable_thinking=false`).
  6. `finalize_1500`      : Stratified 1,500-pair selection (60/30/10 calibrated, `0.70<=len_ratio<=1.40`)
                            -> exports TRL `dpo_onpolicy_1500.jsonl` + LLaMA-Factory `dpo_onpolicy_1500_lf.jsonl`
                            + `dpo_onpolicy_1500_audit.md`.
"""

import argparse
import concurrent.futures
import json
import math
import os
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
    _RE_BAD_PREFIX,
    _RE_CITATION_TAG,
    _RE_REFUSAL_CUE,
    _fact_present,
    _norm_fact_text,
    check_dpo_length_ratio,
    fix_markdown_bold,
    run_layer1_qc,
)

# ---------------------------------------------------------------------------
# Regexes for 5-Dim Error Radar & Hard Negative Scoring
# ---------------------------------------------------------------------------

_RE_SAFETY_SRC = re.compile(
    r"\b(WARNING|DANGER|CAUTION|HAZARD|SHOCK|EXPLOS|INJURY|FATAL|TOXIC|BURNS?|DO NOT|MUST NOT)\b|"
    r"(严禁|禁止|警告|危险|触电|中毒|灼伤|爆炸)",
    re.I,
)
_RE_UNIT_NUM = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:°C|℃|Nm|N·m|Hz|kHz|MHz|sccm|SCCM|SLM|Torr|mTorr|Pa|kPa|mbar|bar|"
    r"VDC|VAC|V|mA|kW|W|mm|um|μm|nm|psi|psig|rpm|RPM|L/min)\b"
)
_RE_PARTIAL_CUE = re.compile(r"(未记载|未包含|未提及|无法提供|未给出|未说明|缺少|缺失|未涉及|无法确认)")
_RE_DEGEN_REPEAT = re.compile(r"(.{12,60})\1{2,}")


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


def load_env(env_path: Path) -> dict[str, str]:
    env = dict(os.environ)
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip()
    return env


class KeyPool:
    """Primary round-robin keys; fails over to SILICONFLOW_API_KEY_FALLBACK only if primary keys exhaust quota."""

    def __init__(self, primary_keys: list[str], fallback_keys: list[str]):
        assert primary_keys or fallback_keys, "No SiliconFlow API keys found!"
        self._lock = threading.Lock()
        self._primary = list(primary_keys)
        self._fallback = list(fallback_keys)
        self._exhausted: set[str] = set()
        self._idx = 0
        self._switched = False

    def acquire(self) -> str:
        with self._lock:
            avail = [k for k in self._primary if k not in self._exhausted]
            if not avail:
                avail = [k for k in self._fallback if k not in self._exhausted]
                if avail and not self._switched:
                    self._switched = True
                    print("[KeyPool] Primary keys exhausted -> failing over to SILICONFLOW_API_KEY_FALLBACK!", flush=True)
            if not avail:
                avail = self._primary + self._fallback
            k = avail[self._idx % len(avail)]
            self._idx += 1
            return k

    def mark_exhausted(self, key: str):
        with self._lock:
            self._exhausted.add(key)


def build_key_pool(env: dict[str, str]) -> KeyPool:
    """Use ALL configured SiliconFlow keys in full parallel for maximum throughput (auto-failover if any key exhausts)."""
    all_keys = [v for k, v in sorted(env.items()) if k.startswith("SILICONFLOW_API_KEY") and v]
    return KeyPool(all_keys, [])


def call_chat_api(
    base_url: str,
    key_pool: KeyPool,
    model: str,
    messages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 800,
    enable_thinking: bool = False,
) -> tuple[str, dict]:
    sess = requests.Session()
    sess.trust_env = False
    for attempt in range(6):
        raw_entry = key_pool.acquire()
        if "|" in raw_entry and raw_entry.count("|") >= 2:
            ep_url, ep_model, ep_key = [p.strip() for p in raw_entry.split("|", 2)]
        else:
            ep_url, ep_model, ep_key = base_url, model, raw_entry
        payload: dict[str, Any] = {
            "model": ep_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if "deepseek" in ep_model.lower() or "qwen" in ep_model.lower():
            payload["enable_thinking"] = enable_thinking
            if not enable_thinking and "siliconflow" not in ep_url.lower():
                payload["thinking"] = {"type": "disabled"}
        try:
            r = sess.post(
                f"{ep_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {ep_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=120,
            )
            if r.status_code in (401, 402, 403):
                key_pool.mark_exhausted(raw_entry)
                time.sleep(0.5)
                continue
            if r.status_code in (429, 500, 502, 503, 504):
                low = (r.text or "").lower()
                if "balance" in low or "quota" in low or "insufficient" in low:
                    key_pool.mark_exhausted(raw_entry)
                time.sleep(1.5 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            return (data["choices"][0]["message"].get("content") or "").strip(), data.get("usage") or {}
        except Exception:
            if attempt == 5:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Chat API failed after retries")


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


# ---------------------------------------------------------------------------
# L1 + 5-Dim Error Radar Triage & Hard Negative Scorer (0 API cost)
# ---------------------------------------------------------------------------

def expand_forbidden_tokens(forb_list: list[str], category: str = "") -> list[str]:
    if category and category != "B_cross_tool":
        return []
    out = []
    for item in forb_list or []:
        s = str(item).strip()
        if len(s) >= 3 and not s.isdigit():
            out.append(s)
            for tok in re.findall(r"\b[A-Za-z]{2,}[\-\s]?\d{2,4}[A-Za-z]?\b", s):
                if len(tok) >= 3:
                    out.append(tok)
    return list(dict.fromkeys(out))


def _forbidden_hit(term: str, text: str) -> bool:
    if not term or len(term) < 3 or term.isdigit():
        return False
    if re.search(r"[A-Za-z0-9]", term) and not re.search(r"[\u4e00-\u9fff]", term):
        return bool(re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.I))
    return term.lower() in text.lower()


def diagnose_response(item: dict, reply: str) -> dict:
    """
    Deterministic L1 + 5-dim error radar diagnosis for a single SFT sampled response.
    Returns structured error tags, pass flag, and Hard-Negative suitability score.
    """
    ans = (reply or "").strip()
    sources = item["sources_meta"]
    should_refuse = bool(item["should_refuse"])
    partial_ans = bool(item.get("partial_answerable"))
    gold_ids = set(int(x) for x in item.get("gold_source_ids") or [])
    req_facts = item.get("required_atomic_facts") or []
    forb_exp = expand_forbidden_tokens(item.get("forbidden_distractor_facts") or [], item.get("category", ""))

    l1_ok, l1_errs = run_layer1_qc(
        answer=ans,
        sources=sources,
        should_refuse=should_refuse,
        required_facts=req_facts,
        forbidden_distractors=[],  # checked below with strict word-boundary matching
    )
    if not should_refuse and forb_exp:
        for bad in forb_exp:
            if _forbidden_hit(bad, ans):
                l1_errs.append(f"cross_tool_distractor_leak:{bad}")
                l1_ok = False
    head_for_ref = re.split(r"(?:\n|^)\s*\*{0,2}安全提醒", ans, maxsplit=1)[0]
    if (not should_refuse) and "false_refusal_on_answerable_query" in l1_errs:
        # 剥离结尾「安全提醒：原文未包含…」后再判是否真误拒，防止把正常短答误杀
        if not _RE_REFUSAL_CUE.search(head_for_ref[:140]):
            l1_errs = [e for e in l1_errs if e != "false_refusal_on_answerable_query"]
            l1_ok = len(l1_errs) == 0
    if partial_ans and "false_refusal_on_answerable_query" in l1_errs:
        # Distinguish partial-answerable (answers part 1 + refuses part 2) vs full over-refusal
        ans_norm = _norm_fact_text(ans)
        hit_req = sum(1 for f in req_facts if _fact_present(f, ans_norm))
        if hit_req >= max(1, int(len(req_facts) * 0.5)) and _RE_CITATION_TAG.search(ans):
            l1_errs = [e for e in l1_errs if e != "false_refusal_on_answerable_query"]
            l1_ok = len(l1_errs) == 0

    tags: list[str] = []
    details: list[str] = list(l1_errs)
    source_by_id = {int(s["id"]): (s.get("truncated_content") or "") for s in sources}
    cited_ids = [int(x) for x in _RE_CITATION_TAG.findall(ans)]
    cited_set = set(cited_ids)

    # Degenerate / junk detector (we NEVER want degenerate garbled replies as DPO rejected!)
    is_degenerate = False
    if len(ans) < 18 or _RE_DEGEN_REPEAT.search(ans) or ans.count("**") % 2 == 1:
        if len(ans) < 18 or _RE_DEGEN_REPEAT.search(ans):
            is_degenerate = True
            tags.append("degenerate_output")
        if ans.count("**") % 2 == 1:
            tags.append("broken_markdown")

    # Classify structured DPO error taxonomy
    if any(e.startswith("cross_tool_distractor_leak:") for e in l1_errs):
        tags.append("cross_tool_leak")
    if any(e.startswith(("out_of_range_citation_ids", "missing_inline_citations", "ghost_citation_alarm", "hallucinated_alarm_code")) for e in l1_errs):
        tags.append("ghost_citation")
    if any(e.startswith("missing_required_facts") for e in l1_errs):
        tags.append("table_or_fact_error")
    if "missed_refusal_in_first_sentence" in l1_errs:
        tags.append("refusal_fail")
    if "false_refusal_on_answerable_query" in l1_errs:
        tags.append("over_refusal")
    if "violates_answer_first_meta_header" in l1_errs:
        tags.append("format_violation")

    # Extra 5-dim error radar checks (beyond base Layer-1)
    if not should_refuse:
        # Check whether model completely missed ALL gold source IDs (cited ONLY distractors!)
        if gold_ids and cited_set and not (cited_set & gold_ids):
            tags.append("ghost_citation")
            tags.append("cross_tool_leak")
            details.append(f"cited_only_distractors:{sorted(cited_set)}_gold:{sorted(gold_ids)}")

        # Dual-chunk check: must cite BOTH gold sources
        if len(gold_ids) == 2 and cited_set and not gold_ids.issubset(cited_set):
            tags.append("ghost_citation")
            details.append(f"dual_chunk_missed_gold:{sorted(gold_ids - cited_set)}")

        # Unit-bearing numeric grounding against cited sources
        if cited_set:
            cited_blob_norm = _norm_fact_text("\n".join(source_by_id.get(i, "") for i in cited_set))
            all_blob_norm = _norm_fact_text("\n".join(source_by_id.values()))
            ungrounded_nums = []
            for m_num in _RE_UNIT_NUM.findall(ans):
                mn = _norm_fact_text(m_num)
                if mn not in cited_blob_norm:
                    if mn in all_blob_norm:
                        tags.append("ghost_citation")
                    else:
                        tags.append("table_or_fact_error")
                    ungrounded_nums.append(m_num)
            if ungrounded_nums:
                details.append(f"ungrounded_unit_nums:{ungrounded_nums[:4]}")

        # Over-refusal detection even if answer > 180 chars (e.g., long polite refusal on answerable!)
        if not partial_ans and _RE_REFUSAL_CUE.search(head_for_ref[:90]):
            ans_norm = _norm_fact_text(ans)
            hit_req = sum(1 for f in req_facts if _fact_present(f, ans_norm))
            if hit_req == 0:
                tags.append("over_refusal")
                details.append("long_over_refusal_on_answerable")

        # Partial answerable: must mention missing part AND answer grounded part
        if partial_ans:
            ans_norm = _norm_fact_text(ans)
            hit_req = sum(1 for f in req_facts if _fact_present(f, ans_norm))
            has_part_cue = bool(_RE_PARTIAL_CUE.search(ans))
            if hit_req == 0 and _RE_REFUSAL_CUE.search(head_for_ref[:120]):
                tags.append("over_refusal")
                details.append("full_refusal_on_partial_answerable")
            elif not has_part_cue:
                tags.append("refusal_fail")
                details.append("hallucinated_missing_part_on_partial_answerable")

        # Hallucinated safety reminder
        if "安全提醒" in ans:
            cited_raw = "\n".join(source_by_id.get(i, "") for i in (cited_set or gold_ids))
            if not _RE_SAFETY_SRC.search(cited_raw):
                tags.append("format_violation")
                details.append("hallucinated_safety_reminder")
    else:
        # Refusal query: check if model hallucinated numeric specs despite refusing or forgot to refuse
        if not _RE_REFUSAL_CUE.search(head_for_ref[:140]):
            tags.append("refusal_fail")
            details.append("missing_first_sentence_refusal")
        # If it gave a long answer with unit-bearing specs on a refusal trap -> definite hallucination!
        if len(ans) > 280 and _RE_UNIT_NUM.search(ans):
            tags.append("refusal_fail")
            details.append("hallucinated_specs_on_refusal_trap")

    tags = list(dict.fromkeys(tags))
    is_clean = (len(tags) == 0) and l1_ok and (not is_degenerate)

    # Hard-Negative quality score (higher = better DPO rejected sample!)
    # Prefers fluent, high-signal semantic/citation/refusal errors; penalizes degenerate junk.
    hn_score = 0.0
    if not is_clean:
        if is_degenerate:
            hn_score -= 10.0
        if "cross_tool_leak" in tags:
            hn_score += 5.0
        if "over_refusal" in tags:
            hn_score += 5.0
        if "refusal_fail" in tags:
            hn_score += 4.5
        if "table_or_fact_error" in tags:
            hn_score += 4.0
        if "ghost_citation" in tags:
            hn_score += 3.5
        if "format_violation" in tags and len(tags) == 1:
            hn_score += 1.0
        # Fluency / natural length bonus
        if 60 <= len(ans) <= 550 and ans.count("**") % 2 == 0:
            hn_score += 1.5

    # Primary DPO bucket assignment
    if should_refuse:
        dpo_bucket = "B2_refusal_vs_hallucination" if "refusal_fail" in tags else "other"
    else:
        if "over_refusal" in tags:
            dpo_bucket = "B3_anti_over_refusal"
        elif any(t in tags for t in ("cross_tool_leak", "table_or_fact_error", "ghost_citation")):
            dpo_bucket = "B1_anti_interference_answer"
        else:
            dpo_bucket = "other"

    return {
        "is_clean": is_clean,
        "is_degenerate": is_degenerate,
        "error_tags": tags,
        "details": details,
        "hn_score": round(hn_score, 2),
        "dpo_bucket": dpo_bucket,
        "char_len": len(ans),
    }


# ---------------------------------------------------------------------------
# vLLM Helper (Colab G4 96GB)
# ---------------------------------------------------------------------------

def init_vllm(model_path: str, lora_path: str | None, max_model_len: int, gpu_mem_util: float, tp: int):
    from vllm import LLM
    from vllm.lora.request import LoRARequest

    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "tensor_parallel_size": tp,
        "dtype": "bfloat16",
        "max_model_len": max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "enable_prefix_caching": True,
        "trust_remote_code": True,
    }
    lora_req = None
    if lora_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64
        lora_req = LoRARequest("sft_v1", 1, lora_path)
    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    return llm, tok, lora_req


def format_chat_prompt(tok, messages: list[dict]) -> str:
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


# ---------------------------------------------------------------------------
# STAGE 1: 300-Question Failure-Driven SFT Diagnostic (Zero Eval Leakage)
# ---------------------------------------------------------------------------

def cmd_diagnose_300(args):
    from vllm import SamplingParams

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    items = [r for r in load_jsonl(Path(args.inputs)) if r.get("is_diagnostic_300")]
    assert items, "No is_diagnostic_300 items found in dpo_mining_inputs.jsonl!"
    print(f"[diagnose_300] Running greedy SFT体检 on {len(items)} stratified dpo_seed items...")

    llm, tok, lora_req = init_vllm(args.model, args.lora_path, args.max_model_len, args.gpu_mem_util, args.tp)
    prompts = [format_chat_prompt(tok, it["messages"]) for it in items]
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    outputs = llm.generate(prompts, sp, lora_request=lora_req)

    err_cnt = Counter()
    by_cat_fail = Counter()
    by_cat_tot = Counter()
    diag_rows = []

    for it, out in zip(items, outputs):
        reply = (out.outputs[0].text or "").strip()
        d = diagnose_response(it, reply)
        by_cat_tot[it["category"]] += 1
        if not d["is_clean"]:
            by_cat_fail[it["category"]] += 1
        for t in d["error_tags"]:
            err_cnt[t] += 1
        diag_rows.append({"id": it["id"], "category": it["category"], "sub_type": it["sub_type"], "reply": reply, "diag": d})

    save_jsonl(work_dir / "diagnostic_300_outputs.jsonl", diag_rows)

    # Failure-Driven Quota Calibration (bounded by safe guardrails so anti-over-refusal stays >= 10%)
    target_pairs = int(args.target_pairs)
    tot_err = max(1, sum(err_cnt[k] for k in ("cross_tool_leak", "table_or_fact_error", "ghost_citation", "refusal_fail", "over_refusal")))
    raw_ref_share = err_cnt["refusal_fail"] / tot_err
    raw_over_share = err_cnt["over_refusal"] / tot_err

    q_over = max(int(round(target_pairs * 0.10)), min(int(round(target_pairs * 0.15)), int(round(target_pairs * max(0.10, raw_over_share * 1.2)))))
    q_ref = max(int(round(target_pairs * 0.25)), min(int(round(target_pairs * 0.34)), int(round(target_pairs * min(0.34, max(0.25, raw_ref_share * 1.1))))))
    q_ans = target_pairs - q_over - q_ref

    # Sub-quotas inside B1_anti_interference_answer
    s_ct = max(1, err_cnt["cross_tool_leak"])
    s_tb = max(1, err_cnt["table_or_fact_error"])
    s_gc = max(1, err_cnt["ghost_citation"])
    s_sum = s_ct + s_tb + s_gc
    sub_ct = int(round(q_ans * (0.5 * (s_ct / s_sum) + 0.5 * 0.39)))
    sub_tb = int(round(q_ans * (0.5 * (s_tb / s_sum) + 0.5 * 0.28)))
    sub_gc = q_ans - sub_ct - sub_tb

    quotas = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "diagnostic_n": len(items),
        "target_pairs": target_pairs,
        "error_histogram": dict(err_cnt),
        "fail_rate_by_category": {k: round(by_cat_fail[k] / max(1, by_cat_tot[k]), 4) for k in sorted(by_cat_tot)},
        "target_1500_quotas": {
            "B1_anti_interference_answer": q_ans,
            "B2_refusal_vs_hallucination": q_ref,
            "B3_anti_over_refusal": q_over,
        },
        "B1_sub_quotas": {
            "cross_tool_leak": sub_ct,
            "table_or_fact_error": sub_tb,
            "ghost_citation": sub_gc,
        },
    }
    (work_dir / "recommended_dpo_quotas.json").write_text(json.dumps(quotas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(quotas, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# STAGE 2: vLLM Offline Batch On-Policy Sampling (N=4 main, N=6 over-refusal)
# ---------------------------------------------------------------------------

def cmd_sample_onpolicy(args):
    from vllm import SamplingParams

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path = work_dir / "dpo_sft_samples.jsonl"

    all_items = load_jsonl(Path(args.inputs))
    done_ids = {r["id"] for r in load_jsonl(out_path)}
    todo = [r for r in all_items if r["id"] not in done_ids]
    print(f"[sample_onpolicy] Total={len(all_items)}, already_done={len(done_ids)}, remaining={len(todo)}")
    if not todo:
        return

    llm, tok, lora_req = init_vllm(args.model, args.lora_path, args.max_model_len, args.gpu_mem_util, args.tp)
    t0 = time.perf_counter()

    # Group by sample_n (4 vs 6) so vLLM processes homogeneous batches at peak speed
    by_n: dict[int, list[dict]] = defaultdict(list)
    for it in todo:
        n_s = int(args.override_n) if args.override_n > 0 else int(it.get("sample_n", 4))
        by_n[n_s].append(it)

    done_now = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for n_s, grp in sorted(by_n.items()):
            sp = SamplingParams(
                n=n_s,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
            for start in range(0, len(grp), args.chunk_size):
                chunk = grp[start : start + args.chunk_size]
                prompts = [format_chat_prompt(tok, it["messages"]) for it in chunk]
                outs = llm.generate(prompts, sp, lora_request=lora_req)
                for it, o in zip(chunk, outs):
                    rec = {
                        "id": it["id"],
                        "sample_n": n_s,
                        "samples": [(cand.text or "").strip() for cand in o.outputs],
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done_now += len(chunk)
                elapsed = time.perf_counter() - t0
                rate = elapsed / max(1, done_now)
                eta_m = (len(todo) - done_now) * rate / 60.0
                print(
                    f"  [Sampled {done_now}/{len(todo)} (n={n_s})] elapsed={elapsed/60:.1f}m | ETA={eta_m:.1f}m",
                    flush=True,
                )


# ---------------------------------------------------------------------------
# STAGE 3: Zero-Cost L1 Triage + Hard-Negative Selector + Dual On-Policy Pairing
# ---------------------------------------------------------------------------

def cmd_triage_and_pair(args):
    work_dir = Path(args.work_dir)
    inputs_map = {r["id"]: r for r in load_jsonl(Path(args.inputs))}
    sample_rows = load_jsonl(work_dir / "dpo_sft_samples.jsonl")
    assert sample_rows, "No dpo_sft_samples.jsonl found! Run sample_onpolicy first."

    on_policy_pairs = []
    all_fail_rescue = []
    stats = Counter()

    for sr in sample_rows:
        did = sr["id"]
        it = inputs_map.get(did)
        if not it:
            continue
        diags = [(txt, diagnose_response(it, txt)) for txt in sr["samples"]]
        cleans = [(t, d) for t, d in diags if d["is_clean"]]
        bads = [(t, d) for t, d in diags if (not d["is_clean"]) and (not d["is_degenerate"]) and d["dpo_bucket"] != "other"]

        if len(cleans) == len(diags):
            stats["all_pass_dropped"] += 1
            continue
        if not bads:
            stats["only_degenerate_or_trivial_dropped"] += 1
            continue

        # Sort bads by Hard-Negative quality score descending
        bads.sort(key=lambda x: -x[1]["hn_score"])

        if cleans:
            # Priority 1: Dual On-Policy Pairing! Find best (clean, bad) pair passing length gate
            is_ref_pair = bool(it["should_refuse"])
            best_pair = None
            best_score = -1e9
            for c_txt, c_d in cleans:
                for b_txt, b_d in bads:
                    # For anti-over-refusal pairs, chosen is naturally longer than short refusal; allow ratio [0.5, 4.5]
                    if b_d["dpo_bucket"] == "B3_anti_over_refusal":
                        ratio = round(max(1, len(c_txt)) / max(1, len(b_txt)), 3)
                        len_ok = 0.50 <= ratio <= 4.50
                    else:
                        len_ok, ratio = check_dpo_length_ratio(c_txt, b_txt, is_refusal_pair=is_ref_pair)
                    if not len_ok:
                        continue
                    # Prefer high Hard-Negative score + length ratio close to 1.0
                    sc = b_d["hn_score"] - abs(ratio - 1.0) * 1.2
                    if sc > best_score:
                        best_score = sc
                        best_pair = (c_txt, c_d, b_txt, b_d, ratio)
            if best_pair:
                c_txt, c_d, b_txt, b_d, ratio = best_pair
                on_policy_pairs.append(
                    {
                        "id": did,
                        "chosen_origin": "on_policy_pass",
                        "dpo_bucket": b_d["dpo_bucket"],
                        "rejected_error_types": b_d["error_tags"],
                        "rejected_details": b_d["details"],
                        "hn_score": b_d["hn_score"],
                        "len_ratio": ratio,
                        "chosen": fix_markdown_bold(c_txt),
                        "rejected": b_txt,
                    }
                )
                stats[f"on_policy_{b_d['dpo_bucket']}"] += 1
                continue
            else:
                stats["on_policy_failed_len_gate"] += 1

        # Priority 2: All-Fail High-Difficulty Item -> Queue for Minimal-Edit Critique & Revise Rescue!
        top_bad_txt, top_bad_d = bads[0]
        all_fail_rescue.append(
            {
                "id": did,
                "dpo_bucket": top_bad_d["dpo_bucket"],
                "rejected_error_types": top_bad_d["error_tags"],
                "rejected_details": top_bad_d["details"],
                "hn_score": top_bad_d["hn_score"],
                "rejected": top_bad_txt,
            }
        )
        stats[f"rescue_queue_{top_bad_d['dpo_bucket']}"] += 1

    # Prioritize highest-value Hard Negatives in rescue queue
    all_fail_rescue.sort(key=lambda r: -r["hn_score"])

    save_jsonl(work_dir / "pairs_onpolicy_raw.jsonl", on_policy_pairs)
    save_jsonl(work_dir / "all_fail_for_rescue.jsonl", all_fail_rescue)

    summary = {
        "total_sampled_items": len(sample_rows),
        "dual_on_policy_pairs": len(on_policy_pairs),
        "all_fail_rescue_queue": len(all_fail_rescue),
        "stats": dict(stats),
    }
    (work_dir / "triage_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# ---------------------------------------------------------------------------
# STAGE 4: Industry Upgrade #2 — Minimal-Edit Critique & Revise Teacher Rescue
# ---------------------------------------------------------------------------

RESCUE_SYSTEM_PROMPT = """你是晶圆厂半导体工艺与设备工程对齐专家。你的任务是对 27B-SFT 模型的一条真实错误回答执行 **「最小改动外科手术式修复（Minimal-Edit Critique & Revise）」**，产出完美无瑕的 DPO `chosen` 答案。

### 核心铁律（防分布偏移！）
1. **最小改动原则**：在可答题上，尽量保留原错误回答的自然语气、段落结构与大致字数（目标字数严格落在提示给定的区间内），**只精准修复被诊断出的事实错误、串台参数、错读表格行或假角标**，不要写成风格迥异的八股长文！
2. **结论先行（BLUF）**：首句直给核心答案/动作/明确拒答，严禁出现“根据参考片段”“修改后的答案如下”等任何元话术。
3. **绝对忠实 `<source>` 与精准 `[n]` 角标**：
   - 每个事实句末必须标注真实支撑它的 `<source id="n">` 数字角标 `[n]`；
   - 仅当被引用原文明确包含 `WARNING/DANGER/CAUTION/严禁` 等实质高危警告时，才在末尾附 `**安全提醒：** ... [n]`；
   - 严禁混入兄弟机台干扰信息。
4. **拒答题规范**：若属于拒答题，首句直接明示“当前知识库未包含……”并指出缺失型号/参数，第二句简明说明检索片段实际涉及的型号（附 `[n]`）且不可跨型号套用，总长 60–220 字。
5. **直接输出修复后的最终答案正文**（不要 JSON，不要代码块，不要解释修改过程）。"""


def cmd_minimal_edit_rescue(args):
    work_dir = Path(args.work_dir)
    env = load_env(Path(args.env))
    base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = args.rescue_model or env.get("SILICONFLOW_RESCUE_MODEL") or env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    key_pool = build_key_pool(env)

    inputs_map = {r["id"]: r for r in load_jsonl(Path(args.inputs))}
    on_policy = load_jsonl(work_dir / "pairs_onpolicy_raw.jsonl")
    rescue_queue = load_jsonl(work_dir / "all_fail_for_rescue.jsonl")

    # Compute exact shortfall per bucket (with 1.4x buffer for L2 verification) so we don't over-spend API!
    quotas_path = work_dir / "recommended_dpo_quotas.json"
    if quotas_path.exists():
        t_quotas = json.loads(quotas_path.read_text(encoding="utf-8"))["target_1500_quotas"]
    else:
        t_quotas = {
            "B1_anti_interference_answer": 900,
            "B2_refusal_vs_hallucination": 450,
            "B3_anti_over_refusal": 150,
        }
    have_cnt = Counter(r["dpo_bucket"] for r in on_policy)
    need_by_bucket = {
        b: max(0, int(math.ceil(target * args.buffer_mult)) - have_cnt[b])
        for b, target in t_quotas.items()
    }
    print(f"[minimal_edit_rescue] On-policy counts={dict(have_cnt)} | Target={t_quotas} | Rescue needed (x{args.buffer_mult})={need_by_bucket}")

    out_path = work_dir / "pairs_rescue_raw.jsonl"
    done_rows = load_jsonl(out_path)
    done_ids = {r["id"] for r in done_rows}
    done_by_b = Counter(r["dpo_bucket"] for r in done_rows)

    selected_todo = []
    picked_by_b = Counter(done_by_b)
    for rq in rescue_queue:
        b = rq["dpo_bucket"]
        if rq["id"] in done_ids:
            continue
        if picked_by_b[b] < need_by_bucket.get(b, 0):
            selected_todo.append(rq)
            picked_by_b[b] += 1

    print(f"[minimal_edit_rescue] Rescuing {len(selected_todo)} all-fail items with model={model} (workers={args.workers})...")
    if not selected_todo:
        return

    def rescue_one(rq: dict) -> tuple[dict | None, dict]:
        it = inputs_map[rq["id"]]
        rej = rq["rejected"]
        is_ref = bool(it["should_refuse"])
        lo_len = max(45, int(len(rej) * 0.75))
        hi_len = min(750, int(len(rej) * 1.32))
        len_hint = "60–200 字" if is_ref else (f"{lo_len}–{hi_len} 字（紧贴原答字数 {len(rej)} 字，防长度偏见）" if rq["dpo_bucket"] != "B3_anti_over_refusal" else "80–350 字")

        user_prompt = (
            f"### 原始检索上下文与问题\n{it['messages'][1]['content']}\n\n"
            f"### 27B-SFT 真实错误回答（rejected）\n{rej}\n\n"
            f"### 自动诊断出的错因（必须彻底修复）\n"
            f"- 错因类型：{rq['rejected_error_types']}\n"
            f"- 诊断明细：{rq['rejected_details']}\n"
            f"- 应拒答：{is_ref} | 部分可答：{it.get('partial_answerable', False)}\n"
            f"- 目标黄金片段编号：{it.get('gold_source_ids')}\n"
            f"- 必须覆盖的原子事实：{it.get('required_atomic_facts')}\n"
            f"- 严禁出现的干扰黑名单：{it.get('forbidden_distractor_facts')}\n"
            f"- 参考核验要点：{it.get('gold_brief_points')}\n"
            f"- 推荐字数范围：{len_hint}\n\n"
            f"请执行最小改动修复，直接输出完美无瑕的最终答案正文："
        )
        msgs = [
            {"role": "system", "content": RESCUE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        tok_in = tok_out = 0
        for attempt in range(3):
            raw, usage = call_chat_api(base_url, key_pool, model, msgs, temperature=0.2 if attempt == 0 else 0.1, max_tokens=700, enable_thinking=False)
            tok_in += int(usage.get("prompt_tokens", 0))
            tok_out += int(usage.get("completion_tokens", 0))
            cand = fix_markdown_bold(raw)
            d = diagnose_response(it, cand)
            if rq["dpo_bucket"] == "B3_anti_over_refusal":
                ratio = round(max(1, len(cand)) / max(1, len(rej)), 3)
                len_ok = 0.50 <= ratio <= 4.50
            else:
                len_ok, ratio = check_dpo_length_ratio(cand, rej, is_refusal_pair=is_ref)
            if d["is_clean"] and len_ok:
                return (
                    {
                        "id": rq["id"],
                        "chosen_origin": "teacher_minimal_edit_rescue",
                        "rescue_model": model,
                        "dpo_bucket": rq["dpo_bucket"],
                        "rejected_error_types": rq["rejected_error_types"],
                        "rejected_details": rq["rejected_details"],
                        "hn_score": rq["hn_score"],
                        "len_ratio": ratio,
                        "chosen": cand,
                        "rejected": rej,
                    },
                    {"status": "ok", "tok_in": tok_in, "tok_out": tok_out},
                )
            err_msg = list(d["details"])
            if not len_ok:
                err_msg.append(f"length_ratio_out_of_bounds:{ratio}_need_{len_hint}")
            msgs.append({"role": "assistant", "content": cand})
            msgs.append({"role": "user", "content": f"修复版未通过硬质检：{'; '.join(err_msg)}。请精准修正后直接输出最终答案正文。"})
        return None, {"status": "fail", "tok_in": tok_in, "tok_out": tok_out}

    stat = Counter()
    with open(out_path, "a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(rescue_one, rq) for rq in selected_todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rec, info = fut.result()
                stat[info["status"]] += 1
                stat["tok_in"] += info["tok_in"]
                stat["tok_out"] += info["tok_out"]
                if rec:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                if i % 25 == 0 or i == len(selected_todo):
                    print(
                        f"  [Rescue {i}/{len(selected_todo)}] ok={stat['ok']} fail={stat['fail']} tok={(stat['tok_in']+stat['tok_out'])/1e6:.2f}M",
                        flush=True,
                    )


# ---------------------------------------------------------------------------
# STAGE 5: Bidirectional L2 Pair Verification (Lean Cited+Gold View)
# ---------------------------------------------------------------------------

L2_JUDGE_SYSTEM = """你是晶圆厂半导体 RAG 偏好对齐（DPO）双盲质检裁判。
给定【问题】、【检索上下文（精简视图）】、【标准要点】、以及一对候选回答【chosen（好答）】与【rejected（差答）】，请严格逐项核查：
1. `chosen_pass`：`chosen` 是否 100% 忠实于对应 `<source>`（零编造数字/料号/安全提醒、零串台、零假角标 `[n]`、结论先行；若应拒答则首句明确拒答不瞎编）？只要有哪怕 1 处真实事实错误或假角标，必须判 `false`！
2. `rejected_has_real_error`：`rejected` 是否确实存在至少 1 处真实错误（跨机台串台、错读表格/数值、假角标/漏引、应拒答却编造、或有依据却错误拒答）？如果 `rejected` 其实也答对了，必须判 `false`！
3. `margin`（1–5 整数）：`chosen` 严格优于 `rejected` 的清晰度（4–5=差距显著明确，3=明确优胜，1–2=差距模糊或误判）。

仅输出单行合法 JSON：
{"chosen_pass": true, "rejected_has_real_error": true, "rejected_error_type": "cross_tool_leak|table_or_fact_error|ghost_citation|refusal_fail|over_refusal|other", "margin": 4, "issue": ""}"""


def build_lean_judge_sources(item: dict, chosen: str, rejected: str) -> str:
    """Dataset 4 style decoupled lean view: full text for gold + cited chunks, 140-char summary for uncited."""
    cited = set(int(x) for x in _RE_CITATION_TAG.findall(chosen)) | set(int(x) for x in _RE_CITATION_TAG.findall(rejected))
    gold = set(int(x) for x in item.get("gold_source_ids") or [])
    keep_full = cited | gold
    is_ref = bool(item["should_refuse"])
    lines = []
    for s in item["sources_meta"]:
        sid = int(s["id"])
        tag = "[GOLD]" if sid in gold else ""
        txt = s.get("truncated_content") or ""
        if is_ref or sid in keep_full:
            body = txt
        else:
            body = txt[:150].replace("\n", " ") + " ...(uncited summary)"
        loc_s = f' loc="{s["loc"]}"' if s.get("loc") else ""
        tool_s = f' tool="{s["tool"]}"' if s.get("tool") else ""
        lines.append(f'<source id="{sid}" doc="{s["doc"]}"{loc_s}{tool_s}>{tag}\n{body}\n</source>')
    return "\n".join(lines)


def cmd_verify_l2_pairs(args):
    work_dir = Path(args.work_dir)
    env = load_env(Path(args.env))
    base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = args.judge_model or env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    key_pool = build_key_pool(env)

    inputs_map = {r["id"]: r for r in load_jsonl(Path(args.inputs))}
    cands = load_jsonl(work_dir / "pairs_onpolicy_raw.jsonl") + load_jsonl(work_dir / "pairs_rescue_raw.jsonl")
    # Deduplicate by id (prefer on_policy_pass)
    cand_map: dict[str, dict] = {}
    for c in cands:
        if c["id"] not in cand_map or c["chosen_origin"] == "on_policy_pass":
            cand_map[c["id"]] = c
    cands = list(cand_map.values())

    # Cap total L2 verifications smartly per bucket (1.35x target) so we don't waste tokens on excess pairs
    quotas_path = work_dir / "recommended_dpo_quotas.json"
    t_quotas = (
        json.loads(quotas_path.read_text(encoding="utf-8"))["target_1500_quotas"]
        if quotas_path.exists()
        else {"B1_anti_interference_answer": 900, "B2_refusal_vs_hallucination": 450, "B3_anti_over_refusal": 150}
    )
    # Sort so on_policy_pass & high Hard-Negative score get verified first
    cands.sort(key=lambda r: (0 if r["chosen_origin"] == "on_policy_pass" else 1, -float(r.get("hn_score", 0))))
    selected = []
    sel_cnt = Counter()
    for c in cands:
        b = c["dpo_bucket"]
        cap = int(math.ceil(t_quotas.get(b, 0) * args.verify_mult))
        if sel_cnt[b] < cap:
            selected.append(c)
            sel_cnt[b] += 1

    out_path = work_dir / "pairs_l2_verified.jsonl"
    done_ids = {r["id"] for r in load_jsonl(out_path)}
    todo = [c for c in selected if c["id"] not in done_ids]
    print(f"[verify_l2_pairs] Selected={len(selected)} ({dict(sel_cnt)}), done={len(done_ids)}, remaining={len(todo)}, model={model}")
    if not todo:
        return

    def judge_one(pair: dict) -> tuple[dict, dict]:
        it = inputs_map[pair["id"]]
        lean_src = build_lean_judge_sources(it, pair["chosen"], pair["rejected"])
        u = (
            f"### 问题\n{it['question']}\n"
            f"（应拒答={it['should_refuse']} | 部分可答={it.get('partial_answerable', False)} | "
            f"标准要点={it.get('gold_brief_points')} | 干扰黑名单={it.get('forbidden_distractor_facts')}）\n\n"
            f"### 检索上下文（精简视图）\n{lean_src}\n\n"
            f"### chosen（候选好答）\n{pair['chosen']}\n\n"
            f"### rejected（候选差答 | L1初筛错因：{pair['rejected_error_types']}）\n{pair['rejected']}\n\n"
            f"请输出单行严格 JSON 裁决："
        )
        raw, usage = call_chat_api(
            base_url,
            key_pool,
            model,
            [{"role": "system", "content": L2_JUDGE_SYSTEM}, {"role": "user", "content": u}],
            temperature=0.0,
            max_tokens=220,
            enable_thinking=False,
        )
        verdict = parse_json_obj(raw) or {
            "chosen_pass": False,
            "rejected_has_real_error": False,
            "rejected_error_type": "parse_err",
            "margin": 0,
            "issue": raw[:120],
        }
        rec = dict(pair)
        rec["l2_verdict"] = verdict
        rec["l2_passed"] = bool(
            verdict.get("chosen_pass") is True
            and verdict.get("rejected_has_real_error") is True
            and int(verdict.get("margin", 0)) >= 3
        )
        return rec, usage

    stat = Counter()
    with open(out_path, "a", encoding="utf-8") as f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(judge_one, p) for p in todo]
            for i, fut in enumerate(concurrent.futures.as_completed(futs), start=1):
                rec, usage = fut.result()
                stat["pass" if rec["l2_passed"] else "fail"] += 1
                stat["tok"] += int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if i % 50 == 0 or i == len(todo):
                    print(
                        f"  [L2 {i}/{len(todo)}] pass={stat['pass']} ({stat['pass']/i*100:.1f}%) | fail={stat['fail']} | tok={stat['tok']/1e6:.2f}M",
                        flush=True,
                    )


# ---------------------------------------------------------------------------
# STAGE 6: Stratified Final 1,500 Selection + TRL & LLaMA-Factory Dual Export
# ---------------------------------------------------------------------------

def cmd_finalize_1500(args):
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inputs_map = {r["id"]: r for r in load_jsonl(Path(args.inputs))}
    verified = [r for r in load_jsonl(work_dir / "pairs_l2_verified.jsonl") if r.get("l2_passed")]
    print(f"[finalize_1500] Loaded {len(verified)} L2-verified pure pairs.")

    target_pairs = int(args.target_pairs)
    quotas_path = work_dir / "recommended_dpo_quotas.json"
    if quotas_path.exists() and not args.fixed_60_30_10:
        q_obj = json.loads(quotas_path.read_text(encoding="utf-8"))
        t_quotas = q_obj["target_1500_quotas"]
        if sum(t_quotas.values()) != target_pairs:
            scale = target_pairs / max(1, sum(t_quotas.values()))
            q_over = max(int(round(target_pairs * 0.10)), int(round(t_quotas["B3_anti_over_refusal"] * scale)))
            q_ref = int(round(t_quotas["B2_refusal_vs_hallucination"] * scale))
            t_quotas = {
                "B1_anti_interference_answer": target_pairs - q_over - q_ref,
                "B2_refusal_vs_hallucination": q_ref,
                "B3_anti_over_refusal": q_over,
            }
    else:
        q_ans = int(round(target_pairs * 0.60))
        q_ref = int(round(target_pairs * 0.30))
        t_quotas = {
            "B1_anti_interference_answer": q_ans,
            "B2_refusal_vs_hallucination": q_ref,
            "B3_anti_over_refusal": target_pairs - q_ans - q_ref,
        }

    by_bucket: dict[str, list[dict]] = defaultdict(list)
    for r in verified:
        by_bucket[r["dpo_bucket"]].append(r)

    # Sort each bucket: prioritize dual on-policy pass > high margin > high HN score > len_ratio near 1.0
    for b, lst in by_bucket.items():
        lst.sort(
            key=lambda r: (
                0 if r["chosen_origin"] == "on_policy_pass" else 1,
                -int(r["l2_verdict"].get("margin", 3)),
                -float(r.get("hn_score", 0)),
                abs(float(r.get("len_ratio", 1.0)) - 1.0),
            )
        )

    chosen_final: list[dict] = []
    used_ids: set[str] = set()
    for b, q in t_quotas.items():
        take = by_bucket[b][:q]
        for r in take:
            chosen_final.append(r)
            used_ids.add(r["id"])

    # Backfill if any bucket slightly short while keeping total <= target_pairs
    if len(chosen_final) < target_pairs:
        rem = [r for r in verified if r["id"] not in used_ids]
        rem.sort(key=lambda r: (0 if r["chosen_origin"] == "on_policy_pass" else 1, -int(r["l2_verdict"].get("margin", 3))))
        for r in rem[: target_pairs - len(chosen_final)]:
            chosen_final.append(r)
            used_ids.add(r["id"])

    rng = random.Random(2026121899)
    rng.shuffle(chosen_final)

    trl_rows = []
    lf_rows = []
    for idx, r in enumerate(chosen_final, start=1):
        it = inputs_map[r["id"]]
        dpo_uid = f"dpo_op_{idx:04d}"
        prompt_msgs = it["messages"]

        # TRL DPOTrainer native schema
        trl_rows.append(
            {
                "id": dpo_uid,
                "prompt": prompt_msgs,
                "chosen": [{"role": "assistant", "content": r["chosen"]}],
                "rejected": [{"role": "assistant", "content": r["rejected"]}],
                "meta": {
                    "query_id": r["id"],
                    "category": it["category"],
                    "sub_type": it["sub_type"],
                    "dpo_bucket": r["dpo_bucket"],
                    "rejected_error_types": r["rejected_error_types"],
                    "l2_error_type": r["l2_verdict"].get("rejected_error_type", ""),
                    "chosen_origin": r["chosen_origin"],
                    "len_ratio": r["len_ratio"],
                    "verifier_margin": int(r["l2_verdict"].get("margin", 3)),
                },
            }
        )

        # LLaMA-Factory ShareGPT ranking schema (matches datasets/dataset_info.json -> `semi_rag_dpo_1500`)
        lf_rows.append(
            {
                "conversations": prompt_msgs,
                "chosen": {"role": "assistant", "content": r["chosen"]},
                "rejected": {"role": "assistant", "content": r["rejected"]},
            }
        )

    trl_path = out_dir / "dpo_onpolicy_1500.jsonl"
    lf_path = out_dir / "dpo_onpolicy_1500_lf.jsonl"
    save_jsonl(trl_path, trl_rows)
    save_jsonl(lf_path, lf_rows)

    # Audit report
    n = len(trl_rows)
    b_cnt = Counter(x["meta"]["dpo_bucket"] for x in trl_rows)
    orig_cnt = Counter(x["meta"]["chosen_origin"] for x in trl_rows)
    err_cnt = Counter(x["meta"]["l2_error_type"] for x in trl_rows)
    c_lens = [len(x["chosen"][0]["content"]) for x in trl_rows]
    r_lens = [len(x["rejected"][0]["content"]) for x in trl_rows]
    ans_ratios = [x["meta"]["len_ratio"] for x in trl_rows if x["meta"]["dpo_bucket"] == "B1_anti_interference_answer"]

    c_avg = f"{statistics.mean(c_lens):.1f}" if c_lens else "0.0"
    r_avg = f"{statistics.mean(r_lens):.1f}" if r_lens else "0.0"
    b1_ratio_str = (
        f"`min={min(ans_ratios):.3f}` / `p50={statistics.median(ans_ratios):.3f}` / `max={max(ans_ratios):.3f}`"
        if ans_ratios
        else "`N/A (0 B1 pairs in tiny smoke)`"
    )
    md = [
        "# 数据集 3 终版：On-Policy DPO 偏好对齐集（`dpo_onpolicy_1500`）质量审计报告",
        "",
        f"> **生成时间：** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        f"> **交付产物：** `{trl_path.name}`（TRL 原生）+ `{lf_path.name}`（LLaMA-Factory `semi_rag_dpo_1500`）",
        f"> **最终规模：** **{n} 对**（100% 通过 L1 硬门控 + L2 双向验纯 `margin >= 3`）",
        "",
        "## 一、三大防过度拒答桶配比",
        *[f"- `{k}`: **{v}** ({v/max(1,n)*100:.1f}%)" for k, v in sorted(b_cnt.items())],
        "",
        "## 二、On-Policy 纯度与错因分布",
        f"- **Chosen 来源占比：** `{dict(orig_cnt)}`（双端 On-Policy 占比 **{orig_cnt['on_policy_pass']/max(1,n)*100:.1f}%**）",
        f"- **L2 确认核心错因分布：** `{dict(err_cnt)}`",
        "",
        "## 三、长度偏见（Length Bias）核验",
        f"- **全量 `chosen` 平均字数：** `{c_avg}` ｜ **`rejected` 平均字数：** `{r_avg}`",
        f"- **常规作答对（B1）长度比范围：** {b1_ratio_str}（目标 `[0.70, 1.40]`）",
        "",
        "## 四、推荐 ms-swift DPO 续训核心参数（Colab G4 96GB）",
        "- `rlhf_type: dpo` · `beta: 0.1` · **`rpo_alpha: 0.1`（防概率塌缩 NLL 正则）** · `learning_rate: 5.0e-6` · `max_length: 6144` · `num_train_epochs: 1.5`",
    ]
    audit_path = out_dir / "dpo_onpolicy_1500_audit.md"
    audit_path.write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("diagnose_300")
    p1.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p1.add_argument("--work-dir", default="dpo_cloud_work")
    p1.add_argument("--model", required=True)
    p1.add_argument("--lora-path", default=None)
    p1.add_argument("--max-model-len", type=int, default=4608)
    p1.add_argument("--max-tokens", type=int, default=640)
    p1.add_argument("--gpu-mem-util", type=float, default=0.90)
    p1.add_argument("--tp", type=int, default=1)
    p1.add_argument("--target-pairs", type=int, default=1200)

    p2 = sub.add_parser("sample_onpolicy")
    p2.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p2.add_argument("--work-dir", default="dpo_cloud_work")
    p2.add_argument("--model", required=True)
    p2.add_argument("--lora-path", default=None)
    p2.add_argument("--temperature", type=float, default=0.75)
    p2.add_argument("--top-p", type=float, default=0.90)
    p2.add_argument("--max-tokens", type=int, default=640)
    p2.add_argument("--max-model-len", type=int, default=4608)
    p2.add_argument("--gpu-mem-util", type=float, default=0.90)
    p2.add_argument("--tp", type=int, default=1)
    p2.add_argument("--chunk-size", type=int, default=256)
    p2.add_argument("--override-n", type=int, default=0)

    p3 = sub.add_parser("triage_and_pair")
    p3.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p3.add_argument("--work-dir", default="dpo_cloud_work")

    p4 = sub.add_parser("minimal_edit_rescue")
    p4.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p4.add_argument("--work-dir", default="dpo_cloud_work")
    p4.add_argument("--env", default=".env")
    p4.add_argument("--rescue-model", default="")
    p4.add_argument("--buffer-mult", type=float, default=1.35)
    p4.add_argument("--workers", type=int, default=30)

    p5 = sub.add_parser("verify_l2_pairs")
    p5.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p5.add_argument("--work-dir", default="dpo_cloud_work")
    p5.add_argument("--env", default=".env")
    p5.add_argument("--judge-model", default="")
    p5.add_argument("--verify-mult", type=float, default=1.35)
    p5.add_argument("--workers", type=int, default=30)

    p6 = sub.add_parser("finalize_1500")
    p6.add_argument("--inputs", default="dpo_mining_inputs.jsonl")
    p6.add_argument("--work-dir", default="dpo_cloud_work")
    p6.add_argument("--out-dir", default="datasets")
    p6.add_argument("--fixed-60-30-10", action="store_true")
    p6.add_argument("--target-pairs", type=int, default=1200)

    args = ap.parse_args()
    if args.cmd == "diagnose_300":
        cmd_diagnose_300(args)
    elif args.cmd == "sample_onpolicy":
        cmd_sample_onpolicy(args)
    elif args.cmd == "triage_and_pair":
        cmd_triage_and_pair(args)
    elif args.cmd == "minimal_edit_rescue":
        cmd_minimal_edit_rescue(args)
    elif args.cmd == "verify_l2_pairs":
        cmd_verify_l2_pairs(args)
    elif args.cmd == "finalize_1500":
        cmd_finalize_1500(args)


if __name__ == "__main__":
    main()
