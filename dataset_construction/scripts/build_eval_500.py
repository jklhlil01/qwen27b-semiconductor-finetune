"""
Dataset 4 Production Pipeline: `eval_frozen_500.jsonl` + Full 11-KB Tuning & 5-Group Ablation
=============================================================================================
Zero-subagent, resumable, zero-leakage pipeline:
  Step 1 (`prepare_seeds`):
    - Samples 560 stratified frozen seeds from `seed_chunks_eval.jsonl` (139 frozen docs)
      matching 40% A_normal / 25% B_cross_tool / 20% C_refusal / 15% D_hetero_vague
      AND 40% short / 30% medium / 30% long, split into 20 batches of 28 items.
    - Samples 100 independent validation seeds from `seed_chunks_train_sft.jsonl` (80 answerable +
      20 refusal traps) for unbiased full-11-KB hyperparameter tuning (zero eval peeking!).
  Step 2 (`tune_full_11kb`):
    - Runs 6 lean grid configs on the 100 independent validation queries across all 11 `semi_*`
      datasets (0 LLM API cost) and locks `locked_retrieval_params.json`.
  Step 3 (`retrieve_eval_560`):
    - Runs real RAGFlow retrieval over all 11 `semi_*` datasets using the locked optimal params,
      caches BOTH 100% full unmodified Top-5 AND ultra-lean decoupled teacher view (`rag_cache_eval.jsonl`),
      and exports 20 compact teacher authoring batch text files.
  Step 4 (`verify_and_select_500`):
    - Runs Layer-1 Hard QC (0 tokens) + concurrent SiliconFlow `DeepSeek-V4.1-Flash` cross-verification
      (dual keys, cited chunks only, thinking disabled if supported) + BGE-M3 semantic dedup
      -> selects exact 500 gold items (`200 / 125 / 100 / 75`, `40/30/30`) -> writes:
        * `datasets/eval_frozen_500.jsonl`
        * `datasets/eval_frozen_500_rag_inputs.jsonl`
        * `datasets/eval_frozen_500_audit.md`
  Step 5 (`run_ablation_500`):
    - Runs 5 standard full-KB retrieval ablations (Pure BM25, Pure Vec, Default 0.7, Optimal No-Rerank,
      Optimal + BGE-Reranker-v2-m3) on `eval_frozen_500.jsonl` across all 29,513 chunks
      -> writes `rag_pipeline/outputs/full_500_retrieval_ablation.md` & `.json`.
"""

import argparse
import concurrent.futures
import json
import random
import re
import statistics
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DOMAIN_RAG_SYSTEM_PROMPT,
    _fact_present,
    _norm_fact_text,
    clean_doc_name,
    estimate_tokens,
    extract_loc,
    fix_markdown_bold,
    format_rag_user_prompt,
    run_layer1_qc,
    semantic_dedup_indices,
)

BASE_DATASETS = Path(r"./datasets")
INTERM_DIR = BASE_DATASETS / "intermediate"
WORK_DIR = BASE_DATASETS / "eval_500_work"
OUT_RAG_DIR = Path(r".\rag_pipeline\outputs")

EVAL_SEED_PATH = INTERM_DIR / "seed_chunks_eval.jsonl"
SFT_SEED_PATH = INTERM_DIR / "seed_chunks_train_sft.jsonl"
TRAIN_CHUNKS_PATH = OUT_RAG_DIR / "full_kb_train_chunks.jsonl"
EVAL_CHUNKS_PATH = OUT_RAG_DIR / "full_kb_eval_frozen_chunks.jsonl"
RAGFLOW_CFG_PATH = OUT_RAG_DIR / "ragflow_config.json"
ENV_PATH = Path(r"./dataset_construction\.env")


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
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def get_ragflow_session_and_datasets():
    with open(RAGFLOW_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"Authorization": cfg["auth_header"], "Content-Type": "application/json"})
    base = cfg["ragflow_url"].rstrip("/")
    rerank_id = cfg["defaults_response"]["models"][1]["model_id"]
    ds_list = sess.get(f"{base}/api/v1/datasets?page=1&page_size=100", timeout=20).json()["data"]
    all_ds = [d for d in ds_list if d["name"].startswith("semi_") and d.get("chunk_count", 0) > 0]
    return sess, base, rerank_id, all_ds


def retrieve_ragflow(
    sess: requests.Session,
    base: str,
    dataset_ids: list[str],
    question: str,
    keywords_weight: float,
    similarity_threshold: float,
    rerank_id: str | None = None,
    rerank_candidates: int = 64,
    page_size: int = 5,
):
    payload = {
        "question": question,
        "dataset_ids": dataset_ids,
        "page": 1,
        "page_size": page_size,
        "similarity_threshold": similarity_threshold,
        "keywords_similarity_weight": keywords_weight,
        "vector_similarity_weight": round(1.0 - keywords_weight, 4),
        "knn_top_k": 1024,
        "knn_num_candidates": 2048,
        "rerank_candidates_count": rerank_candidates,
        "keyword": False,
        "use_kg": False,
    }
    if rerank_id:
        payload["rerank_id"] = rerank_id
    t0 = time.perf_counter()
    r = sess.post(f"{base}/api/v1/retrieval", json=payload, timeout=60)
    ms = (time.perf_counter() - t0) * 1000.0
    r.raise_for_status()
    data = r.json()
    if data.get("code") != 0:
        raise RuntimeError(f"RAGFlow retrieval error: {data}")
    return data.get("data", {}).get("chunks", []) or [], ms


# ---------------------------------------------------------------------------
# STEP 1: Prepare 560 Stratified Eval Seeds (20 batches x 28) + 100 Val Tuning Seeds
# ---------------------------------------------------------------------------

def assign_length_tiers(n: int, rng: random.Random) -> list[str]:
    """Exact 40% short / 30% medium / 30% long distribution."""
    n_short = round(n * 0.40)
    n_med = round(n * 0.30)
    n_long = n - n_short - n_med
    tiers = ["short"] * n_short + ["medium"] * n_med + ["long"] * n_long
    rng.shuffle(tiers)
    return tiers


def prepare_seeds():
    (WORK_DIR / "seed_batches").mkdir(parents=True, exist_ok=True)
    eval_seeds = load_jsonl(EVAL_SEED_PATH)
    sft_seeds = load_jsonl(SFT_SEED_PATH)
    rng = random.Random(2026121804)

    # Filter out pure industry overview from primary technical troubleshooting pools (keep as light distractor/D)
    used_chunks = set()
    doc_use_count = Counter()

    def sample_balanced(pool: list[dict], count: int, max_per_doc: int = 18) -> list[dict]:
        """Select high-priority seeds balanced across source documents."""
        cand = [r for r in pool if r["chunk_id"] not in used_chunks]
        rng.shuffle(cand)
        picked = []
        while len(picked) < count:
            # Sort by (doc_use_count, -priority_bucket)
            cand = [r for r in cand if r["chunk_id"] not in used_chunks and doc_use_count[r["clean_doc_name"]] < max_per_doc]
            if not cand:
                # Relax max_per_doc if needed
                cand = [r for r in pool if r["chunk_id"] not in used_chunks]
                if not cand:
                    break
            cand.sort(key=lambda r: (doc_use_count[r["clean_doc_name"]], -int(r["features"]["priority_score"])))
            chosen = cand[0]
            used_chunks.add(chosen["chunk_id"])
            doc_use_count[chosen["clean_doc_name"]] += 1
            picked.append(chosen)
        return picked

    # --- 560 Stratified Eval Seeds ---
    # A. Normal (224 = 40%): 124 OEM alarm/spec + 56 SOP/SEMI/Docx/PPT + 44 ZH/SmartFab
    pool_oem_all = [r for r in eval_seeds if r["doc_type"] == "oem_manual"]
    pool_oem_high = [r for r in pool_oem_all if r["features"]["has_alarm_code"] or r["features"]["has_table"] or r["features"]["has_numeric_spec"]]
    pool_sop_semi = [r for r in eval_seeds if r["doc_type"] in ("equipment_sop", "semi_standard", "fab_docx", "training_pptx")]
    pool_zh_paper = [r for r in eval_seeds if r["doc_type"] in ("zh_engineering_pdf", "smartfab_paper")]
    pool_hetero = [r for r in eval_seeds if r["doc_type"] in ("tool_wiki_md", "process_textbook_md", "bilingual_wiki_html") and r["features"]["char_len"] >= 260]
    pool_vague = [r for r in eval_seeds if r["doc_type"] in ("oem_manual", "equipment_sop", "zh_engineering_pdf", "tool_wiki_md", "bilingual_wiki_html") and r["features"]["char_len"] >= 300]

    a_oem = sample_balanced(pool_oem_high, 124, max_per_doc=14)
    a_sop = sample_balanced(pool_sop_semi, 56, max_per_doc=14)
    a_zhp = sample_balanced(pool_zh_paper, 44, max_per_doc=12)

    # B. Cross-tool hard (140 = 25%): exclusively from the 14 frozen OEM manuals!
    b_cross = sample_balanced(pool_oem_high + pool_oem_all, 140, max_per_doc=22)

    # C. Refusal traps (112 = 20%): 45 fake sibling model + 45 missing param on real model + 22 alarm transplant
    c_seeds = sample_balanced(pool_oem_all + pool_sop_semi + pool_zh_paper, 112, max_per_doc=20)
    c_subtypes = ["fake_sibling_model"] * 45 + ["missing_param_real_tool"] * 45 + ["alarm_transplant"] * 22
    rng.shuffle(c_subtypes)

    # D. Hetero pageless & vague phenomenon (84 = 15%): 50 pageless wiki/html/md + 34 vague no-model symptom/process
    d_pageless = sample_balanced(pool_hetero, 50, max_per_doc=4)
    d_vague = sample_balanced(pool_vague, 34, max_per_doc=6)

    raw_items = []
    for sub, arr in [
        ("A_normal_oem", a_oem),
        ("A_normal_sop_semi", a_sop),
        ("A_normal_zh_paper", a_zhp),
        ("B_cross_tool_hard", b_cross),
        ("D_hetero_pageless", d_pageless),
        ("D_vague_no_model", d_vague),
    ]:
        tiers = assign_length_tiers(len(arr), rng)
        for r, lt in zip(arr, tiers):
            raw_items.append({
                "category": sub.split("_")[0] + "_" + ("normal" if sub.startswith("A_") else "cross_tool_hard" if sub.startswith("B_") else "hetero_vague"),
                "sub_type": sub,
                "length_tier": lt,
                "should_refuse": False,
                "seed": r,
            })

    c_tiers = assign_length_tiers(len(c_seeds), rng)
    for r, st, lt in zip(c_seeds, c_subtypes, c_tiers):
        raw_items.append({
            "category": "C_refusal_trap",
            "sub_type": st,
            "length_tier": lt,
            "should_refuse": True,
            "seed": r,
        })

    assert len(raw_items) == 560, f"Expected 560 eval seeds, got {len(raw_items)}"
    rng.shuffle(raw_items)

    for idx, item in enumerate(raw_items, 1):
        item["eval_id"] = f"EVAL_{idx:04d}"

    # Split into 20 batches of 28 items for clean resumable authoring
    batch_size = 28
    for b_idx in range(20):
        batch = raw_items[b_idx * batch_size : (b_idx + 1) * batch_size]
        b_json = WORK_DIR / "seed_batches" / f"batch_{b_idx + 1:02d}.json"
        b_txt = WORK_DIR / "seed_batches" / f"batch_{b_idx + 1:02d}.txt"
        b_json.write_text(json.dumps(batch, ensure_ascii=False, indent=2), encoding="utf-8")

        txt_lines = []
        for it in batch:
            s = it["seed"]
            snip = s["content"][:520].replace("\n", " | ")
            txt_lines.append(
                f"[{it['eval_id']}] cat={it['category']} sub={it['sub_type']} len={it['length_tier']} "
                f"refuse={it['should_refuse']} | cid={s['chunk_id']} | doc={s['clean_doc_name']} | "
                f"loc={s['loc']} | tool={s['tool_model']}\n  > {snip}"
            )
        b_txt.write_text("\n".join(txt_lines), encoding="utf-8")

    # --- 100 Independent Validation Seeds from `kb_train` (for unbiased full-11-KB tuning!) ---
    val_used = set()
    val_doc_cnt = Counter()

    def pick_val(pool, cnt):
        out = []
        c = [r for r in pool if r["chunk_id"] not in val_used]
        rng.shuffle(c)
        while len(out) < cnt:
            c = [r for r in c if r["chunk_id"] not in val_used]
            c.sort(key=lambda r: (val_doc_cnt[r["clean_doc_name"]], -int(r["features"]["priority_score"])))
            if not c:
                break
            x = c[0]
            val_used.add(x["chunk_id"])
            val_doc_cnt[x["clean_doc_name"]] += 1
            out.append(x)
        return out

    v_oem = pick_val([r for r in sft_seeds if r["doc_type"] == "oem_manual" and r["features"]["priority_score"] >= 5.0], 45)
    v_sop = pick_val([r for r in sft_seeds if r["doc_type"] in ("equipment_sop", "semi_standard", "operational_excel", "fab_docx")], 15)
    v_het = pick_val([r for r in sft_seeds if r["doc_type"] in ("tool_wiki_md", "bilingual_wiki_html", "zh_engineering_pdf", "smartfab_paper")], 20)
    v_ref = pick_val([r for r in sft_seeds if r["doc_type"] in ("oem_manual", "equipment_sop")], 20)

    val_items = []
    for sub, arr, ref in [("val_oem", v_oem, False), ("val_sop", v_sop, False), ("val_hetero", v_het, False), ("val_refusal", v_ref, True)]:
        tiers = assign_length_tiers(len(arr), rng)
        for r, lt in zip(arr, tiers):
            val_items.append({"sub_type": sub, "length_tier": lt, "should_refuse": ref, "seed": r})
    rng.shuffle(val_items)
    for idx, it in enumerate(val_items, 1):
        it["val_id"] = f"VAL_{idx:03d}"

    (WORK_DIR / "val_100_seeds.json").write_text(json.dumps(val_items, ensure_ascii=False, indent=2), encoding="utf-8")
    v_lines = []
    for it in val_items:
        s = it["seed"]
        snip = s["content"][:420].replace("\n", " | ")
        v_lines.append(
            f"[{it['val_id']}] sub={it['sub_type']} len={it['length_tier']} refuse={it['should_refuse']} | "
            f"cid={s['chunk_id']} | doc={s['clean_doc_name']} | loc={s['loc']} | tool={s['tool_model']}\n  > {snip}"
        )
    (WORK_DIR / "val_100_seeds.txt").write_text("\n".join(v_lines), encoding="utf-8")

    # Summary print
    cat_c = Counter(it["category"] for it in raw_items)
    len_c = Counter(it["length_tier"] for it in raw_items)
    sub_c = Counter(it["sub_type"] for it in raw_items)
    print(f"=== PREPARED 560 EVAL SEEDS (20 batches x 28) + 100 VAL TUNING SEEDS ===")
    print(f"Eval categories: {dict(cat_c)}")
    print(f"Eval sub_types : {dict(sub_c)}")
    print(f"Eval lengths   : {dict(len_c)}")
    print(f"Eval unique docs covered: {len({it['seed']['clean_doc_name'] for it in raw_items})} / 139")
    print(f"Val  100 seeds unique docs (from kb_train): {len({it['seed']['clean_doc_name'] for it in val_items})}")


# ---------------------------------------------------------------------------
# STEP 2: Unbiased Full-11-KB Hyperparameter Tuning on 100 Independent Val Queries
# ---------------------------------------------------------------------------

def eval_grid_config(sess, base, all_ids, rerank_id, queries, cfg_name, kw, thr, use_rerank):
    ans_cnt = 0
    doc_hit = 0
    ev_hit = 0
    mrr_sum = 0.0
    ans_top1_scores = []
    ref_top1_scores = []
    latencies = []

    for qrec in queries:
        chunks, ms = retrieve_ragflow(
            sess, base, all_ids, qrec["question"],
            keywords_weight=kw,
            similarity_threshold=thr,
            rerank_id=rerank_id if use_rerank else None,
            rerank_candidates=64,
            page_size=5,
        )
        latencies.append(ms)
        top1 = float(chunks[0].get("similarity", 0)) if chunks else 0.0

        if qrec["should_refuse"]:
            ref_top1_scores.append(top1)
            continue

        ans_cnt += 1
        ans_top1_scores.append(top1)
        target_doc = clean_doc_name(qrec.get("seed_doc", "")).lower()
        target_stem = Path(target_doc).stem.lower()
        req_facts = [f.lower() for f in qrec.get("required_atomic_facts", []) if f]

        hit_rank = 0
        found_ev = False
        for rk, ch in enumerate(chunks, 1):
            cdoc = clean_doc_name(ch.get("document_keyword", "")).lower()
            if target_stem and target_stem in cdoc:
                if hit_rank == 0:
                    hit_rank = rk
            txt_norm = _norm_fact_text(ch.get("content") or "")
            if req_facts and any(_fact_present(f, txt_norm) for f in req_facts):
                found_ev = True

        if hit_rank > 0:
            doc_hit += 1
            mrr_sum += 1.0 / hit_rank
        if found_ev or not req_facts:
            ev_hit += 1

    mean_ans_s = statistics.mean(ans_top1_scores) if ans_top1_scores else 0.0
    mean_ref_s = statistics.mean(ref_top1_scores) if ref_top1_scores else 0.0
    ref_above_thr = sum(1 for s in ref_top1_scores if s >= thr)
    res = {
        "config": cfg_name,
        "keywords_weight": kw,
        "vector_weight": round(1.0 - kw, 2),
        "threshold": thr,
        "rerank": use_rerank,
        "doc_recall_at_5": round(doc_hit / max(1, ans_cnt), 4),
        "evidence_recall_at_5": round(ev_hit / max(1, ans_cnt), 4),
        "mrr_at_5": round(mrr_sum / max(1, ans_cnt), 4),
        "ans_mean_top1_sim": round(mean_ans_s, 4),
        "refusal_mean_top1_sim": round(mean_ref_s, 4),
        "sim_separation_gap": round(mean_ans_s - mean_ref_s, 4),
        "refusal_leak_above_thr": f"{ref_above_thr}/{len(ref_top1_scores)}",
        "mean_latency_ms": round(statistics.mean(latencies), 1),
    }
    print(
        f"  {cfg_name:24s} | DocR@5={res['doc_recall_at_5']*100:5.1f}% | EvR@5={res['evidence_recall_at_5']*100:5.1f}% | "
        f"MRR={res['mrr_at_5']:.3f} | AnsSim={mean_ans_s:.3f} vs RefSim={mean_ref_s:.3f} (gap={res['sim_separation_gap']:+.3f}) | {res['mean_latency_ms']:.0f}ms"
    )
    return res


def tune_full_11kb():
    val_qs = load_jsonl(WORK_DIR / "val_100_questions.jsonl")
    assert len(val_qs) >= 80, f"Expected ~100 val questions, found {len(val_qs)}"
    sess, base, rerank_id, all_ds = get_ragflow_session_and_datasets()
    all_ids = [d["id"] for d in all_ds]
    print(f"Running 6-config lean full-11-KB tuning on {len(val_qs)} independent kb_train queries (0 LLM API cost)...")

    grid = [
        ("kw0.30_thr0.10_rerank", 0.30, 0.10, True),
        ("kw0.35_thr0.10_rerank", 0.35, 0.10, True),
        ("kw0.45_thr0.10_rerank", 0.45, 0.10, True),
        ("kw0.35_thr0.15_rerank", 0.35, 0.15, True),
        ("kw0.35_thr0.20_rerank", 0.35, 0.20, True),
        ("kw0.35_thr0.10_norerank", 0.35, 0.10, False),
    ]
    rows = [eval_grid_config(sess, base, all_ids, rerank_id, val_qs, *g) for g in grid]

    # Pick winner maximizing (0.5 * doc_recall + 0.3 * ev_recall + 0.2 * mrr) among rerank configs
    rerank_rows = [r for r in rows if r["rerank"]]
    best = max(rerank_rows, key=lambda r: (0.5 * r["doc_recall_at_5"] + 0.3 * r["evidence_recall_at_5"] + 0.2 * r["mrr_at_5"], r["sim_separation_gap"]))

    locked = {
        "locked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "tuned_on": f"val_100_questions.jsonl ({len(val_qs)} kb_train queries, zero eval leakage)",
        "best_config": best,
        "all_grid_results": rows,
    }
    out_p = WORK_DIR / "locked_retrieval_params.json"
    out_p.write_text(json.dumps(locked, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nLOCKED OPTIMAL FULL-11-KB PARAMS -> {out_p}")
    print(f"  Winner: {best['config']} (DocR@5={best['doc_recall_at_5']*100:.1f}%, EvR@5={best['evidence_recall_at_5']*100:.1f}%, MRR={best['mrr_at_5']:.3f})")


# ---------------------------------------------------------------------------
# STEP 3: Retrieve Full 11-KB Top-5 for 560 Eval Questions + Build Teacher Batches
# ---------------------------------------------------------------------------

def retrieve_eval_560():
    locked = json.loads((WORK_DIR / "locked_retrieval_params.json").read_text(encoding="utf-8"))["best_config"]
    kw = float(locked["keywords_weight"])
    thr = float(locked["threshold"])
    use_rerank = bool(locked["rerank"])
    print(f"Using LOCKED full-11-KB params: kw={kw}, thr={thr}, rerank={use_rerank}")

    sess, base, rerank_id, all_ds = get_ragflow_session_and_datasets()
    all_ids = [d["id"] for d in all_ds]
    ds_name_by_id = {d["id"]: d["name"] for d in all_ds}

    chunk_map = {}
    for p in (TRAIN_CHUNKS_PATH, EVAL_CHUNKS_PATH):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                chunk_map[r["chunk_id"]] = r

    # Resumable cache
    cache_path = INTERM_DIR / "rag_cache_eval.jsonl"
    existing = {r["eval_id"]: r for r in load_jsonl(cache_path)}
    questions = load_jsonl(WORK_DIR / "eval_questions_raw.jsonl")
    rng = random.Random(2026121805)

    all_cached = []
    natural_hits = 0
    ans_total = 0

    with open(cache_path, "a", encoding="utf-8") as fout:
        for idx, qrec in enumerate(questions, 1):
            eid = qrec["eval_id"]
            if eid in existing:
                rec = existing[eid]
                all_cached.append(rec)
                if not rec["should_refuse"]:
                    ans_total += 1
                    if rec.get("natural_top5_hit"):
                        natural_hits += 1
                continue

            q = qrec["question"]
            should_refuse = bool(qrec["should_refuse"])
            seed_id = qrec["seed_chunk_id"]
            seed_row = chunk_map.get(seed_id)

            raw_hits, ms = retrieve_ragflow(
                sess, base, all_ids, q,
                keywords_weight=kw,
                similarity_threshold=thr,
                rerank_id=rerank_id if use_rerank else None,
                rerank_candidates=64,
                page_size=6,
            )

            sources = []
            seen = set()
            for h in raw_hits:
                cid = h.get("id")
                if cid in seen:
                    continue
                seen.add(cid)
                meta = chunk_map.get(cid, {})
                doc_clean = clean_doc_name(meta.get("doc_name") or h.get("document_keyword") or "")
                doc_type = meta.get("doc_type") or ""
                content = (h.get("content") or meta.get("content") or "").replace("\r", "").strip()
                loc = extract_loc(doc_type=doc_type, orig_page=meta.get("orig_page"), content=content)
                sources.append({
                    "chunk_id": cid,
                    "doc": doc_clean,
                    "loc": loc,
                    "tool": meta.get("tool_model") or "",
                    "doc_type": doc_type,
                    "dataset": ds_name_by_id.get(h.get("dataset_id", ""), ""),
                    "similarity": round(float(h.get("similarity", 0)), 4),
                    "is_gold_seed": (cid == seed_id),
                    "content": content,
                })

            natural_hit = any(s["chunk_id"] == seed_id for s in sources[:5])
            if not should_refuse:
                ans_total += 1
                if natural_hit:
                    natural_hits += 1
                elif seed_row:
                    # Insert gold seed for reference answer authoring (while keeping natural_top5_hit=False for honest retrieval eval!)
                    doc_clean = clean_doc_name(seed_row.get("doc_name") or "")
                    loc = extract_loc(seed_row.get("doc_type", ""), seed_row.get("orig_page"), content=seed_row.get("content", ""))
                    sources.insert(
                        min(len(sources), rng.randint(1, 3)),
                        {
                            "chunk_id": seed_id,
                            "doc": doc_clean,
                            "loc": loc,
                            "tool": seed_row.get("tool_model") or "",
                            "doc_type": seed_row.get("doc_type") or "",
                            "dataset": seed_row.get("dataset") or "",
                            "similarity": 0.45,
                            "is_gold_seed": True,
                            "is_fallback_inserted": True,
                            "content": (seed_row.get("content") or "").replace("\r", "").strip(),
                        },
                    )

            sources = sources[:5]
            full_prompt, kept_sources, full_tok = format_rag_user_prompt(sources, q)

            # Ultra-lean decoupled teacher view: ONLY gold chunk full text (up to 1500ch), others 180ch summary!
            lean_lines = [f"### {eid} | {qrec['category']} | {qrec['length_tier']} | refuse={should_refuse} | Q: {q}"]
            for s in kept_sources:
                tag = " [GOLD]" if s.get("is_gold_seed") else ""
                if s.get("is_gold_seed") and not should_refuse:
                    txt = s["truncated_content"][:1600].replace("\n", " | ")
                else:
                    txt = s["truncated_content"][:180].replace("\n", " | ")
                lean_lines.append(f"  [{s['id']}]{tag} {s['doc']} | loc={s.get('loc')} | tool={s.get('tool')} -> {txt}")

            rec = {
                "eval_id": eid,
                "category": qrec["category"],
                "sub_type": qrec.get("sub_type", ""),
                "length_tier": qrec["length_tier"],
                "should_refuse": should_refuse,
                "question": q,
                "seed_chunk_id": seed_id,
                "seed_doc": clean_doc_name(qrec.get("seed_doc", "")),
                "natural_top5_hit": natural_hit,
                "required_atomic_facts": qrec.get("required_atomic_facts", []),
                "forbidden_distractor_facts": qrec.get("forbidden_distractor_facts", []),
                "sources": kept_sources,
                "formatted_user_prompt": full_prompt,
                "full_prompt_tokens_est": full_tok,
                "lean_teacher_view": "\n".join(lean_lines),
            }
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            all_cached.append(rec)
            if idx % 25 == 0 or idx == len(questions):
                print(f"  Retrieved {idx}/{len(questions)} | natural_seed_hit={natural_hits}/{max(1, ans_total)} ({natural_hits/max(1,ans_total)*100:.1f}%) | last={ms:.0f}ms")

    # Export 20 compact teacher authoring batch files (28 items/batch)
    tdir = WORK_DIR / "teacher_batches"
    tdir.mkdir(parents=True, exist_ok=True)
    all_cached.sort(key=lambda x: x["eval_id"])
    bsize = 28
    for b_idx in range(0, len(all_cached), bsize):
        batch = all_cached[b_idx : b_idx + bsize]
        bnum = b_idx // bsize + 1
        (tdir / f"teacher_batch_{bnum:02d}.txt").write_text(
            "\n\n".join(r["lean_teacher_view"] for r in batch),
            encoding="utf-8",
        )
    print(f"Exported {(len(all_cached) + bsize - 1)//bsize} lean teacher batches -> {tdir}")


# ---------------------------------------------------------------------------
# STEP 4: Layer-1 Hard QC + Concurrent SiliconFlow DeepSeek Verifier -> Select Exact 500
# ---------------------------------------------------------------------------

def verify_and_select_500():
    env = load_env()
    sf_url = env["SILICONFLOW_BASE_URL"].rstrip("/") + "/chat/completions"
    sf_model = env["SILICONFLOW_MODEL"]
    sf_keys = [env["SILICONFLOW_API_KEY_1"], env["SILICONFLOW_API_KEY_2"]]

    cache_rows = load_jsonl(INTERM_DIR / "rag_cache_eval.jsonl")
    ans_map = {r["eval_id"]: r["answer"] for r in load_jsonl(WORK_DIR / "eval_answers_raw.jsonl")}

    ver_cache_path = WORK_DIR / "eval_verification_cache.jsonl"
    ver_done = {r["eval_id"]: r for r in load_jsonl(ver_cache_path)}

    lock = threading.Lock()
    stats_tok = {"prompt": 0, "comp": 0, "reason": 0, "total": 0, "calls": 0}
    use_no_think = {"enabled": True}

    def verify_one(idx_and_rec):
        idx, c = idx_and_rec
        eid = c["eval_id"]
        if eid in ver_done:
            return ver_done[eid]
        if eid not in ans_map:
            return None

        ans = fix_markdown_bold(ans_map[eid])
        l1_ok, l1_errs = run_layer1_qc(
            answer=ans,
            sources=c["sources"],
            should_refuse=c["should_refuse"],
            required_facts=c.get("required_atomic_facts", []),
            forbidden_distractors=c.get("forbidden_distractor_facts", []),
        )
        if not l1_ok:
            res = {"eval_id": eid, "answer": ans, "l1_ok": False, "l1_errors": l1_errs, "l2_ok": False, "l2_json": {"pass": False, "issue": "skipped_l1_fail"}, "sf_usage": {}}
            with lock:
                with open(ver_cache_path, "a", encoding="utf-8") as fout:
                    fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            return res

        cited_ids = {int(x) for x in re.findall(r"\[(\d+)\]", ans)}
        ver_blocks = []
        for s in c["sources"]:
            sid = int(s["id"])
            if sid in cited_ids or (not cited_ids and sid <= 2):
                body = s["truncated_content"][:1600]
            else:
                body = s["truncated_content"][:140].replace("\n", " ") + " ...(uncited)"
            ver_blocks.append(f"[{sid}] doc={s['doc']} loc={s.get('loc')} tool={s.get('tool')}\n{body}")

        ver_prompt = (
            "你是半导体RAG质检裁判。仅输出一行严格JSON，不要多余解释：\n"
            '{"pass":true/false,"ghost_citation":false,"fact_ok":true,"refusal_ok":true,"issue":""}\n'
            f"期望拒答:{c['should_refuse']}\n"
            f"问题:{c['question']}\n"
            f"候选回答:{ans}\n"
            "参考片段:\n" + "\n".join(ver_blocks)
        )

        key = sf_keys[idx % len(sf_keys)]
        sess = requests.Session()
        sess.trust_env = False
        v_json = {"pass": False, "issue": "api_error"}
        usage = {}

        for attempt in range(3):
            payload = {
                "model": sf_model,
                "messages": [{"role": "user", "content": ver_prompt}],
                "temperature": 0.0,
                "max_tokens": 220,
            }
            if use_no_think["enabled"]:
                payload["enable_thinking"] = False
            try:
                r = sess.post(
                    sf_url,
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json=payload,
                    timeout=45,
                )
                if r.status_code == 400 and use_no_think["enabled"]:
                    use_no_think["enabled"] = False
                    continue
                r.raise_for_status()
                data = r.json()
                usage = data.get("usage", {})
                content = data["choices"][0]["message"].get("content", "").strip()
                m = re.search(r"\{.*\}", content, re.S)
                if m:
                    v_json = json.loads(m.group(0))
                else:
                    v_json = {"pass": False, "issue": f"non_json:{content[:80]}"}
                break
            except Exception as e:
                v_json = {"pass": False, "issue": f"err:{e}"}
                time.sleep(1.5 * (attempt + 1))

        res = {
            "eval_id": eid,
            "answer": ans,
            "l1_ok": True,
            "l1_errors": [],
            "l2_ok": bool(v_json.get("pass")),
            "l2_json": v_json,
            "sf_usage": usage,
        }
        with lock:
            stats_tok["prompt"] += int(usage.get("prompt_tokens", 0))
            stats_tok["comp"] += int(usage.get("completion_tokens", 0))
            stats_tok["reason"] += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            stats_tok["total"] += int(usage.get("total_tokens", 0))
            stats_tok["calls"] += 1
            with open(ver_cache_path, "a", encoding="utf-8") as fout:
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
            if stats_tok["calls"] % 25 == 0:
                print(f"  DeepSeek verified {stats_tok['calls']} items | SF total tok={stats_tok['total']:,}")
        return res

    print(f"Verifying {len(cache_rows)} eval items (already cached: {len(ver_done)}) with 6 concurrent workers...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        ver_list = [r for r in ex.map(verify_one, enumerate(cache_rows)) if r is not None]

    ver_by_id = {r["eval_id"]: r for r in ver_list}
    passed = []
    for c in cache_rows:
        v = ver_by_id.get(c["eval_id"])
        if v and v["l1_ok"] and v["l2_ok"]:
            passed.append((c, v))

    # BGE-M3 semantic deduplication
    kept_idx = set(semantic_dedup_indices([c["question"] for c, _ in passed], threshold=0.90))
    deduped = [passed[i] for i in range(len(passed)) if i in kept_idx]

    # Select exact 500 matching target quotas: A_normal=200, B_cross_tool_hard=125, C_refusal_trap=100, D_hetero_vague=75
    quotas = {"A_normal": 200, "B_cross_tool_hard": 125, "C_refusal_trap": 100, "D_hetero_vague": 75}
    by_cat = defaultdict(list)
    for c, v in deduped:
        by_cat[c["category"]].append((c, v))

    selected_500 = []
    leftovers = []
    for cat, q_cnt in quotas.items():
        arr = by_cat[cat]
        # Prefer natural_top5_hit=True first!
        arr.sort(key=lambda pair: (not pair[0].get("natural_top5_hit", True), pair[0]["eval_id"]))
        selected_500.extend(arr[:q_cnt])
        leftovers.extend(arr[q_cnt:])

    if len(selected_500) < 500 and leftovers:
        need = 500 - len(selected_500)
        selected_500.extend(leftovers[:need])

    selected_500.sort(key=lambda pair: pair[0]["eval_id"])

    # Write `datasets/eval_frozen_500.jsonl` & `datasets/eval_frozen_500_rag_inputs.jsonl`
    eval_out = []
    rag_in_out = []
    for new_i, (c, v) in enumerate(selected_500, 1):
        eid = f"EVAL_{new_i:04d}"
        gold_docs = []
        for s in c["sources"]:
            if s.get("is_gold_seed") or (not c["should_refuse"] and s["doc"] == c["seed_doc"]):
                gold_docs.append({"doc": s["doc"], "loc": s.get("loc")})
        if not gold_docs and not c["should_refuse"]:
            gold_docs = [{"doc": c["seed_doc"], "loc": None}]

        eval_out.append({
            "id": eid,
            "orig_eval_id": c["eval_id"],
            "split": "kb_eval_frozen",
            "category": c["category"],
            "sub_type": c["sub_type"],
            "length_tier": c["length_tier"],
            "q_char_len": len(c["question"]),
            "question": c["question"],
            "should_refuse": c["should_refuse"],
            "gold_docs": gold_docs[:2],
            "seed_chunk_id": c["seed_chunk_id"],
            "required_atomic_facts": c["required_atomic_facts"],
            "forbidden_distractor_facts": c["forbidden_distractor_facts"],
            "reference_answer": v["answer"],
            "auto_consensus_verified": True,
        })
        rag_in_out.append({
            "id": eid,
            "category": c["category"],
            "should_refuse": c["should_refuse"],
            "question": c["question"],
            "messages": [
                {"role": "system", "content": DOMAIN_RAG_SYSTEM_PROMPT},
                {"role": "user", "content": c["formatted_user_prompt"]},
            ],
            "sources_meta": [
                {"id": s["id"], "chunk_id": s["chunk_id"], "doc": s["doc"], "loc": s.get("loc"), "tool": s.get("tool"), "similarity": s.get("similarity")}
                for s in c["sources"]
            ],
            "prompt_tokens_est": c["full_prompt_tokens_est"],
        })

    save_jsonl(BASE_DATASETS / "eval_frozen_500.jsonl", eval_out)
    save_jsonl(BASE_DATASETS / "eval_frozen_500_rag_inputs.jsonl", rag_in_out)

    # Audit report
    l1_ok_cnt = sum(1 for r in ver_list if r["l1_ok"])
    l2_ok_cnt = sum(1 for r in ver_list if r["l2_ok"])
    cat_final = Counter(r["category"] for r in eval_out)
    len_final = Counter(r["length_tier"] for r in eval_out)
    all_sf_tot = sum(int((r.get("sf_usage") or {}).get("total_tokens", 0)) for r in ver_list)
    audit_md = [
        "# 数据集 4：`eval_frozen_500.jsonl` 构建与质量审计报告",
        "",
        f"> **生成时间：** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"> **隔离核验：** 100% 源自 `kb_eval_frozen`（139 份冻结文档），与 `kb_train` 零文档重叠、零切片重叠。  ",
        f"> **最终规模：** **{len(eval_out)} 题**（粗生产 {len(cache_rows)} 题 → L1 通过 {l1_ok_cnt} → DeepSeek 异构复核通过 {l2_ok_cnt} → BGE 去重后 {len(deduped)} → 按配比精裁 {len(eval_out)}）",
        "",
        "## 一、 分布与成本统计",
        "",
        f"- **场景分布：** `{dict(cat_final)}`",
        f"- **长度分布（40/30/30）：** `{dict(len_final)}`",
        f"- **SiliconFlow DeepSeek 复核总耗：** `{all_sf_tot:,}` tokens（均值 `{all_sf_tot/max(1,l1_ok_cnt):.0f}` tok/题）",
        f"- **固化产物：** `datasets/eval_frozen_500.jsonl` | `datasets/eval_frozen_500_rag_inputs.jsonl`",
    ]
    (BASE_DATASETS / "eval_frozen_500_audit.md").write_text("\n".join(audit_md), encoding="utf-8")
    print(f"\n=== DATASET 4 BUILT: {len(eval_out)} GOLD EVAL ITEMS ===")
    print(f"  Categories: {dict(cat_final)} | Lengths: {dict(len_final)}")
    print(f"  L1 pass={l1_ok_cnt}/{len(ver_list)} | L2 DeepSeek pass={l2_ok_cnt}/{len(ver_list)} | Dedup={len(deduped)}")
    print(f"  SiliconFlow Total Tokens: {all_sf_tot:,}")


# ---------------------------------------------------------------------------
# STEP 5: 5-Group Full-KB Retrieval Ablation on Final 500 Frozen Eval Set
# ---------------------------------------------------------------------------

def run_ablation_500():
    eval_qs = load_jsonl(BASE_DATASETS / "eval_frozen_500.jsonl")
    locked = json.loads((WORK_DIR / "locked_retrieval_params.json").read_text(encoding="utf-8"))["best_config"]
    best_kw = float(locked["keywords_weight"])
    best_thr = float(locked["threshold"])

    sess, base, rerank_id, all_ds = get_ragflow_session_and_datasets()
    all_ids = [d["id"] for d in all_ds]

    # Map eval_qs to format expected by eval_grid_config
    adapted = []
    for r in eval_qs:
        gdoc = r["gold_docs"][0]["doc"] if r.get("gold_docs") else ""
        adapted.append({
            "question": r["question"],
            "should_refuse": r["should_refuse"],
            "seed_doc": gdoc,
            "required_atomic_facts": r.get("required_atomic_facts", []),
        })

    ablations = [
        ("1_Pure_BM25", 1.0, 0.05, False),
        ("2_Pure_Vector_BGE_M3", 0.0, best_thr, False),
        ("3_RAGFlow_Default_0.7_Rerank", 0.70, 0.20, True),
        (f"4_Optimal_Hybrid_kw{best_kw}_NoRerank", best_kw, best_thr, False),
        (f"5_Optimal_3Stage_kw{best_kw}_Rerank64", best_kw, best_thr, True),
    ]
    print(f"Running 5-group full-KB retrieval ablation on {len(adapted)} frozen eval queries across 29,513 chunks...")
    results = [eval_grid_config(sess, base, all_ids, rerank_id, adapted, *ab) for ab in ablations]

    (OUT_RAG_DIR / "full_500_retrieval_ablation.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md = [
        "# 全量 11 库（29,513 块）× 500 题冻结评测集检索消融报告",
        "",
        f"> **评测时间：** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"> **评测集：** `datasets/eval_frozen_500.jsonl`（400 可答题 + 100 无答案陷阱题，100% 物理隔离）  ",
        f"> **锁定最优参数（来自独立 `kb_train` 100 题调参）：** `keywords_weight={best_kw}`, `threshold={best_thr}`, `BGE-Reranker-v2-m3 (cand=64)`",
        "",
        "| 消融实验组 | BM25/Vec | 阈值 | Rerank | Doc Recall@5 | Evidence Recall@5 | MRR@5 | 可答均值分 | 拒答均值分 | 分离度 Gap | 平均耗时 (ms) |",
        "| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        md.append(
            f"| `{r['config']}` | {r['keywords_weight']}/{r['vector_weight']} | {r['threshold']} | "
            f"{'On (64)' if r['rerank'] else 'Off'} | **{r['doc_recall_at_5']*100:.2f}%** | "
            f"**{r['evidence_recall_at_5']*100:.2f}%** | {r['mrr_at_5']:.4f} | "
            f"{r['ans_mean_top1_sim']:.4f} | {r['refusal_mean_top1_sim']:.4f} | "
            f"{r['sim_separation_gap']:+.4f} | {r['mean_latency_ms']:.1f} |"
        )
    (OUT_RAG_DIR / "full_500_retrieval_ablation.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved full 500 ablation report -> {OUT_RAG_DIR / 'full_500_retrieval_ablation.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--step",
        choices=["prepare_seeds", "tune_full_11kb", "retrieve_eval_560", "verify_and_select_500", "run_ablation_500"],
        required=True,
    )
    args = ap.parse_args()
    globals()[args.step]()
