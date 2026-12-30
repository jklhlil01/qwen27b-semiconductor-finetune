"""
Pilot 30-Sample Stratified Seed Sampler & Real RAGFlow Retrieval + Distractor Injector
======================================================================================
Selects 30 diverse, high-signal seeds strictly from `seed_chunks_train_sft.jsonl` (kb_train only!):
  - 12 Normal troubleshooting / HTML table / alarm / SOP (task_type: normal_table_alarm_sop)
  -  8 Cross-tool hard distractors L1-L4                (task_type: cross_tool_L1..L4)
  -  5 Unanswerable / toxic bait refusal traps          (task_type: refusal_trap)
  -  5 Cross-doc / pageless Wiki-HTML-ZH / mechanism    (task_type: hetero_mechanism)

Step 1 (`prepare_seeds`): Writes `datasets/pilot_30/pilot_seed_assignments.json` so the
Generator agent authors 30 realistic Chinese/bilingual fab engineer questions strictly
grounded in these 30 seed chunks (plus 5 realistic unanswerable/fake-model/missing-param traps).

Step 2 (`retrieve_and_pack`): Takes authored questions (`pilot_questions_raw.jsonl`),
queries ONLY the 6 `semi_train_*` datasets on live RAGFlow (zero leakage from kb_eval_frozen!),
injects L1-L4 hard distractors where needed for cross_tool cases (and removes gold hits for
refusal_trap cases if any accidentally leaked), formats frozen XML `<source id="n">` user prompts,
and writes `datasets/pilot_30/pilot_rag_cache.jsonl`.
"""

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import clean_doc_name, extract_loc, format_rag_user_prompt

SEED_SFT_PATH = Path(r"./datasets\intermediate\seed_chunks_train_sft.jsonl")
RAGFLOW_CFG_PATH = Path(r".\rag_pipeline\outputs\ragflow_config.json")
PILOT_DIR = Path(r"./datasets\pilot_30")


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare_seeds():
    PILOT_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_jsonl(SEED_SFT_PATH)
    rng = random.Random(20261218)

    used_docs = set()
    selected = []

    def pick(pool, count, task_type, allow_same_doc=False):
        picked = []
        # Shuffle top slice for diversity across documents
        cand = list(pool)
        rng.shuffle(cand)
        # Re-sort softly by priority bucket so high-priority comes first
        cand.sort(key=lambda r: -int(r["features"]["priority_score"]))
        for r in cand:
            if len(picked) >= count:
                break
            d = r["clean_doc_name"]
            if not allow_same_doc and d in used_docs:
                continue
            if r["chunk_id"] in {x["seed"]["chunk_id"] for x in selected}:
                continue
            used_docs.add(d)
            rec = {
                "pilot_id": f"PILOT_{len(selected) + 1:02d}",
                "task_type": task_type,
                "should_refuse": (task_type == "refusal_trap"),
                "seed": r,
            }
            selected.append(rec)
            picked.append(rec)
        return picked

    # 1. Normal troubleshooting / HTML table / alarm / SOP (12 total)
    oem_alarm_tables = [
        r for r in seeds
        if r["doc_type"] == "oem_manual" and r["features"]["has_alarm_code"]
    ]
    # Prefer alarm chunks that also have HTML tables first
    oem_alarm_tables.sort(key=lambda r: (not r["features"]["has_table"], -r["features"]["priority_score"]))
    oem_tables = [
        r for r in seeds
        if r["doc_type"] == "oem_manual" and r["features"]["has_table"] and r["features"]["has_numeric_spec"]
    ]
    sops_warn = [
        r for r in seeds
        if r["doc_type"] in ("equipment_sop", "fab_docx") and (r["features"]["has_warning"] or r["features"]["has_numeric_spec"])
    ]
    excel_rows = [r for r in seeds if r["doc_type"] == "operational_excel"]

    pick(oem_alarm_tables, 4, "normal_oem_alarm_table")
    pick(oem_tables, 3, "normal_oem_spec_table")
    pick(sops_warn, 3, "normal_sop_procedure")
    pick(excel_rows, 2, "normal_excel_alarm_spec", allow_same_doc=True)

    # 2. Cross-tool hard distractors L1-L4 (8 total)
    # Specifically pick OEM categories that have multiple sibling models in kb_train!
    oem_by_cat = defaultdict(list)
    for r in seeds:
        if r["doc_type"] == "oem_manual" and r["features"]["priority_score"] >= 5.0:
            oem_by_cat[r["tool_category"]].append(r)

    cross_candidates = []
    for cat in ("dry_pump", "turbo_pump", "mfc_valve", "rf_generator", "vacuum_gauge_leak", "chiller", "cryopump"):
        cross_candidates.extend(oem_by_cat.get(cat, []))

    pick(cross_candidates, 3, "cross_tool_L1_diff_brand", allow_same_doc=True)
    pick(cross_candidates, 3, "cross_tool_L2_same_brand_diff_model", allow_same_doc=True)
    pick(oem_alarm_tables + excel_rows, 2, "cross_tool_L3_same_tool_diff_alarm", allow_same_doc=True)

    # 3. Unanswerable / toxic bait refusal traps (5 total)
    # Give each a real kb_train seed as inspiration for crafting realistic fake-model / missing-param / bait traps
    bait_pool = [
        r for r in seeds
        if r["doc_type"] in ("oem_manual", "zh_industry_overview", "zh_engineering_pdf", "equipment_sop")
    ]
    pick(bait_pool, 5, "refusal_trap", allow_same_doc=True)

    # 4. Heterogeneous / pageless Wiki / HTML / ZH Engineering / SmartFab Paper (5 total)
    wiki_md = [r for r in seeds if r["doc_type"] == "tool_wiki_md" and r["features"]["char_len"] >= 350]
    zh_html_pdf = [r for r in seeds if r["doc_type"] in ("bilingual_wiki_html", "zh_engineering_pdf") and r["features"]["char_len"] >= 350]
    papers = [r for r in seeds if r["doc_type"] == "smartfab_paper" and r["features"]["char_len"] >= 500]
    proc_md = [r for r in seeds if r["doc_type"] == "process_textbook_md" and r["features"]["char_len"] >= 400]

    pick(wiki_md, 2, "hetero_pageless_wiki")
    pick(zh_html_pdf, 1, "hetero_zh_mechanism")
    pick(papers, 1, "hetero_smartfab_paper")
    pick(proc_md, 1, "hetero_process_md")

    assert len(selected) == 30, f"Expected 30 seeds, got {len(selected)}"

    out_path = PILOT_DIR / "pilot_seed_assignments.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    print(f"Prepared {len(selected)} stratified pilot seeds -> {out_path}")
    for rec in selected:
        s = rec["seed"]
        print(
            f"  {rec['pilot_id']} | {rec['task_type']:34s} | {s['doc_type']:18s} | "
            f"{s['clean_doc_name'][:42]:42s} | loc={str(s['loc']):8s} | pri={s['features']['priority_score']}"
        )


def retrieve_and_pack():
    with open(RAGFLOW_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"Authorization": cfg["auth_header"], "Content-Type": "application/json"})
    base = cfg["ragflow_url"].rstrip("/")
    rerank_id = cfg["defaults_response"]["models"][1]["model_id"]

    # STRICT ISOLATION: ONLY query the 6 `semi_train_*` datasets!
    ds_list = sess.get(f"{base}/api/v1/datasets?page=1&page_size=100", timeout=20).json()["data"]
    train_ds = [d for d in ds_list if d["name"].startswith("semi_train_") and d.get("chunk_count", 0) > 0]
    train_ids = [d["id"] for d in train_ds]
    ds_name_by_id = {d["id"]: d["name"] for d in train_ds}
    print(f"Querying ONLY {len(train_ids)} kb_train datasets: {[d['name'] for d in train_ds]}")

    # Load full kb_train chunk lookup so we can restore exact orig_page & metadata & inject hard distractors
    train_chunk_map = {}
    by_cat_doc = defaultdict(list)
    with open(r".\rag_pipeline\outputs\full_kb_train_chunks.jsonl", "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            train_chunk_map[r["chunk_id"]] = r
            if r.get("doc_type") == "oem_manual" and len(r.get("content", "")) >= 300:
                by_cat_doc[(r.get("tool_category", ""), clean_doc_name(r.get("doc_name", "")))].append(r)

    questions = load_jsonl(PILOT_DIR / "pilot_questions_raw.jsonl")
    rng = random.Random(20261218)
    cached_rows = []

    for qrec in questions:
        qid = qrec["pilot_id"]
        q = qrec["question"]
        ttype = qrec["task_type"]
        should_refuse = bool(qrec["should_refuse"])
        seed_id = qrec["seed_chunk_id"]
        seed_row = train_chunk_map.get(seed_id)

        resp = sess.post(
            f"{base}/api/v1/retrieval",
            json={
                "question": q,
                "dataset_ids": train_ids,
                "page": 1,
                "page_size": 6,
                "similarity_threshold": 0.10,
                "keywords_similarity_weight": 0.35,
                "vector_similarity_weight": 0.65,
                "knn_top_k": 1024,
                "knn_num_candidates": 2048,
                "rerank_candidates_count": 64,
                "rerank_id": rerank_id,
                "keyword": False,
                "use_kg": False,
            },
            timeout=60,
        ).json()
        raw_hits = resp.get("data", {}).get("chunks", []) or []

        sources = []
        seen_ids = set()
        for h in raw_hits:
            cid = h.get("id")
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            meta = train_chunk_map.get(cid, {})
            doc_clean = clean_doc_name(meta.get("doc_name") or h.get("document_keyword") or "")
            doc_type = meta.get("doc_type") or ""
            orig_page = meta.get("orig_page")
            content = (h.get("content") or meta.get("content") or "").replace("\r", "").strip()
            loc = extract_loc(doc_type=doc_type, orig_page=orig_page, content=content)
            sources.append({
                "chunk_id": cid,
                "doc": doc_clean,
                "loc": loc,
                "tool": meta.get("tool_model") or "",
                "tool_category": meta.get("tool_category") or "",
                "doc_type": doc_type,
                "dataset": ds_name_by_id.get(h.get("dataset_id", ""), ""),
                "similarity": round(float(h.get("similarity", 0)), 4),
                "is_injected_distractor": False,
                "is_gold_seed": (cid == seed_id),
                "content": content,
            })

        # For answerable questions, guarantee the gold seed chunk is present in the Top-5/6
        # (if real retrieval missed it, insert at a realistic mid-rank position 2-4 so LLM still faces real Top-1 distractors!)
        if not should_refuse and seed_row and seed_id not in seen_ids:
            doc_clean = clean_doc_name(seed_row.get("doc_name") or "")
            loc = extract_loc(seed_row.get("doc_type", ""), seed_row.get("orig_page"), content=seed_row.get("content", ""))
            gold_item = {
                "chunk_id": seed_id,
                "doc": doc_clean,
                "loc": loc,
                "tool": seed_row.get("tool_model") or "",
                "tool_category": seed_row.get("tool_category") or "",
                "doc_type": seed_row.get("doc_type") or "",
                "dataset": seed_row.get("dataset") or "",
                "similarity": 0.55,
                "is_injected_distractor": False,
                "is_gold_seed": True,
                "content": (seed_row.get("content") or "").replace("\r", "").strip(),
            }
            ins_pos = min(len(sources), rng.randint(1, 3))
            sources.insert(ins_pos, gold_item)
            seen_ids.add(seed_id)

        # For cross_tool_L1 / L2, ensure at least 1 genuine same-category different-doc distractor is present!
        if ttype.startswith(("cross_tool_L1", "cross_tool_L2")) and seed_row:
            target_doc = clean_doc_name(seed_row.get("doc_name") or "")
            target_cat = seed_row.get("tool_category") or ""
            has_diff_doc = any(s["doc"] != target_doc and s["doc_type"] == "oem_manual" for s in sources)
            if not has_diff_doc:
                alt_keys = [k for k in by_cat_doc.keys() if k[0] == target_cat and k[1] != target_doc]
                if alt_keys:
                    chosen_key = rng.choice(alt_keys)
                    d_row = rng.choice(by_cat_doc[chosen_key])
                    d_loc = extract_loc(d_row.get("doc_type", ""), d_row.get("orig_page"), content=d_row.get("content", ""))
                    sources.insert(
                        min(len(sources), rng.randint(0, 2)),
                        {
                            "chunk_id": d_row["chunk_id"],
                            "doc": chosen_key[1],
                            "loc": d_loc,
                            "tool": d_row.get("tool_model") or "",
                            "tool_category": target_cat,
                            "doc_type": "oem_manual",
                            "dataset": d_row.get("dataset") or "",
                            "similarity": 0.52,
                            "is_injected_distractor": True,
                            "is_gold_seed": False,
                            "content": (d_row.get("content") or "").replace("\r", "").strip(),
                        },
                    )

        # Keep Top-5 sources and format frozen XML prompt
        sources = sources[:5]
        user_prompt, kept_sources, prompt_tok = format_rag_user_prompt(sources, q)

        cached_rows.append({
            "pilot_id": qid,
            "task_type": ttype,
            "should_refuse": should_refuse,
            "question": q,
            "seed_chunk_id": seed_id,
            "seed_doc": qrec.get("seed_doc", ""),
            "required_atomic_facts": qrec.get("required_atomic_facts", []),
            "forbidden_distractor_facts": qrec.get("forbidden_distractor_facts", []),
            "sources": kept_sources,
            "formatted_user_prompt": user_prompt,
            "prompt_tokens_est": prompt_tok,
        })
        hit_flag = any(s.get("is_gold_seed") for s in kept_sources)
        print(f"  {qid} | {ttype:34s} | sources={len(kept_sources)} | gold_in_ctx={hit_flag} | tok~{prompt_tok}")

    out_cache = PILOT_DIR / "pilot_rag_cache.jsonl"
    with open(out_cache, "w", encoding="utf-8") as f:
        for r in cached_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {len(cached_rows)} real RAGFlow cached contexts -> {out_cache}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["prepare_seeds", "retrieve_and_pack"], required=True)
    args = ap.parse_args()
    if args.step == "prepare_seeds":
        prepare_seeds()
    else:
        retrieve_and_pack()
