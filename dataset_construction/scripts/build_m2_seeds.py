"""
Build M2 High-Value Seed Chunk Pools (Zero-Human Deterministic Filtering & Stratified Split)
==========================================================================================
Reads:
  - .\rag_pipeline\outputs\full_kb_train_chunks.jsonl      (22,697 chunks)
  - .\rag_pipeline\outputs\full_kb_eval_frozen_chunks.jsonl (6,816 chunks)

Writes:
  - ./datasets\intermediate\seed_chunks_train_sft.jsonl    (kb_train 60% SFT seed pool)
  - ./datasets\intermediate\seed_chunks_train_dpo.jsonl    (kb_train 40% DPO seed pool)
  - ./datasets\intermediate\seed_chunks_eval.jsonl         (kb_eval_frozen seed pool)
  - ./datasets\intermediate\m2_seed_audit.json             (full audit statistics)

Key guarantees:
  1. Filters out <120ch fragments, TOC/index, ARTISAN ads, Declaration of Conformity,
     PPT placeholder junk, garbled Japanese OCR, and paper bibliography sections.
  2. Within `kb_train`, deterministically splits high-value chunks 60% -> `sft_seed` and
     40% -> `dpo_seed` at the (doc, 5-page-section / chunk-cluster) granularity so SFT and
     On-Policy DPO draw from disjoint passages of the same rich tool corpus.
  3. Verifies ZERO chunk_id overlap across all 3 pools and ZERO document overlap between
     `kb_train` pools and `eval_seed`.
"""

import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from common import clean_doc_name, classify_seed_chunk, extract_loc

TRAIN_CHUNKS_PATH = Path(r".\rag_pipeline\outputs\full_kb_train_chunks.jsonl")
EVAL_CHUNKS_PATH = Path(r".\rag_pipeline\outputs\full_kb_eval_frozen_chunks.jsonl")
INTERM_DIR = Path(r"./datasets\intermediate")


def deterministic_bucket(key: str) -> float:
    """Return a deterministic float in [0.0, 1.0) from SHA-256."""
    h = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(h[:8], 16) / float(0x100000000)


def process_jsonl(path: Path, split_name: str):
    kept = []
    reject_reasons = Counter()
    total = 0

    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            total += 1
            row = json.loads(line)
            ok, reason, features = classify_seed_chunk(row)
            if not ok:
                reject_reasons[reason] += 1
                continue

            doc_clean = clean_doc_name(row.get("doc_name") or "")
            doc_type = row.get("doc_type") or ""
            loc = extract_loc(
                doc_type=doc_type,
                orig_page=row.get("orig_page"),
                content=row.get("content") or "",
            )

            # Determine pool role
            if split_name == "kb_eval_frozen":
                pool_role = "eval_seed"
            else:
                # Cluster by (orig_rel_path, page_block_of_5 or chunk_group_of_3)
                # so adjacent chunks from the same table/section stay together in either SFT or DPO
                orig_p = row.get("orig_page")
                if doc_type == "operational_excel":
                    cluster_id = f"{row.get('orig_rel_path', doc_clean)}::row_{row['chunk_id']}"
                elif orig_p is not None:
                    cluster_id = f"{row.get('orig_rel_path', doc_clean)}::pblk_{int(orig_p) // 5}"
                else:
                    cluster_id = f"{row.get('orig_rel_path', doc_clean)}::cblk_{idx // 3}"
                pool_role = "sft_seed" if deterministic_bucket(cluster_id) < 0.60 else "dpo_seed"

            seed_rec = {
                "chunk_id": row["chunk_id"],
                "dataset": row.get("dataset"),
                "split": split_name,
                "pool_role": pool_role,
                "doc_id": row.get("doc_id"),
                "clean_doc_name": doc_clean,
                "orig_rel_path": row.get("orig_rel_path") or "",
                "loc": loc,
                "doc_type": doc_type,
                "tool_category": row.get("tool_category") or "",
                "tool_model": row.get("tool_model") or "",
                "features": features,
                "content": (row.get("content") or "").replace("\r", "").strip(),
            }
            kept.append(seed_rec)

    return total, kept, reject_reasons


def summarize_pool(records: list[dict]) -> dict:
    by_doc_type = Counter(r["doc_type"] for r in records)
    by_tool_cat = Counter(r["tool_category"] for r in records)
    unique_docs = len({r["orig_rel_path"] for r in records})
    has_table = sum(1 for r in records if r["features"]["has_table"])
    has_alarm = sum(1 for r in records if r["features"]["has_alarm_code"])
    has_spec = sum(1 for r in records if r["features"]["has_numeric_spec"])
    has_warn = sum(1 for r in records if r["features"]["has_warning"])
    has_loc = sum(1 for r in records if r["loc"] is not None)
    high_pri = sum(1 for r in records if r["features"]["priority_score"] >= 5.0)
    return {
        "count": len(records),
        "unique_source_docs": unique_docs,
        "with_loc": has_loc,
        "has_table": has_table,
        "has_alarm_code": has_alarm,
        "has_numeric_spec": has_spec,
        "has_warning": has_warn,
        "high_priority_ge5": high_pri,
        "by_doc_type": dict(by_doc_type),
        "by_tool_category": dict(by_tool_cat),
    }


def write_jsonl(path: Path, records: list[dict]):
    # Sort descending by priority_score so top high-signal seeds are immediately inspectable
    ordered = sorted(records, key=lambda r: (-r["features"]["priority_score"], r["clean_doc_name"], r["chunk_id"]))
    with open(path, "w", encoding="utf-8") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    INTERM_DIR.mkdir(parents=True, exist_ok=True)

    tr_total, tr_kept, tr_rej = process_jsonl(TRAIN_CHUNKS_PATH, "kb_train")
    ev_total, ev_kept, ev_rej = process_jsonl(EVAL_CHUNKS_PATH, "kb_eval_frozen")

    sft_seeds = [r for r in tr_kept if r["pool_role"] == "sft_seed"]
    dpo_seeds = [r for r in tr_kept if r["pool_role"] == "dpo_seed"]
    eval_seeds = ev_kept

    # Strict isolation checks
    sft_ids = {r["chunk_id"] for r in sft_seeds}
    dpo_ids = {r["chunk_id"] for r in dpo_seeds}
    ev_ids = {r["chunk_id"] for r in eval_seeds}
    tr_docs = {r["orig_rel_path"] for r in tr_kept}
    ev_docs = {r["orig_rel_path"] for r in eval_seeds}

    assert len(sft_ids & dpo_ids) == 0, "Chunk overlap between sft_seed and dpo_seed!"
    assert len((sft_ids | dpo_ids) & ev_ids) == 0, "Chunk overlap between train and eval!"
    assert len(tr_docs & ev_docs) == 0, f"Document leakage between train and eval: {tr_docs & ev_docs}"

    write_jsonl(INTERM_DIR / "seed_chunks_train_sft.jsonl", sft_seeds)
    write_jsonl(INTERM_DIR / "seed_chunks_train_dpo.jsonl", dpo_seeds)
    write_jsonl(INTERM_DIR / "seed_chunks_eval.jsonl", eval_seeds)

    audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_raw_chunks": tr_total,
        "train_kept_chunks": len(tr_kept),
        "train_rejected_by_reason": dict(tr_rej),
        "eval_raw_chunks": ev_total,
        "eval_kept_chunks": len(ev_kept),
        "eval_rejected_by_reason": dict(ev_rej),
        "isolation_verified": {
            "sft_vs_dpo_chunk_overlap": 0,
            "train_vs_eval_chunk_overlap": 0,
            "train_vs_eval_doc_overlap": 0,
        },
        "pools": {
            "sft_seed": summarize_pool(sft_seeds),
            "dpo_seed": summarize_pool(dpo_seeds),
            "eval_seed": summarize_pool(eval_seeds),
        },
    }

    with open(INTERM_DIR / "m2_seed_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("=== M2 SEED POOL BUILD COMPLETE (ZERO OVERLAP VERIFIED) ===")
    print(f"Train raw: {tr_total} -> kept: {len(tr_kept)} (rejected: {dict(tr_rej)})")
    print(f"Eval  raw: {ev_total} -> kept: {len(ev_kept)} (rejected: {dict(ev_rej)})")
    for name in ("sft_seed", "dpo_seed", "eval_seed"):
        p = audit["pools"][name]
        print(
            f"  [{name:9s}] count={p['count']:5d} | docs={p['unique_source_docs']:3d} | "
            f"loc={p['with_loc']:4d} | table={p['has_table']:4d} | alarm={p['has_alarm_code']:4d} | "
            f"spec={p['has_numeric_spec']:4d} | warn={p['has_warning']:4d} | high_pri={p['high_priority_ge5']:4d}"
        )


if __name__ == "__main__":
    main()
