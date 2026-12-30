"""
Top-up & Global BGE-M3 Dedup Finalizer for Dataset 2 (`sft_general_replay_700.jsonl`)
=====================================================================================
Downloads compact, high-signal shards directly from hf-mirror (no HF datasets-server 429),
fills the remaining 3 sub-buckets to exact 700/700 targets (490 ZH + 210 EN; 250/200/150/100),
runs GLOBAL BGE-M3 semantic dedup (cosine > 0.88) with automatic backfill, validates every row,
and emits the final JSONL + audit report + sample showcase.
"""

import json
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_dataset2_general_replay import (
    TARGETS,
    _RE_JSON_LIKE,
    _RE_MD_TABLE,
    _RE_READING_CUE,
    _RE_STRUCT_CUE,
    detect_lang,
    extract_pair,
    is_valid_pair,
)
from common import GENERAL_REPLAY_SYSTEM_PROMPT, estimate_tokens, semantic_dedup_indices

OUT_JSONL = Path(r"./datasets\sft_general_replay_700.jsonl")
OUT_AUDIT = Path(r"./datasets\intermediate\dataset2_general_replay_audit.json")
CACHE_DIR = Path(r"C:\Users\He\.gemini\antigravity\brain\107e7119-54d7-4df7-aca9-32a75267c646\scratch\hf_cache")

SHARDS = [
    ("coig_pc_core_sample.jsonl", "m-a-p/COIG-CQIA", "coig_pc/coig_pc_core_sample.jsonl"),
    ("zhihu_score9.0-10_clean_v10.jsonl", "m-a-p/COIG-CQIA", "zhihu/zhihu_score9.0-10_clean_v10.jsonl"),
    ("zhihu_score8.5-9.0_clean_v4.jsonl", "m-a-p/COIG-CQIA", "zhihu/zhihu_score8.5-9.0_clean_v4.jsonl"),
    ("finance_coig_pc.jsonl", "m-a-p/COIG-CQIA", "finance/finance_coig_pc.jsonl"),
    ("segmentfault_upvote5_clean.jsonl", "m-a-p/COIG-CQIA", "segmentfault/segmentfault_upvote5_clean.jsonl"),
    ("alpaca_gpt4_data_zh.json", "shibing624/alpaca-zh", "alpaca_gpt4_data_zh.json"),
    ("smol_constraints_train.parquet", "HuggingFaceTB/smoltalk", "data/smol-constraints/train-00000-of-00001.parquet"),
]


def download_shard(sess: requests.Session, local_name: str, repo: str, rel_path: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dst = CACHE_DIR / local_name
    if dst.exists() and dst.stat().st_size > 10_000:
        print(f"  [cached] {local_name} ({dst.stat().st_size/1024/1024:.2f} MB)")
        return dst
    url = f"https://hf-mirror.com/datasets/{repo}/resolve/main/{rel_path}"
    print(f"  [downloading] {url}")
    with sess.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(dst, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                if chunk:
                    f.write(chunk)
    print(f"  [done] {local_name} ({dst.stat().st_size/1024/1024:.2f} MB)")
    return dst


def iter_shard_rows(path: Path, tag: str):
    if path.suffix == ".jsonl":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except Exception:
                    continue
    elif path.suffix == ".json":
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            data = json.load(f)
        if isinstance(data, list):
            for rec in data:
                yield rec
    elif path.suffix == ".parquet":
        df = pd.read_parquet(path)
        for rec in df.to_dict(orient="records"):
            # Convert numpy arrays inside messages if any
            if "messages" in rec and hasattr(rec["messages"], "tolist"):
                rec["messages"] = rec["messages"].tolist()
            yield rec


def classify_needed_bucket(u: str, a: str, lang: str, tag: str) -> str | None:
    """Specialized high-precision classifier for the 3 top-up buckets."""
    has_md_tbl = bool(_RE_MD_TABLE.search(a) or _RE_MD_TABLE.search(u))
    has_json = bool(_RE_JSON_LIKE.search(a) or _RE_JSON_LIKE.search(u))
    has_kv_or_struct = bool(
        re.search(r"\{\{[a-z_]+:[^}]+\}\}", a)  # structured entity extraction tags
        or (a.count("\n1.") >= 1 and a.count("\n2.") >= 1 and a.count("\n3.") >= 1 and _RE_STRUCT_CUE.search(u))
        or (a.count("\n-") >= 4 and _RE_STRUCT_CUE.search(u))
        or (a.count("**") >= 6 and ("：" in a or ":" in a) and _RE_STRUCT_CUE.search(u))
    )

    if has_md_tbl or has_json or has_kv_or_struct:
        return "structured_table_markdown_json"

    if lang == "zh":
        if "coig_pc" in tag and (len(u) >= 160 or _RE_READING_CUE.search(u)):
            return "long_context_reading"
        if len(u) >= 240 and (_RE_READING_CUE.search(u) or len(u) >= 340):
            return "long_context_reading"

    return None


def main():
    rng = random.Random(20261218)
    sess = requests.Session()

    # 1. Load existing 504 high-quality items
    buckets = defaultdict(list)
    existing_keys = set()
    if OUT_JSONL.exists():
        with open(OUT_JSONL, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                m = r["meta"]
                u = r["messages"][1]["content"]
                a = r["messages"][2]["content"]
                key = u[:200].strip().lower()
                existing_keys.add(key)
                buckets[(m["general_category"], m["lang"])].append({
                    "source_dataset": m["source_dataset"],
                    "general_category": m["general_category"],
                    "lang": m["lang"],
                    "user": u,
                    "assistant": a,
                    "prompt_tokens_est": m["prompt_tokens_est"],
                    "answer_tokens_est": m["answer_tokens_est"],
                    "total_tokens_est": m["total_tokens_est"],
                    "is_existing": True,
                    "struct_score": 2 if (_RE_MD_TABLE.search(a) or _RE_JSON_LIKE.search(a)) else 1,
                })

    print("Existing bucket counts:")
    for k, tgt in TARGETS.items():
        print(f"  {k[0]:32s} [{k[1]}]: {len(buckets[k]):3d} / {tgt}")

    # 2. Download compact shards from hf-mirror and harvest top-up candidates
    extra_cands = defaultdict(list)
    for local_name, repo, rel_path in SHARDS:
        p = download_shard(sess, local_name, repo, rel_path)
        tag = f"{repo}/{rel_path.split('/')[0]}"
        added = 0
        for row in iter_shard_rows(p, tag):
            parsed = extract_pair(row, tag)
            if not parsed:
                continue
            u, a, extra = parsed
            key = u[:200].strip().lower()
            if key in existing_keys:
                continue
            lang = detect_lang(u + "\n" + a)
            ok, _ = is_valid_pair(u, a, lang, extra)
            if not ok:
                continue
            cat = classify_needed_bucket(u, a, lang, tag)
            if not cat:
                continue
            if len(buckets[(cat, lang)]) >= TARGETS[(cat, lang)]:
                continue
            existing_keys.add(key)
            has_strong_struct = bool(_RE_MD_TABLE.search(a) or _RE_JSON_LIKE.search(a))
            extra_cands[(cat, lang)].append({
                "source_dataset": tag,
                "general_category": cat,
                "lang": lang,
                "user": u,
                "assistant": a,
                "prompt_tokens_est": estimate_tokens(u),
                "answer_tokens_est": estimate_tokens(a),
                "total_tokens_est": estimate_tokens(u) + estimate_tokens(a),
                "is_existing": False,
                "struct_score": 3 if has_strong_struct else 1,
            })
            added += 1
        print(f"  Harvested from {local_name:36s}: +{added} valid top-up candidates")

    # 3. Merge existing + sorted top-up candidates (prioritize genuine MD tables / JSON first!)
    for (cat, lang), tgt in TARGETS.items():
        need = tgt - len(buckets[(cat, lang)])
        if need <= 0:
            buckets[(cat, lang)] = buckets[(cat, lang)][:tgt]
            continue
        pool = extra_cands[(cat, lang)]
        rng.shuffle(pool)
        if cat == "structured_table_markdown_json":
            pool.sort(key=lambda x: (-x["struct_score"], abs(x["total_tokens_est"] - 650)))
        else:
            pool.sort(key=lambda x: -min(x["prompt_tokens_est"], 900))
        # Take generous pool for global BGE dedup backfill
        buckets[(cat, lang)].extend(pool[: max(need * 3, need + 80)])

    # 4. Global BGE-M3 semantic deduplication (cosine > 0.88) with exact per-bucket target filling
    ordered_pool = []
    for k in TARGETS:
        # Put existing items first, then top-ranked backfill candidates
        ordered_pool.extend(buckets[k])

    print(f"\nRunning GLOBAL BGE-M3 semantic dedup over {len(ordered_pool)} candidates...")
    kept_indices = set(semantic_dedup_indices([x["user"][:600] for x in ordered_pool], threshold=0.88))
    dedup_removed = len(ordered_pool) - len(kept_indices)
    print(f"Global BGE-M3 dedup removed {dedup_removed} near-duplicates.")

    final_by_bucket = defaultdict(list)
    for idx, item in enumerate(ordered_pool):
        if idx not in kept_indices:
            continue
        k = (item["general_category"], item["lang"])
        if len(final_by_bucket[k]) < TARGETS[k]:
            final_by_bucket[k].append(item)

    final_items = []
    print("\n=== FINAL BUCKET COUNTS ===")
    for k, tgt in TARGETS.items():
        got = len(final_by_bucket[k])
        print(f"  {k[0]:32s} [{k[1]}]: {got:3d} / {tgt}")
        final_items.extend(final_by_bucket[k])

    rng.shuffle(final_items)

    # 5. Strict schema validation & save
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for idx, item in enumerate(final_items, 1):
            rec = {
                "id": f"sft_gen_{idx:04d}",
                "messages": [
                    {"role": "system", "content": GENERAL_REPLAY_SYSTEM_PROMPT},
                    {"role": "user", "content": item["user"]},
                    {"role": "assistant", "content": item["assistant"]},
                ],
                "meta": {
                    "source_dataset": item["source_dataset"],
                    "general_category": item["general_category"],
                    "lang": item["lang"],
                    "prompt_tokens_est": item["prompt_tokens_est"],
                    "answer_tokens_est": item["answer_tokens_est"],
                    "total_tokens_est": item["total_tokens_est"],
                },
            }
            assert len(rec["messages"]) == 3
            assert rec["messages"][0]["content"] == GENERAL_REPLAY_SYSTEM_PROMPT
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    by_cat = Counter(x["general_category"] for x in final_items)
    by_lang = Counter(x["lang"] for x in final_items)
    by_src = Counter(x["source_dataset"] for x in final_items)
    tot_toks = sorted(x["total_tokens_est"] for x in final_items)
    md_tbl_cnt = sum(1 for x in final_items if _RE_MD_TABLE.search(x["assistant"]) or _RE_MD_TABLE.search(x["user"]))
    json_cnt = sum(1 for x in final_items if _RE_JSON_LIKE.search(x["assistant"]))

    audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_path": str(OUT_JSONL),
        "final_count": len(final_items),
        "global_bge_dedup_removed": dedup_removed,
        "by_category": dict(by_cat),
        "by_lang": dict(by_lang),
        "by_source_dataset": dict(by_src),
        "structured_signals": {"with_markdown_table": md_tbl_cnt, "with_json_object": json_cnt},
        "token_stats": {
            "min": tot_toks[0] if tot_toks else 0,
            "p50": tot_toks[len(tot_toks) // 2] if tot_toks else 0,
            "p90": tot_toks[int(len(tot_toks) * 0.9)] if tot_toks else 0,
            "max": tot_toks[-1] if tot_toks else 0,
        },
    }
    with open(OUT_AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n=== DATASET 2 FINALIZED: {len(final_items)} / 700 -> {OUT_JSONL} ===")
    print("Audit:", json.dumps(audit, ensure_ascii=False, indent=2))

    # Print 4 diverse samples (1 per category)
    print("\n=== SPOT-CHECK SAMPLES ===")
    seen_c = set()
    for x in final_items:
        c = x["general_category"]
        if c not in seen_c:
            seen_c.add(c)
            print(f"[{c} | {x['lang']} | {x['source_dataset']} | {x['total_tokens_est']} tok]")
            print(f"  U: {x['user'][:140].replace(chr(10), ' ')}")
            print(f"  A: {x['assistant'][:160].replace(chr(10), ' ')}")


if __name__ == "__main__":
    main()
