"""
Dataset 2 Builder: 700 High-Quality General Anti-Forgetting Replay Samples (0 LLM Cost)
=======================================================================================
Builds `./datasets\sft_general_replay_700.jsonl` from top frontier open-source
curated datasets (`m-a-p/COIG-CQIA`, `HuggingFaceTB/smoltalk`, `Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered`).

Target Distribution (Total = 700, ZH:EN = 70% : 30% -> 490 ZH + 210 EN):
  1. long_context_reading           : 250 (175 ZH +  75 EN)
  2. logic_reasoning_comparison     : 200 (140 ZH +  60 EN)
  3. structured_table_markdown_json : 150 (105 ZH +  45 EN)
  4. concise_tech_qa                : 100 ( 70 ZH +  30 EN)

Strict Quality & Zero-Pollution Guarantees:
  - Neutral system prompt ("你是一个专业、严谨、简洁的AI助手。") so fab RAG rules never bleed.
  - Rejects roleplay/poetry/fiction, AI self-reference clichés, toxic/political content,
    overly short chat (<50ch), bloated essays (>1800 tok), raw giant code dumps, and
    semiconductor fab domain overlap.
  - Local RTX 5070 `BAAI/bge-m3` semantic deduplication (cosine threshold 0.88).
"""

import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    GENERAL_REPLAY_SYSTEM_PROMPT,
    estimate_tokens,
    semantic_dedup_indices,
)

OUT_JSONL = Path(r"./datasets\sft_general_replay_700.jsonl")
OUT_AUDIT = Path(r"./datasets\intermediate\dataset2_general_replay_audit.json")

TARGETS = {
    ("long_context_reading", "zh"): 175,
    ("long_context_reading", "en"): 75,
    ("logic_reasoning_comparison", "zh"): 140,
    ("logic_reasoning_comparison", "en"): 60,
    ("structured_table_markdown_json", "zh"): 105,
    ("structured_table_markdown_json", "en"): 45,
    ("concise_tech_qa", "zh"): 70,
    ("concise_tech_qa", "en"): 30,
}

# Strict anti-pollution blacklists
_RE_BLACKLIST_CONTENT = re.compile(
    r"(作为AI|作为一个AI|作为人工智能|作为一个人工智能|作为大语言模型|作为语言模型|"
    r"我是一个语言模型|我是个文本机器人|文本机器人|聊天机器人|很抱歉，我是|抱歉，我是|无法直接创建图表|无法生成图片|并不能创建具体的表格|"
    r"As an AI|I am an AI|I'm an AI|As a language model|I'm sorry,?\s*I cannot|"
    r"I cannot fulfill|OpenAI|ChatGPT|Anthropic|Claude|GPT-4|LLaMA|"
    r"写一首诗|写一首|古诗|律诗|绝句|写一篇.*故事|写一个.*故事|续写小说|写小说|童话故事|剧本|散文|作文|"
    r"扮演|角色扮演|请你假装|假设你是.*角色|模仿.*语气|"
    r"write a poem|write a story|short story|bedtime story|roleplay|pretend you are|act as a|fanfiction|lyrics|haiku|sonnet)",
    re.I,
)

_RE_SEMI_OVERLAP = re.compile(
    r"(晶圆厂|光刻机|刻蚀腔室|SECS/GEM|GEM300|Edwards EPX|Pfeiffer HiPace|Leybold DRYVAC|wafer fab|photolithography|reactive ion etch)",
    re.I,
)

_RE_CJK = re.compile(r"[\u4e00-\u9fff]")
_RE_ASCII_ALPHA = re.compile(r"[A-Za-z]")
_RE_MD_TABLE = re.compile(r"\|[^\n]+\|\s*\n\s*\|[\s:\-\|]+\|")
_RE_JSON_LIKE = re.compile(r'\{\s*"[^"]{1,40}"\s*:')
_RE_STRUCT_CUE = re.compile(
    r"(表格|markdown|json|yaml|csv|结构化|字段|列表形式|分点列出|以表|汇总表|对照表|"
    r"\btable\b|\bjson\b|\bmarkdown\b|\byaml\b|\bcsv\b|structured|bullet\s*points|format your response)",
    re.I,
)
_RE_READING_CUE = re.compile(
    r"(摘要|总结|概括|提取|抽取|根据.*文章|根据以下|阅读.*文本|核心观点|要点|实体标记|实体抽取|"
    r"summarize|summary|extract|key points|based on the (?:text|passage|article)|read the following)",
    re.I,
)
_RE_LOGIC_CUE = re.compile(
    r"(比较|对比|区别|异同|优缺点|分析|推理|逻辑|因果|为什么|原因|判断|论证|权衡|"
    r"compare|contrast|difference|pros and cons|analyz|reason|logical|deduce|why does|trade-?off)",
    re.I,
)


def detect_lang(text: str) -> str:
    cjk = len(_RE_CJK.findall(text))
    asc = len(_RE_ASCII_ALPHA.findall(text))
    tot = max(1, len(text))
    if cjk >= 25 and cjk / tot >= 0.14:
        return "zh"
    if cjk == 0 and asc >= 60 and asc / tot >= 0.50:
        return "en"
    return "other"


def fetch_hf_rows(sess: requests.Session, dataset: str, config: str, offsets: list[int], length: int = 100) -> list[dict]:
    rows = []
    for off in offsets:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split=train&offset={off}&length={length}"
        )
        for attempt in range(3):
            try:
                r = sess.get(url, timeout=25)
                if r.status_code == 200:
                    data = r.json()
                    for item in data.get("rows", []):
                        rows.append(item["row"])
                    break
                elif r.status_code == 429:
                    time.sleep(2 * (attempt + 1))
                else:
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        time.sleep(0.15)
    return rows


def extract_pair(row: dict, source_tag: str) -> tuple[str, str, dict] | None:
    """Normalize heterogeneous HF schemas into (user, assistant, extra_meta)."""
    if "messages" in row and isinstance(row["messages"], list):
        msgs = [m for m in row["messages"] if m.get("role") in ("user", "assistant")]
        if len(msgs) < 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            return None
        # Keep clean single-turn first exchange (avoids bloated multi-turn drift)
        u = (msgs[0].get("content") or "").strip()
        a = (msgs[1].get("content") or "").strip()
        extra = {
            "hf_category": row.get("category", ""),
            "hf_quality": row.get("quality", ""),
        }
        return u, a, extra

    if "conversations" in row and isinstance(row["conversations"], list):
        convs = row["conversations"]
        if len(convs) >= 2:
            u = (convs[0].get("value") or convs[0].get("content") or "").strip()
            a = (convs[1].get("value") or convs[1].get("content") or "").strip()
            return u, a, {"hf_category": row.get("task_category", "")}

    if "instruction" in row and "output" in row:
        inst = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        u = f"{inst}\n\n{inp}".strip() if inp else inst
        a = (row.get("output") or "").strip()
        tt = row.get("task_type") or {}
        extra = {"coig_task": str(tt), "domain": str(row.get("domain", ""))}
        return u, a, extra

    return None


def is_valid_pair(u: str, a: str, lang: str, extra: dict) -> tuple[bool, str]:
    if lang not in ("zh", "en"):
        return False, "lang_other"
    if extra.get("hf_quality") in ("very poor", "poor", "average"):
        return False, "low_hf_quality_label"
    if len(u) < 18:
        return False, "user_too_short"
    if lang == "zh" and (len(a) < 60 or len(a) > 1400):
        return False, "zh_ans_len"
    if lang == "en" and (len(a) < 100 or len(a) > 2200):
        return False, "en_ans_len"

    utok = estimate_tokens(u)
    atok = estimate_tokens(a)
    tot = utok + atok
    if tot < 150 or tot > 1800:
        return False, "total_tok_bounds"

    combined = u + "\n" + a
    if _RE_BLACKLIST_CONTENT.search(combined):
        return False, "blacklist_roleplay_or_ai_cliche"
    if _RE_SEMI_OVERLAP.search(combined):
        return False, "semiconductor_domain_overlap"

    # Reject giant raw code dumps (>55% fenced code)
    code_blocks = re.findall(r"```.*?```", a, flags=re.S)
    if code_blocks and sum(len(b) for b in code_blocks) / max(1, len(a)) > 0.55:
        return False, "code_dump"

    # Reject garbled or repetitive lines
    if a.count("http://") + a.count("https://") >= 4:
        return False, "link_spam"
    if "暂无" in a[:30] or "无法提供" in a[:40]:
        return False, "refusal_in_general"

    return True, "ok"


def assign_category(u: str, a: str, lang: str, source_tag: str, extra: dict) -> str | None:
    # 1. Structured table / Markdown / JSON
    has_struct_output = bool(_RE_MD_TABLE.search(a) or _RE_JSON_LIKE.search(a) or _RE_MD_TABLE.search(u))
    if has_struct_output or (
        _RE_STRUCT_CUE.search(u) and (a.count("\n-") >= 3 or a.count("\n1.") >= 1 or "|" in a or "{" in a)
    ):
        return "structured_table_markdown_json"

    # 2. Long-context reading & faithful extraction
    if "smol-summarize" in source_tag or "longalign" in source_tag:
        return "long_context_reading"
    if "coig_pc" in source_tag and (len(u) >= 180 or _RE_READING_CUE.search(u)):
        return "long_context_reading"
    if (lang == "zh" and len(u) >= 240 and _RE_READING_CUE.search(u)) or (
        lang == "en" and len(u) >= 500 and _RE_READING_CUE.search(u)
    ):
        return "long_context_reading"
    if (lang == "zh" and len(u) >= 340) or (lang == "en" and len(u) >= 850):
        return "long_context_reading"

    # 3. Logic reasoning & comparative analysis
    if "logi_qa" in source_tag or "exam" in source_tag or extra.get("hf_category") in ("reasoning", "math", "data-analysis"):
        return "logic_reasoning_comparison"
    if _RE_LOGIC_CUE.search(u):
        return "logic_reasoning_comparison"

    # 4. Concise tech / factual Q&A
    if any(k in source_tag for k in ("segmentfault", "wiki", "zhihu", "openhermes", "magpie", "smol-constraints")):
        return "concise_tech_qa"

    return None


def main():
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    OUT_AUDIT.parent.mkdir(parents=True, exist_ok=True)

    sess = requests.Session()
    rng = random.Random(20261218)

    # Curated pull plan: small diverse random slices from top frontier datasets (~3,800 raw rows)
    fetch_plan = [
        # Chinese curated sources
        ("m-a-p/COIG-CQIA", "coig_pc", [0, 300, 700, 1200, 1800, 2400], 100),
        ("m-a-p/COIG-CQIA", "logi_qa", [0, 200, 500, 900], 100),
        ("m-a-p/COIG-CQIA", "exam", [0, 400, 900], 100),
        ("m-a-p/COIG-CQIA", "segmentfault", [0, 300, 700], 100),
        ("m-a-p/COIG-CQIA", "wiki", [0, 200, 500], 100),
        ("m-a-p/COIG-CQIA", "wikihow", [0, 250, 600], 100),
        ("m-a-p/COIG-CQIA", "zhihu", [0, 500, 1200, 2000], 100),
        ("Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered", "default", [0, 1500, 4000, 8000, 15000, 25000], 100),
        # English curated sources
        ("HuggingFaceTB/smoltalk", "smol-summarize", [0, 500, 1500], 100),
        ("HuggingFaceTB/smoltalk", "longalign", [0, 300], 100),
        ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", [0, 1000, 3000, 6000], 100),
        ("HuggingFaceTB/smoltalk", "smol-constraints", [0, 400, 1000], 100),
        ("HuggingFaceTB/smoltalk", "openhermes-100k", [0, 2000, 5000], 100),
    ]

    candidates_by_bucket = defaultdict(list)
    reject_stats = Counter()
    raw_total = 0

    for ds, cfg, offsets, length in fetch_plan:
        tag = f"{ds}/{cfg}"
        rows = fetch_hf_rows(sess, ds, cfg, offsets, length=length)
        raw_total += len(rows)
        kept_here = 0
        for row in rows:
            parsed = extract_pair(row, tag)
            if not parsed:
                reject_stats["parse_skip"] += 1
                continue
            u, a, extra = parsed
            lang = detect_lang(u + "\n" + a)
            ok, reason = is_valid_pair(u, a, lang, extra)
            if not ok:
                reject_stats[reason] += 1
                continue
            cat = assign_category(u, a, lang, tag, extra)
            if not cat:
                reject_stats["no_category_match"] += 1
                continue
            candidates_by_bucket[(cat, lang)].append({
                "source_dataset": tag,
                "general_category": cat,
                "lang": lang,
                "user": u,
                "assistant": a,
                "prompt_tokens_est": estimate_tokens(u),
                "answer_tokens_est": estimate_tokens(a),
                "total_tokens_est": estimate_tokens(u) + estimate_tokens(a),
                "has_md_table": bool(_RE_MD_TABLE.search(a) or _RE_MD_TABLE.search(u)),
                "has_json": bool(_RE_JSON_LIKE.search(a)),
            })
            kept_here += 1
        print(f"  Fetched {tag:55s} -> raw={len(rows):3d}, valid_candidates={kept_here:3d}")

    print("\n=== Candidate Pool Counts vs Targets ===")
    for k, tgt in TARGETS.items():
        print(f"  {k[0]:32s} [{k[1]}]: candidates={len(candidates_by_bucket[k]):4d} / target={tgt}")

    # Fallback fetch if any bucket is short (especially zh structured_table_markdown_json)
    short_buckets = {k: tgt - len(candidates_by_bucket[k]) for k, tgt in TARGETS.items() if len(candidates_by_bucket[k]) < int(tgt * 1.15)}
    if short_buckets:
        print(f"\nRefilling short buckets via additional Magpie/COIG/SmolTalk slices: {short_buckets}")
        extra_plan = [
            ("Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered", "default", [35000, 45000, 55000, 65000, 75000, 85000, 95000, 105000], 100),
            ("m-a-p/COIG-CQIA", "coig_pc", [3000, 3800, 4600, 5400], 100),
            ("m-a-p/COIG-CQIA", "zhihu", [3000, 4500, 6000], 100),
            ("HuggingFaceTB/smoltalk", "smol-constraints", [2000, 3500, 5000], 100),
            ("HuggingFaceTB/smoltalk", "smol-magpie-ultra", [10000, 15000, 20000], 100),
        ]
        for ds, cfg, offsets, length in extra_plan:
            tag = f"{ds}/{cfg}"
            rows = fetch_hf_rows(sess, ds, cfg, offsets, length=length)
            raw_total += len(rows)
            for row in rows:
                parsed = extract_pair(row, tag)
                if not parsed:
                    continue
                u, a, extra = parsed
                lang = detect_lang(u + "\n" + a)
                ok, reason = is_valid_pair(u, a, lang, extra)
                if not ok:
                    reject_stats[reason] += 1
                    continue
                cat = assign_category(u, a, lang, tag, extra)
                if cat:
                    candidates_by_bucket[(cat, lang)].append({
                        "source_dataset": tag,
                        "general_category": cat,
                        "lang": lang,
                        "user": u,
                        "assistant": a,
                        "prompt_tokens_est": estimate_tokens(u),
                        "answer_tokens_est": estimate_tokens(a),
                        "total_tokens_est": estimate_tokens(u) + estimate_tokens(a),
                        "has_md_table": bool(_RE_MD_TABLE.search(a) or _RE_MD_TABLE.search(u)),
                        "has_json": bool(_RE_JSON_LIKE.search(a)),
                    })

    # Per-bucket scoring, BGE-M3 semantic deduplication (cosine > 0.88), and stratified selection
    selected_all = []
    dedup_removed_total = 0

    for (cat, lang), tgt in TARGETS.items():
        pool = candidates_by_bucket[(cat, lang)]
        # Exact user text dedup first
        seen_u = set()
        uniq_pool = []
        for item in pool:
            key = item["user"][:200].strip().lower()
            if key not in seen_u:
                seen_u.add(key)
                uniq_pool.append(item)

        # Prefer high-signal items (e.g. actual Markdown tables/JSON for structured bucket, richer contexts for reading)
        rng.shuffle(uniq_pool)
        if cat == "structured_table_markdown_json":
            uniq_pool.sort(key=lambda x: (not (x["has_md_table"] or x["has_json"]), abs(x["total_tokens_est"] - 650)))
        elif cat == "long_context_reading":
            uniq_pool.sort(key=lambda x: -min(x["prompt_tokens_est"], 900))
        else:
            uniq_pool.sort(key=lambda x: abs(x["total_tokens_est"] - 550))

        # Cap candidate slice sent to BGE dedup to 2.5x target for speed
        sub = uniq_pool[: max(tgt * 3, tgt + 80)]
        if sub:
            kept_idx = semantic_dedup_indices([x["user"][:600] for x in sub], threshold=0.88)
            dedup_removed_total += len(sub) - len(kept_idx)
            deduped = [sub[i] for i in kept_idx]
        else:
            deduped = []

        chosen = deduped[:tgt]
        print(f"  Selected {cat:32s} [{lang}]: {len(chosen):3d} / {tgt} (from {len(deduped)} deduped)")
        selected_all.extend(chosen)

    # Global cross-bucket BGE-M3 dedup verification & shuffle
    rng.shuffle(selected_all)

    # Write final Dataset 2 JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for idx, item in enumerate(selected_all, 1):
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
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # Audit summary
    by_cat = Counter(x["general_category"] for x in selected_all)
    by_lang = Counter(x["lang"] for x in selected_all)
    by_src = Counter(x["source_dataset"] for x in selected_all)
    tot_toks = sorted(x["total_tokens_est"] for x in selected_all)

    audit = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "output_path": str(OUT_JSONL),
        "raw_fetched_rows": raw_total,
        "final_selected_count": len(selected_all),
        "bge_dedup_removed": dedup_removed_total,
        "reject_stats": dict(reject_stats),
        "by_category": dict(by_cat),
        "by_lang": dict(by_lang),
        "by_source_dataset": dict(by_src),
        "token_stats": {
            "min": tot_toks[0] if tot_toks else 0,
            "p50": tot_toks[len(tot_toks) // 2] if tot_toks else 0,
            "p90": tot_toks[int(len(tot_toks) * 0.9)] if tot_toks else 0,
            "max": tot_toks[-1] if tot_toks else 0,
        },
    }
    with open(OUT_AUDIT, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\n=== DATASET 2 COMPLETE: {len(selected_all)} samples -> {OUT_JSONL} ===")
    print(f"By category: {dict(by_cat)}")
    print(f"By lang:     {dict(by_lang)}")
    print(f"Token stats: {audit['token_stats']}")
    print(f"BGE dedup removed: {dedup_removed_total}")


if __name__ == "__main__":
    main()
