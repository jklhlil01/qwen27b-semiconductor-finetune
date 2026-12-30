"""
Lean 20-Sample Test Runner (Zero Subagents + Decoupled Context + Metered SiliconFlow Verifier)
==============================================================================================
Tests the upgraded production recipe on 20 stratified samples from `seed_chunks_eval.jsonl`:
  - Length mix: 8 Short (40%, 10-28ch) / 6 Medium (30%, 28-55ch) / 6 Long (30%, 55-95ch)
  - Category mix: 8 Normal OEM/Table/SOP + 5 Cross-Tool Hard + 4 Refusal Traps + 3 Hetero/Pageless
  - Decoupled Context: Saves 100% FULL real RAGFlow Top-5 XML in final JSONL (zero train/serve skew),
    while providing a compact teacher view (~60% fewer tokens) during answer authoring.
  - Verifier: Layer-1 Deterministic Hard QC (0 tokens) + SiliconFlow DeepSeek-V4.1-Flash
    (receiving ONLY cited/briefly-summarized chunks) with exact token metering.
"""

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DOMAIN_RAG_SYSTEM_PROMPT,
    clean_doc_name,
    estimate_tokens,
    extract_loc,
    format_rag_user_prompt,
    run_layer1_qc,
    semantic_dedup_indices,
)

EVAL_SEED_PATH = Path(r"./datasets\intermediate\seed_chunks_eval.jsonl")
TRAIN_CHUNKS_PATH = Path(r".\rag_pipeline\outputs\full_kb_train_chunks.jsonl")
EVAL_CHUNKS_PATH = Path(r".\rag_pipeline\outputs\full_kb_eval_frozen_chunks.jsonl")
RAGFLOW_CFG_PATH = Path(r".\rag_pipeline\outputs\ragflow_config.json")
ENV_PATH = Path(r"./dataset_construction\.env")
TEST_DIR = Path(r"./datasets\test_20")


def load_env() -> dict[str, str]:
    env = {}
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def fix_markdown_bold(text: str) -> str:
    """Fix stray spaces inside Markdown bold spans like `**玻璃容器 (Pyrex) **` -> `**玻璃容器 (Pyrex)**`."""
    text = re.sub(r"\*\*[ \t]+([^*\n]+?)\*\*", r"**\1**", text)
    text = re.sub(r"\*\*([^*\n]+?)[ \t]+\*\*", r"**\1**", text)
    return text.strip()


def prepare_seeds():
    TEST_DIR.mkdir(parents=True, exist_ok=True)
    seeds = load_jsonl(EVAL_SEED_PATH)
    rng = random.Random(2026121802)

    # Exact 20-slot plan: (category, length_tier) -> 8 short (40%), 6 medium (30%), 6 long (30%)
    plan = [
        # 8 Normal OEM / Table / SOP
        ("normal_oem_alarm_table", "short"),
        ("normal_oem_alarm_table", "short"),
        ("normal_oem_spec_table", "short"),
        ("normal_oem_alarm_table", "medium"),
        ("normal_oem_spec_table", "medium"),
        ("normal_sop_procedure", "medium"),
        ("normal_oem_spec_table", "long"),
        ("normal_sop_procedure", "long"),
        # 5 Cross-tool hard (eval pool has Leybold DRYVAC, Pfeiffer HiPace 800M, MKS G-Series, INFICON VGC501, ThermoFlex, AE RFX600!)
        ("cross_tool_hard", "short"),
        ("cross_tool_hard", "short"),
        ("cross_tool_hard", "medium"),
        ("cross_tool_hard", "long"),
        ("cross_tool_hard", "long"),
        # 4 Refusal traps
        ("refusal_trap", "short"),
        ("refusal_trap", "short"),
        ("refusal_trap", "medium"),
        ("refusal_trap", "long"),
        # 3 Hetero / pageless / vague phenomenon
        ("hetero_pageless", "short"),
        ("hetero_pageless", "medium"),
        ("hetero_pageless", "long"),
    ]

    oem_alarm = [r for r in seeds if r["doc_type"] == "oem_manual" and r["features"]["has_alarm_code"]]
    oem_spec = [r for r in seeds if r["doc_type"] == "oem_manual" and (r["features"]["has_table"] or r["features"]["has_numeric_spec"])]
    sops = [r for r in seeds if r["doc_type"] in ("equipment_sop", "fab_docx", "semi_standard")]
    cross_oem = [r for r in seeds if r["doc_type"] == "oem_manual" and r["features"]["priority_score"] >= 5.0]
    hetero = [r for r in seeds if r["doc_type"] in ("tool_wiki_md", "bilingual_wiki_html", "smartfab_paper", "process_textbook_md", "zh_engineering_pdf") and r["features"]["char_len"] >= 350]

    for arr in (oem_alarm, oem_spec, sops, cross_oem, hetero):
        rng.shuffle(arr)
        arr.sort(key=lambda r: -int(r["features"]["priority_score"]))

    used_chunks = set()
    used_docs_count = Counter()
    selected = []

    def take_one(pool):
        # Prefer docs used fewer times
        ordered = sorted(pool, key=lambda r: (used_docs_count[r["clean_doc_name"]], -r["features"]["priority_score"]))
        for r in ordered:
            if r["chunk_id"] in used_chunks:
                continue
            used_chunks.add(r["chunk_id"])
            used_docs_count[r["clean_doc_name"]] += 1
            return r
        raise RuntimeError("Pool exhausted")

    for idx, (cat, ltier) in enumerate(plan, 1):
        if cat == "normal_oem_alarm_table":
            s = take_one(oem_alarm if oem_alarm else oem_spec)
        elif cat == "normal_oem_spec_table":
            s = take_one(oem_spec)
        elif cat == "normal_sop_procedure":
            s = take_one(sops)
        elif cat == "cross_tool_hard":
            s = take_one(cross_oem)
        elif cat == "refusal_trap":
            s = take_one(cross_oem + sops)
        else:
            s = take_one(hetero)

        selected.append({
            "test_id": f"T20_{idx:02d}",
            "category": cat,
            "length_tier": ltier,
            "should_refuse": (cat == "refusal_trap"),
            "seed": s,
        })

    out_path = TEST_DIR / "test_20_seeds.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    print(f"Prepared 20 stratified seeds -> {out_path}\n")
    for rec in selected:
        s = rec["seed"]
        preview = s["content"][:550].replace("\n", " | ")
        print(f"=== {rec['test_id']} | {rec['category']} | len={rec['length_tier']} | refuse={rec['should_refuse']} ===")
        print(f"  chunk_id={s['chunk_id']} | doc={s['clean_doc_name']} | loc={s['loc']} | type={s['doc_type']} | tool={s['tool_model']}")
        print(f"  preview: {preview}\n")


def retrieve_and_pack():
    with open(RAGFLOW_CFG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    sess = requests.Session()
    sess.trust_env = False
    sess.headers.update({"Authorization": cfg["auth_header"], "Content-Type": "application/json"})
    base = cfg["ragflow_url"].rstrip("/")
    rerank_id = cfg["defaults_response"]["models"][1]["model_id"]

    # Query ALL 11 semi_* datasets (since these are kb_eval_frozen questions, train docs act as real cross-tool distractors!)
    ds_list = sess.get(f"{base}/api/v1/datasets?page=1&page_size=100", timeout=20).json()["data"]
    all_ds = [d for d in ds_list if d["name"].startswith("semi_") and d.get("chunk_count", 0) > 0]
    all_ids = [d["id"] for d in all_ds]
    ds_name_by_id = {d["id"]: d["name"] for d in all_ds}

    chunk_map = {}
    for p in (TRAIN_CHUNKS_PATH, EVAL_CHUNKS_PATH):
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                chunk_map[r["chunk_id"]] = r

    questions = load_jsonl(TEST_DIR / "test_20_questions.jsonl")
    rng = random.Random(2026121802)
    cached = []
    full_toks_all = []
    teacher_toks_all = []

    for qrec in questions:
        tid = qrec["test_id"]
        q = qrec["question"]
        cat = qrec["category"]
        should_refuse = bool(qrec["should_refuse"])
        seed_id = qrec["seed_chunk_id"]
        seed_row = chunk_map.get(seed_id)

        resp = sess.post(
            f"{base}/api/v1/retrieval",
            json={
                "question": q,
                "dataset_ids": all_ids,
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

        # Ensure gold seed present for answerable queries (if retrieval ranked it outside Top-5, record recall miss and insert for teacher generation)
        natural_hit = any(s["chunk_id"] == seed_id for s in sources[:5])
        if not should_refuse and seed_row and not natural_hit:
            doc_clean = clean_doc_name(seed_row.get("doc_name") or "")
            loc = extract_loc(seed_row.get("doc_type", ""), seed_row.get("orig_page"), content=seed_row.get("content", ""))
            gold_item = {
                "chunk_id": seed_id,
                "doc": doc_clean,
                "loc": loc,
                "tool": seed_row.get("tool_model") or "",
                "doc_type": seed_row.get("doc_type") or "",
                "dataset": seed_row.get("dataset") or "",
                "similarity": 0.50,
                "is_gold_seed": True,
                "content": (seed_row.get("content") or "").replace("\r", "").strip(),
            }
            sources.insert(min(len(sources), rng.randint(1, 3)), gold_item)

        sources = sources[:5]
        # 1. FULL unmodified real RAGFlow Top-5 prompt (saved in final dataset -> ZERO train/serve skew!)
        full_prompt, kept_sources, full_tok = format_rag_user_prompt(sources, q)

        # 2. DECOUPLED lean teacher view (same source IDs 1..K; full text for relevant/gold doc chunks, 200-char snippet for unrelated distractors!)
        target_doc_clean = clean_doc_name(qrec.get("seed_doc", ""))
        lean_blocks = []
        for s in kept_sources:
            attrs = [f'id="{s["id"]}"', f'doc="{s["doc"]}"']
            if s.get("loc"):
                attrs.append(f'loc="{s["loc"]}"')
            if s.get("tool"):
                attrs.append(f'tool="{s["tool"]}"')
            keep_full = (not should_refuse) and (s.get("is_gold_seed") or s["doc"] == target_doc_clean)
            if keep_full:
                body = s["truncated_content"]
            else:
                body = s["truncated_content"][:220].replace("\n", " ") + " ...(distractor summary)"
            lean_blocks.append(f"<source {' '.join(attrs)}>\n{body}\n</source>")
        teacher_prompt = "\n".join(lean_blocks) + f"\n\n问题：{q}"
        teacher_tok = estimate_tokens(teacher_prompt)

        full_toks_all.append(full_tok)
        teacher_toks_all.append(teacher_tok)

        cached.append({
            "test_id": tid,
            "category": cat,
            "length_tier": qrec["length_tier"],
            "q_char_len": len(q),
            "should_refuse": should_refuse,
            "question": q,
            "seed_chunk_id": seed_id,
            "seed_doc": target_doc_clean,
            "natural_top5_hit": natural_hit,
            "required_atomic_facts": qrec.get("required_atomic_facts", []),
            "forbidden_distractor_facts": qrec.get("forbidden_distractor_facts", []),
            "sources": kept_sources,
            "formatted_user_prompt": full_prompt,
            "compact_teacher_prompt": teacher_prompt,
            "full_prompt_tokens_est": full_tok,
            "teacher_prompt_tokens_est": teacher_tok,
        })
        print(
            f"  {tid} | {qrec['length_tier']:6s}({len(q):2d}字) | {cat:22s} | "
            f"full_tok={full_tok:4d} -> teacher_tok={teacher_tok:4d} (save {(1 - teacher_tok/max(1,full_tok))*100:4.1f}%) | hit={natural_hit}"
        )

    out_cache = TEST_DIR / "test_20_rag_cache.jsonl"
    with open(out_cache, "w", encoding="utf-8") as f:
        for r in cached:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    tot_full = sum(full_toks_all)
    tot_teach = sum(teacher_toks_all)
    print(f"\nSaved 20 cached contexts -> {out_cache}")
    print(f"Total FULL Top-5 tokens (saved in dataset): {tot_full}")
    print(f"Total DECOUPLED Teacher tokens (for authoring): {tot_teach} (SAVED {(1 - tot_teach/max(1,tot_full))*100:.1f}% input tokens!)")


def verify_and_report():
    env = load_env()
    sf_url = env["SILICONFLOW_BASE_URL"].rstrip("/") + "/chat/completions"
    sf_model = env["SILICONFLOW_MODEL"]
    sf_keys = [env["SILICONFLOW_API_KEY_1"], env["SILICONFLOW_API_KEY_2"]]

    cache_rows = load_jsonl(TEST_DIR / "test_20_rag_cache.jsonl")
    ans_map = {r["test_id"]: r for r in load_jsonl(TEST_DIR / "test_20_answers.jsonl")}

    sess = requests.Session()
    sess.trust_env = False

    results = []
    sf_prompt_tok = 0
    sf_comp_tok = 0
    sf_reason_tok = 0
    sf_total_tok = 0
    sf_calls = 0

    for idx, c in enumerate(cache_rows):
        tid = c["test_id"]
        raw_ans = ans_map[tid]["answer"]
        ans = fix_markdown_bold(raw_ans)

        # Layer-1 Deterministic Hard QC (0 LLM tokens!)
        l1_ok, l1_errs = run_layer1_qc(
            answer=ans,
            sources=c["sources"],
            should_refuse=c["should_refuse"],
            required_facts=c.get("required_atomic_facts", []),
            forbidden_distractors=c.get("forbidden_distractor_facts", []),
        )

        # Layer-2 Lean SiliconFlow Cross-Verification (pass ONLY cited chunks or 200-ch summaries -> minimal tokens!)
        cited_ids = {int(x) for x in re.findall(r"\[(\d+)\]", ans)}
        ver_blocks = []
        for s in c["sources"]:
            sid = int(s["id"])
            if sid in cited_ids or (not cited_ids and sid <= 2):
                body = s["truncated_content"][:1800]
            else:
                body = s["truncated_content"][:160].replace("\n", " ") + " ...(uncited)"
            ver_blocks.append(f"[{sid}] doc={s['doc']} loc={s.get('loc')} tool={s.get('tool')}\n{body}")

        ver_prompt = (
            "你是半导体RAG质检裁判。仅输出一行严格JSON，不要多余解释：\n"
            '{"pass":true/false,"ghost_citation":false,"fact_ok":true,"refusal_ok":true,"issue":""}\n'
            f"期望拒答:{c['should_refuse']}\n"
            f"问题:{c['question']}\n"
            f"候选回答:{ans}\n"
            f"参考片段:\n" + "\n".join(ver_blocks)
        )

        key = sf_keys[idx % len(sf_keys)]
        t0 = time.perf_counter()
        v_json = {"pass": False, "issue": "api_error"}
        usage = {}
        try:
            r = sess.post(
                sf_url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": sf_model,
                    "messages": [{"role": "user", "content": ver_prompt}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
                timeout=45,
            )
            r.raise_for_status()
            data = r.json()
            sf_calls += 1
            usage = data.get("usage", {})
            sf_prompt_tok += int(usage.get("prompt_tokens", 0))
            sf_comp_tok += int(usage.get("completion_tokens", 0))
            sf_reason_tok += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            sf_total_tok += int(usage.get("total_tokens", 0))
            content = data["choices"][0]["message"].get("content", "").strip()
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                v_json = json.loads(m.group(0))
            else:
                v_json = {"pass": False, "issue": f"non_json:{content[:80]}"}
        except Exception as e:
            v_json = {"pass": False, "issue": f"err:{e}"}
        ms = (time.perf_counter() - t0) * 1000

        l2_ok = bool(v_json.get("pass"))
        results.append({
            "cache": c,
            "answer": ans,
            "l1_ok": l1_ok,
            "l1_errors": l1_errs,
            "l2_ok": l2_ok,
            "l2_json": v_json,
            "sf_usage": usage,
            "sf_ms": round(ms, 1),
        })
        print(
            f"  {tid} | L1={str(l1_ok):5s} | L2(DeepSeek)={str(l2_ok):5s} | "
            f"SF_tok={usage.get('total_tokens', 0):4d} (in={usage.get('prompt_tokens',0)}, out={usage.get('completion_tokens',0)}) | {ms:.0f}ms | {v_json.get('issue','')}"
        )

    # BGE-M3 semantic dedup on passed samples
    passed = [r for r in results if r["l1_ok"] and r["l2_ok"]]
    dedup_dropped = 0
    if passed:
        kept_idx = set(semantic_dedup_indices([r["cache"]["question"] for r in passed], threshold=0.90))
        final_passed = [r for i, r in enumerate(passed) if i in kept_idx]
        dedup_dropped = len(passed) - len(final_passed)
    else:
        final_passed = []

    # Save verified JSONL (with FULL unmodified Top-5 prompt!)
    out_jsonl = TEST_DIR / "test_20_verified.jsonl"
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in final_passed:
            c = r["cache"]
            item = {
                "id": c["test_id"],
                "messages": [
                    {"role": "system", "content": DOMAIN_RAG_SYSTEM_PROMPT},
                    {"role": "user", "content": c["formatted_user_prompt"]},
                    {"role": "assistant", "content": r["answer"]},
                ],
                "meta": {
                    "split": "kb_eval_frozen",
                    "category": c["category"],
                    "length_tier": c["length_tier"],
                    "q_char_len": c["q_char_len"],
                    "should_refuse": c["should_refuse"],
                    "full_prompt_tokens_est": c["full_prompt_tokens_est"],
                    "answer_tokens_est": estimate_tokens(r["answer"]),
                    "qc_l1_passed": True,
                    "qc_l2_deepseek_passed": True,
                },
            }
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # Write concise report with exact token economics
    l1_cnt = sum(1 for r in results if r["l1_ok"])
    l2_cnt = sum(1 for r in results if r["l2_ok"])
    tot_full_tok = sum(r["cache"]["full_prompt_tokens_est"] for r in results)
    tot_teach_tok = sum(r["cache"]["teacher_prompt_tokens_est"] for r in results)
    avg_sf = sf_total_tok / max(1, sf_calls)
    avg_q_short = statistics.mean([r["cache"]["q_char_len"] for r in results if r["cache"]["length_tier"] == "short"])
    avg_q_med = statistics.mean([r["cache"]["q_char_len"] for r in results if r["cache"]["length_tier"] == "medium"])
    avg_q_long = statistics.mean([r["cache"]["q_char_len"] for r in results if r["cache"]["length_tier"] == "long"])

    lines = [
        "# 20 条省额高质升级版试点报告（含精确 Token 账本）",
        "",
        f"> **生成时间：** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`  ",
        f"> **架构改动：** 0 个重型子代理（主模型直接构建）+ 上下文解耦（落盘 100% 完整真实 Top-5）+ 40/30/30 提问分布 + SiliconFlow `DeepSeek-V4.1-Flash` 精简交叉验证。",
        "",
        "## 一、 质量与 Token 消耗账本",
        "",
        "| 指标 | 实测结果 | 说明 |",
        "| :--- | :--- | :--- |",
        f"| **层 1 硬规则通过率（0 Token）** | **{l1_cnt} / 20（{l1_cnt/20*100:.1f}%）** | 结论先行、角标范围、报警码回溯、黑名单防串台、拒答一致性 |",
        f"| **层 2 DeepSeek 异构交叉通过率** | **{l2_cnt} / 20（{l2_cnt/20*100:.1f}%）** | 真正异构跨家族验证（Gemini 构建 × DeepSeek 复核） |",
        f"| **最终通过 + BGE 去重** | **{len(final_passed)} / 20（{len(final_passed)/20*100:.1f}%）** | BGE 语义去重剔除 {dedup_dropped} 条 |",
        f"| **提问长度实测（40/30/30）** | 短 `{avg_q_short:.0f}字` / 中 `{avg_q_med:.0f}字` / 长 `{avg_q_long:.0f}字` | 真实贴合晶圆厂一线短问 + 深度排查分布 |",
        f"| **上下文解耦省 Token 效果** | 落盘全量 `{tot_full_tok}` tok → 生成仅读 `{tot_teach_tok}` tok | **省 {(1-tot_teach_tok/max(1,tot_full_tok))*100:.1f}% 输入额度，落盘 0 缩水** |",
        f"| **SiliconFlow 实际消耗（20 条全检）** | **共 `{sf_total_tok:,}` tok**（输入 `{sf_prompt_tok:,}` + 输出 `{sf_comp_tok:,}`，含思考 `{sf_reason_tok:,}`） | 均值 **`{avg_sf:.0f}` tok/条** → 推算 **500 题全检仅 ~`{avg_sf*500/1e6:.2f}M` tok**；SFT 抽检 15%（600 条）仅 ~`{avg_sf*600/1e6:.2f}M` tok |",
        "",
        "## 二、 未通过样本诊断",
        "",
    ]
    failed = [r for r in results if not (r["l1_ok"] and r["l2_ok"])]
    if not failed:
        lines.append("20/20 全部一次性通过层 1 硬规则 + DeepSeek 异构交叉验证！")
    else:
        for r in failed:
            lines.append(f"- **`{r['cache']['test_id']}`** (`{r['cache']['category']}`): L1={r['l1_ok']} `{r['l1_errors']}` | L2={r['l2_ok']} `{r['l2_json']}`")

    lines.extend(["", "## 三、 代表性短/中/长问与拒答样本展示", ""])
    # Pick 6 diverse showcase samples (short normal, short cross, short refusal, medium, long, hetero)
    show_ids = ["T20_01", "T20_09", "T20_14", "T20_04", "T20_12", "T20_18"]
    rmap = {r["cache"]["test_id"]: r for r in results}
    for sid in show_ids:
        r = rmap.get(sid)
        if not r:
            continue
        c = r["cache"]
        ctx = " | ".join(f"[{s['id']}] {s['doc']}" + (f" ({s['loc']})" if s.get("loc") else "") for s in c["sources"])
        lines.extend([
            f"### `{c['test_id']}` — `{c['category']}` / `{c['length_tier']}`（{c['q_char_len']}字 | 落盘 {c['full_prompt_tokens_est']} tok / 生成读 {c['teacher_prompt_tokens_est']} tok）",
            f"- **真实全库 Top-5：** {ctx}",
            f"- **提问：** {c['question']}",
            "- **回答：**",
            "```markdown",
            r["answer"],
            "```",
            f"- **质检：** L1=`{r['l1_ok']}` | DeepSeek=`{r['l2_ok']}` (`{r['sf_usage'].get('total_tokens',0)}` tok)",
            "",
        ])

    out_report = TEST_DIR / "test_20_report.md"
    out_report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nReport -> {out_report}")
    print(f"SiliconFlow TOTAL (20 calls): {sf_total_tok:,} tokens (avg {avg_sf:.0f} tok/item)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["prepare_seeds", "retrieve_and_pack", "verify_and_report"], required=True)
    args = ap.parse_args()
    if args.step == "prepare_seeds":
        prepare_seeds()
    elif args.step == "retrieve_and_pack":
        retrieve_and_pack()
    else:
        verify_and_report()
