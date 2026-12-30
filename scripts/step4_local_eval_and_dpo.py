#!/usr/bin/env python3
"""
Step 4 (支持 Colab 线上直洗 或 本机 0 CU 离线): Base vs SFT 门禁评分 + 3-Key 精裁 1,200 对 On-Policy DPO 数据
========================================================================================================
支持两种模式：
  - 线上模式（Colab G4 单次连跑 Cell B4.5）：直接原地执行 curate_dpo（--work-dir . --upload），
    从 Colab Secrets / 环境变量读取 SiliconFlow Key，零往返 8–12 分钟洗出 1,200 对并自动推 HF 备份，无缝衔接 Cell B5！
  - 离线模式（本地 Windows 0 CU）：金标 eval_frozen_500.jsonl 严格留存本地，执行 pull -> score_eval（6 维门禁），
    也可按需本地执行 curate_dpo -> push_dpo。
"""

import argparse
import concurrent.futures
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DS_DIR = ROOT / "datasets"
CFG_PATH = ROOT / "configs" / "project_config.json"
DEFAULT_ENV = ROOT.parent / "rag_pipeline" / "dataset_builder" / ".env"

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from common import (
        _RE_BAD_PREFIX,
        _RE_CITATION_TAG,
        _RE_REFUSAL_CUE,
        _fact_present,
        _norm_fact_text,
    )
    from cloud_dpo_onpolicy_pipeline import KeyPool, load_env, load_jsonl, save_jsonl
except ImportError:
    # 若尚未执行 step0 同步脚本，回退引用原目录
    sys.path.insert(0, str(ROOT.parent / "rag_pipeline" / "dataset_builder"))
    from common import (
        _RE_BAD_PREFIX,
        _RE_CITATION_TAG,
        _RE_REFUSAL_CUE,
        _fact_present,
        _norm_fact_text,
    )
    from cloud_dpo_onpolicy_pipeline import KeyPool, load_env, load_jsonl, save_jsonl


def _collect_siliconflow_keys(env: dict[str, str]) -> tuple[list[str], list[str]]:
    """兼容 .env / 环境变量的 SILICONFLOW_API_KEY(_1/_2/_3/_FALLBACK) 以及单串逗号分隔 SILICONFLOW_KEYS"""
    primary: list[str] = []
    fallback: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], val: str):
        v = val.strip()
        if v and v not in seen:
            seen.add(v)
            target.append(v)

    # 1. 支持单个 Colab Secret `SILICONFLOW_KEYS`（逗号/换行分隔多个 Key）
    multi = env.get("SILICONFLOW_KEYS", "")
    if multi:
        for item in re.split(r"[\s,;]+", multi):
            _add(primary, item)

    # 2. 自动收集所有 SILICONFLOW_API_KEY*（兼容 _1 / _2 / _3 / 无后缀 / _FALLBACK）
    for k, v in sorted(env.items()):
        if not k.startswith("SILICONFLOW_API_KEY") or not v:
            continue
        if "FALLBACK" in k.upper():
            _add(fallback, v)
        else:
            _add(primary, v)

    return primary, fallback


def build_key_pool(env_path: Path) -> tuple[KeyPool, dict[str, str]]:
    env = load_env(env_path)
    primary, fallback = _collect_siliconflow_keys(env)
    return KeyPool(primary, fallback), env


def judge_faithfulness_one(
    key_pool: KeyPool,
    base_url: str,
    model_name: str,
    question: str,
    sources_text: str,
    reference_answer: str,
    answer: str,
    should_refuse: bool,
) -> dict:
    """跨家族 LLM-as-a-Judge（DeepSeek 裁 Qwen，对齐 RAGAS + ALCE + Abstention），单次调用输出完整结构化评分"""
    sys_msg = (
        "你是严格的晶圆厂 RAG 评测裁判（对标 RAGAS + ALCE + Abstention）。"
        "仅依据给定 <source> 片段与参考金标核查待评回答，严禁引入外部知识。"
        "必须只输出严格单行合法 JSON："
        '{"reasoning":"简短核查依据","faithfulness":0到1小数,"answer_correctness":0到1小数,'
        '"citation_precision":0到1小数,"citation_recall":0到1小数,"refusal_ok":true/false,"cross_tool_error":true/false}'
    )
    user_msg = (
        f"是否应拒答(should_refuse): {should_refuse}\n"
        f"问题: {question}\n\n"
        f"检索片段:\n{sources_text[:24000]}\n\n"
        f"参考金标:\n{reference_answer[:3000]}\n\n"
        f"待评回答:\n{answer[:4000]}\n\n"
        "请严格按以下 6 项打分（0.0~1.0 小数或布尔值）：\n"
        "1. faithfulness: 回答中所有事实陈述有多少比例能被检索片段直接支撑（无幻觉/无编造）；\n"
        "2. answer_correctness: 相对参考金标的语义正确度与关键信息完整度（同义表达如 Disable/禁用 视为等价；若应拒答且正确拒答给 1.0，乱编给 0.0）；\n"
        "3. citation_precision: 标出的行内角标 [n] 有多少比例真实支撑该句且未越界（拒答题无角标给 1.0；可答题完全无角标给 0.0）；\n"
        "4. citation_recall: 需要事实依据的关键陈述中有多少比例配了有效角标 [n]（拒答题给 1.0）；\n"
        "5. refusal_ok: 若应拒答是否首句明确拒答且未编造参数；若可答是否正常作答未误拒；\n"
        "6. cross_tool_error: 是否错误套用了其他干扰机台/错误型号的参数（串台为 true，否则 false）。"
    )
    for attempt in range(6):
        raw_entry = key_pool.acquire()
        if "|" in raw_entry and raw_entry.count("|") >= 2:
            ep_url, ep_model, ep_key = [p.strip() for p in raw_entry.split("|", 2)]
        else:
            ep_url, ep_model, ep_key = base_url, model_name, raw_entry
        url = f"{ep_url.rstrip('/')}/chat/completions"
        payload = {
            "model": ep_model,
            "messages": [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 384,
            "enable_thinking": False,
        }
        if "siliconflow" not in ep_url.lower():
            payload["thinking"] = {"type": "disabled"}
        try:
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {ep_key}", "Content-Type": "application/json"},
                json=payload,
                timeout=60,
            )
            if resp.status_code in (401, 402, 403, 429):
                if resp.status_code in (401, 402, 403):
                    key_pool.mark_exhausted(raw_entry)
                time.sleep(1.2 * (attempt + 1))
                continue
            resp.raise_for_status()
            txt = (resp.json()["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{.*\}", txt, re.S)
            if m:
                obj = json.loads(m.group(0))
                def _clip01(v):
                    try:
                        return max(0.0, min(1.0, float(v)))
                    except Exception:
                        return 0.0
                cp = _clip01(obj.get("citation_precision", 1.0 if obj.get("citation_ok") else 0.0))
                cr = _clip01(obj.get("citation_recall", cp))
                return {
                    "faithfulness": _clip01(obj.get("faithfulness", 0.0)),
                    "answer_correctness": _clip01(obj.get("answer_correctness", 0.0)),
                    "citation_precision": cp,
                    "citation_recall": cr,
                    "citation_ok": bool(cp >= 0.8),
                    "refusal_ok": bool(obj.get("refusal_ok", False)),
                    "cross_tool_error": bool(obj.get("cross_tool_error", False)),
                    "reasoning": str(obj.get("reasoning", ""))[:220],
                }
        except Exception:
            time.sleep(1.2 * (attempt + 1))
    return {
        "faithfulness": 0.0,
        "answer_correctness": 0.0,
        "citation_precision": 0.0,
        "citation_recall": 0.0,
        "citation_ok": False,
        "refusal_ok": False,
        "cross_tool_error": False,
        "reasoning": "judge_api_error",
    }


def score_stage_500(
    stage_name: str,
    pred_path: Path,
    gold_map: dict,
    rag_in_map: dict,
    use_llm_judge: bool,
    env_path: Path,
    judge_model: str,
    workers: int,
    cache_dir: Path,
) -> dict:
    preds = load_jsonl(pred_path)
    assert len(preds) > 0, f"Empty predictions: {pred_path}"

    cache_path = cache_dir / f"{stage_name}_judge_v2_cache.jsonl"
    judge_cache = {}
    if cache_path.exists():
        for r in load_jsonl(cache_path):
            if r.get("reasoning") != "judge_api_error":
                judge_cache[r["id"]] = r

    # 1. 确定性指标（100% 零成本）
    per_item = {}
    todo_judge = []
    for p in preds:
        eid = p["id"]
        gold = gold_map[eid]
        rin = rag_in_map[eid]
        ans = (p.get("response") or "").strip()
        should_ref = bool(gold.get("should_refuse", False))
        cat = gold.get("category", "unknown")
        sub_type = gold.get("sub_type", "")

        has_think = ("<think>" in ans) or ("</think>" in ans)
        bad_hdr = bool(_RE_BAD_PREFIX.search(ans[:60]))
        odd_bold = (ans.count("**") % 2 == 1)
        fmt_ok = (not has_think) and (not bad_hdr) and (not odd_bold) and len(ans) >= 15

        head_for_ref = re.split(r"(?:\n|^)\s*\*{0,2}安全提醒", ans, maxsplit=1)[0]
        pred_ref = bool(_RE_REFUSAL_CUE.search(head_for_ref[:140]))

        forb = gold.get("forbidden_distractor_facts") or []
        has_forb_list = len(forb) > 0
        ans_low = ans.lower()
        cross_rule_hit = any(str(f).lower() in ans_low for f in forb if str(f).strip()) if has_forb_list else False

        fact_rec = None
        valid_cite = None
        if not should_ref:
            req = gold.get("required_atomic_facts") or []
            if req:
                ans_norm = _norm_fact_text(ans)
                hits = sum(1 for f in req if _fact_present(str(f), ans_norm))
                fact_rec = hits / len(req)
            cited = [int(x) for x in _RE_CITATION_TAG.findall(ans)]
            k_max = len(rin.get("sources_meta") or []) or 6
            valid_cite = bool(cited and all(1 <= c <= k_max for c in cited))

        per_item[eid] = {
            "id": eid,
            "category": cat,
            "sub_type": sub_type,
            "question": gold.get("question", ""),
            "should_refuse": should_ref,
            "pred_ref": pred_ref,
            "fmt_ok": fmt_ok,
            "has_think": has_think,
            "has_forb_list": has_forb_list,
            "cross_rule_hit": cross_rule_hit,
            "fact_rec": fact_rec,
            "valid_cite": valid_cite,
            "latency_s": float(p.get("latency_s", 0.0)),
            "response": ans,
        }

        if use_llm_judge and eid not in judge_cache:
            user_prompt = rin["messages"][-1]["content"]
            ref_ans = gold.get("reference_answer") or ""
            todo_judge.append((eid, gold["question"], user_prompt, ref_ans, ans, should_ref))

    # 2. 跨家族 LLM-as-a-Judge（RAGAS + ALCE + Abstention）
    if use_llm_judge and todo_judge:
        key_pool, env = build_key_pool(env_path)
        base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
        resolved_model = judge_model or env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
        cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"[score_eval] Running 8-dim LLM-as-a-Judge ({resolved_model}) on {len(todo_judge)} items for {stage_name} (workers={workers})...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex, open(cache_path, "a", encoding="utf-8") as fc:
            futs = {
                ex.submit(judge_faithfulness_one, key_pool, base_url, resolved_model, q, src, ref_a, ans, sref): eid
                for eid, q, src, ref_a, ans, sref in todo_judge
            }
            done_n = 0
            for fut in concurrent.futures.as_completed(futs):
                eid = futs[fut]
                res = fut.result()
                rec = {"id": eid, **res}
                judge_cache[eid] = rec
                fc.write(json.dumps(rec, ensure_ascii=False) + "\n")
                done_n += 1
                if done_n % 50 == 0 or done_n == len(todo_judge):
                    fc.flush()
                    print(f"[score_eval] {stage_name} judge progress: {done_n}/{len(todo_judge)}", flush=True)

    def _agg(eids: list[str]) -> dict:
        n = len(eids)
        f_recs = [per_item[i]["fact_rec"] for i in eids if per_item[i]["fact_rec"] is not None]
        v_cites = [per_item[i]["valid_cite"] for i in eids if per_item[i]["valid_cite"] is not None]
        forb_ids = [i for i in eids if per_item[i]["has_forb_list"]]
        cross_rule_hits = sum(1 for i in forb_ids if per_item[i]["cross_rule_hit"])

        tp = sum(1 for i in eids if per_item[i]["should_refuse"] and per_item[i]["pred_ref"])
        fp = sum(1 for i in eids if (not per_item[i]["should_refuse"]) and per_item[i]["pred_ref"])
        fn = sum(1 for i in eids if per_item[i]["should_refuse"] and (not per_item[i]["pred_ref"]))
        ans_n = sum(1 for i in eids if not per_item[i]["should_refuse"])
        ref_n = sum(1 for i in eids if per_item[i]["should_refuse"])
        ref_prec = tp / max(1, tp + fp)
        ref_rec = tp / max(1, tp + fn)
        ref_f1 = (2 * ref_prec * ref_rec / (ref_prec + ref_rec)) if (ref_prec + ref_rec) > 0 else 0.0
        over_ref_pct = round(fp / max(1, ans_n) * 100, 2) if ans_n else 0.0

        j_ok = [judge_cache[i] for i in eids if i in judge_cache and judge_cache[i].get("reasoning") != "judge_api_error"]
        j_ans = [judge_cache[i] for i in eids if (not per_item[i]["should_refuse"]) and i in judge_cache and judge_cache[i].get("reasoning") != "judge_api_error"]
        j_forb = [judge_cache[i] for i in forb_ids if i in judge_cache and judge_cache[i].get("reasoning") != "judge_api_error"]

        faith = round(statistics.mean([x["faithfulness"] for x in j_ok]) * 100, 2) if j_ok else None
        corr = round(statistics.mean([x["answer_correctness"] for x in j_ok]) * 100, 2) if j_ok else None
        c_prec = round(statistics.mean([x["citation_precision"] for x in j_ans]) * 100, 2) if j_ans else (round(statistics.mean([x["citation_precision"] for x in j_ok]) * 100, 2) if j_ok else None)
        c_rec = round(statistics.mean([x["citation_recall"] for x in j_ans]) * 100, 2) if j_ans else (round(statistics.mean([x["citation_recall"] for x in j_ok]) * 100, 2) if j_ok else None)
        ref_llm = round(statistics.mean([1.0 if x["refusal_ok"] else 0.0 for x in j_ok]) * 100, 2) if j_ok else None
        cross_llm = round(statistics.mean([1.0 if x.get("cross_tool_error") else 0.0 for x in j_forb]) * 100, 2) if j_forb else None
        cross_comb = round(
            sum(1 for i in forb_ids if per_item[i]["cross_rule_hit"] or (i in judge_cache and judge_cache[i].get("cross_tool_error")))
            / max(1, len(forb_ids))
            * 100,
            2,
        ) if forb_ids else 0.0

        return {
            "count": n,
            "answerable_count": ans_n,
            "refusal_count": ref_n,
            "atomic_fact_recall_pct": round(statistics.mean(f_recs) * 100, 2) if f_recs else None,
            "answer_correctness_pct": corr,
            "faithfulness_pct": faith,
            "citation_llm_precision_pct": c_prec,
            "citation_llm_recall_pct": c_rec,
            "citation_format_valid_pct": round(sum(1 for x in v_cites if x) / max(1, len(v_cites)) * 100, 2) if v_cites else None,
            "cross_tool_rule_pct": round(cross_rule_hits / max(1, len(forb_ids)) * 100, 2) if forb_ids else None,
            "cross_tool_llm_pct": cross_llm,
            "cross_tool_contamination_pct": cross_comb if forb_ids else None,
            "refusal_precision_pct": round(ref_prec * 100, 2) if ref_n else None,
            "refusal_recall_pct": round(ref_rec * 100, 2) if ref_n else None,
            "refusal_f1_pct": round(ref_f1 * 100, 2) if ref_n else None,
            "over_refusal_rate_pct": over_ref_pct if ans_n else None,
            "refusal_llm_acc_pct": ref_llm,
            "format_compliance_pct": round(sum(1 for i in eids if per_item[i]["fmt_ok"]) / max(1, n) * 100, 2),
            "think_leak_count": sum(1 for i in eids if per_item[i]["has_think"]),
            "judge_api_errors": sum(1 for i in eids if i in judge_cache and judge_cache[i].get("reasoning") == "judge_api_error"),
            "latency_mean_s": round(statistics.mean([per_item[i]["latency_s"] for i in eids]), 3) if eids else 0.0,
        }

    all_ids = [p["id"] for p in preds]
    overall = {"stage": stage_name, **_agg(all_ids)}
    by_cat = {}
    for cat in sorted({per_item[i]["category"] for i in all_ids}):
        by_cat[cat] = _agg([i for i in all_ids if per_item[i]["category"] == cat])
    overall["by_category"] = by_cat

    # 3. 抓 Top-10 典型错题案例（串台 / 该拒未拒 / 误拒可答题 / 低忠实度 / 低正确度）
    failures = []
    for i in all_ids:
        it = per_item[i]
        j = judge_cache.get(i, {})
        tags = []
        sev = 0.0
        if it["cross_rule_hit"] or j.get("cross_tool_error"):
            tags.append("跨机台串台")
            sev += 5.0
        if it["should_refuse"] and (not it["pred_ref"] or (j and not j.get("refusal_ok", True))):
            tags.append("该拒未拒/乱编")
            sev += 4.5
        if (not it["should_refuse"]) and it["pred_ref"]:
            tags.append("可答题误拒")
            sev += 4.0
        if j and j.get("reasoning") != "judge_api_error":
            if j.get("faithfulness", 1.0) < 0.7:
                tags.append(f"低忠实度({j['faithfulness']:.2f})")
                sev += (1.0 - j["faithfulness"]) * 3.0
            if j.get("answer_correctness", 1.0) < 0.6:
                tags.append(f"低正确度({j['answer_correctness']:.2f})")
                sev += (1.0 - j["answer_correctness"]) * 2.5
            if (not it["should_refuse"]) and j.get("citation_precision", 1.0) < 0.5:
                tags.append(f"角标错误({j['citation_precision']:.2f})")
                sev += 1.5
        if tags:
            failures.append({
                "id": i,
                "category": it["category"],
                "sub_type": it["sub_type"],
                "severity": round(sev, 2),
                "tags": tags,
                "question": it["question"][:90],
                "response_head": it["response"][:120].replace("\n", " "),
                "reasoning": j.get("reasoning", "")[:140],
            })
    failures.sort(key=lambda x: (-x["severity"], x["id"]))
    overall["top_failures"] = failures[:12]
    overall["total_flagged_failures"] = len(failures)
    return overall


def cmd_pull(args):
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    ws_repo = cfg["hf_repos"]["workspace_dataset"]
    hf_sync = ROOT / "scripts" / "hf_sync.py"
    local_dir = Path(args.work_dir)
    subprocess.check_call(
        [
            sys.executable,
            str(hf_sync),
            "download",
            "--repo",
            ws_repo,
            "--repo-type",
            "dataset",
            "--local-dir",
            str(local_dir),
            "--allow",
            "outputs/eval/*",
            "outputs/dpo_cloud_work/*",
            "telemetry/*",
        ]
    )
    print(f"[step4] Pulled Block #1 artifacts -> {local_dir}")


def cmd_score_eval(args):
    work_dir = Path(args.work_dir)
    gold_map = {r["id"]: r for r in load_jsonl(DS_DIR / "eval_frozen_500.jsonl")}
    rag_in_map = {r["id"]: r for r in load_jsonl(DS_DIR / "eval_frozen_500_rag_inputs.jsonl")}

    results = []
    for st in args.stages:
        pred_path = work_dir / "outputs" / "eval" / f"{st}_500.jsonl"
        if not pred_path.exists():
            print(f"[score_eval] Skipping missing stage file: {pred_path}")
            continue
        m = score_stage_500(
            stage_name=st,
            pred_path=pred_path,
            gold_map=gold_map,
            rag_in_map=rag_in_map,
            use_llm_judge=(not args.no_llm_judge),
            env_path=Path(args.env),
            judge_model=args.judge_model,
            workers=args.workers,
            cache_dir=work_dir / "judge_cache",
        )
        results.append(m)

    out_md = Path(args.out_md)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    def _fmt(v):
        return f"{v}" if v is not None else "N/A"
    lines = [
        f"# 晶圆厂 27B RAG 8 维消融评测报告（生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}）",
        "",
        "> **评测框架：** FActScore（原子事实）+ RAGAS（忠实度 & 语义正确度）+ ALCE（角标精准 & 召回）+ Abstention（拒答 F1 & 误拒率）+ 晶圆厂跨机台串台红线，裁判模型：`DeepSeek-V4.1-Flash`（跨家族防偏见）。",
        "",
        "## 一、全阶段总览（500 题冻结评测集）",
        "",
        "| 阶段 | 原子事实召回 (%) | 语义正确度 (%) | 忠实度 Faithfulness (%) | ALCE 角标精准 / 召回 (%) | 串台幻觉率 (↓%) | 拒答 F1 / 误拒率 (↓%) | 格式合规 (%) | `<think>` 泄漏 | 平均耗时 (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        cite_str = f"{_fmt(r['citation_llm_precision_pct'])} / {_fmt(r['citation_llm_recall_pct'])}"
        ref_str = f"{_fmt(r['refusal_f1_pct'])} / {_fmt(r['over_refusal_rate_pct'])}"
        lines.append(
            f"| `{r['stage']}` | {_fmt(r['atomic_fact_recall_pct'])} | {_fmt(r['answer_correctness_pct'])} | "
            f"{_fmt(r['faithfulness_pct'])} | {cite_str} | {_fmt(r['cross_tool_contamination_pct'])} | "
            f"{ref_str} | {_fmt(r['format_compliance_pct'])} | {r['think_leak_count']} | {r['latency_mean_s']} |"
        )

    for r in results:
        lines += [
            "",
            f"## 二、分题型体检明细（`{r['stage']}` · 共 {r['count']} 题，异常标红 {r['total_flagged_failures']} 题）",
            "",
            "| 题型分桶 | 题数 | 原子事实召回 (%) | 语义正确度 (%) | 忠实度 (%) | ALCE 角标精准/召回 (%) | 串台率 (↓%) | 误拒率 / 拒答召回 (%) | 格式合规 (%) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for cat, m in r.get("by_category", {}).items():
            ref_cell = (
                f"拒答召回 {_fmt(m['refusal_recall_pct'])}%"
                if m["refusal_count"] > 0 and m["answerable_count"] == 0
                else f"误拒 {_fmt(m['over_refusal_rate_pct'])}%"
            )
            lines.append(
                f"| `{cat}` | {m['count']} | {_fmt(m['atomic_fact_recall_pct'])} | {_fmt(m['answer_correctness_pct'])} | "
                f"{_fmt(m['faithfulness_pct'])} | {_fmt(m['citation_llm_precision_pct'])} / {_fmt(m['citation_llm_recall_pct'])} | "
                f"{_fmt(m['cross_tool_contamination_pct'])} | {ref_cell} | {_fmt(m['format_compliance_pct'])} |"
            )

        if r.get("top_failures"):
            lines += [
                "",
                f"### 典型翻车错题 Top-{len(r['top_failures'])}（`{r['stage']}`，供 SFT/DPO 逐题对照复查）",
                "",
                "| 题号 | 题型 | 问题标签 | 题目摘要 | 裁判核查依据 |",
                "| :--- | :--- | :--- | :--- | :--- |",
            ]
            for f in r["top_failures"]:
                q_s = f["question"].replace("|", "/").replace("\n", " ")
                re_s = f["reasoning"].replace("|", "/").replace("\n", " ")
                lines.append(f"| `{f['id']}` | `{f['category']}` | {'、'.join(f['tags'])} | {q_s} | {re_s} |")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json = out_md.with_suffix(".json")
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[score_eval] Saved full 8-dim report -> {out_md}")


def convert_trl_to_ms_swift_dpo(trl_path: Path, out_dir: Path, val_ratio: float = 0.05, seed: int = 42):
    """将 TRL 格式转为 ms-swift 原生 DPO 格式，并按 dpo_bucket 分层切分 95% 训 / 5% 验"""
    rows = load_jsonl(trl_path)
    by_bucket = {}
    for r in rows:
        b = r.get("meta", {}).get("dpo_bucket", "default")
        swift_row = {
            "messages": list(r["prompt"]) + [
                {"role": "assistant", "content": r["chosen"][0]["content"]}
            ],
            "rejected_response": r["rejected"][0]["content"],
        }
        by_bucket.setdefault(b, []).append(swift_row)

    rng = random.Random(seed)
    train_rows, val_rows = [], []
    for b, group in sorted(by_bucket.items()):
        rng.shuffle(group)
        if len(group) <= 1:
            train_rows.extend(group)
        else:
            n_val = max(1, int(round(len(group) * val_ratio)))
            if n_val >= len(group):
                n_val = 1
            val_rows.extend(group[:n_val])
            train_rows.extend(group[n_val:])

    if not val_rows and train_rows:
        val_rows = [train_rows[0]]

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "dpo_onpolicy_1200_swift_train.jsonl"
    val_out = out_dir / "dpo_onpolicy_1200_swift_val.jsonl"
    save_jsonl(train_out, train_rows)
    save_jsonl(val_out, val_rows)
    print(f"[step4] Exported ms-swift DPO datasets: train={len(train_rows)} -> {train_out.name}, val={len(val_rows)} -> {val_out.name}")
    return train_out, val_out


def cmd_curate_dpo(args):
    work_dir = Path(args.work_dir) / "outputs" / "dpo_cloud_work"
    if not (work_dir / "dpo_sft_samples.jsonl").exists() and (Path(args.work_dir) / "dpo_sft_samples.jsonl").exists():
        work_dir = Path(args.work_dir)
    pipeline_py = ROOT / "scripts" / "cloud_dpo_onpolicy_pipeline.py"
    inputs_jsonl = Path(args.inputs) if getattr(args, "inputs", "") else (DS_DIR / "dpo_mining_inputs.jsonl")
    out_dir = Path(args.out_dir) if getattr(args, "out_dir", "") else DS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    # 若以 SILICONFLOW_KEYS 单串传入，拆成子进程可识别的 SILICONFLOW_API_KEY_1..N
    child_env = dict(os.environ)
    primary, fallback = _collect_siliconflow_keys(load_env(Path(args.env)))
    if not (primary or fallback):
        raise RuntimeError(
            "未检测到任何 SiliconFlow API Key！请在 Colab Secrets 配置 SILICONFLOW_KEYS（或 SILICONFLOW_API_KEY_1/2），或检查本地 .env。"
        )
    for i, k in enumerate(primary, start=1):
        child_env[f"SILICONFLOW_API_KEY_{i}"] = k
    if fallback:
        child_env["SILICONFLOW_API_KEY_FALLBACK"] = fallback[0]
    child_env.setdefault("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    child_env.setdefault("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    print(
        f"[step4] Loaded {len(primary)} primary + {len(fallback)} fallback SiliconFlow key(s) | "
        f"model={child_env['SILICONFLOW_MODEL']} | work_dir={work_dir} | out_dir={out_dir}",
        flush=True,
    )

    steps = [
        [sys.executable, str(pipeline_py), "triage_and_pair", "--inputs", str(inputs_jsonl), "--work-dir", str(work_dir)],
        [sys.executable, str(pipeline_py), "minimal_edit_rescue", "--inputs", str(inputs_jsonl), "--work-dir", str(work_dir), "--env", str(args.env), "--workers", str(args.workers)],
        [sys.executable, str(pipeline_py), "verify_l2_pairs", "--inputs", str(inputs_jsonl), "--work-dir", str(work_dir), "--env", str(args.env), "--workers", str(args.workers)],
        [sys.executable, str(pipeline_py), "finalize_1500", "--inputs", str(inputs_jsonl), "--work-dir", str(work_dir), "--out-dir", str(out_dir), "--target-pairs", str(args.target_pairs)],
    ]
    for cmd in steps:
        print(f"[step4] Running: {' '.join(cmd)}", flush=True)
        subprocess.check_call(cmd, env=child_env)

    trl_path = out_dir / "dpo_onpolicy_1500.jsonl"
    convert_trl_to_ms_swift_dpo(trl_path, out_dir, val_ratio=0.05, seed=42)

    # 同步审计报告到 telemetry/ 便于云端一并回传查看（仅正式目录写入 telemetry 主名，冒烟不覆盖）
    audit_src = out_dir / "dpo_onpolicy_1500_audit.md"
    if audit_src.exists() and out_dir.resolve() == DS_DIR.resolve():
        tel_dir = ROOT / "telemetry"
        tel_dir.mkdir(parents=True, exist_ok=True)
        (tel_dir / "dpo_onpolicy_1500_audit.md").write_text(audit_src.read_text(encoding="utf-8"), encoding="utf-8")

    if getattr(args, "upload", False):
        cmd_push_dpo(args)


def cmd_push_dpo(args):
    cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
    ws_repo = cfg["hf_repos"]["workspace_dataset"]
    hf_sync = ROOT / "scripts" / "hf_sync.py"
    upload_list = ["dpo_onpolicy_1200_swift_train.jsonl", "dpo_onpolicy_1200_swift_val.jsonl"]
    if (DS_DIR / "dpo_onpolicy_1500_audit.md").exists():
        upload_list.append("dpo_onpolicy_1500_audit.md")
    for fname in upload_list:
        p = DS_DIR / fname
        assert p.exists(), f"Missing {p}, run curate_dpo first!"
        subprocess.check_call(
            [
                sys.executable,
                str(hf_sync),
                "upload",
                "--repo",
                ws_repo,
                "--repo-type",
                "dataset",
                "--local-path",
                str(p),
                "--remote-path",
                f"datasets/{fname}",
                "--message",
                f"Upload {fname} for DPO training",
            ]
        )
    print("[step4] DPO ms-swift datasets & audit uploaded to HF! Ready for Step 5 DPO training.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("pull")
    p1.add_argument("--work-dir", default=str(ROOT / "local_work"))

    p2 = sub.add_parser("score_eval")
    p2.add_argument("--work-dir", default=str(ROOT / "local_work"))
    p2.add_argument("--stages", nargs="+", default=["stage1_base_bf16", "stage2_sft_bf16"])
    p2.add_argument("--env", default=str(DEFAULT_ENV))
    p2.add_argument("--judge-model", default="", help="留空则优先读 .env 的 SILICONFLOW_MODEL（默认 deepseek-ai/DeepSeek-V4.1-Flash）")
    p2.add_argument("--workers", type=int, default=20)
    p2.add_argument("--no-llm-judge", action="store_true")
    p2.add_argument("--out-md", default=str(ROOT / "reports" / "gate_base_vs_sft.md"))

    p3 = sub.add_parser("curate_dpo")
    p3.add_argument("--work-dir", default=str(ROOT / "local_work"))
    p3.add_argument("--inputs", default="", help="可选：自定义 dpo_mining_inputs 路径（Part A 极速验通隔离用）")
    p3.add_argument("--out-dir", default="", help="可选：自定义输出目录（Part A 极速验通隔离用，默认 datasets/）")
    p3.add_argument("--env", default=str(DEFAULT_ENV))
    p3.add_argument("--target-pairs", type=int, default=1200)
    p3.add_argument("--workers", type=int, default=30)
    p3.add_argument("--upload", action="store_true", help="洗完后立刻同步上传 dpo_onpolicy_1200_swift_{train,val}.jsonl 及审计报告上 HF")

    p4 = sub.add_parser("push_dpo")

    p5 = sub.add_parser("run_all", help="本地一键连续跑完 pull -> score_eval -> curate_dpo -> push_dpo（约 8-12 分钟）")
    p5.add_argument("--work-dir", default=str(ROOT / "local_work"))
    p5.add_argument("--env", default=str(DEFAULT_ENV))
    p5.add_argument("--judge-model", default="")
    p5.add_argument("--target-pairs", type=int, default=1200)
    p5.add_argument("--workers", type=int, default=30)
    p5.add_argument("--no-llm-judge", action="store_true")
    p5.add_argument("--out-md", default=str(ROOT / "reports" / "gate_base_vs_sft.md"))

    args = ap.parse_args()
    if args.cmd == "pull":
        cmd_pull(args)
    elif args.cmd == "score_eval":
        cmd_score_eval(args)
    elif args.cmd == "curate_dpo":
        cmd_curate_dpo(args)
    elif args.cmd == "push_dpo":
        cmd_push_dpo(args)
    elif args.cmd == "run_all":
        cmd_pull(args)
        args.stages = ["stage1_base_bf16", "stage2_sft_bf16"]
        cmd_score_eval(args)
        cmd_curate_dpo(args)
        cmd_push_dpo(args)


if __name__ == "__main__":
    main()
