#!/usr/bin/env python3
"""
Step 3 云端纯 GPU 采样包装器（在 /content/venv_infer 中运行）
=============================================================
1. 在 250 题独立体检子集上跑贪婪解码（T=0.0），生成 diagnostic_300_outputs.jsonl 与 recommended_dpo_quotas.json
2. 在全部 2,251 题高难挖掘池上跑 vLLM 批量 On-Policy 采样（主池 N=4 / 防误拒钓鱼池 N=6）
   - 吸收 Qwen 业界实战经验：加入轻微 repetition_penalty=1.05 + min_p=0.05 防止高温复读
   - 支持断点续采（每 256 题落盘一次）
3. 采样完立即返回，所有 API 救济与 L2 裁判严格留在 Step 4 本地 0 CU 离线执行！
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_venv_bin}:{os.environ.get('PATH', '')}"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cloud_dpo_onpolicy_pipeline import diagnose_response, format_chat_prompt, load_jsonl, save_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Merged SFT BF16 local path")
    ap.add_argument("--inputs", required=True, help="Path to dpo_mining_inputs.jsonl")
    ap.add_argument("--work-dir", required=True, help="Output dir for diagnostic + raw samples")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--temperature", type=float, default=0.75)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--repetition-penalty", type=float, default=1.05)
    ap.add_argument("--min-p", type=float, default=0.05)
    ap.add_argument("--chunk-size", type=int, default=256)
    ap.add_argument("--target-pairs", type=int, default=1200)
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    items = load_jsonl(Path(args.inputs))
    diag_items = [r for r in items if r.get("is_diagnostic_300")]

    diag_out = work_dir / "diagnostic_300_outputs.jsonl"
    quotas_out = work_dir / "recommended_dpo_quotas.json"
    raw_out = work_dir / "dpo_sft_samples.jsonl"

    done_ids = set()
    if raw_out.exists():
        for r in load_jsonl(raw_out):
            done_ids.add(r["id"])

    need_diag = not (diag_out.exists() and quotas_out.exists())
    todo_items = [r for r in items if r["id"] not in done_ids]

    if not need_diag and not todo_items:
        print(f"[step3_dpo] Diagnostic and all {len(items)} samples already exist. Skipping GPU load!", flush=True)
        return

    from vllm import LLM, SamplingParams

    t0 = time.time()
    print(f"[step3_dpo] Loading vLLM model={args.model} max_model_len={args.max_model_len}...", flush=True)
    llm_kwargs = dict(
        model=args.model,
        tensor_parallel_size=1,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        dtype="bfloat16",
        enable_prefix_caching=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("limit_mm_per_prompt", None)
        llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    load_sec = round(time.time() - t0, 2)
    print(f"[step3_dpo] Model loaded in {load_sec}s.", flush=True)

    # ---- Phase 3A: 250-question SFT diagnostic ----
    diag_sec = 0.0
    if need_diag:
        td0 = time.time()
        print(f"[step3_dpo] Running greedy SFT diagnostic on {len(diag_items)} items...", flush=True)
        prompts = [format_chat_prompt(tok, it["messages"]) for it in diag_items]
        sp_diag = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
        outputs = llm.generate(prompts, sp_diag)

        err_cnt = Counter()
        by_cat_fail = Counter()
        by_cat_tot = Counter()
        diag_rows = []
        for it, out in zip(diag_items, outputs):
            reply = (out.outputs[0].text or "").strip()
            d = diagnose_response(it, reply)
            by_cat_tot[it["category"]] += 1
            if not d["is_clean"]:
                by_cat_fail[it["category"]] += 1
            for tag in d["error_tags"]:
                err_cnt[tag] += 1
            diag_rows.append({"id": it["id"], "category": it["category"], "sub_type": it["sub_type"], "reply": reply, "diag": d})

        save_jsonl(diag_out, diag_rows)

        target_pairs = int(args.target_pairs)
        tot_err = max(1, sum(err_cnt[k] for k in ("cross_tool_leak", "table_or_fact_error", "ghost_citation", "refusal_fail", "over_refusal")))
        raw_ref_share = err_cnt["refusal_fail"] / tot_err
        raw_over_share = err_cnt["over_refusal"] / tot_err

        q_over = max(int(round(target_pairs * 0.10)), min(int(round(target_pairs * 0.15)), int(round(target_pairs * max(0.10, raw_over_share * 1.2)))))
        q_ref = max(int(round(target_pairs * 0.25)), min(int(round(target_pairs * 0.34)), int(round(target_pairs * min(0.34, max(0.25, raw_ref_share * 1.1))))))
        q_ans = target_pairs - q_over - q_ref

        s_ct = max(1, err_cnt["cross_tool_leak"])
        s_tb = max(1, err_cnt["table_or_fact_error"])
        s_gc = max(1, err_cnt["ghost_citation"])
        s_sum = s_ct + s_tb + s_gc
        sub_ct = int(round(q_ans * (0.5 * (s_ct / s_sum) + 0.5 * 0.39)))
        sub_tb = int(round(q_ans * (0.5 * (s_tb / s_sum) + 0.5 * 0.28)))
        sub_gc = q_ans - sub_ct - sub_tb

        quotas = {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "diagnostic_n": len(diag_items),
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
        quotas_out.write_text(json.dumps(quotas, ensure_ascii=False, indent=2), encoding="utf-8")
        diag_sec = round(time.time() - td0, 2)
        print(f"[step3_dpo] Diagnostic done in {diag_sec}s -> {quotas_out}", flush=True)
        print(json.dumps(quotas, ensure_ascii=False, indent=2), flush=True)

    # ---- Phase 3B: 2,251-question On-Policy sampling (N=4 main, N=6 over-refusal) ----
    sample_sec = 0.0
    if todo_items:
        ts0 = time.time()
        by_n = {}
        for it in todo_items:
            n_val = int(it.get("sample_n", 4))
            by_n.setdefault(n_val, []).append(it)

        total_done = len(done_ids)
        with open(raw_out, "a", encoding="utf-8") as fout:
            for n_val, group in sorted(by_n.items()):
                print(
                    f"[step3_dpo] Sampling {len(group)} items with N={n_val}, T={args.temperature}, "
                    f"top_p={args.top_p}, rep_pen={args.repetition_penalty}, min_p={args.min_p}...",
                    flush=True,
                )
                sp = SamplingParams(
                    n=n_val,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    min_p=args.min_p,
                    repetition_penalty=args.repetition_penalty,
                    max_tokens=args.max_tokens,
                )
                for start in range(0, len(group), args.chunk_size):
                    chunk = group[start : start + args.chunk_size]
                    prompts = [format_chat_prompt(tok, it["messages"]) for it in chunk]
                    tc = time.time()
                    outs = llm.generate(prompts, sp)
                    for it, o in zip(chunk, outs):
                        samples = [(cand.text or "").strip() for cand in o.outputs]
                        row = {
                            "id": it["id"],
                            "category": it["category"],
                            "sub_type": it["sub_type"],
                            "sample_n": n_val,
                            "samples": samples,
                        }
                        fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                    fout.flush()
                    total_done += len(chunk)
                    print(f"[step3_dpo] Progress: {total_done}/{len(items)} items (chunk {time.time()-tc:.1f}s)", flush=True)
        sample_sec = round(time.time() - ts0, 2)

    timing = {
        "model": args.model,
        "load_sec": load_sec,
        "diag_sec": diag_sec,
        "sample_sec": sample_sec,
        "total_items": len(items),
        "newly_sampled": len(todo_items),
    }
    (work_dir / "dpo_sample_timing.json").write_text(json.dumps(timing, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step3_dpo] ALL DONE -> {raw_out} | timing={json.dumps(timing)}", flush=True)


if __name__ == "__main__":
    main()
