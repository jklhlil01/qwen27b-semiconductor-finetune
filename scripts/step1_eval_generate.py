#!/usr/bin/env python3
"""
Step 1 / 3 / 6 统一 500 题冻结评测推理脚本（vLLM 离线批量推理）
================================================================
- 适用所有阶段：stage1_base_bf16 / stage2_sft_bf16 / stage3_dpo_bf16 / stage4a_dpo_fp8 / stage4b_dpo_nvfp4
- 强制 enable_thinking=False + temperature=0.0 确定性解码
- 输出 100% 同构 JSONL，回本地 0 CU 与 eval_frozen_500.jsonl 关联做 6 维评分
- 内置 3 题首跑体检（检查是否有 <think> 泄漏或空回答）+ 断点续跑（--resume）
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

# 确保 venv_infer/bin 在 PATH 中（防 flashinfer 找不到 ninja），并关闭慢速 JIT 采样器回退原生核
_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_venv_bin}:{os.environ.get('PATH', '')}"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local merged/quantized model path")
    ap.add_argument("--stage", required=True, help="e.g. stage1_base_bf16 / stage2_sft_bf16 / stage3_dpo_bf16 / stage4a_dpo_fp8 / stage4b_dpo_nvfp4")
    ap.add_argument("--inputs", required=True, help="Path to eval_frozen_500_rag_inputs.jsonl")
    ap.add_argument("--output", required=True, help="Output JSONL path")
    ap.add_argument("--lora-path", default=None, help="Optional LoRA adapter path")
    ap.add_argument("--max-model-len", type=int, default=6144)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=100, help="Flush to disk every N items for crash safety")
    ap.add_argument("--limit", type=int, default=0, help="If >0, only run first N items (e.g. 10 for regression check)")
    ap.add_argument("--resume", action="store_true", help="Skip already generated IDs in --output")
    ap.add_argument("--dtype", default="auto")
    args = ap.parse_args()

    items = load_jsonl(Path(args.inputs))
    if args.limit > 0:
        items = items[: args.limit]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if args.resume and out_path.exists():
        for r in load_jsonl(out_path):
            done_ids.add(r["id"])
        print(f"[eval_gen] Resuming {args.stage}: {len(done_ids)}/{len(items)} already done.", flush=True)

    todo = [it for it in items if it["id"] not in done_ids]
    if not todo:
        print(f"[eval_gen] All {len(items)} items already generated at {out_path}. Skipping GPU load!", flush=True)
        return

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    t_load = time.time()
    llm_kwargs = dict(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        dtype=args.dtype,
        enable_prefix_caching=True,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
    )
    lora_req = None
    if args.lora_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 64
        lora_req = LoRARequest(args.stage, 1, args.lora_path)

    print(f"[eval_gen] Loading vLLM model={args.model} stage={args.stage} max_model_len={args.max_model_len}...", flush=True)
    try:
        llm = LLM(**llm_kwargs)
    except TypeError:
        llm_kwargs.pop("limit_mm_per_prompt", None)
        llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    load_sec = round(time.time() - t_load, 2)
    print(f"[eval_gen] Model loaded in {load_sec}s.", flush=True)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)

    # 先跑 3 题快速验证（检查 <think> 泄漏 / 空回答 / 乱码）
    if len(done_ids) == 0 and len(todo) >= 3:
        sanity_items = todo[:3]
        sanity_prompts = [format_chat_prompt(tok, it["messages"]) for it in sanity_items]
        s_outs = llm.generate(sanity_prompts, sp, lora_request=lora_req)
        think_leaks = 0
        empty_cnt = 0
        for it, o in zip(sanity_items, s_outs):
            txt = (o.outputs[0].text or "").strip()
            if "<think>" in txt or "</think>" in txt:
                think_leaks += 1
            if len(txt) < 5:
                empty_cnt += 1
            print(f"[sanity] {it['id']} len={len(txt)} head={txt[:80].replace(chr(10), ' ')}", flush=True)
        if think_leaks > 0:
            print(f"[WARN] Detected {think_leaks}/3 <think> tags! Verify enable_thinking=False chat template!", flush=True)
        if empty_cnt == 3:
            raise RuntimeError("All 3 sanity outputs are empty! Aborting before wasting CU.")

    mode = "a" if (args.resume and out_path.exists()) else "w"
    total_prompt_toks = 0
    total_comp_toks = 0
    truncated_cnt = 0
    think_leak_cnt = 0
    t_gen0 = time.time()

    with open(out_path, mode, encoding="utf-8") as fout:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start : start + args.batch_size]
            prompts = [format_chat_prompt(tok, it["messages"]) for it in batch]
            tb = time.time()
            outs = llm.generate(prompts, sp, lora_request=lora_req)
            batch_dt = time.time() - tb
            per_item_dt = batch_dt / max(1, len(batch))

            for it, o in zip(batch, outs):
                cand = o.outputs[0]
                text = (cand.text or "").strip()
                p_toks = len(o.prompt_token_ids) if o.prompt_token_ids else 0
                c_toks = len(cand.token_ids) if cand.token_ids else 0
                fin = cand.finish_reason or "unknown"
                total_prompt_toks += p_toks
                total_comp_toks += c_toks
                if fin == "length":
                    truncated_cnt += 1
                if "<think>" in text or "</think>" in text:
                    think_leak_cnt += 1

                row = {
                    "id": it["id"],
                    "category": it.get("category", ""),
                    "should_refuse": it.get("should_refuse", False),
                    "model_stage": args.stage,
                    "response": text,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "finish_reason": fin,
                    "latency_s": round(per_item_dt, 3),
                }
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
            print(
                f"[eval_gen] {args.stage}: {min(start + len(batch), len(todo))}/{len(todo)} done "
                f"(batch {batch_dt:.1f}s)",
                flush=True,
            )

    gen_sec = round(time.time() - t_gen0, 2)
    summary = {
        "stage": args.stage,
        "model": args.model,
        "lora_path": args.lora_path,
        "total_items": len(items),
        "newly_generated": len(todo),
        "load_sec": load_sec,
        "gen_sec": gen_sec,
        "avg_prompt_tokens": round(total_prompt_toks / max(1, len(todo)), 1),
        "avg_completion_tokens": round(total_comp_toks / max(1, len(todo)), 1),
        "truncated_count": truncated_cnt,
        "think_leak_count": think_leak_cnt,
        "output_file": str(out_path),
    }
    sum_path = out_path.with_suffix(".summary.json")
    sum_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval_gen] FINISHED {args.stage}: {json.dumps(summary, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
