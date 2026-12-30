#!/usr/bin/env python3
"""
Step 2 冒烟前 10 秒真实分词器长度核验
======================================
直接加载 Qwen/Qwen3.8-27B 真实 tokenizer（enable_thinking=False），
精确统计 sft_train_4500.jsonl 与 sft_val_200.jsonl 的真实 Token 长度分布，
确保 cutoff_len=6144 实现 0 条截断。
"""

import argparse
import json
from pathlib import Path
from transformers import AutoTokenizer


def inspect_file(tok, path: Path, cutoff: int) -> dict:
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    lens = []
    asst_lens = []
    for r in rows:
        msgs = r["messages"]
        try:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            full_text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            prompt_text = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        n_full = len(tok.encode(full_text, add_special_tokens=False))
        n_prompt = len(tok.encode(prompt_text, add_special_tokens=False))
        lens.append(n_full)
        asst_lens.append(max(1, n_full - n_prompt))

    s = sorted(lens)
    n = len(s)
    pct = lambda p: s[min(n - 1, int(n * p))]
    over_cutoff = sum(x > cutoff for x in lens)
    over_4608 = sum(x > 4608 for x in lens)
    over_5120 = sum(x > 5120 for x in lens)
    asst_ratio = sum(asst_lens) / max(1, sum(lens))
    return {
        "file": path.name,
        "count": n,
        "min": s[0],
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": s[-1],
        "over_4608": over_4608,
        "over_5120": over_5120,
        f"over_{cutoff}": over_cutoff,
        "assistant_token_share_pct": round(asst_ratio * 100, 2),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--cutoff", type=int, default=6144)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    rep = {
        "model": args.model,
        "cutoff_len": args.cutoff,
        "train": inspect_file(tok, Path(args.train), args.cutoff),
        "val": inspect_file(tok, Path(args.val), args.cutoff),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rep, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
