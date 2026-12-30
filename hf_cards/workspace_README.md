---
language:
  - zh
  - en
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
tags:
  - semiconductor
  - wafer-fab
  - rag
  - sft
  - dpo
  - on-policy-dpo
  - quantization-calibration
  - vllm-benchmark
  - qwen
  - industrial-ai
pretty_name: Semiconductor Fab RAG 27B SFT, On-Policy DPO, Eval & Telemetry Workspace
---

# semi-rag-qwen38-27b-workspace

**Clean Datasets, Document-Isolated 500-Q Benchmark, 4-Round vLLM Stress Results & Single A100-80GB Telemetry Logs**

- **Full Code, Data Cleaning & Training Repo**: [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune)
- **Production 4-bit Model (`25.00 GiB`)**: [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
- **LoRA Adapters (`4.78 GiB`)**: [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)
- **FP8 Dynamic Model (`33.48 GiB`)**: [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)

## Dataset Inventory (`datasets/`)

All training and evaluation sets obey **strict document-level isolation** (`kb_train` 546 docs vs `kb_eval_frozen` 140 unseen docs split by OEM equipment model):

| File | Samples | Avg Chars | Purpose |
| :--- | ---: | ---: | :--- |
| `datasets/sft_train_4500.jsonl` | 4,500 | 5,304 | Stage 2 SFT train set (85% semiconductor fab RAG + 15% general replay, 0 truncation at 6,144) |
| `datasets/sft_val_200.jsonl` | 200 | 5,046 | Stage 2 SFT validation & best-checkpoint selection set |
| `datasets/dpo_mining_inputs.jsonl` | 2,251 | 6,014 | Hard on-policy mining prompts (0 SFT / Eval overlap) for SFT self-sampling |
| `datasets/dpo_onpolicy_1200_swift_train.jsonl` | 1,005 | 6,294 | 4-pool curated high-purity On-Policy DPO training pairs (ms-swift format) |
| `datasets/dpo_onpolicy_1200_swift_val.jsonl` | 65 | 6,294 | On-Policy DPO validation pairs |
| `datasets/eval_frozen_500_rag_inputs.jsonl` | 500 | 7,304 | Frozen 500-Q RAG inference inputs (`A:199 / B:124 / C:102 / D:75`) |
| `datasets/eval_frozen_500.jsonl` | 500 | 286 | Reference gold answers, atomic facts, cross-tool blacklists & abstention labels |
| `datasets/calib_128.jsonl` | 128 | 6,920 | Stratified long-context calibration set for domain-calibrated W4A16 GPTQ |
| `datasets/vllm_bench_200.jsonl` | 200 | 6,704 | Fixed long-prompt concurrency benchmark set (`c=1, 4, 8, 16, 32`) |

## Additional Reproducibility Artifacts
- `outputs/eval/`: Raw deterministic (`T=0.0`) 500-question model generations across all 6 stages (`stage1_base_bf16`, `stage1b_base_w4a16`, `stage2_sft_bf16`, `stage3_dpo_bf16`, `stage4a_dpo_fp8`, `stage4b_dpo_w4a16`).
- `outputs/bench/`: Raw 4-round vLLM concurrency JSONs and server logs (`round1_dpo_bf16_baseline`, `round2_w4a16_default`, `round3_w4a16_engine_opt`, `round4_w4a16_mtp_opt`).
- `telemetry/`: Full NVIDIA A100-80GB time-series VRAM/utilization/power logs and training curves (`.png`).

## Download via CLI

```bash
hf download jklhlil/semi-rag-qwen38-27b-workspace --repo-type dataset --local-dir ./semi_work
```
