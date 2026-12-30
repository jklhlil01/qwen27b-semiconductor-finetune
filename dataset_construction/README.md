# Stage 2: Zero-Leakage 6-Dataset Synthesis & 5-Pool On-Policy DPO Curation

This directory contains the synthesis, verification, purification, and packaging scripts for all **6 core datasets** powering `Qwen/Qwen3.8-27B` semiconductor fab fine-tuning, alignment, quantization, and benchmarking.

> All final clean `.jsonl` datasets (`81.71 MB`) are hosted on Hugging Face Hub:
> [`jklhlil/semi-rag-qwen38-27b-workspace`](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace)

## Core Design Principles

1. **Physical 3-Pool Zero-Leakage Isolation**: `kb_train` (546 docs) and `kb_eval_frozen` (140 unseen OEM models/SOPs) have zero document overlap. Inside `kb_train`, chunks are partitioned with 0% overlap into `sft_seed` (60%) and `dpo_seed` (40%).
2. **Zero Train/Serve Skew**: All RAG `user` contexts are 100% authentic retrieved chunks preserving raw HTML `<table>` / `rowspan` markup and real paginated vs pageless `loc` anchors — never synthetic mock paragraphs.
3. **Mathematically Zero Ghost Citations**: Single-pass seed authoring emits placeholder citations `[G1]/[G2]` using only the gold chunk(s), which are deterministically remapped to real `[1]..[K]` positions after offline distractor shuffling.
4. **Zero-Human-Review Automated QC Funnels**: Deterministic Layer-1 hard gates + 5-Dim Error Radar + cross-family LLM-as-a-Judge (`DeepSeek-V4.1-Flash`) + local `BAAI/bge-m3` semantic deduplication.

## Dataset Inventory & Construction Pipelines

| Dataset | File (on HF Workspace) | Samples | Key Construction Highlights |
| :--- | :--- | ---: | :--- |
| **1. Domain RAG SFT** | `sft_train_4500.jsonl` (+ `sft_val_200.jsonl`) | 4,000 domain (+ 700 replay → 4,500/200) | 45% normal / 25% L1–L4 cross-tool / 15% refusal / 15% hetero; `31.7%` HTML `<table>` (`10.1%` `rowspan`); dynamic `K∈{1..6}` with `90.2%` of B-bucket gold chunks NOT in `[1]` |
| **2. General Replay** | Merged at 15% into `sft_train_4500` | 700 (ZH 70% / EN 30%) | `Magpie-Qwen2-Pro-ZH`, `hfl/stem_zh` (physics/chem), `COIG-CQIA`, `smoltalk`; strict 0 semiconductor keyword overlap; 100% verified Markdown tables in structured bucket; BGE-M3 dedup (`cos>0.88`) |
| **3A. DPO Mining Pool** | `dpo_mining_inputs.jsonl` | 2,251 | `3,028 → 2,251` via Layer-A 10-dim hard purge (-378) + 100% Layer-B DeepSeek audit (-399); includes `C3` knowledge-conflict bait; 0 SFT/Eval overlap |
| **3B. 5-Pool On-Policy DPO** | `dpo_onpolicy_1200_swift_train/val.jsonl` | 1,005 + 65 | Curated from 9,600 real SFT rollouts across **5 pools**: `Pool A1` (86 on-policy fails), `Pool A2` (43 minimal-edit rescues), `Pool B` (42 self-sampling disagreements), `Pool C` (313 refusal left wall), `Pool D` (533 minimal-edit laser pairs for P0 faults), `Pool E` (53 refusal right wall). `96.0%` SFT-native `chosen`, median length ratio `1.000` |
| **4. Frozen Benchmark** | `eval_frozen_500*.jsonl` | 500 | 100% unseen `kb_eval_frozen` docs; `A_normal` (199) / `B_cross_tool_hard` (124) / `C_refusal_trap` (102) / `D_hetero_vague` (75); untouched real Top-5 RAG contexts across 29,513 chunks |
| **5. W4A16 Calibration** | `calib_128.jsonl` | 128 | Stratified from `rerank=True` long-context slices (`calib_seq_len=4096`) to hold 4-bit quantization loss `<1%` |
| **6. vLLM Stress Bench** | `vllm_bench_200.jsonl` | 200 | Stratified `rerank=True` short/medium/long + answerable/refusal prompts for `c=1..32` benchmarking |

## Quick Setup

```bash
cp dataset_construction/.env.example dataset_construction/.env
# Fill in your OpenAI-compatible Teacher / Judge API keys in .env
```

See [docs/03_dataset_overview.md](../docs/03_dataset_overview.md) and [docs/04_dpo_curation_methodology.md](../docs/04_dpo_curation_methodology.md) for full statistical audits and theoretical references (*FactTune*, *Smaug/DPO-Positive*, *Iterative RPO*, *Tülu 3*).
