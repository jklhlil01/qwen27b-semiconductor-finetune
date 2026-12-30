---
pretty_name: SemiFab-27B — Semiconductor Wafer Fab SFT, 5-Pool On-Policy DPO, Frozen Eval & Quantization Dataset Suite
language:
  - zh
  - en
license: apache-2.0
task_categories:
  - question-answering
  - text-generation
size_categories:
  - 1K<n<10K
tags:
  - semiconductor
  - wafer-fab
  - rag
  - sft
  - dpo
  - on-policy-dpo
  - rpo
  - quantization-calibration
  - w4a16
  - vllm-benchmark
  - qwen
  - industrial-ai
  - equipment-troubleshooting
configs:
  - config_name: sft
    default: true
    data_files:
      - split: train
        path: datasets/sft_train_4500.jsonl
      - split: validation
        path: datasets/sft_val_200.jsonl
  - config_name: dpo_pairs
    data_files:
      - split: train
        path: datasets/dpo_onpolicy_1200_swift_train.jsonl
      - split: validation
        path: datasets/dpo_onpolicy_1200_swift_val.jsonl
  - config_name: eval_frozen_gold
    data_files:
      - split: test
        path: datasets/eval_frozen_500.jsonl
  - config_name: eval_frozen_inputs
    data_files:
      - split: test
        path: datasets/eval_frozen_500_rag_inputs.jsonl
  - config_name: dpo_mining_pool
    data_files:
      - split: train
        path: datasets/dpo_mining_inputs.jsonl
  - config_name: quant_calib_128
    data_files:
      - split: train
        path: datasets/calib_128.jsonl
  - config_name: vllm_bench_200
    data_files:
      - split: test
        path: datasets/vllm_bench_200.jsonl
---

# SemiFab-27B: Semiconductor Wafer Fab SFT, On-Policy DPO, Frozen Eval & Quantization Dataset Suite

> **A zero-leakage, production-grade bilingual (ZH/EN) dataset suite engineered for fine-tuning, aligning, quantizing, and benchmarking `Qwen/Qwen3.8-27B` on semiconductor wafer fab equipment troubleshooting RAG.**

- **GitHub Code, Cleaning & Training Pipeline**: [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune)
- **Hugging Face Collection (Full Suite)**: [Qwen3.8-27B Semiconductor Wafer Fab Suite](https://huggingface.co/collections/jklhlil/qwen38-27b-semiconductor-wafer-fab-suite-6b34e639032e0d3ab826884e)
- **Production 4-bit Model (`25.00 GiB`, `3.73×` vLLM Speedup)**: [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
- **SFT + DPO LoRA Adapters (`4.78 GiB`)**: [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)
- **FP8 Dynamic Fallback Model (`33.48 GiB`)**: [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)

---

## Quick Load (`datasets` Python API)

All **7 subsets** are explicitly configured for instant **Hugging Face Dataset Viewer** browsing and one-line loading via `datasets.load_dataset`:

```python
from datasets import load_dataset

# 1. Stage 2 LoRA SFT (4,500 train + 200 val; 85% semiconductor fab RAG + 15% general replay)
sft = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "sft")

# 2. Stage 3 5-Pool On-Policy DPO Preference Pairs (1,005 train + 65 val; ms-swift format)
dpo = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "dpo_pairs")

# 3. Document-Isolated 500-Question Benchmark (Gold Answers & Untouched Top-5 RAG Inputs)
eval_gold = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "eval_frozen_gold", split="test")
eval_inputs = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "eval_frozen_inputs", split="test")

# 4. Purified On-Policy DPO Hard Mining Pool (2,251 prompts, 0 SFT/Eval overlap)
mining = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "dpo_mining_pool", split="train")

# 5. Domain-Calibrated W4A16 GPTQ Calibration Set (128 long-context fab samples)
calib = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "quant_calib_128", split="train")

# 6. Fixed Long-Context vLLM Concurrency Benchmark Prompts (200 prompts)
bench = load_dataset("jklhlil/semi-rag-qwen38-27b-workspace", "vllm_bench_200", split="test")
```

Or download the entire workspace (including 6-stage raw eval outputs, 4-round vLLM JSONs, and A100 telemetry logs):

```bash
hf download jklhlil/semi-rag-qwen38-27b-workspace --repo-type dataset --local-dir ./semi_work
```

---

## Dataset Inventory & Subset Configs

| Config Name | Splits & Rows | File Path | Avg Chars (`P50 / Max`) | Core Purpose |
| :--- | :--- | :--- | :---: | :--- |
| **`sft`** *(default)* | `train`: 4,500<br>`validation`: 200 | `datasets/sft_train_4500.jsonl`<br>`datasets/sft_val_200.jsonl` | 5,304 (`4,628 / 13,571`)<br>5,046 (`4,700 / 13,030`) | **85% Semiconductor Fab RAG + 15% General STEM Replay**, 0 truncation at `cutoff_len=6144` |
| **`dpo_pairs`** | `train`: 1,005<br>`validation`: 65 | `datasets/dpo_onpolicy_1200_swift_train.jsonl`<br>`datasets/dpo_onpolicy_1200_swift_val.jsonl` | 6,294 (`5,703 / 13,209`)<br>6,294 (`5,876 / 13,084`) | **5-Pool On-Policy DPO+RPO** preference pairs (`96.0%` SFT-native `chosen`, median len ratio `1.000`) |
| **`dpo_mining_pool`** | `train`: 2,251 | `datasets/dpo_mining_inputs.jsonl` | 6,014 (`5,438 / 12,619`) | 100% Layer-A + Layer-B audited hard mining prompts (`0` SFT/Eval overlap) for SFT self-sampling |
| **`eval_frozen_gold`** | `test`: 500 | `datasets/eval_frozen_500.jsonl` | 286 (`277 / 596`) | Hold-out gold answers, atomic facts, cross-tool blacklists & abstention labels (`A:199 / B:124 / C:102 / D:75`) |
| **`eval_frozen_inputs`** | `test`: 500 | `datasets/eval_frozen_500_rag_inputs.jsonl` | 7,304 (`7,000 / 14,196`) | Untouched real full-KB (`29,513` chunks) Top-5 RAG XML inputs for fair cross-stage `T=0.0` evaluation |
| **`quant_calib_128`** | `train`: 128 | `datasets/calib_128.jsonl` | 6,920 (`7,428 / 10,093`) | Stratified `rerank=True` long-context calibration set for W4A16 GPTQ (`calib_seq_len=4096`) |
| **`vllm_bench_200`** | `test`: 200 | `datasets/vllm_bench_200.jsonl` | 6,704 (`6,364 / 12,644`) | Stratified `rerank=True` short/medium/long + answerable/refusal prompts for `c=1..32` vLLM stress testing |

---

## How These Datasets Were Constructed (Engineering Methodology)

Every subset obeys four non-negotiable engineering principles: **(1) Physical Zero-Leakage Isolation**, **(2) Zero Train/Serve Skew** (100% authentic retrieved HTML `<table>`/`rowspan` chunks), **(3) Mathematically Zero Ghost Citations**, and **(4) Automated Zero-Human-Review Quality Funnels**.

### 1. Physical 3-Pool Corpus Isolation (`3,004 → 686` Core Documents)
- **Two-Round Lossless Cleaning**: Starting from 3,004 public files (`3.98 GB`, 15 formats: OEM equipment manuals, university/national-lab cleanroom SOPs, SEMI standards, FDC/yield surveys, fab wikis, office tables), magic-byte validation + global SHA-256 deduplication + two-round filtering distilled **686 high-SNR core documents (`535.53 MB`)** with zero corruption and zero duplicates.
- **Model-Level Equipment-Family Split**: OEM manuals were partitioned **by equipment model within each equipment family** (e.g., training on `Edwards EPX` while freezing `Edwards QDP` and `Leybold DRYVAC`), creating strictly disjoint pools:
  - `kb_train` (**546 documents, 79.6%**): further partitioned with **0% chunk overlap** into `sft_seed` (60%) and `dpo_seed` (40%).
  - `kb_eval_frozen` (**140 unseen documents, 20.4%**): permanently locked for `eval_frozen_500`.
- **Heterogeneous Citation Anchors**: Every document is tagged with its native anchor type (`page_num` for PDFs/PPTs, `section_heading` for MDs/HTMLs/DOCXs, `sheet_row` for XLSXs).

### 2. Domain RAG SFT (`4,000` Samples) + General Replay (`700` Samples) → `sft` (`4,500 / 200`)
- **Single-Pass Seed Authoring & Deterministic Citation Remapping**: The author model sees *only* the gold seed chunk(s) once and outputs placeholder tags **`[G1]` / `[G2]`** (and `{{RETRIEVED_SUMMARY}}` for refusals). After real hybrid retrieval (`kw=0.45 / vec=0.55 / thr=0.10` + `BGE-Reranker-v2-m3`) and offline shuffling, placeholders are deterministically remapped to real `[1]..[K]` positions — mathematically guaranteeing **0 ghost citations**.
- **Real Complex Layouts & Anti-Position-Bias**:
  - Covers **468 unique `kb_train` docs** across `A` Normal (`45%`), `B` Cross-Tool Hard Distractors (`25%`), `C` Refusal Traps (`15%`), and `D` Multi-Doc/Pageless (`15%`).
  - **31.7%** contain raw HTML `<table>` (`10.1%` complex `rowspan`); paginated vs pageless `loc` ratio (`42.5% / 57.5%`) mirrors the real corpus.
  - Dynamic chunk count $K \in \{1..6\}$ with **L1–L4 Hard Distractors** (cross-brand, sibling model, same tool different alarm, industry report bait) placed at `[1]`: **64.6% of all gold chunks** (and **90.2% in B-bucket**) are *not* in position `[1]`.
- **3-Layer Automated QC Funnel**: Layer-1 deterministic rules (`96.63%` pass) → 5-Dim Error Radar (`4.5%` high-risk suspects) → Layer-2 targeted cross-family Judge (`DeepSeek-V4.1-Flash`).
- **General Anti-Forgetting Replay (`700` samples, 15% mix)**: 70% ZH / 30% EN STEM & engineering corpora (`Magpie-Qwen2-Pro-Chinese`, `hfl/stem_zh_instruction`, `COIG-CQIA`, `smoltalk`), strictly **0 semiconductor keyword overlap**, independent neutral system prompt, **100% verified Markdown tables** in the structured bucket, and `BAAI/bge-m3` dedup (`cos > 0.88`).

### 3. 5-Pool On-Policy DPO (`2,251` Mining Pool → `1,070` Zero-Noise Pairs)
- **Purified Hard Mining Pool (`3,028 → 2,251`)**: Sampled exclusively from `dpo_seed` (`0` SFT/Eval overlap), dual `BGE-M3` deduplicated, featuring **Knowledge-Conflict Bait (`C3`)** to catch pretraining-memory hallucinations. Every item passed **Layer-A 10-dim rule purge (-378)** AND **100% Layer-B DeepSeek auditing (-399)**, eliminating all false-refusal leaks.
- **SFT Self-Sampling (`9,600` Real Rollouts) → 5-Pool Surgical Curation**:
  - **`96.0%`** (`1,027 / 1,070`) of `chosen` responses originate from **SFT's own distribution**, with **median `chosen/rejected` length ratio = `1.000`** (zero length bias):

| Pool | Pairs | Share | Median Len Ratio | Targeted Industrial Failure Mode |
| :--- | :---: | :---: | :---: | :--- |
| **`Pool A1` (Pure On-Policy L1 Fails)** | 86 | 8.0% | `1.007` | Real SFT rollouts failing cross-tool, atomic-fact, citation, or refusal checks |
| **`Pool A2` (Minimal-Edit Rescue)** | 43 | 4.0% | `1.014` | Hard queries where all SFT rollouts failed → minimal-edit critique & revise |
| **`Pool B` (Self-Sampling Disagreement)** | 42 | 3.9% | `0.998` | Double-blind symmetric A/B judge catching SFT's adjacent-row/number contradictions |
| **`Pool C` (Refusal Left Wall `B2`)** | 313 | 29.3% | `1.472` | Enforces strict first-sentence refusal on `C1–C4` traps (prevents fabrication) |
| **`Pool D` (Minimal-Edit Laser Pairs)** | 533 | 49.8% | **`1.000`** | 88–95% identical to SFT's own correct output vs single-point P0 faults (adjacent table row swap, 10× magnitude/pin/thread flip, `[k+1]` ghost citation, cross-tool leak); designed for `rpo_alpha=0.25` |
| **`Pool E` (Refusal Right Wall `B3`)** | 53 | 5.0% | `1.117` | Partial-answerable & messy tables that *must not* be refused (prevents cowardice) |

All `1,070` pairs passed a **full-context zero-truncation L2 double-blind gate** (`chosen_pass == True AND rejected_has_real_error == True AND margin >= 4`).

---

## 中文核心摘要

本数据集仓是 **单卡 NVIDIA A100-80GB `Qwen3.8-27B` 半导体晶圆厂微调与加速全链路** 的完整开放数据与实验证据库，已配置标准多子集 `configs`，支持上方 **Dataset Viewer 在线预览/筛选** 及 `load_dataset` 一行加载：

- **`sft`（`4,500` 训 / `200` 验）**：由 4,000 条晶圆厂领域 RAG SFT（含 `31.7%` 原生 HTML 表格、`10.1%` `rowspan`、L1–L4 跨机台硬干扰前置且 B 类 `90.2%` 金种子不在 `[1]`、Single-Pass `[G1]/[G2]` 确定性重映射保证 0 假角标）与 700 条中英 7:3 理工通用防遗忘回放（零半导体词重叠）按 `85:15` 混洗切分。
- **`dpo_pairs`（`1,005` 训 / `65` 验）**：基于 `dpo_mining_pool`（2,251 条 100% 净化高难挖掘池）由 SFT 自采样 `9,600` 条真实回答经 **五路精洗（Pool A1 / A2 / B / C 拒答左墙 / D 四类最小编辑激光对 / E 拒答右墙）** 产出，`96.0%` `chosen` 来自 SFT 原分布，长度比中位数 `1.000`。
- **`eval_frozen_gold` & `eval_frozen_inputs`（`500` 题）**：严格来自 140 份按 OEM 型号物理隔离的未见文档（`A:199 / B:124 / C:102 / D:75`），零训练泄露。
- **`quant_calib_128`（`128` 条）& `vllm_bench_200`（`200` 条）**：从 `rerank=True` 真实长上下文子集分层抽取，用于 W4A16 GPTQ 校准（保 48 层 `linear_attn` 为 BF16）与 4 轮 vLLM 并发压测。

---

## Additional Reproducibility Artifacts in This Repository
- `outputs/eval/`: Deterministic (`T=0.0`) 500-question raw model generations across all 6 stages (`stage1_base_bf16`, `stage1b_base_w4a16`, `stage2_sft_bf16`, `stage3_dpo_bf16`, `stage4a_dpo_fp8`, `stage4b_dpo_w4a16`).
- `outputs/bench/`: Raw 4-round vLLM concurrency JSONs and server logs (`round1_dpo_bf16_baseline`, `round2_w4a16_default`, `round3_w4a16_engine_opt`, `round4_w4a16_mtp_opt`).
- `telemetry/`: Single NVIDIA A100-80GB VRAM/utilization/power time-series logs and training curves (`.png`).

## Citation

```bibtex
@misc{qwen27b_semiconductor_finetune_2026,
  title        = {SemiFab-27B: End-to-End Semiconductor Wafer Fab Dataset Suite, Post-Training, Hybrid-Attention W4A16 Quantization, and vLLM Acceleration on a Single A100-80GB},
  author       = {jklhlil01},
  year         = {2026},
  howpublished = {\url{https://github.com/jklhlil01/qwen27b-semiconductor-finetune}},
  note         = {Dataset available at https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace}
}
```
