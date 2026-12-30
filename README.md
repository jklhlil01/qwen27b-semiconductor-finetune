<div align="center">

<img src="assets/social_preview.png" alt="Qwen27B Semiconductor Fine-Tuning on Single A100-80GB Banner" width="100%"/>

# Qwen27B Semiconductor Fine-Tuning (`qwen27b-semiconductor-finetune`)

**End-to-End Semiconductor Wafer Fab LLM Dataset Engineering, Post-Training & Inference Acceleration on a Single NVIDIA A100-80GB**  
*2-Round Data Cleaning · Zero-Leakage 6-Dataset Synthesis · 5-Pool On-Policy DPO+RPO · LoRA SFT · Hybrid-Attention W4A16 GPTQ · vLLM 3.73× Speedup*

[**English**](README.md) | [**简体中文**](README_CN.md) | [**AI Crawler Summary (`llms.txt`)**](llms.txt)

[![HF Model W4A16](https://img.shields.io/badge/🤗%20Model-W4A16%20(25%20GiB)-FFD21E?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
[![HF Adapters](https://img.shields.io/badge/🤗%20LoRA-SFT%20%2B%20DPO%20Adapters-blue?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)
[![HF Model FP8](https://img.shields.io/badge/🤗%20Model-FP8%20Dynamic-8A2BE2?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)
[![HF Dataset](https://img.shields.io/badge/🤗%20Dataset-Workspace%20%26%20Logs-10B981?style=for-the-badge)](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=for-the-badge)](LICENSE)

</div>

---

## Executive Summary

**`qwen27b-semiconductor-finetune`** is a fully reproducible, production-verified engineering pipeline that adapts **`Qwen/Qwen3.8-27B`** into a high-precision **semiconductor wafer fab equipment troubleshooting & industrial RAG model** on a **single NVIDIA A100-SXM4-80GB GPU** (zero OOM across all stages, peak SFT VRAM `74.4 GiB`, peak DPO VRAM `64.1 GiB`).

Covering **two-round lossless corpus cleaning (`3,004 → 686` documents)**, **zero-leakage 6-dataset construction** (including 5-pool On-Policy DPO curation with zero manual labeling), **zero-truncation LoRA SFT (`cutoff=6144`)**, **light On-Policy DPO+RPO surgical alignment**, **domain-calibrated W4A16 GPTQ preserving all 48 `linear_attn` Gated DeltaNet layers in BF16**, and **4-round controlled vLLM benchmarking**, the final 4-bit release ([`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)) delivers:

- **3.73× faster single-user generation (`46.83` vs `12.57 tok/s`)** and **4.20× lower TPOT latency (`18.3 ms` vs `76.8 ms`)** on a single A100-80GB via `W4A16 Marlin + CUDA Graph + Prefix Caching`.
- **51.7% smaller model footprint (`51.77 GiB → 25.00 GiB`)** and **51.6% lower KV cache footprint at `c=32` (`52.20% → 25.26%`)**, reaching **`3,005.6 tok/s`** peak total throughput.
- **95.83% FActScore atomic fact recall** on a strictly document-isolated 500-question semiconductor fab benchmark — outperforming both **BF16 Base (`+3.38%`)** and **official `RedHatAI/Qwen3.8-27B-INT4` (`+2.73%`)**.
- **0.00% cross-equipment contamination** (B-bucket 124 hard cross-tool cases, down from `0.81%`) and **0.00% false abstention rate** (398 answerable questions, down from `1.01%` / `1.26%`), with **99.25% / 99.91% ALCE citation precision/recall** and **74.2% fewer redundant safety disclaimers**.

---

## Headline Benchmark Results (Single A100-80GB · 500-Question Isolated Eval)

Evaluated with cross-family LLM-as-a-Judge (`DeepSeek-V4.1-Flash`) on **500 document-isolated wafer fab troubleshooting questions** (`kb_eval_frozen`: 140 unseen OEM manuals/SOPs, zero document overlap with training):

| Metric | Base BF16<br>`Qwen/Qwen3.8-27B` | Official 4-bit<br>`RedHatAI/Qwen3.8-27B-INT4` | **Ours: DPO-W4A16 + vLLM**<br>`jklhlil/semi-rag-qwen38-27b-w4a16` | vs Base BF16 | vs Official INT4 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model Disk Footprint** | `51.77 GiB` | `18.14 GiB` | **`25.00 GiB`** | **`-51.7%`** (`-26.77 GiB`) | `+6.86 GiB` *(48 `linear_attn` in BF16)* |
| **Online Speed (`c=1`)** | `12.57 tok/s` | — | **`46.83 tok/s`** | **`3.73×` (`+272.6%`)** | — |
| **Decode Latency (TPOT P50)** | `76.8 ms` | — | **`18.3 ms`** | **`4.20×` faster (`-76.2%`)** | — |
| **8-Concurrency Throughput (`c=8`)** | `78.22 tok/s` | — | **`187.96 tok/s`** | **`2.40×` (`+140.3%`)** | — |
| **32-Conc Peak / KV Usage** | `170.4 tok/s` / `52.20%` | — | **`201.5 tok/s` / `25.26%`** | **`+18.3%` / KV `-51.6%`** | — |
| **FActScore Atomic Recall** | `92.45%` | `93.10%` | **`95.83%`** | **`+3.38%`** | **`+2.73%`** |
| **RAGAS Semantic Correctness** | `97.88%` | `97.62%` | **`97.98%`** | **`+0.10%`** | **`+0.36%`** |
| **RAGAS Faithfulness** | `99.11%` | `98.71%` | **`98.66%`** | `-0.45%` *(`<1%` lossless gate)* | `-0.05%` |
| **ALCE Citation Prec / Rec** | `99.32% / 99.84%` | `99.04% / 99.33%` | **`99.25% / 99.91%`** | `-0.07% / +0.07%` | **`+0.21% / +0.58%`** |
| **Cross-Tool Contamination (↓)** | `0.81%` | `0.81%` | **`0.00%`** | **Eliminated (`-0.81%`)** | **Eliminated (`-0.81%`)** |
| **False Abstention Rate (↓)** | `1.01%` (4/398) | `1.26%` (5/398) | **`0.00%` (0/398)** | **Eliminated (`-1.01%`)** | **Eliminated (`-1.26%`)** |
| **Abstention F1** | `97.09%` | `97.61%` | **`98.51%`** *(DPO BF16: `99.01%`)* | **`+1.42%`** | **`+0.90%`** |
| **Redundant Safety Boilerplate (↓)** | `128` cases | `121` cases | **`33` cases** | **`-74.2%`** | **`-72.7%`** |
| **Output Truncation / `<think>` Leak** | `0 / 0` | `1 / 0` | **`0 / 0`** | Tied (`0`) | **Fixed (`-1`)** |

<div align="center">
<img src="assets/ablation_6stage_evolution.png" alt="6-Stage Semiconductor Evaluation Ablation Chart" width="98%"/>
<br/>
<img src="assets/vllm_4round_speedup.png" alt="Single A100-80GB 4-Round vLLM Speedup Benchmark" width="98%"/>
</div>

---

## End-to-End 6-Stage Pipeline Architecture

```mermaid
flowchart LR
    S1["1. Data Cleaning<br/>3,004 → 686 Core Docs<br/>SHA-256 Dedup +<br/>546 Train / 140 Frozen Split"]
    S2["2. Dataset Engineering<br/>4,500 SFT (85/15 Replay)<br/>2,251 DPO Pool → 1,070 Pairs<br/>500 Eval / 128 Calib / 200 Bench"]
    S3["3. LoRA SFT (A100 80G)<br/>ms-swift + Liger-Kernel + FLA<br/>r=32, rsLoRA, cutoff=6144<br/>Peak VRAM 74.4 GiB"]
    S4["4. On-Policy DPO+RPO<br/>5-Pool Surgical Curation<br/>1,005 Pairs | r=16 (No rsLoRA)<br/>beta=0.15, rpo=0.25 | 64.1 GiB"]
    S5["5. Domain W4A16 GPTQ<br/>llm-compressor (128 Calib)<br/>Protect 48 linear_attn BF16<br/>51.77 → 25.00 GiB"]
    S6["6. vLLM Production<br/>Marlin + CUDA Graph +<br/>Prefix Caching + Text-Only<br/>46.83 tok/s (3.73x) | 18.3ms"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

## Deep Dive: How We Built the 6 Semiconductor Datasets

High-precision vertical fine-tuning succeeds or fails on **data engineering**. Every dataset in this project follows four strict engineering laws: **physical zero-leakage isolation**, **zero train/serve skew** (real retrieved HTML `<table>` / `rowspan` chunks, never LLM-fabricated mock contexts), **automated zero-human-review QC funnels**, and **on-policy failure-driven alignment**.

### 0. Physical Zero-Leakage Corpus Governance (`3,004 → 686` Core Docs)
1. **Two-Round Lossless Cleaning (`data_cleaning/`)**: Starting from **3,004 raw public files (3.98 GB)** across 15 formats (OEM equipment manuals, cleanroom SOPs, SEMI standards, FDC/yield papers, fab wikis, office/tabular docs), magic-byte validation + global SHA-256 deduplication + two-round filtering distill **686 high-SNR core documents (535.53 MB)** while archiving 2,318 non-core files losslessly (`686 + 2,318 = 3,004`, 0 corrupt, 0 duplicates).
2. **Model-Level Equipment-Family Split**: OEM manuals are partitioned **by equipment model within each equipment family** (e.g., training on `Edwards EPX` while freezing `Edwards QDP` and `Leybold DRYVAC`), creating two physically isolated pools:
   - `kb_train`: **546 documents (79.6%)** → further split with **0% chunk overlap** into `sft_seed` (60%) and `dpo_seed` (40%).
   - `kb_eval_frozen`: **140 documents (20.4%)** → strictly locked for the 500-question hold-out benchmark.
3. **Heterogeneous Citation Anchors**: Every document carries an explicit anchor type (`page_num` for 156 PDFs/PPTs, `section_heading` for 528 MDs/HTMLs/DOCXs, `sheet_row` for 2 XLSXs) so the model learns faithful citation across both paginated and pageless industrial documents.

### 1. Dataset 1 — Domain RAG SFT (`4,000` Samples): 6-Node Zero-Ghost-Citation Pipeline
Built via `dataset_construction/scripts/build_sft_4000.py` + `deepseek_sft_author.py`:
- **Node 1 (High-Signal Seed Stratification)**: Secondary filtering removes TOC stubs, revision logs, and copyright headers (`10,659 → 9,521` chunks), enforcing a per-document cap across **468 unique `kb_train` documents** across 4 scenario buckets: **`A` Normal Troubleshooting/Tables (`45%`)**, **`B` Cross-Equipment Hard Distractors (`25%`)**, **`C` Unanswerable/Poison Refusal Traps (`15%`)**, and **`D` Multi-Doc & Pageless Heterogeneous (`15%`)**, balanced across real engineer query lengths (`40%` short / `30%` medium / `30%` long).
- **Node 2 (Single-Pass Seed Authoring with Placeholder Tags)**: Instead of feeding noisy Top-K contexts into the author LLM, the author sees **only the exact gold seed chunk(s) once** and outputs `{question, answer_template, required_atomic_facts, forbidden_distractor_facts}` using placeholder citations **`[G1]` / `[G2]`** (and `{{RETRIEVED_SUMMARY}}` for refusals). Combined with 12 hard local rules + up to 2 self-repair retries, this saves 85%+ authoring tokens and mathematically guarantees **0 ghost citations**.
- **Node 3 (BGE-M3 Semantic Dedup + Real Hybrid Retrieval)**: Local `BAAI/bge-m3` removes semantic duplicates (`cosine > 0.89`), then real hybrid retrieval (`kw=0.45 / vec=0.55 / thr=0.10` + `BGE-Reranker-v2-m3`) runs strictly on `semi_train_*` KBs.
- **Node 4 (Deterministic Offline Assembly & Anti-Position-Bias)**:
  - Preserves raw HTML `<table>` (`31.7%` of all samples; `10.1%` complex `rowspan`) and real paginated vs pageless `loc` distribution (`42.5% / 57.5%`).
  - Injects **L1–L4 Hard Distractors** into B-bucket (`L1` cross-brand, `L2` same-brand sibling model, `L3` same tool different alarm, `L4` industry report bait) with **`96.2%` hard-distractor coverage**.
  - Randomizes chunk count **$K \in \{1..6\}$** and places hard distractors at `[1]` so **64.6% of all gold chunks** (and **90.2% in B-bucket**) are *not* in position `[1]`, then deterministically remaps `[G1]/[G2]` to real `[1]..[6]`.
- **Node 5 (3-Layer Zero-Human QC Funnel)**:
  1. *Layer-1 Deterministic Rules (100% scan)*: Citation bounds, atomic fact matching, alarm code back-tracing, refusal format, conservative BPE length cap → `96.63%` pass.
  2. *5-Dim Error Radar*: Flags numeric-unit hallucinations, truncation guesses, sibling-model leaks, and markdown anomalies (`4.5%` high-risk suspects).
  3. *Layer-2 Targeted Cross-Family Judge*: Adjudicates all flagged suspects + complex HTML/dual-chunk/C2 cases, trimming defective items to lock the final **4,000** pristine domain samples.

### 2. Dataset 2 — General Anti-Forgetting Replay (`700` Samples, 15% Mix)
Built via `dataset_construction/scripts/rebuild_dataset2_clean.py` (100% automated, zero LLM API cost):
- **70% ZH / 30% EN STEM & Engineering Sources**: `Magpie-Qwen2-Pro-200K-Chinese`, `hfl/stem_zh_instruction` (Physics & Chemistry), `COIG-CQIA`, and `HuggingFaceTB/smoltalk` (`smol-summarize`, `smol-constraints`, `openhermes-100k`, `smol-magpie-ultra`).
- **Domain Anti-Contamination Gate**: Strips any sample containing semiconductor equipment keywords (wafer fab, lithography, SECS/GEM, Edwards, Pfeiffer, Leybold, etc.) and uses an independent neutral system prompt so general reasoning never collides with fab citation rules.
- **4 Verified Capability Buckets + BGE-M3 Dedup (`cos > 0.88`)**: `long_context_reading` (250), `logic_reasoning_comparison` (200), `structured_table_markdown_json` (150, **100% verified valid Markdown tables**), `concise_tech_qa` (100).
- Merged 85:15 with Dataset 1 (`4,700` total) and stratified-split (`seed=42`) into **`sft_train_4500.jsonl`** + **`sft_val_200.jsonl`**.

### 3. Dataset 3 — 5-Pool On-Policy DPO (`2,251` Mining Pool → `1,070` Zero-Noise Pairs)
SFT boosted FActScore (`+2.52%`) and eliminated false refusals (`0.00%`), but slightly increased subtle P0 fab errors (e.g., adjacent-row table swaps, 10× voltage misreads, out-of-bounds `[2]` citations, and fabricating steps when docs are missing). To fix these *surgically* without alignment tax (`dataset_construction/scripts/build_dpo_mining_pool.py` → `purify_dpo_mining_2500.py` → `scripts/step3_dpo_sample.py` → `scripts/step4_curate_4pool_dpo.py`):
- **Stage 3A · 100% Purified Hard Mining Pool (`3,028 → 2,251`)**: Sampled exclusively from `dpo_seed` (0 overlap with SFT or Eval), dual BGE-M3 deduplicated (against SFT-4000 & intra-pool), including **Knowledge-Conflict Bait (`C3`)** to catch models reciting pretraining memory instead of `<source>`. Every single item passed **Layer-A 10-dim rule purging (-378)** AND **100% Layer-B DeepSeek auditing (-399)**, eliminating all false-refusal leaks.
- **Stage 3B · SFT Self-Sampling (`9,600` Real Outputs) → 5-Pool Surgical Pairing (`1,070` Pairs)**:
  - `96.0%` (`1,027 / 1,070`) of `chosen` responses come directly from **SFT's own distribution**, with **median `chosen/rejected` length ratio = `1.000`** (eliminating DPO length bias!):

| Preference Pool | Final Pairs | Share | Median Len Ratio | Engineering Role |
| :--- | :---: | :---: | :---: | :--- |
| **`Pool A1` (Pure On-Policy L1 Fails)** | `86` | `8.0%` | `1.007` | Both `chosen` & `rejected` from SFT's real rollouts (cross-tool, missing facts, bad citations) |
| **`Pool A2` (Minimal-Edit Rescue)** | `43` | `4.0%` | `1.014` | Hard queries where all SFT rollouts failed → minimal-edit critique & revise preserving SFT style |
| **`Pool B` (Self-Sampling Disagreement)** | `42` | `3.9%` | `0.998` | Catches SFT's own adjacent-row/number contradictions via double-blind symmetric A/B judge |
| **`Pool C` (Refusal Left Wall `B2`)** | `313` | `29.3%` | `1.472` | Enforces strict first-sentence refusal on `C1–C4` traps so the model never hallucinates steps |
| **`Pool D` (Minimal-Edit Laser Pairs)** | `533` | `49.8%` | **`1.000`** | SFT's own correct output (88–95% identical) vs surgical single-point P0 error (adjacent table row swap, 10× magnitude/pin/thread flip, `[k+1]` ghost citation, cross-tool leak) — paired with `rpo_alpha=0.25` to prevent probability collapse |
| **`Pool E` (Refusal Right Wall `B3`)** | `53` | `5.0%` | `1.117` | Partial-answerable & messy tables that *must not* be refused — prevents over-refusal cowardice |
| **Total (`train=1,005 / val=65`)** | **`1,070`** | **`100%`** | **`1.000`** | **100% passed full-context zero-truncation L2 gate (`chosen_pass ∧ rejected_err ∧ margin≥4`)** |

### 4. Datasets 4, 5 & 6 — Frozen Eval (`500`), W4A16 Calib (`128`), and vLLM Bench (`200`)
- **`eval_frozen_500*.jsonl`**: 100% drawn from the 140 unseen `kb_eval_frozen` documents across 4 buckets (`A_normal`: 199, `B_cross_tool_hard`: 124, `C_refusal_trap`: 102, `D_hetero_vague`: 75) with untouched real Top-5 RAG contexts (`29,513`-chunk full-KB retrieval) and structured gold atomic facts + cross-tool blacklists.
- **`calib_128.jsonl` & `vllm_bench_200.jsonl`**: Stratified directly from `rerank=True` real RAG contexts so GPTQ calibration (`calib_seq_len=4096`) and vLLM concurrency stress testing (`c=1..32`) match production token distributions with zero skew.

---

## Pre-Trained Models & Open Datasets (Hugging Face Hub)

> Each Hugging Face repository is intentionally kept standalone so users can plug any model directly into `vllm serve` or `from_pretrained()` without downloading unused precision variants (e.g., pulling only 25 GiB W4A16 instead of 63+ GiB).

| Artifact | Hugging Face Repository | Size | Description |
| :--- | :--- | :---: | :--- |
| **Production 4-bit Model (Recommended)** | [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16) | `25.00 GiB` | Final DPO-aligned `W4A16` GPTQ model with 48 `linear_attn` layers preserved in BF16. Ready for vLLM Marlin (`3.73×` speedup). |
| **SFT & DPO LoRA Adapters** | [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters) | `4.78 GiB` | `sft_v1_lora` (`checkpoint-280`), SFT milestones, and `dpo_v1_lora` (`checkpoint-63`). Merge sequentially onto `Qwen/Qwen3.8-27B` for full BF16. |
| **FP8 Dynamic Fallback Model** | [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8) | `33.48 GiB` | Calibration-free `FP8_DYNAMIC` quantization of DPO-BF16 (`95.31%` FActScore), ideal for Hopper/Ada/Blackwell GPUs. |
| **Datasets, Benchmarks & Telemetry** | [`jklhlil/semi-rag-qwen38-27b-workspace`](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace) | `0.06 GiB` | All 9 clean `.jsonl` datasets (`sft_train_4500`, `dpo_onpolicy_1200_swift_*`, `eval_frozen_500*`, `calib_128`, `vllm_bench_200`), 6-stage raw eval outputs, 4-round vLLM JSONs, and A100 telemetry logs. |

---

## Quick Start

### Option A: Serve the 25 GiB 4-bit Model with vLLM (`3.73×` Speedup)

Requires a single GPU with ≥ 32–40 GB VRAM (on NVIDIA A100-80GB, weights occupy `24.15 GiB`, leaving ~48 GiB for high-concurrency KV Cache):

```bash
git clone https://github.com/jklhlil01/qwen27b-semiconductor-finetune.git
cd qwen27b-semiconductor-finetune

# Launch production Round-3 vLLM configuration (CUDA Graph + Prefix Caching + Text-Only)
bash scripts/serve_vllm_w4a16.sh
```

Or invoke `vllm serve` directly:

```bash
VLLM_USE_FLASHINFER_SAMPLER=0 vllm serve jklhlil/semi-rag-qwen38-27b-w4a16 \
  --served-model-name semi-rag-qwen38-27b-w4a16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --trust-remote-code \
  --enable-prefix-caching \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 64 \
  --limit-mm-per-prompt '{"image": 0, "video": 0}'
```

Query via OpenAI-compatible Python client (always disable `<think>` for deterministic industrial RAG):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="semi-rag-qwen38-27b-w4a16",
    temperature=0.0,
    max_tokens=1024,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    messages=[
        {"role": "system", "content": "You are a semiconductor wafer fab equipment troubleshooting assistant. Answer strictly from the provided <source> snippets with inline [1] citations. Refuse explicitly if equipment models do not match."},
        {"role": "user", "content": "<source id=\"1\" doc=\"Edwards_QDP_Manual.pdf\" page=\"42\">Check gearbox oil level: 6 Monthly. Clean exhaust silencer: 3 Monthly.</source>\nWhat are the maintenance intervals for Edwards QDP gearbox oil level check and exhaust silencer cleaning?"},
    ],
)
print(resp.choices[0].message.content)
```

### Option B: Reproduce the Full Single-A100-80GB Pipeline (`SFT → DPO → W4A16 → vLLM Bench`)

```bash
# 1. Build dual isolated venvs (/content/venv_train & /content/venv_infer) with pure-Triton flash-linear-attention
bash scripts/setup_venvs.sh both

# 2. Download clean datasets from Hugging Face workspace
export HF_TOKEN="hf_your_token"
python scripts/hf_sync.py download --repo jklhlil/semi-rag-qwen38-27b-workspace --local-dir /content/semi_work

# 3. Verify 0-truncation token length distribution & run SFT (smoke -> full)
/content/venv_train/bin/python scripts/step2_check_tokenizer_len.py
bash scripts/step2_sft_train.sh smoke
bash scripts/step2_sft_train.sh full

# 4. Merge SFT LoRA -> Self-sample DPO mining pool -> 5-pool curate -> Light On-Policy DPO+RPO
/content/venv_train/bin/python scripts/merge_lora.py --base Qwen/Qwen3.8-27B --adapter /content/semi_work/outputs/sft_v1_run/best --output /content/semi_work/merged/sft_bf16
bash scripts/step5_dpo_train.sh full

# 5. Merge DPO LoRA -> Domain-calibrated W4A16 GPTQ (48 linear_attn preserved) -> 4-round vLLM benchmark
/content/venv_infer/bin/python scripts/step6_quantize_and_bench.py quant \
  --model /content/semi_work/merged/dpo_bf16 \
  --scheme W4A16 \
  --calib-file /content/semi_work/datasets/calib_128.jsonl \
  --output-dir /content/semi_work/quant/dpo_w4a16
```

You can also run the entire workflow step-by-step via the clean Colab A100 notebook: [`notebooks/qwen27B_semi.ipynb`](notebooks/qwen27B_semi.ipynb).

---

## Single A100-80GB VRAM & Utilization Profile (Production Telemetry)

| Pipeline Stage | Core Task | Peak VRAM (/ 80 GiB) | Avg GPU Util | Key Artifact |
| :--- | :--- | :---: | :---: | :--- |
| **1. Base Eval** | `Qwen/Qwen3.8-27B` 500-Q frozen eval | `73.2 GiB` | `88.9%` | `stage1_base_bf16` |
| **2. LoRA SFT** | 4,500 samples, 2.0 epochs (`cutoff=6144`, 0 truncation) | **`74.4 GiB`** | **`96.1%`** | `sft_v1_lora` (`ckpt-280`) |
| **3. SFT Merge + Eval** | BF16 merge + 500-Q gate eval | `73.2 GiB` | `78.4%` | `stage2_sft_bf16` |
| **4. DPO Self-Sampling** | On-policy candidate rollouts on 2,251 hard prompts | `73.1 GiB` | **`97.9%`** | `1,070` 5-pool curated pairs |
| **5. DPO+RPO Align** | 1,005 pairs, 1.0 epoch (`cutoff=5120`, zero extra ref-model VRAM) | **`64.1 GiB`** | **`90.5%`** | `dpo_v1_lora` (`ckpt-63`) |
| **6. DPO Merge + Eval** | BF16 merge + 500-Q gate eval | `73.2 GiB` | `66.5%` | `stage3_dpo_bf16` |
| **7. W4A16 GPTQ Quant** | 128-sample domain calib (`seq_len=4096`), 48 `linear_attn` BF16 | `78.6 GiB` | `79.4%` | `dpo_w4a16` (`25.00 GiB`) |
| **8. 4-Round vLLM Bench** | BF16 vs W4A16 Eager vs W4A16 Optimized vs MTP | `72.6 GiB` | `91.2%` *(R3)* | **`46.83 tok/s` (`3.73×`)** |
| **9. FP8 Dynamic Fallback** | Calibration-free FP8 quant + 500-Q eval | `73.7 GiB` | `82.5%` | `dpo_fp8` (`33.48 GiB`) |

---

## Key Engineering Insights & FAQ

### 1. Why did W4A16 quantization make Qwen3.8-27B 17.7% *slower* in vLLM Round 2, and how did Round 3 hit 3.73×?
- **Round 1 (`DPO-BF16` eager baseline)**: `12.57 tok/s`, TPOT `76.8 ms`, `c=32` KV `52.20%`.
- **Round 2 (`DPO-W4A16` with `--enforce-eager` / no CUDA Graph)**: Dropped to **`10.34 tok/s` (`0.82×`)** and TPOT `93.3 ms`. In a 64-layer hybrid-attention 27B model, Python/CPU kernel dispatch overhead dominated without CUDA Graph (GPU utilization fell to `39.5%`), masking 4-bit memory bandwidth savings — even though KV Cache usage immediately halved (`52.20% → 23.02%`).
- **Round 3 (`DPO-W4A16` + CUDA Graph + `--enable-prefix-caching` + `--limit-mm-per-prompt '{"image": 0, "video": 0}'`)**: Removing CPU launch bottlenecks pushed GPU utilization to **`91.2%`**, unleashing the full W4A16 Marlin bandwidth advantage: **`46.83 tok/s` (`3.73×`)**, **`18.3 ms` TPOT (`4.20×` faster)**, **`187.96 tok/s` at `c=8` (`2.40×`)**, and **`3,005.6 tok/s` total throughput at `c=32`**.

### 2. Why preserve all 48 `linear_attn` layers in BF16 during W4A16 GPTQ quantization?
`Qwen3.8-27B` is a hybrid-attention architecture where 75% of layers (48 of 64) use **Gated DeltaNet linear attention (`linear_attn`)**. Quantizing linear-attention state recurrence projections to INT4 introduces compounding drift across 4,000–8,000 token fab manuals. Explicitly excluding:
```python
IGNORE_LAYERS = ["lm_head", "re:.*linear_attn.*", "re:.*embed_tokens$", "re:.*visual.*", "re:.*mtp.*"]
```
and calibrating with `128` real long-context fab samples (`calib_seq_len=4096`) lets our `25.00 GiB` W4A16 model beat official `RedHatAI/Qwen3.8-27B-INT4` (`18.14 GiB`) by **`+2.73%` FActScore (`95.83%` vs `93.10%`)**, eliminate output truncations (`1 → 0`), eliminate false abstentions (`1.26% → 0.00%`), and preserve **`99.91%` ALCE citation recall**.

### 3. Why disable `rsLoRA` during On-Policy DPO, and how to prevent probability collapse on minimal-edit pairs?
- **`rsLoRA` scaling trap**: At `r=16, alpha=32`, `rsLoRA` scales updates by $\alpha/\sqrt{r} = 8.0$ (4× larger than standard LoRA $\alpha/r = 2.0$), silently quadrupling `lr=3e-6` to `1.2e-5`. Disabling `use_rslora` + using `beta=0.15, lr=3e-6, 1.0 epoch` keeps alignment surgical.
- **RPO anchor for minimal-edit pairs**: Because `Pool D` pairs differ by only a few tokens (e.g., 1 pin number or 1 citation), standard DPO risks simultaneous probability collapse of both `chosen` and `rejected`. Enabling **`rpo_alpha=0.25`** ($\mathcal{L} = \mathcal{L}_{\text{DPO}} + 0.25 \cdot \mathcal{L}_{\text{NLL}}(y_w)$) locks in `chosen` log-probabilities, restoring faithfulness to **`99.11%`** and Abstention F1 to **`99.01%`**.

### 4. Why was Round 4 MTP speculative decoding slower (`37.24` vs `46.83 tok/s`)?
Default LoRA merging does not copy base `mtp.*` draft-head tensors unless explicitly forwarded, leaving the MTP head uninitialized and doubling KV cache usage (`25.26% → 51.08%`). Use Round 3 for production until `mtp.*` weight passthrough is added in `merge_lora.py`.

---

## Repository Structure

```text
qwen27b-semiconductor-finetune/
├── README.md                          # English flagship documentation
├── README_CN.md                       # Chinese full documentation
├── llms.txt                           # Structured GEO manifest for AI search engines
├── LICENSE                            # Apache-2.0
├── configs/
│   ├── project_config.json            # Single source of truth for SFT/DPO/Quant/Bench hyperparams
│   └── dataset_info.json              # ms-swift dataset registry
├── data_cleaning/                     # Stage 1: Acquisition, SHA-256 dedup & 2-round lossless cleaning
│   ├── scripts/                       # clean_core_dataset.py, clean_ragflow_dataset.py, audit_and_dedup.py, ...
│   ├── splits/                        # kb_train_list.txt (546) & kb_eval_frozen_list.txt (140)
│   └── audits/                        # Round 1 & Round 2 conservation audit JSONs
├── dataset_construction/              # Stage 2: 6-dataset synthesis & 5-pool On-Policy DPO curation
│   ├── scripts/                       # build_sft_4000.py, rebuild_dataset2_clean.py, build_dpo_mining_pool.py, purify_dpo_mining_2500.py, build_eval_500.py, common.py, ...
│   └── .env.example                   # API key template (no secrets)
├── scripts/                           # Stage 3–6: SFT, On-Policy DPO, W4A16/FP8 Quant & vLLM Bench
│   ├── setup_venvs.sh                 # Dual isolated venv builder + pure-Triton flash-linear-attention
│   ├── step0_prepare_and_upload.py    # Stratified 85/15 SFT split & HF workspace sync
│   ├── step1_eval_generate.py         # Deterministic T=0.0 vLLM 500-Q batch inference
│   ├── step2_check_tokenizer_len.py   # Real-tokenizer 0-truncation audit
│   ├── step2_sft_train.sh             # Single A100-80GB LoRA SFT (smoke & full)
│   ├── step3_dpo_sample.py            # SFT on-policy multi-candidate sampling
│   ├── step4_curate_4pool_dpo.py      # 5-pool precision DPO pair curation
│   ├── step4_local_eval_and_dpo.py    # Cross-family 8-dim LLM-as-a-Judge evaluation
│   ├── step5_dpo_train.sh             # Light On-Policy DPO+RPO (no extra ref-model VRAM)
│   ├── step6_quantize_and_bench.py    # W4A16/FP8 llm-compressor + 4-round vLLM concurrency bench
│   ├── step7_final_report.py          # Automated ablation & telemetry report generator
│   ├── merge_lora.py                  # LoRA -> BF16 merger
│   ├── serve_vllm_w4a16.sh            # 1-command production vLLM serving script (Round 3)
│   └── telemetry_monitor.py           # GPU VRAM/power/util logger
├── notebooks/
│   └── qwen27B_semi.ipynb             # Reproducible end-to-end A100-80GB notebook
├── docs/                              # Full engineering & benchmark reports (01–10)
├── assets/                            # Hero banner, vLLM benchmark charts & training curves
└── hf_cards/                          # Standardized Hugging Face Model & Dataset Cards
```

---

## Detailed Technical Reports (`docs/`)

| Report | Contents |
| :--- | :--- |
| [01 · Data Catalog](docs/01_data_catalog.md) | Raw 3,004-file / 3.98 GB semiconductor corpus provenance across 15 formats |
| [02 · 2-Round Data Cleaning](docs/02_data_cleaning_report.md) | Lossless governance (`3,004 → 686`), 3 citation anchor types & zero-leakage split |
| [03 · Dataset Overview](docs/03_dataset_overview.md) | Exact token/character distributions for all 6 datasets (`4,500` SFT, `1,070` DPO, `500` Eval, `128` Calib, `200` Bench) |
| [04 · 5-Pool On-Policy DPO](docs/04_dpo_curation_methodology.md) | Theory, failure taxonomy & full-context L2 audit for 5-pool on-policy preference curation |
| [05 · SFT Training Report](docs/05_sft_training_report.md) | Stage 2 SFT loss curves, checkpoint selection (`ckpt-280`) & 500-Q gate results |
| [06 · DPO + Quant + Bench Deep Dive](docs/06_dpo_quant_bench_report.md) | Stage 3–5 full engineering retrospective & pitfalls solved |
| [07 · Full Pipeline Summary](docs/07_full_pipeline_summary.md) | End-to-end A100-80GB executive report |
| [08 · 6-Stage × 8-Dim Ablation](docs/08_ablation_8dim_report.md) | Per-bucket breakdown (`A/B/C/D`) and Top failure case analysis across all 6 stages |
| [09 · 4-Round vLLM Benchmark](docs/09_vllm_4round_benchmark.md) | Full concurrency sweep (`c=1, 4, 8, 16, 32`) TTFT/TPOT/ITL/VRAM/KV table |
| [10 · Telemetry Ledger](docs/10_telemetry_and_cost_ledger.md) | Hardware utilization & thermal profile telemetry |

---

## Citation

```bibtex
@misc{qwen27b_semiconductor_finetune_2026,
  title        = {Qwen27B Semiconductor Fine-Tuning: End-to-End Wafer Fab Dataset Engineering, Post-Training, Hybrid-Attention W4A16 Quantization, and vLLM Acceleration on a Single A100-80GB},
  author       = {jklhlil01},
  year         = {2026},
  howpublished = {\url{https://github.com/jklhlil01/qwen27b-semiconductor-finetune}},
  note         = {Models and datasets available at https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16}
}
```

## License & Compliance

- **Code & Scripts**: Licensed under the [Apache License 2.0](LICENSE).
- **Model Weights**: Derived from `Qwen/Qwen3.8-27B`; usage of the released weights on Hugging Face is subject to the upstream Qwen base model license.
- **Data Governance**: No proprietary third-party OEM PDFs are committed to this GitHub repository; we open-source the acquisition, cleaning, split manifests, and synthesis pipeline for reproducible **Bring-Your-Own-Docs (BYOD)** industrial adaptation.
