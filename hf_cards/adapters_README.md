---
base_model: Qwen/Qwen3.8-27B
base_model_relation: adapter
pipeline_tag: text-generation
library_name: peft
language:
  - zh
  - en
license: apache-2.0
datasets:
  - jklhlil/semi-rag-qwen38-27b-workspace
tags:
  - semiconductor
  - wafer-fab
  - rag
  - qwen
  - lora
  - rslora
  - sft
  - dpo
  - rpo
  - ms-swift
  - peft
  - a100
---

# semi-rag-qwen38-27b-adapters

**SFT & On-Policy DPO+RPO LoRA Adapters for `Qwen/Qwen3.8-27B` (Semiconductor Wafer Fab RAG)**

- **Full Code & Reproducibility Repo**: [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune)
- **Ready-to-Serve 4-bit Production Model**: [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
- **FP8 Dynamic Fallback**: [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)
- **Datasets & Telemetry**: [`jklhlil/semi-rag-qwen38-27b-workspace`](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace)

## Repository Contents

| Subdirectory | Stage | Hyperparameters | 500-Q Isolated Eval Highlights |
| :--- | :--- | :--- | :--- |
| `sft_v1_lora/` | Best Stage 2 SFT (`checkpoint-280`) | `r=32, alpha=64, rsLoRA=True, lr=4e-5, cutoff=6144` | FActScore **`94.97%`** (`+2.52%`), Cross-Tool `0.00%`, False Refusal `0.00%` |
| `dpo_v1_lora/` | Best Stage 3 DPO (`checkpoint-63`) | `r=16, alpha=32, rsLoRA=False, beta=0.15, rpo_alpha=0.25, lr=3e-6` | FActScore **`95.02%`**, Faithfulness **`99.11%`**, Abstention F1 **`99.01%`** |
| `sft_checkpoints/` | SFT Intermediate Milestones | `checkpoint-140 / 280 / 420 / 564` | Saved for epoch ablation & convergence tracking |

## Two-Step Merge to Full BF16

> **Important**: `dpo_v1_lora` was trained on top of the **merged `sft_bf16` weights**, not the raw `Qwen/Qwen3.8-27B` base. Merge sequentially:

```bash
# Step 1: Base + sft_v1_lora -> sft_bf16
python scripts/merge_lora.py --base Qwen/Qwen3.8-27B --adapter ./sft_v1_lora --output ./merged/sft_bf16

# Step 2: sft_bf16 + dpo_v1_lora -> dpo_bf16
python scripts/merge_lora.py --base ./merged/sft_bf16 --adapter ./dpo_v1_lora --output ./merged/dpo_bf16
```

Full training scripts (`step2_sft_train.sh`, `step5_dpo_train.sh`, `merge_lora.py`) are available in [github.com/jklhlil01/qwen27b-semiconductor-finetune](https://github.com/jklhlil01/qwen27b-semiconductor-finetune).
