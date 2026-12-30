# Stage 1: Semiconductor Corpus Acquisition & 2-Round Lossless Data Cleaning

This directory contains the reproducible scripts, document-level train/eval split manifests, and audit logs that govern our semiconductor fab corpus from **3,004 raw files (3.98 GB)** down to **686 high-SNR core documents (535.53 MB)** with **zero file loss**, **zero SHA-256 duplicates**, and **strict document-level train/eval isolation**.

## Key Cleaning Highlights

| Stage | Documents | Total Size | Core PDFs | Integrity Check |
| :--- | ---: | ---: | ---: | :--- |
| Raw collected corpus | 3,004 | 3,977.92 MB | 806 | Mixed noise, empty tables, crawler drift |
| Round 1 (`clean_core_dataset.py`) | 962 | 577.91 MB | 164 | 0 corrupt, 0 exact duplicates |
| **Round 2 Final Core (`clean_ragflow_dataset.py`)** | **686** | **535.53 MB** | **152** | **0 corrupt / 0 empty / 0 SHA-256 duplicates** |
| Lossless Non-Core Archive | 2,318 | 3,442.39 MB | 654 | 100% conserved (`686 + 2,318 = 3,004`) |

## Zero-Leakage Document-Level Split (`splits/`)

To guarantee zero data leakage between SFT/DPO training and the frozen 500-question benchmark, OEM manuals were split **by equipment model within each equipment family** (and stratified 80/20 across other document categories):
- `splits/kb_train_list.txt` — **546 documents (79.6%, 409.54 MB)**: exclusive source for SFT, On-Policy DPO mining, and W4A16 calibration.
- `splits/kb_eval_frozen_list.txt` — **140 documents (20.4%, 125.99 MB)**: strictly frozen for the 500-question evaluation benchmark (e.g., Leybold DRYVAC, Edwards QDP, Pfeiffer HiPace 800M, Horiba SEC-N100, Advanced Energy RFX600, Keysight B1500A).

## Usage

```bash
export SEMI_DATA_DIR="./data"
export SEMI_ARCHIVE_DIR="./data_archive_noncore"

# 1. Audit magic bytes & global SHA-256 deduplication
python data_cleaning/scripts/audit_and_dedup.py

# 2. Round 1 lossless cleaning (strip academic/patent bloat, drift pages, empty tables)
python data_cleaning/scripts/clean_core_dataset.py

# 3. Round 2 targeted tuning & document-level Train/Eval isolation split
python data_cleaning/scripts/clean_ragflow_dataset.py
```

For full source breakdown and heterogeneous citation anchor specifications (`page_num` / `section_heading` / `sheet_row`), see [docs/01_data_catalog.md](../docs/01_data_catalog.md) and [docs/02_data_cleaning_report.md](../docs/02_data_cleaning_report.md).
