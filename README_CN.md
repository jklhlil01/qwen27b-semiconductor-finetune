<div align="center">

<img src="assets/social_preview.png" alt="单卡 A100-80GB Qwen3.8-27B 半导体大模型微调与量化加速全链路" width="100%"/>

# Qwen27B 半导体大模型微调与加速全链路（`qwen27b-semiconductor-finetune`）

**单卡 NVIDIA A100-80GB 打造晶圆厂设备排障专用 27B 大模型：数据工程 · SFT · On-Policy DPO · 量化 · 加速完整开源**  
*两轮无损数据清洗 · 零泄露六大数据集构建 · 五路精洗 On-Policy DPO+RPO · 保护 48 层 `linear_attn` W4A16 量化 · vLLM 3.73× 加速*

[**English**](README.md) | [**简体中文**](README_CN.md) | [**AI 检索摘要 (`llms.txt`)**](llms.txt)

[![HF Model W4A16](https://img.shields.io/badge/🤗%20主成品模型-W4A16%20(25%20GiB)-FFD21E?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)
[![HF Adapters](https://img.shields.io/badge/🤗%20LoRA%20权重-SFT%20%2B%20DPO-blue?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters)
[![HF Model FP8](https://img.shields.io/badge/🤗%20兜底模型-FP8%20Dynamic-8A2BE2?style=for-the-badge)](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8)
[![HF Dataset](https://img.shields.io/badge/🤗%20数据集与日志-Workspace-10B981?style=for-the-badge)](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=for-the-badge)](LICENSE)

</div>

---

## 核心成果一句话总结

本项目是一套**完全可复现、全流程有实测遥测与评测数据支撑**的半导体晶圆厂垂直领域大模型数据构建、微调与推理加速工程：在**单卡 NVIDIA A100-SXM4-80GB**（SFT 峰值显存 `74.4 GiB`，DPO 峰值显存 `64.1 GiB`，全程 0 OOM）上，将通用基座 **`Qwen/Qwen3.8-27B`** 依次经过**两轮无损数据清洗 → 零泄露六大数据集构建 → 零截断 LoRA SFT → 五路精洗 On-Policy DPO+RPO → 保护 48 层线性注意力的领域校准 W4A16 GPTQ 量化 → vLLM 满血并发加速**，最终交付 [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16)：

- **线上单并发提速 `3.73×`（`12.57 → 46.83 tok/s`）**、**单字延迟 TPOT 提速 `4.20×`（`76.8 ms → 18.3 ms`）**，8 并发吞吐达 **`187.96 tok/s`（`2.40×`）**，32 并发总吞吐 **`3,005.6 tok/s`**。
- **权重体积压半（`51.77 GiB → 25.00 GiB`，省 `51.7%`）**，32 并发下 KV Cache 占用从 `52.20%` 降至 **`25.26%`（省 `51.6%`）**。
- 在**文档级物理隔离的 500 题晶圆厂排障冻结评测集**上，原子事实召回（FActScore）达 **`95.83%`**，同时大幅领先 **原版 BF16 基座（`+3.38%`）** 与 **官方 `RedHatAI/Qwen3.8-27B-INT4`（`+2.73%`）**。
- **跨机台串台率 `0.00%`**（B 桶 124 题高难跨设备干扰，基座 `0.81%`）、**可答题误拒率 `0.00%`**（398 题可答题，基座 `1.01%` / 官方 4-bit `1.26%`），ALCE 角标精准/召回 **`99.25% / 99.91%`**，冗余安全提醒废话减少 **`74.2%`**。

---

## 核心评测与压测成绩单（单卡 A100-80GB · 500 题零泄露隔离评测）

> 评测协议：采用跨家族裁判模型 `DeepSeek-V4.1-Flash` 防同源偏见，500 题全部来自训练期严禁触碰的 `kb_eval_frozen`（140 份按设备型号硬隔离的未见 OEM 手册与 SOP）。

| 对比维度 | 原版 BF16 基座<br>`Qwen/Qwen3.8-27B` | 官方 4-bit 基座<br>`RedHatAI/Qwen3.8-27B-INT4` | **本项目最终 4-bit 加速版**<br>`jklhlil/semi-rag-qwen38-27b-w4a16` | 相对原版 BF16 | 相对官方 4-bit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **模型权重体积** | `51.77 GiB` | `18.14 GiB` | **`25.00 GiB`** | **压缩 `-51.7%`** | `+6.86 GiB`*（保留 48 层线性注意力 BF16） |
| **线上单并发速度（`c=1`）** | `12.57 tok/s` | — | **`46.83 tok/s`** | **`3.73×`（`+272.6%`）** | — |
| **单字生成延迟（TPOT P50）** | `76.8 ms` | — | **`18.3 ms`** | **`4.20×` 提速（`-76.2%`）** | — |
| **8 并发吞吐（`c=8`）** | `78.22 tok/s` | — | **`187.96 tok/s`** | **`2.40×`（`+140.3%`）** | — |
| **32 并发峰值 / KV 占用** | `170.4 tok/s` / `52.20%` | — | **`201.5 tok/s` / `25.26%`** | **`+18.3%` / KV 省 `51.6%`** | — |
| **原子事实召回（FActScore）** | `92.45%` | `93.10%` | **`95.83%`** | **`+3.38%`** | **`+2.73%`** |
| **语义正确度（RAGAS）** | `97.88%` | `97.62%` | **`97.98%`** | **`+0.10%`** | **`+0.36%`** |
| **忠实度（Faithfulness）** | `99.11%` | `98.71%` | **`98.66%`** | `-0.45%` *（满足 `<1%` 无损门禁）* | `-0.05%` |
| **角标精准 / 召回（ALCE）** | `99.32% / 99.84%` | `99.04% / 99.33%` | **`99.25% / 99.91%`** | `-0.07% / +0.07%` | **`+0.21% / +0.58%`** |
| **跨机台串台率（↓）** | `0.81%` | `0.81%` | **`0.00%`** | **清零** | **清零** |
| **可答题误拒率（↓）** | `1.01%` (4/398) | `1.26%` (5/398) | **`0.00%` (0/398)** | **清零** | **清零** |
| **拒答 F1（Abstention）** | `97.09%` | `97.61%` | **`98.51%`** *(DPO BF16: `99.01%`)* | **`+1.42%`** | **`+0.90%`** |
| **冗余安全提醒废话（↓）** | `128` 题 | `121` 题 | **`33` 题** | **减少 `74.2%`** | **减少 `72.7%`** |
| **输出截断 / `<think>` 泄漏** | `0 / 0` | `1 / 0` | **`0 / 0`** | 持平满分 | **清零截断** |

<div align="center">
<img src="assets/ablation_6stage_evolution.png" alt="6阶段8维消融演化图" width="98%"/>
<br/>
<img src="assets/vllm_4round_speedup.png" alt="单卡A100四轮vLLM并发压测对比图" width="98%"/>
</div>

---

## 六阶段全链路架构

```mermaid
flowchart LR
    S1["1. 两轮数据清洗<br/>3,004 → 686 核心文档<br/>SHA-256 去重 +<br/>546 训 / 140 冻结隔离"]
    S2["2. 六大数据集构建<br/>4,500 SFT (85/15 回放)<br/>2,251 挖掘池 → 1,070 DPO<br/>500 评测 / 128 校准 / 200 压测"]
    S3["3. LoRA SFT (A100 80G)<br/>ms-swift + Liger + FLA<br/>r=32, rsLoRA, cutoff=6144<br/>峰值显存 74.4 GiB"]
    S4["4. On-Policy DPO+RPO<br/>五路精洗外科手术纠偏<br/>1,005 对 | r=16 (关 rsLoRA)<br/>beta=0.15, rpo=0.25 | 64.1 GiB"]
    S5["5. 领域校准 W4A16<br/>llm-compressor (128 校准)<br/>保护 48 层 linear_attn BF16<br/>51.77 → 25.00 GiB"]
    S6["6. vLLM 满血加速<br/>Marlin + CUDA Graph +<br/>Prefix Caching + 纯文本模式<br/>46.83 tok/s (3.73x) | 18.3ms"]

    S1 --> S2 --> S3 --> S4 --> S5 --> S6
```

---

## 重点详解：半导体领域六大数据集是怎么构建出来的？

垂直领域大模型微调的成败，**80% 取决于数据工程**。本项目从原始 3,004 份公开文档出发，坚持 **4 条工程铁律**：① **物理级文档/切片零泄露**；② **零 Train/Serve Skew**（训练上下文 100% 是真实检索出来的原生 HTML `<table>`/`rowspan` 切片，绝不用大模型编造假段落）；③ **全自动多层漏斗零人工质检**；④ **On-Policy 真实错题驱动对齐**。

### 0. 第一关：两轮无损清洗 + 按设备型号硬隔离（`data_cleaning/`）
1. **两轮无损提纯（`3,004 → 686` 份核心文档）**：对覆盖 15 种格式的 **3,004 份原始公开语料（3.98 GB）** 做魔数校验与全局 SHA-256 去重；第一轮剥离泛学术论文、专利长文本、爬虫漂移维基与空壳表；第二轮针对大手册保留与多校冲突 SOP 治理，并定向捞回 Smart Fab / FDC / 良率工程综述，最终锁定 **686 份高信噪比文档（535.53 MB）**，其余 2,318 份无损归档（`686 + 2,318 = 3,004` 100% 守恒，0 损坏、0 重复）。
2. **三池物理硬隔离（彻底防泄露）**：
   - **OEM 手册按设备家族内部按型号硬切分**（例如训练集看 `Edwards EPX`，冻结评测集看 `Edwards QDP` 与 `Leybold DRYVAC`），物理拆成 **`kb_train`（546 份，79.6%）** 与 **`kb_eval_frozen`（140 份，20.4%）**；
   - 在 `kb_train` 内部，再把切片按 **0% 重叠** 物理拆分为 **`sft_seed`（60%）** 和 **`dpo_seed`（40%）**，确保 SFT 训练集、DPO 挖掘池、500 题评测集三者互不污染。
3. **三类异构溯源锚点**：为每份文档统一打标 `page_num`（PDF/PPT 156 份）、`section_heading`（MD/HTML/DOCX 528 份）、`sheet_row`（XLSX 2 份），解决无页码文档如何规范溯源的问题。

### 1. 数据集 1 · 领域 RAG SFT（`4,000` 条）：六节点“零假角标 + 抗位置偏置”流水线
脚本见 [`dataset_construction/scripts/build_sft_4000.py`](dataset_construction/scripts/build_sft_4000.py) 与 [`deepseek_sft_author.py`](dataset_construction/scripts/deepseek_sft_author.py)：
- **节点 1 · 高信号种子分层与单文档上限**：二次过滤剔除目录/修订日志/版权页（`10,659 → 9,521` 块），施加 Doc Cap 防止单本 600 页巨册垄断，覆盖 **468 份** `kb_train` 文档；严格规划 4 大场景配比：**A 常规排障/表格（45%）**、**B L1–L4 跨机台强干扰（25%）**、**C 无答案与毒饵拒答（15%）**、**D 跨文档与无页码异构（15%）**，并按产线真实问长配比（40% 短问 / 30% 中问 / 30% 长问）。
- **节点 2 · Single-Pass 单遍看种 + 占位角标重映射（核心省额防幻觉设计）**：写作模型只看 1 遍核心金种子原文（不灌 Top-K 噪声，省 85%+ 额度），一次性产出 `{question, answer_template, required_atomic_facts, forbidden_distractor_facts}`，答案中统一用占位符 **`[G1]`/`[G2]`**（拒答留 `{{RETRIEVED_SUMMARY}}`），配合 12 条本地硬规则 + 最多 2 轮带错因自修复，数学级实现 **0 假角标（Ghost Citation）**。
- **节点 3 · BGE-M3 语义去重 + 真实混合检索落盘**：本地 `BAAI/bge-m3` 语义去重（`cosine > 0.89`）后，仅在 6 个 `semi_train_*` 库跑无偏锁定的混合检索（`kw=0.45 / vec=0.55 / thr=0.10` + `BGE-Reranker-v2-m3`），原样保留原生 HTML `<table>`（占比 **31.7%**，含复杂 `rowspan` **10.1%**）与真实有/无页码比例（`42.5% / 57.5%`）。
- **节点 4 · 离线确定性装配（专治“永远看 `[1]`”捷径）**：
  - B 类题 100% 校验并补插 **L1 跨品牌 / L2 同品牌兄弟型号 / L3 同机台异报警 / L4 行业研报毒饵**（硬干扰覆盖率 **96.2%**）；
  - 块数 $K \in \{1..6\}$ 动态波动，且刻意把强干扰压在 `[1]`、金种子打散到 `[2]~[6]`（全体可答题 **64.6%** 不在 `[1]`，B 类 **90.2%** 不在 `[1]`），最后把 `[G1]/[G2]` 确定性重映射为真实 `[1]..[6]`。
- **节点 5 · 三层漏斗零人工全自动质检**：
  1. **Layer-1 确定性硬门控（100% 扫描）**：查角标越界、原子事实命中、报警码回溯、拒答格式、保守 BPE 防截断上限（通过率 `96.63%`）；
  2. **5 维错误雷达**：专扫带单位数字幻觉、原文截断脑补、兄弟型号串台、Markdown 异常，圈出 `4.5%` 高危嫌疑；
  3. **Layer-2 定向跨家族裁判**：对雷达嫌疑 + 复杂表格/双块/C2 拒答定向复审淘汰瑕疵，最终精确裁定 **4,000 条**高质量领域 SFT 样本。

### 2. 数据集 2 · 通用防遗忘回放集（`700` 条，占合并 SFT 15%）
脚本见 [`dataset_construction/scripts/rebuild_dataset2_clean.py`](dataset_construction/scripts/rebuild_dataset2_clean.py)（全自动纯 Python + BGE-M3，**0 LLM API 成本**）：
- **中英 7:3 现代理工工程源**：精选 `Magpie-Qwen2-Pro-200K-Chinese`、`hfl/stem_zh_instruction`（物理/化学）、`COIG-CQIA` 与 `HuggingFaceTB/smoltalk` 四个工程/约束/长文子集。
- **零半导体重叠隔离**：正则剔除一切晶圆厂/机台品牌词，并配独立中性 System Prompt，防止通用回放干扰领域 RAG 厂规。
- **四大能力硬校验 + BGE-M3 去重（`cos > 0.88`）**：长文阅读（250）、逻辑推理对比（200）、结构化表格/JSON（150，**100% 通过规范 Markdown 表格校验**）、简洁工程问答（100）。
- 与数据集 1 按 **85% : 15%** 全局混洗（`4,700` 条），固定种子分层切分为 **`sft_train_4500.jsonl`** + **`sft_val_200.jsonl`**。

### 3. 数据集 3 · 五路精洗 On-Policy DPO（`2,251` 高难挖掘池 → `1,070` 零杂质偏好对）
SFT 后事实召回大涨 `+2.52%`、误拒清零，但也暴露出极少数 P0 边界退化（同表相邻型号串行、10 倍数量级误读、越界假角标、无文档编造步骤）。我们拒绝用外部大模型“演戏编错答”，构建了 **两段式五路 On-Policy 精洗流水线**（[`build_dpo_mining_pool.py`](dataset_construction/scripts/build_dpo_mining_pool.py) → [`purify_dpo_mining_2500.py`](dataset_construction/scripts/purify_dpo_mining_2500.py) → [`step3_dpo_sample.py`](scripts/step3_dpo_sample.py) → [`step4_curate_4pool_dpo.py`](scripts/step4_curate_4pool_dpo.py)）：
- **前半段 · 100% 全量净化高难挖掘池（`3,028 → 2,251`）**：仅采自 `dpo_seed`（0 SFT/Eval 重叠），经跨 SFT + 池内双重 BGE-M3 去重，专门内置 **反预训练记忆冲突陷阱（`C3`）** 专抓“不看 `<source>` 偷背记忆”；随后过 **Layer-A 10 维硬洗（-378）** + **100% 全量 Layer-B DeepSeek 逐条严审（-399）**，将所有伪拒答泄密与低相关噪点彻底清零。
- **后半段 · SFT 自采样（`9,600` 条真实回答）→ 五路协同外科手术成对（`1,070` 对）**：
  - **`96.0%`（`1,027 / 1,070`）的 `chosen` 来自 SFT 自身真实分布**，全盘 **`chosen/rejected` 长度比中位数恰好 `1.000`**（根治 DPO 长度捷径）：

| 偏好数据池 | 终版保留对数 | 占比 | 长度比中位数 | 核心业务作用 |
| :--- | :---: | :---: | :---: | :--- |
| **`Pool A1`（双端 On-Policy 真错）** | `86` | `8.0%` | `1.007` | 好答与差答均来自 SFT 真实采样（串台/缺项/假角标/误拒） |
| **`Pool A2`（硬骨头最小改动救济）** | `43` | `4.0%` | `1.014` | SFT 全错题按 L1 精准错因做最小改动修复，保留 SFT 原有风格与字数 |
| **`Pool B`（自采样分歧双盲查表）** | `42` | `3.9%` | `0.998` | 专抓 SFT 多次采样中同表相邻行数字/角标自相矛盾（A/B 随机位次双盲核查） |
| **`Pool C`（拒答左墙 `B2` 补强）** | `313` | `29.3%` | `1.472` | 覆盖 `C1–C4` 四类陷阱，堵死无文档编造与跨机台嫁接 |
| **`Pool D`（四类最小编辑激光对）** | `533` | `49.8%` | **`1.000`** | 保持 SFT 满分答卷 88%~95% 不变，定向注入 4 类单点 P0 高混淆微错（邻行串位、10× 数量级/引脚/内外螺纹反转、越界 `[k+1]` 假角标、跨机台细节混入），配合 **`rpo_alpha=0.25`** 防止小编辑距离概率塌缩 |
| **`Pool E`（拒答右墙 `B3` 防胆小）** | `53` | `5.0%` | `1.117` | 半可答与排版错乱表格样本，防模型因左墙补强退化成“啥都拒答” |
| **汇总（`train=1,005 / val=65`）** | **`1,070`** | **`100%`** | **`1.000`** | **100% 通过全上下文零截断 L2 三联门控（`chosen_pass ∧ rejected_err ∧ margin≥4`）** |

### 4. 数据集 4、5、6 · 冻结评测集（`500`）、量化校准集（`128`）与压测集（`200`）
- **`eval_frozen_500*.jsonl`**：100% 源自 140 份未见 `kb_eval_frozen` 文档，按 `A_normal`（199）/ `B_cross_tool_hard`（124）/ `C_refusal_trap`（102）/ `D_hetero_vague`（75）分层，完整落盘全 11 库（29,513 切片）未修改的真实 Top-5 RAG 上下文与原子事实/串台黑名单真值。
- **`calib_128.jsonl` & `vllm_bench_200.jsonl`**：全部从 `rerank=True` 高价值长上下文子集分层抽取，确保 W4A16 GPTQ 校准（`calib_seq_len=4096`）与 vLLM 并发压测与真实生产分布 100% 一致。

---

## Hugging Face 开源模型与数据集全家桶

> 4 个仓库按职责独立托管，确保你可以直接用 `vllm serve` 拉取 25 GiB 主成品，而无需被迫下载 63+ GiB 全家桶权重。

| 开源资产 | Hugging Face 仓库地址 | 体积 | 说明 |
| :--- | :--- | :---: | :--- |
| **最终投产 4-bit 主成品（推荐）** | [`jklhlil/semi-rag-qwen38-27b-w4a16`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-w4a16) | `25.00 GiB` | DPO 对齐 + 保护 48 层 `linear_attn` BF16 的 W4A16 GPTQ 成品，开箱即跑 vLLM Marlin `3.73×` 加速 |
| **SFT + DPO LoRA 权重** | [`jklhlil/semi-rag-qwen38-27b-adapters`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-adapters) | `4.78 GiB` | 含最优 `sft_v1_lora`（`checkpoint-280`）、SFT 里程碑存档与 `dpo_v1_lora`（`checkpoint-63`），两步串联即可合并回全精度 BF16 |
| **FP8 动态量化兜底版** | [`jklhlil/semi-rag-qwen38-27b-fp8`](https://huggingface.co/jklhlil/semi-rag-qwen38-27b-fp8) | `33.48 GiB` | 免校准 `FP8_DYNAMIC` 版本（FActScore `95.31%`），适合 Hopper/Ada/Blackwell 原生 FP8 显卡 |
| **全套数据集、压测与遥测仓** | [`jklhlil/semi-rag-qwen38-27b-workspace`](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace) | `0.06 GiB` | 9 份洁净 `.jsonl` 数据集、6 阶段原始答卷、4 轮压测 JSON 与完整 A100 监控曲线 |

---

## 快速上手

### 方式一：单条命令用 vLLM 跑起 25 GiB 4-bit 主成品（`3.73×` 提速）

```bash
git clone https://github.com/jklhlil01/qwen27b-semiconductor-finetune.git
cd qwen27b-semiconductor-finetune

# 启动 Round 3 生产满血配置（CUDA Graph + Prefix Caching + 关闭多模态视觉头）
bash scripts/serve_vllm_w4a16.sh
```

Python 调用示例（工业 RAG 场景务必关闭思考标签 `enable_thinking: False`）：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
resp = client.chat.completions.create(
    model="semi-rag-qwen38-27b-w4a16",
    temperature=0.0,
    max_tokens=1024,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    messages=[
        {"role": "system", "content": "你是半导体晶圆厂设备排障专家。严格依据提供的 <source> 片段作答并标注 [1] 角标；若设备型号不匹配或证据缺失，首句明确拒答。"},
        {"role": "user", "content": "<source id=\"1\" doc=\"Edwards_QDP_Manual.pdf\" page=\"42\">Check gearbox oil level: 6 Monthly. Clean exhaust silencer: 3 Monthly.</source>\nEdwards QDP 检查齿轮箱油位和清洁排气消音器周期各是多久？"},
    ],
)
print(resp.choices[0].message.content)
```

### 方式二：在单卡 A100-80GB 完整复现（双隔离环境 → SFT → DPO → W4A16 → 压测）

```bash
# 1. 构建双物理隔离环境（训练 /content/venv_train 与推理量化 /content/venv_infer，自动装纯 Triton flash-linear-attention）
bash scripts/setup_venvs.sh both

# 2. 拉取 Hugging Face 洁净数据集
export HF_TOKEN="hf_你的token"
python scripts/hf_sync.py download --repo jklhlil/semi-rag-qwen38-27b-workspace --local-dir /content/semi_work

# 3. 真实分词器 0 截断检查 + SFT 冒烟与全量训练（峰值显存 74.4 GiB）
/content/venv_train/bin/python scripts/step2_check_tokenizer_len.py
bash scripts/step2_sft_train.sh smoke
bash scripts/step2_sft_train.sh full

# 4. 合并 SFT LoRA -> 自采样挖掘池 -> 五路精洗 -> 轻力 On-Policy DPO+RPO（峰值显存 64.1 GiB）
/content/venv_train/bin/python scripts/merge_lora.py --base Qwen/Qwen3.8-27B --adapter /content/semi_work/outputs/sft_v1_run/best --output /content/semi_work/merged/sft_bf16
bash scripts/step5_dpo_train.sh full

# 5. 合并 DPO LoRA -> 128 条晶圆厂长文校准 W4A16 GPTQ 量化（保护 48 层 linear_attn）
/content/venv_infer/bin/python scripts/step6_quantize_and_bench.py quant \
  --model /content/semi_work/merged/dpo_bf16 \
  --scheme W4A16 \
  --calib-file /content/semi_work/datasets/calib_128.jsonl \
  --output-dir /content/semi_work/quant/dpo_w4a16
```

也支持直接打开端到端 Notebook 按单元一键执行：[`notebooks/qwen27B_semi.ipynb`](notebooks/qwen27B_semi.ipynb)。

---

## 核心工程踩坑与反常识发现（FAQ）

### Q1：为什么纯做 W4A16 量化（Round 2）反而比 BF16 慢了 17.7%？
- **Round 1（DPO-BF16 裸跑）**：`12.57 tok/s`，TPOT `76.8 ms`，`c=32` KV 占用 `52.20%`。
- **Round 2（W4A16 + `--enforce-eager` 关 CUDA Graph）**：跌到 **`10.34 tok/s`（`0.82×`）**！原因是 27B 混合架构有 64 层，不开 CUDA Graph 时 CPU 逐层发指令开销巨大，GPU 利用率跌至 `39.5%`，吞掉了 4-bit 显存带宽减半的红利（不过 KV 占用立刻腰斩至 `23.02%`）。
- **Round 3（W4A16 + CUDA Graph + Prefix Caching + 关闭多模态视觉头）**：消除 CPU 调度瓶颈后 GPU 利用率飙升至 **`91.2%`**，单并发直接冲到 **`46.83 tok/s`（`3.73×`）**、单字延迟 **`18.3 ms`（`4.20×` 提速）**。

### Q2：混合注意力模型（Qwen3.8-27B）4-bit 量化为什么要保护全部 48 层 `linear_attn`？
`Qwen3.8-27B` 内部 75%（48/64 层）是 Gated DeltaNet 线性注意力层（`linear_attn`），对低比特量化误差极其敏感。我们在 `llm-compressor` 中强制配置 `ignore=["lm_head", "re:.*linear_attn.*", "re:.*embed_tokens$", "re:.*visual.*", "re:.*mtp.*"]` 并配合 128 条真实晶圆厂长文校准（`calib_seq_len=4096`），虽然体积比官方 `RedHatAI/Qwen3.8-27B-INT4`（`18.14 GiB`）多留了 `6.86 GiB`，但换来了 **FActScore 高出 `+2.73%`（`95.83%` vs `93.10%`）、0 截断、0 误拒、99.91% 角标召回** 的压倒性优势。

### Q3：单卡 80GB A100 怎么无 OOM 跑通 27B SFT + On-Policy DPO？
1. **双隔离虚拟环境**：训练环境（`ms-swift` + `Liger-Kernel` + `bitsandbytes 8-bit AdamW` + 纯 Triton `flash-linear-attention`）与推理量化环境（`vLLM` + `llm-compressor`）物理隔离，彻底杜绝依赖冲突。
2. **DPO 零额外 Reference Model 显存**：以合并后的 `sft_bf16` 为底座，新挂轻力 `DPO-LoRA` 且**不传 `--ref_model`**（由 LoRA 共享冻结底座计算参考 logp），`cutoff_len=5120` 下峰值显存仅 **`64.1 GiB`**（余量近 16 GiB）。
3. **DPO 刻意关闭 `use_rslora` + 开启 `rpo_alpha=0.25`**：在 `r=16, alpha=32` 下开启 rsLoRA 会把有效学习率隐性放大 4 倍导致策略漂移；采用标准 LoRA + `beta=0.15` + `rpo_alpha=0.25` + `lr=3e-6` 轻力 1 轮精修，既防止最小编辑偏好对的概率塌缩，又直接将忠实度拉回 **`99.11%`**、拒答 F1 推至 **`99.01%`**。

---

## 全套专题技术文档索引（`docs/`）

- [01 · 3,004 份原始半导体语料来源清单](docs/01_data_catalog.md)
- [02 · 两轮无损数据清洗与零泄露切分报告](docs/02_data_cleaning_report.md)
- [03 · 六大洁净数据集长度分布与显存护栏总览](docs/03_dataset_overview.md)
- [04 · 五路精洗 On-Policy DPO 方法论白皮书](docs/04_dpo_curation_methodology.md)
- [05 · Stage 2 SFT 完整训练曲线与 500 题评测报告](docs/05_sft_training_report.md)
- [06 · Stage 3~5 DPO、双轨量化与压测深度复盘](docs/06_dpo_quant_bench_report.md)
- [07 · 27B 单卡 A100 全链路总报告](docs/07_full_pipeline_summary.md)
- [08 · 6 阶段 8 维消融明细与 Top 错题分析](docs/08_ablation_8dim_report.md)
- [09 · vLLM 四轮解耦并发压测原表](docs/09_vllm_4round_benchmark.md)
- [10 · 硬件遥测原始账本](docs/10_telemetry_and_cost_ledger.md)

---

## 开源协议与合规说明

- **代码与脚本**：采用 [Apache License 2.0](LICENSE) 开源协议。
- **模型权重**：基于 `Qwen/Qwen3.8-27B` 衍生训练，请遵守上游基座模型许可证条款。
- **数据合规**：本 GitHub 仓库**不包含任何第三方原厂受版权保护的 PDF 手册原件**，仅开源采集、两轮无损清洗、文档级隔离切分清单与数据集构造脚本，支持任意企业/研究团队 **BYOD（自带内部文档）** 一键复现。
