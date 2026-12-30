# Qwen3.8-27B 晶圆厂 RAG 全链路报告（训练 → 对齐 → 4-bit 量化加速 → 评测）

> **项目目标**：将 27B 通用大模型打造为「不串台、不瞎编、有角标、单卡跑得快」的晶圆厂设备排障 RAG 专用模型。  
> **硬件平台**：单卡 **NVIDIA A100-SXM4-80GB**（系统内存 167.1 GB，磁盘 235.7 GB）。  
> **最终交付物**：**4-bit 加速版主成品** `jklhlil/semi-rag-qwen38-27b-w4a16`（`25.00 GiB`）+ **vLLM 引擎满血加速配置**（CUDA Graph + Prefix Caching + 纯文本模式）。  
> **符号约定**：本报告所有对比数据中，**`+` 一律代表正向提升/变好**（如准确率上升、串台/误拒减少、体积压缩、速度加快），**`-` 一律代表下降/变差**。

---

## 一、核心结果总览（原始基座 vs 最终 4-bit 加速版）

一句话结论：**模型体积压掉一半以上、线上单卡生成速度暴涨 3.73 倍、显存/KV 占用腰斩的同时，晶圆厂专业知识召回反而大幅领先原版全精度基座，且跨机台串台与可答题误拒双双清零。**

| 对比维度 | 原版 BF16 基座<br>`Qwen/Qwen3.8-27B` | 官方 4-bit 基座<br>`RedHatAI/Qwen3.8-27B-INT4` | **最终 4-bit 加速版**<br>`DPO-W4A16 + vLLM 优化` | 相对原版 BF16 提升<br>（`+` 好 / `-` 差） | 相对官方 4-bit 提升<br>（`+` 好 / `-` 差） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **模型权重体积** | `51.77 GiB` | `18.14 GiB` | **`25.00 GiB`** | **压缩 `+51.7%`**（省 `26.77 GiB`） | `-6.86 GiB`*（保留高精度注意力层） |
| **线上单并发速度（`c=1`）** | `12.57 tok/s` | 未测线上 | **`46.83 tok/s`** | **`+272.6%`（`3.73×`）** | — |
| **单字生成延迟（TPOT）** | `76.8 ms` | 未测线上 | **`18.3 ms`** | **提速 `+76.2%`（`4.20×`）** | — |
| **8 并发业务吞吐（`c=8`）** | `78.22 tok/s` | 未测线上 | **`187.96 tok/s`** | **`+140.3%`（`2.40×`）** | — |
| **32 并发峰值 / KV 占用** | `170.41 tok/s` / `52.20%` | 未测线上 | **`201.52 tok/s` / `25.26%`** | **吞吐 `+18.3%` / KV 省 `+51.6%`** | — |
| **原子事实召回（FActScore）** | `92.45%` | `93.10%` | **`95.83%`** | **`+3.38%`** | **`+2.73%`** |
| **语义正确度（RAGAS）** | `97.88%` | `97.62%` | **`97.98%`** | **`+0.10%`** | **`+0.36%`** |
| **忠实度（Faithfulness）** | **`99.11%`** | `98.71%` | `98.66%` | `-0.45%`（符合 `<1%` 无损门禁） | `-0.05%` |
| **角标精准 / 召回（ALCE）** | `99.32% / 99.84%` | `99.04% / 99.33%` | **`99.25% / 99.91%`** | `-0.07%` / **`+0.07%`** | **`+0.21%` / `+0.58%`** |
| **跨机台串台率（B 桶 124 题）** | `0.81%` | `0.81%` | **`0.00%`** | **`+0.81%`（清零）** | **`+0.81%`（清零）** |
| **可答题误拒率（398 题）** | `1.01%`（4 题） | `1.26%`（5 题） | **`0.00%`（0 题）** | **`+1.01%`（清零）** | **`+1.26%`（清零）** |
| **拒答 F1（Abstention）** | `97.09%` | `97.61%` | **`98.51%`** | **`+1.42%`** | **`+0.90%`** |
| **冗余安全提醒废话** | `128` 题 | `121` 题 | **`33` 题** | **`+95` 题改善（降 `74.2%`）** | **`+88` 题改善（降 `72.7%`）** |
| **输出截断 / 思考标签泄漏** | `0 / 0` | `1 / 0` | **`0 / 0`** | 持平满分 | **`+1` 题截断清零** |

> *注：相比官方 `RedHatAI` 4-bit（`18.14 GiB`），我们的成品多留了 `6.86 GiB` 用于将全部 48 层 `linear_attn` 线性注意力保持在 BF16 精度，换来了长文档推理零截断、零误拒与事实召回 `+2.73%` 的大幅领先。

---

## 二、硬件与软件运行环境

为避免训练框架与推理引擎的依赖冲突，全链路采用**双隔离虚拟环境**运行在单卡 A100 80GB 上：

| 项目 | 实测配置 |
| :--- | :--- |
| **GPU / 显存** | `NVIDIA A100-SXM4-80GB`（`80.00 GiB` HBM2e） |
| **宿主机内存 / 磁盘** | 系统内存 `167.05 GB` ｜ 可用磁盘 `235.68 GB` ｜ Linux `6.6.159+` ｜ Python `3.13` |
| **训练环境 `/content/venv_train`** | `PyTorch 2.16 (CUDA 13.2)` · `ms-swift 4.6.2` · `Liger-Kernel 0.8.7` · `flash-linear-attention 0.6.2` · `bitsandbytes 0.51.0` |
| **推理与量化环境 `/content/venv_infer`** | `PyTorch 2.14 (CUDA 13.0)` · `vLLM 0.35.0` · `llm-compressor 0.15.0` · `compressed-tensors 0.20.1` · `flash-linear-attention`（无依赖补装） |
| **数据规模（0 截断审计）** | SFT 训练集 `4,500` 条 + 验证集 `200` 条（最长 `5,416 tok`，`cutoff=6144` 全量 0 截断）；DPO 偏好集 `1,005` 训 + `65` 验；冻结评测集 `500` 题（严格本地隔离）；量化校准集 `128` 条；在线压测集 `200` 条 |

---

## 三、全链路各阶段耗时与显存消耗总表（正式生产实测）

整套全链路从原始模型评测、微调、对齐、双轨量化到四轮并发压测，**纯计算累计约 `12.5 小时`**，全程单卡 A100 80GB 稳定跑完（无任何训练 OOM，显存峰值最高 `76.2 GiB`）：

| 流水线阶段 | 核心任务说明 | 实际耗时 | 显存峰值（/ 80 GiB） | GPU 利用率均值 | 峰值功耗 / 温度 | 关键产出 |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **1. 基座基准评测** | 原始 `Qwen3.8-27B` 跑 500 题摸底 | `9.8 min` | `73.2 GiB` (`74,990 MB`) | `88.9%` | `496 W / 70°C` | `stage1_base_bf16` 基准成绩 |
| **2. SFT 全量微调** | 4,500 条晶圆厂数据，LoRA 2 轮（564 步） | **`6h 09m`** (`369.1 min`) | **`74.4 GiB`** (`76,162 MB`) | **`96.1%`** | `504 W / 65°C` | 自动择优 `checkpoint-280`（`0.87 GB`） |
| **3. SFT 合并 + 评测** | 合并 BF16 权重 + 500 题验收 | `12.5 min` | `73.2 GiB` (`74,988 MB`) | `78.4%` | `530 W / 68°C` | `stage2_sft_bf16` 成绩 |
| **4. DPO 自产负样本采样** | 用 SFT 自身批量采样候选回答供本地精洗 | `59.0 min` | `73.1 GiB` (`74,824 MB`) | **`97.9%`** | `530 W / 69°C` | 本地 0 卡洗出 `1,070` 对高纯 DPO 数据 |
| **5. DPO 轻力对齐训练** | 1,005 对偏好数据，1 轮 63 步（RPO 防漂移） | **`2h 07m`** (`126.8 min`) | **`64.1 GiB`** (`65,608 MB`) | **`90.5%`** | `538 W / 70°C` | 自动择优 `checkpoint-63`（`dpo_v1_lora`） |
| **6. DPO 合并 + 评测** | 合并 `dpo_bf16` + 500 题验收 | `15.2 min` | `73.2 GiB` (`74,990 MB`) | `66.5%` | `497 W / 71°C` | `stage3_dpo_bf16` 成绩 |
| **7. 4-bit 主成品量化** | `W4A16` GPTQ + 128 条长文校准（48 层保护） | **`24.6 min`** | `78.6 GiB` (`80,469 MB`)* | `79.4%` | `496 W / 71°C` | **`dpo_w4a16`（`25.00 GiB`）** |
| **8. 4-bit 主成品评测** | `DPO-W4A16` 跑 500 题无损验收 | `9.0 min` | `73.8 GiB` (`75,522 MB`) | `86.9%` | `422 W / 70°C` | `stage4b_dpo_w4a16` 成绩 |
| **9. 四轮并发压测** | BF16 基线 → 4-bit 默认 → **4-bit 满血** → MTP | `98.2 min`（满血轮仅 **`14.0 min`**） | `72.6 GiB` (`74,336 MB`) | 满血轮 **`91.2%`** | `470 W / 70°C` | 实锤单卡 **`3.73×` 吞吐 / `4.20×` 延迟** |
| **10. 官方 4-bit 对照评测** | 拉取 `RedHatAI` 4-bit 跑 500 题苹果比苹果 | `11.7 min` | `73.3 GiB` (`75,076 MB`) | `71.9%` | `425 W / 69°C` | `stage1b_base_w4a16` 对照成绩 |
| **11. FP8 兜底量化 + 评测** | `FP8_DYNAMIC` 免校准量化 + 500 题验收 | **`11.3 min`**（量化仅 `2.5 min`） | `73.7 GiB` (`75,504 MB`) | `82.5%` | `470 W / 71°C` | `dpo_fp8`（`33.48 GiB`）兜底成品 |

> **关键资源结论：**
> - **显存水位**：SFT 训练峰值 `74.4 GiB`（余量 ~5.6 GiB）、DPO 训练峰值 `64.1 GiB`（余量 ~15.9 GiB）、vLLM 线上满血服务显存按 `0.90` 利用率预分配至 `72.6 GiB`（其中 4-bit 权重仅占 **`24.15 GiB`**，其余近 `48 GiB` 全部让给高并发 KV Cache！）。
> - **唯一显存高位点（已永久修复）**：第 7 步 `W4A16` 量化在写盘完成后启动内置 10 题回归子进程时，因父进程尚未释放显存一度顶到 `78.6 GiB` 并触发子进程 OOM（权重本身已 100% 写盘成功）；已通过在脚本移除进程内回归、改由独立进程评测彻底根治。
> - **算力成本附注**：全程跨 2 个开机块累计在线 `14.48 小时`（计算效率 `89.3%`），真实消耗 `188.54 CU`（低于 `200 CU` 预算，账户结余 `142.39 CU`）。

---

## 四、四步演进宏观对比（每一步带来了什么收益？）

| 演进阶段 | 核心作用（通俗理解） | 模型大小 | 事实召回 | 忠实度 | B 桶串台 | 可答题误拒 | 拒答 F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 · 原始 Base** | 通用底座摸底：底子强，但专业参数容易抓漏、爱写安全废话、偶发跨机台串台 | `51.77 GiB` | `92.45%` | `99.11%` | `0.81%` | `1.01%` | `97.09%` |
| **Stage 2 · SFT 微调** | **学会行业知识与规范**：事实召回大涨 **`+2.52%`**、串台/误拒双清零，但极少数题变“激进”（忠实度 `-0.38%`） | `50.97 GiB` | `94.97%` | `98.73%` | **`0.00%`** | **`0.00%`** | `98.51%` |
| **Stage 3 · DPO 对齐** | **外科手术式纠偏**：用自产错题轻力精修，把忠实度拉回 **`99.11%`**（追平 Base）、拒答 F1 冲至 **`99.01%`**，且不丢知识 | `50.97 GiB` | `95.02%` | **`99.11%`** | **`0.00%`** | **`0.00%`** | **`99.01%`** |
| **Stage 4/5 · 最终 4-bit 加速版** | **半体积无损落地 + 引擎提速**：体积压半、速度飙升 **`3.73×`**，事实召回反超至全场最高 **`95.83%`**，综合表现优于 FP8 兜底版 | **`25.00 GiB`** | **`95.83%`** | `98.66%` | **`0.00%`** | **`0.00%`** | `98.51%` |

*(注：兜底版 `DPO-FP8` 为 `33.48 GiB`，事实召回 `95.31%`、忠实度 `98.68%`，但因免校准量化偶发漏标，ALCE 角标精准仅 `97.47%`，综合实力不如经过 128 条真实晶圆厂长文校准的 `DPO-W4A16` 主成品。)*

---

## 五、4-bit 量化与 vLLM 引擎加速实测（单卡 A100 80GB）

为了搞清楚「速度到底是谁提上来的」，我们在同一套 200 条长上下文晶圆厂 RAG 压测集上做了四轮严格控制变量压测：

| 压测轮次 | 配置方案 | 整轮压测耗时 | `c=1` 输出速率（vs R1） | `c=1` 单字延迟 TPOT（vs R1） | `c=8` 吞吐（vs R1） | `c=32` 输出 / 总吞吐 | `c=32` KV 占用 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Round 1（基线）** | `DPO-BF16` 裸跑（无图、无前缀缓存） | `30.4 min` | `12.57 tok/s` | `76.8 ms` | `78.22 tok/s` | `170.4 / 2,537 tok/s` | `52.20%` |
| **Round 2（纯量化）** | `DPO-W4A16`（仅压缩权重，未开引擎加速） | `35.5 min` | `10.34 tok/s`（`-17.7%`） | `93.3 ms`（`-21.5%`） | `65.88 tok/s`（`-15.8%`） | `152.7 / 2,274 tok/s` | **`23.02%`**（省 `+55.9%`） |
| **Round 3（最终投产版 🏆）** | **`DPO-W4A16` + CUDA Graph + Prefix Caching** | **`14.0 min`** | **`46.83 tok/s`（`+272.6%` / `3.73×`）** | **`18.3 ms`（提速 `+76.2%` / `4.20×`）** | **`187.96 tok/s`（`+140.3%` / `2.40×`）** | **`201.5 / 3,006 tok/s`** | **`25.26%`**（省 `+51.6%`） |
| **Round 4（MTP 实验）** | Round 3 叠加 MTP 投机解码 | `18.2 min` | `37.24 tok/s`（`+196.3%`） | `23.9 ms`（提速 `+68.9%`） | `144.75 tok/s`（`+85.1%`） | `156.0 / 2,312 tok/s` | `51.08%` |

**三句大白话看懂加速本质：**
1. **只做量化不开图优化会变慢（Round 2）**：27B 混合架构层数多（64 层），不开 CUDA Graph 时 GPU 利用率只有 `39.5%`，时间全浪费在 CPU 逐层发指令上；但显存红利立竿见影，KV 占用直接腰斩。
2. **「4-bit 量化 + CUDA Graph + Prefix Caching」组合拳瞬间起飞（Round 3）**：消除 CPU 调度瓶颈后，GPU 利用率拉满至 **`91.2%`**，4-bit 显存带宽减半的威力完全释放，单并发飙到 **`46.83 tok/s`（`18.3 ms/字`，丝滑流畅）**，整轮压测耗时直接从 `30.4 分钟` 砍到 **`14.0 分钟`**。
3. **MTP 投机解码为何暂未采用（Round 4）**：合并 LoRA 时 HF 默认未拷贝底座的 `mtp.*` 权重，导致草稿头未初始化、反而多占一倍 KV 显存；后续若在合并脚本中补上 10 行权重透传即可白赚二次加速，当前生产直接使用最稳最快的 **Round 3**。

---

## 六、云端资产与完整日志、遥测文件索引

### 6.1 Hugging Face 私有仓归档（共占用 `64.27 / 100 GiB` 免费配额）

| HF 私有仓库 | 大小 | 说明 |
| :--- | :---: | :--- |
| `jklhlil/semi-rag-qwen38-27b-w4a16` | **`25.00 GiB`** | 🏆 **最终投产主成品（DPO-W4A16）** |
| `jklhlil/semi-rag-qwen38-27b-fp8` | `33.48 GiB` | 高精度兜底成品（DPO-FP8） |
| `jklhlil/semi-rag-qwen38-27b-adapters` | `5.65 GiB` | `sft_v1_lora` + 5 个 SFT 里程碑 + `dpo_v1_lora` |
| `jklhlil/semi-rag-qwen38-27b-workspace` | `0.10 GiB` | 全量数据集、脚本、6 阶段评测、4 轮压测 JSON 与完整遥测日志 |

### 6.2 配套专题报告（本地直达）

- **Base vs 最终 4-bit 加速版 500 题门禁对比**：[gate_base_vs_final_4bit_500_report.md](08_ablation_8dim_report.md)
- **全 6 阶段 8 维消融明细（含每阶段 Top 错题）**：[final_ablation_report.md](08_ablation_8dim_report.md)
- **vLLM 四轮并发压测原表**：[final_3round_vllm_benchmark_report.md](09_vllm_4round_benchmark.md)
- **Stage 2 SFT 详细训练报告**：[Stage2_SFT_27B_完整训练与500题评测报告.md](05_sft_training_report.md)
- **Stage 3~5 深度技术复盘报告**：[Stage3_to_Stage5_DPO_量化_压测全流程终局报告.md](06_dpo_quant_bench_report.md)
- **全流程硬件遥测与 CU 原始账本**：[final_cost_and_telemetry_ledger.md](10_telemetry_and_cost_ledger.md)

### 6.3 完整日志与遥测文件索引（本地全量拉回，可点击直达）

- **HF 云端总目录**：`https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main`
- **本地归档总目录**：[local_work/telemetry/](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry) ｜ [local_work/outputs/eval/](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval) ｜ [local_work/outputs/bench/](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/bench)

| 文件类别 | 本地点击直达路径 | 内容说明 |
| :--- | :--- | :--- |
| **硬件环境指纹与会话墙钟** | [env_fingerprint_a100_1219_0858.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/env_fingerprint_a100_1219_0858.json) · [env_fingerprint_a100_1220_0906.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/env_fingerprint_a100_1220_0906.json)<br>[session_a100_1219_0858_wallclock.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/session_a100_1219_0858_wallclock.json) · [session_a100_1220_0906_wallclock.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/session_a100_1220_0906_wallclock.json) | 两次开机硬件配置、双 venv 精确包版本、开机起止墙钟 |
| **数据长度与产物元数据** | [sft_real_token_stats.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/sft_real_token_stats.json) · [artifact_sizes.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/artifact_sizes.jsonl)<br>[quant_w4a16_meta.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/quant_w4a16_meta.json) · [quant_fp8_dynamic_meta.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/quant_fp8_dynamic_meta.json) · [hf_transfers.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/hf_transfers.jsonl) | 4,700 条真实分词长度、各产物体积、W4A16/FP8 量化元数据与上传日志 |
| **Stage 1 · Base 基准评测** | [block1_step1_base_eval.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step1_base_eval.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step1_base_eval_summary.json) · [_timeseries.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step1_base_eval_timeseries.jsonl)<br>[stage1_base_bf16_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage1_base_bf16_500.jsonl) · [.summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage1_base_bf16_500.summary.json) | Base 500 题原始回答、耗时汇总及秒级显存/功耗曲线 |
| **Stage 2 · SFT 全量训练与评测** | [block1_step2_sft_full.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step2_sft_full.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step2_sft_full_summary.json) · [_timeseries.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step2_sft_full_timeseries.jsonl)<br>[sft_train_logging.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/sft_train_logging.jsonl) · [sft_selected_checkpoint.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/sft_selected_checkpoint.json) · [sft_eval_loss.png](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/sft_eval_loss.png)<br>[block1_step3_merge_sft.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step3_merge_sft.log) · [block1_step3_sft_eval.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step3_sft_eval.log) · [stage2_sft_bf16_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage2_sft_bf16_500.jsonl) | 6h09m 全程训练日志、自动择优记录、Loss 曲线、合并与 500 题回答 |
| **Stage 3 · DPO 采样、训练与评测** | [block1_step3_dpo_sample.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step3_dpo_sample.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block1_step3_dpo_sample_summary.json)<br>[block2_step5_merge_sft.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step5_merge_sft.log) · [block2_step5_dpo_full.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step5_dpo_full.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step5_dpo_full_summary.json) · [_timeseries.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step5_dpo_full_timeseries.jsonl)<br>[dpo_train_logging.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/dpo_train_logging.jsonl) · [dpo_selected_checkpoint.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/dpo_selected_checkpoint.json) · [dpo_eval_rewards_margins.png](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/dpo_eval_rewards_margins.png)<br>[block2_step6_merge_dpo.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_merge_dpo.log) · [block2_step6_eval_dpo_bf16.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_eval_dpo_bf16.log) · [stage3_dpo_bf16_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage3_dpo_bf16_500.jsonl) | DPO 采样日志、63 步训练遥测、Reward Margin 曲线、合并与 500 题回答 |
| **Stage 4/5 · W4A16 / FP8 / 官方 4-bit** | [block2_step6_quant_w4a16.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_quant_w4a16.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_quant_w4a16_summary.json) · [block2_step6_eval_dpo_w4a16.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_eval_dpo_w4a16.log)<br>[block2_step6_quant_fp8.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_quant_fp8.log) · [_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_quant_fp8_summary.json) · [block2_step6_eval_dpo_fp8.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_eval_dpo_fp8.log)<br>[block2_step6_eval_base_w4a16.log](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_eval_base_w4a16.log)<br>[stage4b_dpo_w4a16_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage4b_dpo_w4a16_500.jsonl) · [stage4a_dpo_fp8_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage4a_dpo_fp8_500.jsonl) · [stage1b_base_w4a16_500.jsonl](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/eval/stage1b_base_w4a16_500.jsonl) | 4-bit 主成品、FP8 兜底版与官方 4-bit 的量化遥测及全部 500 题评测集 |
| **vLLM 四轮并发压测原始数据** | [round1_dpo_bf16_baseline.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/bench/round1_dpo_bf16_baseline.json) · [round2_w4a16_default.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/bench/round2_w4a16_default.json)<br>[round3_w4a16_engine_opt.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/bench/round3_w4a16_engine_opt.json) · [round4_w4a16_mtp_opt.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/outputs/bench/round4_w4a16_mtp_opt.json)<br>[block2_step6_bench_round1_bf16_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_bench_round1_bf16_summary.json) · [round2_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_bench_round2_w4a16_summary.json) · [round3_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_bench_round3_w4a16_opt_summary.json) · [round4_summary.json](https://huggingface.co/datasets/jklhlil/semi-rag-qwen38-27b-workspace/tree/main/telemetry/block2_step6_bench_round4_w4a16_mtp_summary.json) | 四轮 5 档并发原始延迟/吞吐 JSON、vLLM 服务端日志与对应硬件遥测 |
