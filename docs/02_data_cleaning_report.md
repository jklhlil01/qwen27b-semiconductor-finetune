# 晶圆厂工艺与设备知识库数据清洗说明文档（DATA_CLEANING_REPORT）

> **最终更新时间：** `2026-12-17 20:10`（已完成两轮无损清洗、精选捞回与文档级隔离切分）  
> **最终核心知识库（RAGFlow 就绪）：** `./data/`  
> **非核心无损归档区（零删除）：** `./data_archive_noncore/`  
> **最终统一索引（含解析模板、溯源锚点、大文档标记与 Train/Eval 切分）：** `data/manifest_ragflow.json`  
> **文档级隔离清单：** `data/splits/kb_train_list.txt` | `data/splits/kb_eval_frozen_list.txt`  
> **可复现脚本：** `data/scripts/clean_core_dataset.py`（一轮） | `data/scripts/clean_ragflow_dataset.py`（二轮）  
> **审计日志：** `data/_reports/cleaning_audit_log.json` | `data/_reports/cleaning_round2_audit_log.json`

---

## 一、 两轮清洗演进与总体守恒结果

本次清洗围绕 **“RAGFlow (DeepDoc) 混合检索 → 构造 27B LoRA SFT / On-Policy DPO 对齐数据 → 文档级隔离冻结评测”** 的工程目标，历经两轮无损治理：
* **第一轮（去脏提纯）：** 剥离 2.06 GB 泛学术论文、810 MB 专利长文本、347 MB 科研报告、930 篇爬虫漂移中英文维基、109 份重名 HTML、空壳 Excel、无原图 VQA 及人员/行政页。
* **第二轮（面向 RAGFlow + SFT/DPO 定向调优与精选捞回）：**
  * **保留全部真实半导体大手册**（标注 `>=10MB` 共 11 份供后续 TOC 按章拆分 + 页码偏移入库，体现真实工业大文档治理能力）；
  * **保留异构无页码文档**（MD / HTML / Word / Excel），统一设计 3 类自适应溯源锚点；
  * **从归档区捞回 37 份高价值资料（91.24 MB）**：7 篇 2026 Smart Fab / FDC / 根因分析轻量化论文 + 25 篇近几年 FDC/PdM/良率/刻蚀/可靠性/CD-SEM 工程综述 + 5 份国产设备与晶圆厂深度报告（独立隔离目录）；
  * **移出 313 份非 RAGFlow 碎片与冲突源（133.62 MB）**：231 份不做工具调用的 Agent 日志碎片、17 份 NIST 行政项目年报、30 份多校同机型冲突 SOP、2 份非晶圆厂显微镜/TCAD 手册、21 份 `<1KB` 目录占位页与 12 份重复实验草稿。

| 指标 | 原始仓库 | 一轮清洗后 | **二轮终版核心库（`data/`）** | 非核心归档区（`data_archive_noncore/`） |
| :--- | ---: | ---: | ---: | ---: |
| **文档文件数** | 3,004 个 | 962 个 | **686 个** | **2,318 个** |
| **总存储容量** | 3,977.92 MB | 577.91 MB | **535.53 MB** | **3,442.39 MB** |
| **核心 PDF 数量** | 806 份 | 164 份 | **152 份（513.66 MB）** | 654 份 |
| **文件守恒核验** | 3,004 / 3,977.92 MB | 100% 守恒 | **686 + 2,318 = 3,004 个** | **535.53 + 3,442.39 = 3,977.92 MB（零丢失）** |
| **核心库质量校验** | 含空表/重复/漂移噪音 | 0 损坏 / 0 重复 | **0 损坏 / 0 空文件 / 0 SHA-256 重复** | 保留原路径，随时可逆恢复 |

---

## 二、 最终保留了什么（RAGFlow 核心库明细：`data/`）

最终核心库共 **6 个业务目录、686 份高质量文档、535.53 MB**，预计在 RAGFlow 中可切出 **5 万–8 万个高信噪比 Chunk**，兼顾设备报警排障、洁净室 SOP、工艺机理、Smart Fab/FDC/良率管理与中文行业认知：

### 1. 按一级目录分布

| 核心目录 | 文件数 | 容量 (MB) | 格式构成 | 核心定位 |
| :--- | ---: | ---: | :--- | :--- |
| **`01_oem_manuals/`** | **61** | **242.11** | `.pdf` (61) | **跨机台排障与复杂表格主力。** 47 份原厂设备 OEM 手册（覆盖干泵、分子泵、低温泵、MFC、阀门、真空规、检漏仪、射频电源、冷水机、晶圆机械手、量测、参数分析仪、光刻/TEOS 腔室）+ 14 份 SEMI SECS/GEM/GEM300/EDA/APC/ISO 14644-2 工程规范（含全部大手册）。 |
| **`02_fab_sops_and_processes/`** | **42** | **59.55** | `.pdf` (42) | **单一权威洁净室 SOP（已去多校冲突）。** 覆盖光刻（ASML DUV）、ICP/RIE 刻蚀与灰化、CVD/ALD/氧化炉、PVD/CMP、RTA/离子注入、RCA/HF 湿法清洗、SEM/椭偏/台阶仪量测及洁净室 EHS 安全手册。 |
| **`03_smartfab_fdc_yield_papers/`** | **32** | **71.66** | `.pdf` (32) | **精选捞回的 Smart Fab 与良率工程文献。** 7 篇 2026 Smart Fab/FDC/虚拟量测/根因分析论文 + 25 篇 2018–2026 FDC/PdM、晶圆缺陷、等离子体刻蚀、BEOL 电迁移可靠性与 CD-SEM 综述/工程论文。 |
| **`05_fab_wikis_markdown/`** | **437** | **2.22** | `.md` (437) | **一线无页码操作 Wiki 与工艺教程。** 224 份去重后的 UCSB 洁净室机台实操/报错恢复 Wiki + 213 份去除 `<1KB` 占位页后的 Halbleiter/BYU 核心工艺流章节。 |
| **`06_chinese_fab_knowledge/`** | **17** | **140.34** | `.pdf` (17) | **中文工艺教材、SPC/CIM 方案与国产设备认知。** 12 份中文工程教材/SPC/CIM 资料（`zh_fab_pdfs/`）+ 5 份独立隔离的国产半导体设备与晶圆代工报告（`zh_industry_overview/`，打标 `zh_industry_overview` 与修机手册隔离）。 |
| **`08_office_web_tabular_formats/`** | **97** | **19.65** | `.html` (85), `.docx` (5), `.pptx` (3), `.ppt` (1), `.xlsx` (2), `.json` (1) | **多格式异构办公与双语百科底座。** 有效报警/备件/工艺窗口 Excel、SOP/OCAP/8D Word、28nm–55nm 工艺与 FDC 培训 PPT、SECS/GEM E30 Schema，以及 31 中 + 54 英精选纯净半导体核心工艺百科 HTML。 |
| **合计** | **686** | **535.53** | **8 种主流企业文档格式** | **高信噪比、异构全覆盖、大手册完备的 RAGFlow 生产级语料库** |

### 2. 统一异构溯源锚点规范（解决“无页码文档如何溯源”）

在 `manifest_ragflow.json` 中已为每份文档写入 `citation_anchor_type` 与推荐 `ragflow_parser_template`，供后续 SFT/DPO 模板统一对齐：

| 溯源锚点类型 | 文档数 | 适用格式 | RAGFlow 推荐模板 | SFT/DPO 强制输出引用格式 |
| :--- | ---: | :--- | :--- | :--- |
| **`page_num`** | **156** | PDF (152) / PPT (4) | `manual` / `paper` / `book` / `presentation` | `[来源: 文档名, P.页码]` |
| **`section_heading`** | **528** | MD (437) / HTML (85) / DOCX (5) / JSON (1) | `naive` / `manual` | `[来源: 文档名, §章节标题]` |
| **`sheet_row`** | **2** | XLSX (2) | `table` | `[来源: 文件名, Sheet名/关键字段]` |

### 3. 工业级大文档清单（11 份 `>= 10 MB` PDF，保留并标记待 TOC 按章拆分）

全部真实大手册已保留并在 `manifest_ragflow.json` 中标记 `"needs_chapter_split": true`。后续入库 RAGFlow 前建议通过 `PyMuPDF` 按目录书签（TOC）物理拆章、剔除封面/版权/索引废页并记录 `page_offset` 实现绝对页码无损还原：

| 大小 (MB) | 所属切分池 | 文件路径 |
| ---: | :---: | :--- |
| 37.90 | `kb_train` | `01_oem_manuals/expanded_oem/Keithley_4200_SCS_Reference_Manual.pdf` |
| 32.62 | `kb_eval_frozen` | `06_chinese_fab_knowledge/zh_fab_pdfs/01_HIT_微电子制造科学原理与工程技术讲义.pdf` |
| 30.87 | `kb_train` | `06_chinese_fab_knowledge/zh_fab_pdfs/02_中科院半导体所_图解半导体制造工艺教程.pdf` |
| 30.63 | `kb_train` | `01_oem_manuals/expanded_oem/Brooks_CTI_8200_Cryopump_Compressor_Manual.pdf` |
| 17.90 | `kb_train` | `01_oem_manuals/expanded_oem/KLA_Tencor_P17_P7_Surface_Profiler_Manual.pdf` |
| 14.73 | `kb_train` | `06_chinese_fab_knowledge/zh_fab_pdfs/03_中科大_半导体器件原理与工艺导论.pdf` |
| 11.85 | `kb_eval_frozen` | `01_oem_manuals/expanded_oem/KLA_Tencor_AlphaStep_DSeries_User_Manual.pdf` |
| 11.22 | `kb_train` | `01_oem_manuals/semi_cim_sematech/Omron_NJ_Series_SECS_GEM_CPU_Units_Users_Manual_W528.pdf` |
| 11.01 | `kb_train` | `02_fab_sops_and_processes/cmp_pvd_metrology/Utah_CMP_System_SOP.pdf` |
| 10.77 | `kb_train` | `06_chinese_fab_knowledge/zh_fab_pdfs/27_晶圆制造SPC统计过程控制与良率管理资料.pdf` |
| 10.53 | `kb_train` | `06_chinese_fab_knowledge/zh_fab_pdfs/28_半导体晶圆厂CIM与MES智能制造方案.pdf` |

---

## 三、 文档级 `KB_Train` 与 `KB_Eval_Frozen` 硬隔离方案（零数据泄露）

为支撑 27B SFT / On-Policy DPO 训练与严格防泄露评测，脚本已按**设备家族内部按型号硬切分（OEM 手册）+ 确定性分层抽样（其余各类约 20%）**生成两份物理隔离清单：
* **`data/splits/kb_train_list.txt`：** **546 份（79.6%，409.54 MB）** — 仅允许从此池生成 SFT / On-Policy DPO / AWQ 校准集；
* **`data/splits/kb_eval_frozen_list.txt`：** **140 份（20.4%，125.99 MB）** — **严禁参与任何训练样本构造**，专供最终 500+ 黄金评测集出题。

### 各类文档切分统计

| 文档类别 (`doc_type`) | 总计 | `kb_train` | `kb_eval_frozen` | 冻结评测集代表型号（跨品牌/跨型号防串台验证） |
| :--- | ---: | ---: | ---: | :--- |
| `oem_manual` | 47 | 33 | **14** | 干泵 `Leybold DRYVAC` / `Edwards QDP`；分子泵 `Pfeiffer HiPace 800M` / `Leybold TURBOVAC`；MFC/阀 `MKS G-Series` / `Horiba SEC-N100` / `VAT 10.8`；真空规/检漏 `INFICON VGC501` / `Leybold Phoenix`；RF `AE RFX600`；冷水机 `ThermoFlex`；量测 `AlphaStep` / `Keysight B1500A` / `Brooks IS1000` |
| `semi_standard` | 14 | 12 | **2** | `GPD_Global_SECS_GEM`、`Cimetrix_SEMI_EDA_Interface_A` |
| `equipment_sop` | 42 | 34 | **8** | 分层涵盖光刻、刻蚀、CVD/ALD、湿法、量测 SOP |
| `smartfab_paper` | 32 | 26 | **6** | 分层涵盖 2026 Smart Fab 与 FDC/Yield 综述 |
| `zh_engineering_pdf` | 12 | 10 | **2** | 含 `01_HIT` 等 2 份中文核心教材 |
| `zh_industry_overview` | 5 | 4 | **1** | 1 份国产设备深度报告 |
| `tool_wiki_md` | 224 | 179 | **45** | 45 篇独立机台操作与故障恢复 Wiki |
| `process_textbook_md` | 213 | 170 | **43** | 43 篇独立工艺流章节 |
| `bilingual_wiki_html` | 85 | 68 | **17** | 17 篇双语核心工艺百科 |
| `fab_docx` / `training_pptx` | 9 | 7 | **2** | 1 份 Word + 1 份 PPT |
| `operational_excel` / `secs_gem_schema` | 3 | 3 | **0** | 结构化主表与 Schema 留训练集 |
| **合计** | **686** | **546** | **140** | **100% 文档级隔离，覆盖全部核心品类与文档格式** |

---

## 四、 不要了什么（归档区汇总：`data_archive_noncore/`，共 2,318 份 / 3,442.39 MB）

所有移出文件均无损保留在 `./data_archive_noncore/`，按性质归为 5 类：

1. **大体积 Tier-2 泛学术与专利库（3,153.01 MB）：** 未入选的 532 份学术论文、140 份美国专利/泛材料文本（含实测仅 3.2% 沾边制造词的 `semikong_qa_md`）、74 份 OSTI/arXiv 前沿物理报告、1 份 arXiv 摘要 JSONL。
2. **爬虫漂移噪音与实验室行政页（1,143 份）：** 900 份英文漂移维基、30 份中文漂移维基、115 份通用电路/逻辑门/社会学词条、72 份 UCSB 员工简介/计费/废弃页、26 份高校招生门禁 MD。
3. **二轮移出的非 RAGFlow 碎片与多校冲突 SOP（313 份，133.62 MB）：**
   * `non_ragflow_agent_fragments`（231 份，0.10 MB）：`semikongbench-100` 日志/邮件/YAML 碎片；
   * `nist_lab_annual_reports`（17 份，53.93 MB）：NIST 科研项目年报与标样报告；
   * `non_fab_microscope_or_tcad`（2 份，48.18 MB）：基恩士通用数码显微镜、Stanford TSUPREM4 TCAD 仿真手册；
   * `duplicate_conflicting_university_sop`（30 份，31.35 MB）：多余重复的 HMDS、O2 Asher、E-Beam、接触光刻机等冲突 SOP；
   * `short_stub_markdown_lt1kb`（21 份，0.02 MB）与 `ucsb_duplicate_drafts_misc`（12 份，0.03 MB）：极短占位页与重复刻蚀实验草稿。
4. **明确脏数据、空表与重复 HTML（111 份）：** 109 份与 MD 100% 重名的 UCSB HTML、0 行有效数据的空壳 Excel（`Fab_FDC_UCI_SECOM_Sensor_Analytics.xlsx`）、根目录历史副本。
5. **非目标工艺与缺图 VQA（4 份，143.48 MB）：** 94 MB 硅光芯片良率 CSV、2 份本地无 PNG 原图的视觉 VQA JSONL、1 份财经新闻残缺 TXT。

---

## 五、 下一步衔接 RAGFlow 与 SFT/DPO 数据构建

1. **大文档预处理（推荐先跑）：** 读取 `manifest_ragflow.json` 中 `needs_chapter_split=true` 的 11 份大 PDF，按 TOC 目录拆成独立子卷并记录 `page_offset`（确保 DeepDoc 解析快、不 OOM 且页码绝对准确）。
2. **RAGFlow 建库与混合检索调优：** 导入全部 686 份文档（打上 `split / doc_type / citation_anchor_type` 元数据），配置 **`0.7 BM25 + 0.3 BGE-M3 + BGE-Reranker-v2-m3`** 三阶段混合检索。
3. **数据集生成与隔离训练：** 严格仅基于 `kb_train_list.txt`（546 份）的切片生成种子问题 → 经 RAGFlow 真实检索拿 Top-K → 合成 4,000+ SFT 与 2,000 On-Policy DPO 对；最终在 `kb_eval_frozen_list.txt`（140 份）生成的 500 题冻结评测集上验收 Recall@5、Faithfulness、跨机台防串台率与拒答准确率。
