# 晶圆厂工艺与设备 RAG 知识库数据清单（README_DATA_CATALOG）

> **生成时间：** `2026-12-17 00:56:55` | **数据根目录：** `./data/`
>
> **质量审计：** 全部文件已完成魔数校验（`%PDF-` / OOXML ZIP / OLE2 / HTML / JSON）及 **全局 SHA-256 去重**，**零重复文件、零临时残留、零损坏文档**。所有数据均源自**原厂官方/分销商文档、国际半导体标准机构、美国国家实验室、中美顶级高校洁净室、美国能源部/专利局公开库及开源半导体学术基准**（注：采集脚本位于 `scripts/`、抓取日志位于 `_reports/`，均已与正文知识库目录隔离，不计入下表文档统计）。

---

## 一、总体规模与审计摘要

| 指标 | 数值 | 说明 / 来源校验 |
| :--- | :--- | :--- |
| **纯净去重文件总数** | **3,003 个** | 全部通过魔数与可读性校验 |
| **纯净去重总容量** | **3.885 GB（3,977.90 MB）** | 覆盖 28nm–55nm 逻辑与特色工艺全流程 |
| **覆盖文件格式数** | **15 种** | PDF / TXT / MD / HTML / CSV / JSONL / JSON / DOCX / PPTX / PPT / XLSX / YAML / LOG / EML 等 |
| **终审清除精确重复文件** | 18 个 | 此前已额外清除 SemiKong 跨库重复 13,259 条及 9 个重复文件 |
| **终审清除损坏/空文件** | 0 个 | 全部有效可读 |
| **归档脚本与日志目录** | `scripts/`（29 个脚本）、`_reports/`（19 份日志） | 已与 RAG 正文目录隔离，建库扫描时排除 |
| **全局文件级索引** | `manifest.json` | 含每个文件的相对路径、分类、格式、字节数与 SHA-256 哈希 |

---

## 二、按文件格式分布明细

| 格式 | 文件数量 | 容量 (MB) | 容量占比 | 在项目二 RAG / Agent 中的核心作用 | 权威获取来源 |
| :--- | ---: | ---: | ---: | :--- | :--- |
| `.pdf` | 806 | 2,987.17 | 75.09% | 复杂版面、多栏、工艺参数表格、报警码层级与电路/气路图表解析压测 | 国际 OEM 厂商官方/授权手册（Edwards、Pfeiffer、Leybold、AE、MKS、Horiba、VAT、KLA、Keithley、Keysight、Brooks、Agilent、INFICON、SUSS）；NIST/SEMATECH/SEMI 出版物；MIT/Stanford/Cornell/Harvard/Berkeley/UPenn/中科院/哈工大/中科大讲义与 SOP；上交所/港交所国产设备与代工厂公告；OpenAlex、arXiv.org、美国能源部 OSTI.gov |
| `.txt` | 83 | 579.31 | 14.56% | 大规模长文本分块（Parent-Child Chunking）、BM25+向量混合检索与专利/文献问答 | USPTO 美国专利商标局（via Northeastern University `big_patent` CPC H 类半导体专利过滤）；AllenAI SciRepEval 半导体科学文献；HuggingFace 公开微电子/刻蚀与中文半导体语料 |
| `.md` | 1,722 | 243.64 | 6.12% | 带 YAML frontmatter 的结构化标题切分、元数据路由（机台/模块过滤）与 SFT 微调语料 | SemiKong 开源半导体大模型语料库（AItomatic / 东京电子 TEL / AI Alliance，via HuggingFace）；UCSB Nanofab、BYU Cleanroom、UPenn/Stanford/MIT 洁净室 Wiki；德国 Halbleiter.org；中英文 Wikipedia & Wikibooks；USPTO 结构化专利；`semikongbench-100` |
| `.csv` | 51 | 94.30 | 2.37% | 良率/工艺参数与排障结构化数据表、Agent SQL/Pandas 工具调用 | HuggingFace `Taylor658/photonic-integrated-circuit-yield`（94.29 MB 集成电路良率表）；`SamuelChien821/semikongbench-100` 产线排障评测数据表 |
| `.jsonl` | 3 | 50.53 | 1.27% | 结构化文献摘要、晶圆缺陷 VQA / 失效分析标注集与评测集构建 | HuggingFace `Niraya666/WaferSAGE-Wafermap-VQA-Dataset`（15,253 条晶圆缺陷问答）、`ShivamChand/SemiFA-930`（半导体失效分析）；arXiv.org API（1,410 篇半导体制造论文元数据与摘要） |
| `.html` | 194 | 22.36 | 0.56% | HTML DOM 树解析、`<table>`/Infobox 嵌套表格提取与中英文网页知识抽取 | UCSB Nanofab 洁净室官网原始网页（`wiki.nanofab.ucsb.edu`）；英文与中文 Wikipedia 半导体制造专题原始 HTML 页面（`en.wikipedia.org` / `zh.wikipedia.org`） |
| `.ppt` | 1 | 0.48 | 0.01% | 高校半导体微纳加工与 VLSI 良率缺陷课程原版 PPT 课件 | 美国奥本大学（Auburn University）VLSI 设计与晶圆良率缺陷课程官网原版课件 |
| `.xlsx` | 13 | 0.05 | 0.00% | 多 Sheet 晶圆厂设备报警字典、备件库存 BOM、PM 排程表与评测数据表 | `SamuelChien821/semikongbench-100`（10 份评测表格）+ 基于 Edwards/Pfeiffer/AE/MKS/VAT 真实手册报警码与 28nm–55nm 工艺规范整理的 3 份多 Sheet 晶圆厂工程样例表 |
| `.json` | 81 | 0.02 | 0.00% | SECS/GEM 报警协议 Schema、机台配置、评测任务元数据与 Agent 工具接口 | `SamuelChien821/semikongbench-100`（79 份排障评测元数据）；arXiv 索引；基于 SEMI E4/E5/E30/E37 标准整理的 SECS/GEM 报警协议 Schema |
| `.pptx` | 3 | 0.01 | 0.00% | 晶圆厂 28nm–55nm 工艺整合、设备排障与 SPC/APC 新人培训幻灯片 | 基于 28nm–55nm 晶圆厂工艺整合、设备 FDC 排障及 SPC/OCAP 规范编制的 3 份结构化工程培训课件样例 |
| `.docx` | 5 | 0.01 | 0.00% | 晶圆厂标准 SOP、OCAP 超控处置规程、8D 根因分析报告与 CIM 架构文档（含 Word 表格） | 基于 28nm–55nm 产线规范（刻蚀 PM、ArF 光刻 OCAP、Cu-CMP 8D 报告、RCA 湿法安全、CIM/SECS-GEM 架构）编制的 5 份带表格 Word 工程文档样例 |
| `.yaml` | 20 | 0.00 | 0.00% | 排障评测环境配置与规则定义 | HuggingFace `SamuelChien821/semikongbench-100` |
| `.eml` | 10 | 0.00 | 0.00% | 模拟产线工程师异常通报与交接班工单邮件 | HuggingFace `SamuelChien821/semikongbench-100` |
| `.log` | 10 | 0.00 | 0.00% | 模拟晶圆厂机台运行与异常报警日志（供 LangGraph Agent 工具查询） | HuggingFace `SamuelChien821/semikongbench-100` |
| `(no_ext)` | 1 | 0.00 | 0.00% | 数据许可说明文件（`LICENSE-DATA`） | HuggingFace `SamuelChien821/semikongbench-100` |

---

## 三、按一级目录总览

| 目录 | 文件数 | 容量 (MB) | 包含格式 | 内容定位 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `01_oem_manuals/` | 78 | 296.05 | `.pdf`(78) | 原厂核心子系统 OEM 手册、SEMI/SECS-GEM/CIM 规范与 NIST/SEMATECH 权威文档 | Edwards、Pfeiffer、Leybold、INFICON、Agilent/Varian、Brooks/CTI、Advanced Energy、MKS、Horiba、VAT、KLA-Tencor、Keithley、Keysight、SUSS、Cascade、Thermo/SMC 原厂/授权镜像；Cimetrix、Mitsubishi、Omron、GPD Global；SEMATECH/ISMI；美国国家标准与技术研究院（NIST） |
| `02_fab_sops_and_processes/` | 100 | 139.18 | `.pdf`(74), `.md`(26) | 欧美顶级高校与国家实验室洁净室设备 SOP、工艺配方及 EHS 安全手册 | MIT.nano、Stanford SNF、Cornell CNF、UC Berkeley NanoLab、Harvard CNS、UPenn QNF、Duke SMIF、Penn State MRI、Texas A&M、Utah Nanofab、ASU、USC、UC Irvine、RIT、UBC、HKUST、NIST CNST、布鲁克海文国家实验室（BNL） |
| `03_domain_textbooks_papers/` | 557 | 2,064.18 | `.pdf`(556), `.json`(1) | 按晶圆厂 15 大核心工艺模块分类的开放获取学术论文 PDF | OpenAlex 开放获取学术数据库（收录 IEEE OA、MDPI *Micromachines*/*Sensors*、SpringerOpen、NIST 等）；arXiv.org（康奈尔大学预印本库）；美国能源部 OSTI.gov |
| `04_semiconductor_text_corpus/` | 140 | 810.85 | `.txt`(82), `.md`(58) | 大规模去重半导体长文本、美国半导体专利与领域问答语料 | USPTO 美国专利商标局（via Northeastern University `big_patent` CPC H 类）；SemiKong 开源半导体模型训练集（AItomatic/TEL）；AllenAI SciRepEval；HuggingFace 半导体/微电子公开数据集 |
| `04_sft_and_eval_datasets/` | 231 | 0.10 | `.json`(79), `.md`(51), `.csv`(50), `.yaml`(20), `.eml`(10), `.xlsx`(10) | 晶圆厂多步排障 Agent 评测基准包（任务书、日志、工单、表格） | HuggingFace `SamuelChien821/semikongbench-100`（SemiKong 生态晶圆厂运维 Agent 评测集） |
| `05_fab_wikis_markdown/` | 1,557 | 10.83 | `.md`(1557) | 结构化 Markdown 知识库（带 YAML 元数据） | UCSB Nanofab 官方洁净室 Wiki；BYU Cleanroom 官网；德国 Halbleiter.org 半导体工艺百科；Wikimedia Foundation（English Wikipedia & Wikibooks & Wikiversity） |
| `06_chinese_fab_knowledge/` | 48 | 141.47 | `.md`(30), `.pdf`(17), `.txt`(1) | 中文晶圆厂半导体制造讲义、国产设备/代工厂官方公告与中文语料 | 中科院半导体所、哈尔滨工业大学、中国科学技术大学、同济大学、北京工业大学学报、东北大学学报、中国激光杂志社；上交所科创板/巨潮资讯/港交所（中微公司、华海清科、华虹公司、中芯国际公告）；中文 Wikipedia；HuggingFace 中文半导体数据集 |
| `07_open_textbooks_and_manuals/` | 81 | 347.53 | `.pdf`(81) | 长篇半导体专著、技术手册、硕博学位论文及 2024–2026 前沿预印本 | 美国能源部科技信息办公室（US DOE OSTI.gov，39 份技术报告 + 2 篇博士论文）；arXiv.org（41 篇 2024–2026 半导体制造与设备最新预印本） |
| `08_office_web_tabular_formats/` | 211 | 167.71 | `.html`(194), `.docx`(5), `.xlsx`(3), `.jsonl`(3), `.pptx`(3), `.csv`(1) | 企业级 RAG 异构多格式文档集合（Word / PPT / Excel / HTML / CSV / JSONL） | Auburn University 原版课件；HuggingFace（Photonic-IC-Yield、WaferSAGE、SemiFA-930）；arXiv API；UCSB Nanofab 与中英文 Wikipedia 原始 HTML；以及基于真实手册/SEMI 标准编制的 Word/PPT/Excel 工程样例 |

---

## 四、各子目录详细文件构成与样例

### 01_oem_manuals/（78 个文件，296.05 MB）

原厂核心子系统 OEM 手册、SEMI/SECS-GEM/CIM 规范与 NIST/SEMATECH 权威文档（含大量真实报警码、排障表、电路/气路规格）

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `expanded_oem` | 25 | 155.29 | `.pdf`:25 | `Agilent_Varian_TV301SF_Turbo_Pump_Manual.pdf`<br>`Keithley_4200_SCS_Reference_Manual.pdf`<br>`KLA_Tencor_P17_P7_Surface_Profiler_Manual.pdf` | KLA-Tencor、Keithley/Tektronix、Keysight、Cascade Microtech、SUSS MicroTec、Leybold、INFICON、Agilent/Varian、Brooks Automation/CTI-Cryogenics、Thermo NESLAB、SMC 原厂官网与高校/真空授权镜像（RIT SMFL、DTU Nanolab、Kurt J. Lesker 等） |
| `gas_mfc_pressure_valves` | 9 | 12.45 | `.pdf`:9 | `Horiba_S48_MFC_Manual.pdf`<br>`MKS_GSeries_GE50A_GM50A_MFC_Manual.pdf`<br>`VAT_Series_651_Pendulum_Control_Valve_Manual.pdf` | MKS Instruments（Lesker / CMU 镜像）、Horiba STEC 官网（`horiba.com`）、VAT Vacuum Valves 官网（`vatgroup.com` / ArtisanTG / Elettra 同步辐射实验室） |
| `rf_power_generators` | 4 | 10.29 | `.pdf`:4 | `AdvancedEnergy_Cesar_1310_RF_Generator_Manual.pdf`<br>`AdvancedEnergy_MDX500_Magnetron_Drive_Manual.pdf`<br>`AdvancedEnergy_RFX600_RF_Generator_Manual.pdf` | Advanced Energy 原厂手册（托管于 CMU、MIT、Utah Nanofab、Systa 公开技术库） |
| `secs_gem_standards` | 3 | 10.77 | `.pdf`:3 | `EdgeIntegration_GEM_SECS_HSMS_Guide.pdf`<br>`GPD_Global_SECS_GEM_Standards_Guide.pdf`<br>`Mitsubishi_SECS_GEM_Interface_Manual.pdf` | 三菱电机（Mitsubishi Electric）、GPD Global、Edge Integration 官方 SECS/GEM（SEMI E4/E5/E30/E37）技术手册 |
| `semi_cim_sematech` | 28 | 84.07 | `.pdf`:28 | `Cimetrix_CIMControlFramework_SEMI_GEM300_EDA_Datasheet.pdf`<br>`NIST_SP_250_96_Dimensional_Measurement_Nanostructures_CD_SEM.pdf`<br>`SEMATECH_Projects_in_Advanced_Process_Control_APC_OEE.pdf` | Cimetrix（PDF Solutions）、Omron、Mitsubishi、Selete/ISMT、SEMATECH / ISMI、ORNL/Sandia/LBNL 国家实验室、美国国家标准与技术研究院（NIST SP 400/250/260 & NISTIR 系列） |
| `vacuum_pumps` | 9 | 23.18 | `.pdf`:9 | `Edwards_EPX_HiVac_Dry_Pump_Manual_Alarms.pdf`<br>`Pfeiffer_HiPace_300_TC400_Manual_ErrorCodes.pdf`<br>`Edwards_Vacuum_Systems_Safety_Manual.pdf` | Edwards Vacuum 官网与授权服务商（`edwardsvacuum.com` / Trillium US / Lesker / Arizona Univ.）、Pfeiffer Vacuum（PTB Sales / Fergutec / Elettra / ArtisanTG） |

### 02_fab_sops_and_processes/（100 个文件，139.18 MB）

欧美顶级高校与国家实验室洁净室设备 SOP、工艺配方（光刻/刻蚀/CVD/ALD/CMP/PVD/湿法清洗/量测）及 EHS 安全手册

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `cleanroom_safety` | 2 | 3.79 | `.pdf`:2 | `CNF_Laboratory_Usage_and_Safety_Manual.pdf`<br>`Drexel_Hydrofluoric_Acid_Safety_SOP.pdf` | 康奈尔大学微纳加工中心（Cornell CNF）、德雷塞尔大学 EHS（Drexel Univ.） |
| `cmp_pvd_metrology` | 6 | 17.82 | `.pdf`:6 | `ASU_Hitachi_S4700_FESEM_SOP.pdf`<br>`Stanford_SNF_Woollam_Ellipsometer_SOP.pdf`<br>`Utah_CMP_System_SOP.pdf` | 犹他大学 Nanofab、斯坦福大学 SNF、亚利桑那州立大学 ASU NanoFab |
| `etch_and_cvd` | 6 | 11.91 | `.pdf`:6 | `MIT_Expertech_CTR200_LPCVD_Furnace_SOP.pdf`<br>`NIST_Unaxis_Shuttleline_ICP_RIE_Metal_Etch_Manual.pdf`<br>`Oxford_Basic_PECVD_SiH4_Process_Guidelines.pdf` | 麻省理工学院 MIT.nano、NIST CNST 国家实验室、UC Berkeley Marvell NanoLab / Oxford Instruments、斯坦福大学 SNF、加州大学尔湾分校 UCI INRF、犹他大学 Nanofab |
| `expanded_sops` | 82 | 103.57 | `.pdf`:56, `.md`:26 | `018_Nanofabrication_Lab.md`<br>`019_Capabilities.md`<br>`020_Safety.md` | 哈佛大学 CNS、MIT、Stanford SNF、UC Berkeley EECS、UPenn QNF、Duke SMIF、Penn State MRI、Texas A&M AggieFab、USC、ASU、Utah、RIT、UBC、HKUST、NIST 与布鲁克海文国家实验室（BNL）官网直链 |
| `lithography` | 4 | 2.09 | `.pdf`:4 | `CNF_ASML_300C_DUV_Stepper_InfoSheet.pdf`<br>`CNF_ASML_Job_CheatSheet.pdf`<br>`CNF_ASML_User_Operation_Guide_SOP.pdf` | 康奈尔大学微纳加工中心（Cornell CNF — ASML PAS 5500/300C DUV 光刻机 SOP）、乔治梅森大学 NFF |

### 03_domain_textbooks_papers/（557 个文件，2,064.18 MB）

按晶圆厂核心工艺模块分类的开放获取学术论文 PDF

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `(root)` | 1 | 0.00 | `.json`:1 | `_arxiv_manifest.json` | arXiv API 查询索引 |
| `01_fdc_pdm_fault_diagnosis` | 51 | 125.89 | `.pdf`:51 | `2012_W2336000173_Automatic_Control_and_Machine_Learning_for_Semiconducto.pdf`<br>`2013_W2217938338_An_Improved_Fault_Detection_Methodology_for_Semiconduct.pdf` | OpenAlex 开放获取学术库（含 IEEE OA、MDPI、SpringerOpen 等同行评审期刊） |
| `02_wafer_defect_yield_metrology` | 27 | 83.21 | `.pdf`:27 | `2012_W297257425_Statistical_Methods_for_Enhanced_Metrology_in_Semicondu.pdf`<br>`2014_W2083600471_A_virtual_metrology_approach_for_maintenance_compensati.pdf` | OpenAlex 开放获取学术库（虚拟量测、晶圆缺陷与良率建模论文） |
| `03_lithography_opc_overlay` | 28 | 129.09 | `.pdf`:28 | `2001_W4231939088_Silicon_microelectronics_programs_at_the_National_Insti.pdf`<br>`2005_W4244405746_Electronics_and_Electrical_Engineering_Laboratory_Offic.pdf` | OpenAlex 开放获取学术库 & NIST 微电子光刻技术报告 |
| `04_etching_plasma_chamber` | 30 | 90.94 | `.pdf`:30 | `2000_W2162930691_Etching_methodologies_in_111_oriented_silicon_wafers.pdf`<br>`2006_W2044493643_Ultimate_Top_down_Etching_Processes_for_Future_Nanoscal.pdf` | OpenAlex 开放获取学术库（等离子体刻蚀/RIE/ALE 学术论文） |
| `05_cvd_ald_pvd_cmp` | 30 | 239.87 | `.pdf`:30 | `1998_W2165547088_Present_and_Future_Role_of_Chemical_Mechanical_Polishin.pdf`<br>`2000_W267707290_Modeling_and_Simulation_of_a_Tungsten_Chemical_Vapor_De.pdf` | OpenAlex 开放获取学术库（CMP、CVD、ALD、PVD 薄膜沉积论文） |
| `06_cmos_process_integration` | 8 | 64.71 | `.pdf`:8 | `2004_W2135201491_Ultra_thin_plasma_nitrided_oxide_gate_dielectrics_for_a.pdf`<br>`2007_W2277606777_Application_of_CMP_and_wafer_bonding_for_integrating_CM.pdf` | OpenAlex 开放获取学术库（CMOS 栅介质与工艺整合论文） |
| `09_reliability_fa_yield` | 72 | 132.89 | `.pdf`:72 | `electromigration_beol_2012_W2155022099_Time_Dependent_Dielectric_Breakdown_in_Copper_Low_.pdf`<br>`electromigration_beol_2018_W2808324120_Physical_Electrical_and_Reliability_Considerations.pdf` | OpenAlex（22 篇）+ arXiv.org 开放获取（50 篇，TDDB/BTI/HCI/电迁移/FA/良率） |
| `10_ion_implant_rta_thermal` | 36 | 134.44 | `.pdf`:36 | `dopant_diffusion_2002_arXiv_cond-mat_0208355v1_Encapsulation_of_phosphorus_dopants_in_silicon_for_t.pdf`<br>`dopant_diffusion_2011_arXiv_1105.4270v1_Change_in_the_microscopic_diffusion_mechanisms_of_bo.pdf` | arXiv.org 开放获取预印本库（离子注入、掺杂扩散与 RTA 热退火） |
| `11_wet_clean_contamination_amc` | 10 | 61.83 | `.pdf`:10 | `1986_W1666076402_Flat_plate_solar_array_project_Volume_5_Process_development.pdf`<br>`1991_W1523355106_Photovoltaic_Manufacturing_Technology_Phase_1_Final_report.pdf` | OpenAlex / 美国能源部及 NASA/NREL 硅片加工与湿法工艺公开报告 |
| `12_metrology_cdsem_ocd_afm` | 56 | 234.79 | `.pdf`:56 | `cdsem_arxiv_10112665v1_2010_metrology_of_euv_masks_by_euv_scatterometry_and_finite_e.pdf`<br>`cdsem_arxiv_231014815v1_2023_deep_learning_denoiser_assisted_roughness_measurements_e.pdf` | arXiv.org 开放获取预印本库（CD-SEM、OCD 散射测量、椭偏/XRR、缺陷检测） |
| `13_beol_copper_lowk_electroplating` | 61 | 248.82 | `.pdf`:61 | `1999_W2032726912_Copper_low-k_interconnects_for_smaller_and_faster_circuits.pdf`<br>`2004_W2499070019_Faraday_in_the_Fab__A_Look_at_Copper_Plating_Equipment_for_On-Chip_Wirin.pdf` | OpenAlex（45 篇）+ arXiv.org（16 篇）+ 美国能源部 OSTI.gov（3 篇，去重后净留 61 篇） |
| `14_packaging_wat_cp_test` | 45 | 244.71 | `.pdf`:45 | `W2008990681_2014_Cell-Aware_Test.pdf`<br>`W2034006357_1995_Electronics_and_Electrical_Engineering_Laboratory_technical_prog.pdf` | OpenAlex 开放获取学术库（WAT/CP 测试、探针卡、TSV 与 3D 封装） |
| `15_specialty_bcd_eflash_cis_sic` | 102 | 272.99 | `.pdf`:102 | `bcd_ldmos_2010_arxiv_1008_2835_Extended_p_Stepped_Gate_ESG_LDMOS_for_Improved_Per.pdf`<br>`bcd_ldmos_2020_arxiv_2005_14161_Time_resolution_and_power_consumption_of_a_monolit.pdf` | OpenAlex（14 篇）+ arXiv.org（88 篇，BCD/LDMOS、eFlash/NVM、CIS、RF-SOI、SiC/GaN 特色代工工艺） |

### 04_semiconductor_text_corpus/（140 个文件，810.85 MB）

大规模去重半导体长文本与问答语料

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `electrical_electronics_ir` | 11 | 53.24 | `.txt`:11 | `electrical_electronics_ir_part_001.txt`<br>`electrical_electronics_ir_part_002.txt` | HuggingFace `disham993/ElectricalElectronicsIR`（20,001 条去重微电子与电子工程检索语料） |
| `etch_ai_automation` | 1 | 0.00 | `.txt`:1 | `etch_ai_automation_part_001.txt` | HuggingFace `code5312/etch-ai-automation-data`（等离子体刻蚀仿真说明） |
| `scirepeval_semiconductor_papers` | 6 | 26.83 | `.txt`:6 | `scirepeval_semiconductor_papers_part_001.txt`<br>`scirepeval_semiconductor_papers_part_002.txt` | HuggingFace `sitloboi2012/semiconductor_scirepeval_v1`（源自 AllenAI SciRepEval 学术基准，1,561 篇去重半导体文献） |
| `semiconductor_plasma_etch_lit` | 2 | 7.18 | `.txt`:2 | `semiconductor_plasma_etch_lit_part_001.txt`<br>`semiconductor_plasma_etch_lit_part_002.txt` | HuggingFace `mkychsu/semiconductor_small`（4,088 条等离子体刻蚀与图形转移文献语料） |
| `semikong_qa_md` | 39 | 118.15 | `.md`:39 | `semikong_qa_shard_01.md`<br>`semikong_qa_shard_02.md` | HuggingFace `sitloboi2012/SemiKong-Training-Dataset`（AItomatic / 东京电子 TEL / AI Alliance 联合发布的 SemiKong 开源半导体大模型训练集，19,296 条去重问答） |
| `uspto_semiconductor_patents_txt` | 17 | 136.26 | `.txt`:17 | `uspto_semiconductor_patents_001.txt`<br>`uspto_semiconductor_patents_002.txt` | USPTO 美国专利商标局（via HuggingFace `NortheasternUniversity/big_patent` Batch 1 分片，严格按 `H01L`/`G03F`/`C23C` 晶圆制造筛选，5,829 项去重专利） |
| `uspto_patents_batch2_txt` | 45 | 355.03 | `.txt`:45 | `uspto_semi_batch2_001.txt`<br>`uspto_semi_batch2_002.txt` | USPTO 美国专利商标局（via HuggingFace `NortheasternUniversity/big_patent` CPC Section H 分片 `12..23`，与 Batch 1 零重叠，14,730 项去重专利） |
| `uspto_patents_batch3_md` | 19 | 114.16 | `.md`:19 | `uspto_semi_patents_md_001.md`<br>`uspto_semi_patents_md_002.md` | USPTO 美国专利商标局（via HuggingFace `NortheasternUniversity/big_patent` 分片 `26..40`，零重叠，结构化 Markdown 专利分片） |

### 04_sft_and_eval_datasets/（231 个文件，0.10 MB）

晶圆厂多步排障 Agent 评测基准包

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `SamuelChien821__semikongbench-100` | 231 | 0.10 | `.json`:79, `.md`:51, `.csv`:50, `.yaml`:20, `.eml`:10, `.xlsx`:10, `.log`:10, `(no_ext)`:1 | `README.md`<br>`01-shift-request.eml`<br>`LICENSE-DATA` | HuggingFace `SamuelChien821/semikongbench-100`（SemiKong 生态晶圆厂运维与工具调用多步排障基准集） |

### 05_fab_wikis_markdown/（1,557 个文件，10.83 MB）

结构化 Markdown 知识库（带 YAML 元数据）

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `cleanroom_process_md` | 349 | 2.04 | `.md`:349 | `byu_cleanroom_Acid_Safety.md`<br>`byu_cleanroom_Deposition_Growth.md`<br>`halbleiter_2_5D_Integration_The_Interposer.md` | 德国 Halbleiter.org（179 篇）、Wikimedia Wikibooks（113 篇，含 *Semiconductors*/*Microtechnology*）、杨百翰大学 BYU Cleanroom（37 篇）、Wikiversity（20 篇） |
| `ucsb_nanofab_wiki` | 308 | 1.72 | `.md`:308 | `ADT_7100_-_Initial_Setup_Before_Cutting.md`<br>`ASML_5500_Choose_Marks_for_Prealignment.md` | 加州大学圣巴巴拉分校洁净室官方 Wiki（UCSB Nanofab `wiki.nanofab.ucsb.edu` MediaWiki API 直采） |
| `wikipedia_semiconductor_md` | 900 | 7.08 | `.md`:900 | `Photolithography.md`<br>`Reactive-ion_etching.md`<br>`Chemical-mechanical_polishing.md` | Wikimedia Foundation 英文 Wikipedia MediaWiki API（覆盖半导体制造、光刻、刻蚀、薄膜沉积、真空、洁净室、CMOS、量测、EDA 等 12 大分类） |

### 06_chinese_fab_knowledge/（48 个文件，141.47 MB）

中文晶圆厂半导体制造知识库

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `zh_fab_pdfs` | 17 | 140.34 | `.pdf`:17 | `01_HIT_微电子制造科学原理与工程技术讲义.pdf`<br>`02_中科院半导体所_图解半导体制造工艺教程.pdf`<br>`13_中微公司_688012_半导体刻蚀与薄膜设备报告.pdf` | 哈尔滨工业大学（HIT）、中国科学院半导体研究所（CAS）、中国科学技术大学（USTC）、同济大学、长江大学、华北电力大学、北京工业大学学报、东北大学学报、中国激光杂志社；上交所科创板/巨潮资讯/港交所官方公告（中微公司 688012、华海清科 688120、华虹公司 688347、中芯国际）；广发证券深度研报与公开 SPC/CIM 方案 |
| `zh_hf_datasets_txt` | 1 | 0.77 | `.txt`:1 | `zh_hf_semiconductor_shard_001.txt` | HuggingFace 中文半导体数据集（`jclian91/embedding_exp_semiconductor`、`qianqianliu/fintune-chips-data`、`shaowenchen/baikeqa_zh`、`suolyer/baike` 筛选去重） |
| `zh_wikipedia_semi_md` | 30 | 0.36 | `.md`:30 | `130纳米制程.md`<br>`2.5D集成电路.md` | Wikimedia Foundation 中文 Wikipedia MediaWiki API（`zh.wikipedia.org` 半导体制造分类） |

### 07_open_textbooks_and_manuals/（81 个文件，347.53 MB）

长篇半导体专著、技术手册、硕博学位论文及 2024–2026 前沿预印本 PDF

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `(root)` | 81 | 347.53 | `.pdf`:81 | `OSTI_2020_1819546_Direct_metal_contacts_printing_on_4H-SiC_for_alpha_detec.pdf`<br>`OSTI_2022_2004487_Design_and_fabrication_of_multi-metal_patterned_target_a.pdf` | 美国能源部科技信息办公室（US DOE OSTI.gov，39 份官方技术报告/手册 + 2 篇博士学位论文）与 arXiv.org（41 篇 2024–2026 半导体制造前沿预印本，去重后净留 81 份） |

### 08_office_web_tabular_formats/（211 个文件，167.71 MB）

多格式企业级 RAG 异构文档集合（Word / PPT / Excel / HTML / CSV / JSONL）

| 子目录 | 文件数 | 容量 (MB) | 格式构成 | 代表文件样例 | 权威获取来源 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `csv_fab_data` | 1 | 94.29 | `.csv`:1 | `HF_Photonic_IC_Yield_photonic-integrated-circuit-yield.csv` | HuggingFace `Taylor658/photonic-integrated-circuit-yield`（公开集成电路制造良率大表） |
| `excel_xlsx` | 3 | 0.02 | `.xlsx`:3 | `Fab_Equipment_Alarms_SpareParts_PM_Master.xlsx`<br>`Fab_FDC_UCI_SECOM_Sensor_Analytics.xlsx`<br>`Semiconductor_28nm_55nm_Process_Window_Specs.xlsx` | 基于本地 Edwards/Pfeiffer/AE/MKS/VAT 真实手册报警码、28nm–55nm 工艺参数窗口及 UCI SECOM 框架编制的多 Sheet 工程工作簿（供 LangGraph Agent 工具调用与 Excel 解析测试） |
| `html_manuals` | 194 | 22.36 | `.html`:194 | `28_nm_process.html`<br>`Photolithography.html`<br>`半导体器件制造.html` | UCSB Nanofab 洁净室官网（`wiki.nanofab.ucsb.edu`）与中英文 Wikipedia 半导体制造专题原始渲染 HTML |
| `json_structured` | 4 | 50.54 | `.jsonl`:3, `.json`:1 | `HF_WaferSAGE_Wafermap_VQA_train-00000-of-00001.jsonl`<br>`arXiv_Semiconductor_Fab_Papers_Metadata_Abstracts.jsonl`<br>`HF_SemiFA_930_FailureAnalysis_val.jsonl` | HuggingFace `Niraya666/WaferSAGE-Wafermap-VQA-Dataset`（15,253 条）、`ShivamChand/SemiFA-930`、arXiv.org API（1,410 篇）、基于 SEMI E4/E5/E30/E37 标准整理的 SECS/GEM Schema |
| `ppt_pptx` | 4 | 0.49 | `.pptx`:3, `.ppt`:1 | `Auburn_VLSI_Wafer_Yield_Defects_Lecture.ppt`<br>`Training_28nm_55nm_Wafer_Fab_Process_Integration_Overview.pptx`<br>`Training_Semiconductor_Equipment_Alarm_and_FDC_Troubleshooting.pptx` | 奥本大学（Auburn University）VLSI 晶圆良率原版 `.ppt` 课件 + 基于 28nm–55nm 产线工艺/排障/SPC-APC 体系编制的 3 份 `.pptx` 培训课件样例 |
| `word_docx` | 5 | 0.01 | `.docx`:5 | `SOP_28nm_Poly_Etch_Chamber_Seasoning_and_PM_Recovery.docx`<br>`OCAP_28nm_ArF_Lithography_Overlay_and_CD_Excursion.docx`<br>`8D_Report_28nm_M1_Cu_CMP_MicroScratch_Excursion.docx` | 基于 28nm–55nm 晶圆厂真实业务场景（刻蚀 PM、ArF 光刻 OCAP、Cu-CMP 8D 报告、RCA 湿法安全、CIM/SECS-GEM 集成）编制的 5 份带表格双语 Word SOP/报告样例 |

---

## 五、项目二 RAG 建库与元数据路由建议

1. **多格式解析流水线（Document Ingestion）：**
   - **PDF（`01_oem_manuals` / `02_fab_sops_and_processes` / `03_domain_textbooks_papers` / `06_chinese_fab_knowledge/zh_fab_pdfs` / `07_open_textbooks_and_manuals`）：** 采用版面分析 + 表格抽取（如 MinerU / Docling / Unstructured / PyMuPDF），保留原文页码 `page_num` 用于强制溯源引用。
   - **Word / PPT / Excel（`08_office_web_tabular_formats/`）：** 使用 `python-docx`、`python-pptx`、`openpyxl` 提取正文、表格与多 Sheet 结构，确保 SOP 表格、OCAP 矩阵与报警码字典完整切块。
   - **Markdown / HTML / TXT（`04_` / `05_` / `06_` / `08_.../html_manuals`）：** 按 `#`/`##` 标题层级或 HTML DOM 节点做父子文档分块（Parent-Child Chunking），直接解析 YAML frontmatter 写入元数据。
2. **元数据路由隔离（Metadata Routing）：**
   - 直接读取 `manifest.json` 中的 `top_category`、`sub_category` 与文件名解析出的 `vendor`/`tool_model`/`process_module` 字段，在混合检索（BM25 + BGE + Rerank）前按工艺模块/机台型号过滤，避免跨机台参数混淆。
   - 扫描 `data/` 入库时排除 `scripts/` 与 `_reports/` 目录。
3. **LangGraph 智能排障 Agent 工具库：**
   - 将 `08_office_web_tabular_formats/excel_xlsx/Fab_Equipment_Alarms_SpareParts_PM_Master.xlsx`、`csv_fab_data/` 以及 `04_sft_and_eval_datasets/SamuelChien821__semikongbench-100/` 接入 Agent 的实时日志查询与备件库存查询工具。
