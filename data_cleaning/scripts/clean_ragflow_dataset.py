"""
Round-2 Lossless Cleaning, High-Value Rescue & Document-Level Train/Eval Split
for RAGFlow (DeepDoc) + 27B SFT / On-Policy DPO Alignment Pipeline.

Principles:
1. Keep ALL genuine semiconductor big manuals (flag PDFs > 10 MB with `needs_chapter_split=True`
   for industrial TOC chapter splitting + page_offset preservation).
2. Keep heterogeneous formats (PDF/MD/HTML/DOCX/XLSX/PPTX/JSON) with unified adaptive
   citation anchor schemas (`page_num` / `section_heading` / `sheet_row`).
3. Rescue curated high-value Smart Fab 2026 arXiv papers, FDC/PdM/Yield/Etch/Metrology
   engineering surveys, and 5 Chinese domestic equipment/foundry overview reports (isolated
   under `zh_industry_overview/`).
4. Move out only non-RAGFlow agent fragments (SemiKongBench), NIST agency annual reports,
   conflicting multi-university duplicate SOPs, non-fab microscopy/TCAD manuals, and <1KB
   stub/duplicate draft markdowns — strictly lossless to `data_archive_noncore/`.
5. Generate deterministic, leak-free document-level `kb_train` (~80%) vs `kb_eval_frozen` (~20%)
   splits stratified by equipment category/model.
"""

import hashlib
import json
import os
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))
ARCHIVE_DIR = Path(os.environ.get("SEMI_ARCHIVE_DIR", "./data_archive_noncore"))
REPORT_DIR = DATA_DIR / "_reports"
SPLITS_DIR = DATA_DIR / "splits"

SKIP_TOP_DIRS = {"scripts", "_reports", "splits"}
SKIP_ROOT_FILES = {
    "manifest.json",
    "manifest_core.json",
    "manifest_ragflow.json",
    "README_DATA_CATALOG.md",
    "DATA_CLEANING_REPORT.md",
}

# --- A. RESCUE LISTS (from data_archive_noncore -> data) ---
RESCUE_SMARTFAB_2026 = [
    "arXiv_2026_2606.00923_Graph_Attention-Based_Virtual_Metrology_for_Film_Deposit.pdf",
    "arXiv_2026_2606.09227_Trustworthy_Smart_Fabs_via_Professional_Proxies_Scaling_.pdf",
    "arXiv_2026_2606.24173_Lightweight_Transformer_Models_for_On-Device_Fault_Detec.pdf",
    "arXiv_2026_2607.23082_Scoping_Review_of_AI_Metrology_and_ESG_in_the_Semiconduc.pdf",
    "arXiv_2026_2608.30410_SePArate_Segmenting_Patterns_from_Defects_in_Wafer_Manuf.pdf",
    "arXiv_2026_2611.16172_Self-Supervised_Attention-Based_Virtual_Metrology_for_CM.pdf",
    "arXiv_2026_2612.19555_A_Multi-Agent_Prover-Verifier_Framework_for_Root_Cause_A.pdf",
]

RESCUE_FDC_YIELD_PAPERS = [
    ("01_fdc_pdm_fault_diagnosis", "2019_W2996521480_A_Survey_of_Predictive_Maintenance_Systems_Purposes_and.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2019_W4406613075_Process_Optimization_in_Semiconductor_Manufacturing_The.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2021_W3126720116_A_Review_of_Data_Mining_Applications_in_Semiconductor_M.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2021_W7162036287_Predictive_Maintenance_Strategies_for_Semiconductor_Fab.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2022_W4410517465_AI_Powered_Fault_Detection_In_Semiconductor_Fabrication.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2023_W4383343635_Fault_diagnosis_and_self_healing_for_smart_manufacturin.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2023_W4388573975_Application_of_1D_ResNet_for_Multivariate_Fault_Detecti.pdf"),
    ("01_fdc_pdm_fault_diagnosis", "2024_W4404258700_Two_Step_Framework_for_Predictive_Maintenance_of_Cryoge.pdf"),
    ("02_wafer_defect_yield_metrology", "2020_W3004330853_A_Light_Weighted_CNN_Model_for_Wafer_Structural_Defect_.pdf"),
    ("02_wafer_defect_yield_metrology", "2020_W3088622113_Rotation_Invariant_Wafer_Map_Pattern_Classification_Wit.pdf"),
    ("02_wafer_defect_yield_metrology", "2020_W3096084562_A_Novel_Framework_for_Semiconductor_Manufacturing_Final.pdf"),
    ("02_wafer_defect_yield_metrology", "2021_W3158100850_A_Realizable_Overlay_Virtual_Metrology_System_in_Semico.pdf"),
    ("02_wafer_defect_yield_metrology", "2023_W4385965919_Automated_Semiconductor_Defect_Inspection_in_Scanning_E.pdf"),
    ("02_wafer_defect_yield_metrology", "2023_W4389352597_Machine_Learning_on_Multiplexed_Optical_Metrology_Patte.pdf"),
    ("04_etching_plasma_chamber", "2019_W2944926599_Atomic_layer_etching_of_SiO2_with_Ar_and_CHF3_plasmas_A.pdf"),
    ("04_etching_plasma_chamber", "2019_W7128946378_Etching_of_Thin_Layers_to_Atomic_Layers_An_Overview_on_.pdf"),
    ("04_etching_plasma_chamber", "2021_W3157426800_Metasurface_Fabrication_by_Cryogenic_and_Bosch_Deep_Rea.pdf"),
    ("04_etching_plasma_chamber", "2021_W4200388426_A_Review_Inductively_Coupled_Plasma_Reactive_Ion_Etchin.pdf"),
    ("09_reliability_fa_yield", "electromigration_beol_2018_W2808324120_Physical_Electrical_and_Reliability_Considerations.pdf"),
    ("09_reliability_fa_yield", "electromigration_beol_2018_W2861359297_Copper_Metal_for_Semiconductor_Interconnects.pdf"),
    ("09_reliability_fa_yield", "electromigration_beol_2022_W4281694131_Recent_Progress_in_Physics_Based_Modeling_of_Elect.pdf"),
    ("09_reliability_fa_yield", "electromigration_beol_2024_W4401014895_Electromigration_in_Nano_Interconnects_Determining.pdf"),
    ("12_metrology_cdsem_ocd_afm", "cdsem_arxiv_231114947v1_2023_application_of_machine_learning_method_to_model_based_li.pdf"),
    ("12_metrology_cdsem_ocd_afm", "cdsem_arxiv_261005812v1_2026_feature_identification_for_parameter_extraction_and_defe.pdf"),
    ("12_metrology_cdsem_ocd_afm", "cdsem_arxiv_261134507v1_2026_afm_metrology_for_3d_high_aspect_ratio_semiconductor_str.pdf"),
]

RESCUE_ZH_INDUSTRY_REPORTS = [
    "13_中微公司_688012_半导体刻蚀与薄膜设备报告.pdf",
    "15_华海清科_688120_CMP化学机械抛光设备报告.pdf",
    "16_华虹公司_688347_特色工艺晶圆代工报告.pdf",
    "17_中芯国际_28nm与成熟先进制程晶圆代工报告.pdf",
    "24_广发证券_半导体热工艺氧化扩散与清洗设备深度研究.pdf",
]

# --- B. ARCHIVE LISTS (from data -> data_archive_noncore) ---

# 17 NIST / OSTI lab annual reports & reference-material research docs inside semi_cim_sematech
# (Keep Cimetrix 5, Mitsubishi GEM300, Omron SECS/GEM, SEMATECH APC/OEE, Selete 300mm, PMS ISO14644-2, NIST Safety = 11 engineering standards)
ARCHIVE_NIST_REPORTS = {
    "ISMI_SEMATECH_06124825A_Environmental_Characterization_Semiconductor_Equipment.pdf",
    "NBS_SP_400_64_Resistivity_Dopant_Density_Silicon_Wafer.pdf",
    "NISTIR_5851_National_Semiconductor_Metrology_Program_Portfolio.pdf",
    "NISTIR_6498_SEM_Sentinel_CD_SEM_Performance_Measurement.pdf",
    "NISTIR_6884_Silicon_Microelectronics_Programs_at_NIST.pdf",
    "NISTIR_7604_Semiconductor_Microelectronics_Nanoelectronics_Programs.pdf",
    "NIST_SP_250_96_Dimensional_Measurement_Nanostructures_CD_SEM.pdf",
    "NIST_SP_260_165_Calibrated_Overlay_Wafer_Standard_SRM5000.pdf",
    "NIST_SP_400_100_Thin_Film_Reference_Materials_Ellipsometry.pdf",
    "NIST_SP_400_97_Wafer_Level_DC_Parametric_Test_Structures.pdf",
    "NIST_SP_400_99_Interlaboratory_Study_Ellipsometry_SiO2_on_Si.pdf",
    "OSTI_SEMATECH_8463_Particle_Defect_Reduction_PVD_Systems.pdf",
    "OSTI_SEMATECH_973695_Contaminated_EUV_Mask_Cleaning_Evaluation.pdf",
    "OSTI_SEMATECH_CFMRC_554148_Contamination_Free_Manufacturing.pdf",
    "OSTI_SEMATECH_ORNL_245638_Spatial_Signature_Analysis_Wafermaps.pdf",
    "OSTI_SEMATECH_ORNL_453520_Automated_Defect_Classification_SSA.pdf",
    "OSTI_SEMATECH_ORNL_658386_Rapid_Yield_Learning_Optical_Defect_Analysis.pdf",
}

# Non-fab microscopy/TCAD manuals & conflicting multi-university duplicate SOPs in 02_fab_sops_and_processes
ARCHIVE_SOPS_NONFAB_OR_CONFLICT = {
    # Non-fab general microscope & TCAD simulation software
    "Utah_Keyence_VHX5000_Optical_Inspection_Manual.pdf",
    "Stanford_TSUPREM4_IonImplant_Process_Manual.pdf",
    # Duplicate HMDS ovens (keep NIST_YES_310TA_HMDS_VaporPrime_Manual.pdf)
    "Harvard_CNS_YES_HMDS_VaporPrime_SOP.pdf",
    "UCI_INRF_YES15_HMDS_Oven_SOP.pdf",
    "UFL_NRF_Lithography_Processes_HMDS_SOP.pdf",
    "UKansas_YES_310TA_HMDS_Oven_SOP.pdf",
    # Duplicate O2 Plasma Ashers (keep UCI_O2_Plasma_Asher_SOP.pdf)
    "CUNY_ASRC_Oxygen_Plasma_Asher_SOP.pdf",
    "TAMU_Oxygen_Plasma_Asher_SOP.pdf",
    "UFL_NRF_Oxygen_Plasma_Asher_Descum_SOP.pdf",
    # Duplicate E-Beam evaporators (keep UPenn_Lesker_PVD75_EBeam_Evaporator_SOP.pdf as single representative)
    "ASU_CHA_EBeam_Evaporator_SOP.pdf",
    "NotreDame_Oerlikon_EBeam_Evaporator_SOP.pdf",
    "UCI_INRF_CHA_Mark50_Evaporator_SOP.pdf",
    "UKansas_Thermionics_EBeam_Evaporator_SOP.pdf",
    "Utah_Denton_SJ20C_EBeam_Evaporator_SOP.pdf",
    # Duplicate / non-28nm contact mask aligners (keep ASML DUV Stepper + 1 KarlSuss MA6 UCI)
    "Harvard_CNS_ABM_Mask_Aligner_SOP.pdf",
    "Harvard_CNS_KarlSuss_MA6_SOP028.pdf",
    "UNL_MJB4_Mask_Aligner_SOP.pdf",
    "Utah_Suss_MA1006_Mask_Aligner_SOP.pdf",
    "Utah_Heidelberg_uPG101_DirectWrite_Manual.pdf",
    # Duplicate spin coaters (keep GMU_Photoresist_Workstation_SpinCoater_SOP.pdf)
    "ASU_Cee_Spinner_Hotplate_Combo_SOP.pdf",
    "UCI_INRF_Laurell_Photoresist_Spinner_SOP.pdf",
    # Duplicate ALD / Oxidation / RTP / Sputter / Ellipsometer / Profilometer
    "Harvard_CNS_Savannah_ALD_SOP.pdf",
    "UCI_INRF_Cambridge_ALD_SOP.pdf",
    "Utah_MarkIV_Oxidation_Furnace_SOP.pdf",
    "TAMU_Allwin21_AccuThermo_AW610M_RTP_SOP.pdf",
    "Duke_SMIF_Jipelec_JetFirst100_RTA_SOP.pdf",
    "Utah_Denton_Sputter_PVD_SOP.pdf",
    "UCI_INRF_PerkinElmer_2400_Dielectric_Sputter_SOP.pdf",
    "Utah_Gaertner_L117_Ellipsometer_SOP.pdf",
    "MIT_Ellipsometer_SOP.pdf",
    "Yale_Profilometer_SOP.pdf",
    "KU_CV_IV_ProbeStation_Manual.pdf",
}

# Duplicate experimental draft pages & off-topic non-fab drafts in UCSB wiki
ARCHIVE_UCSB_DRAFTS = {
    "Test_Data_of_Etching_SiO2_with_CHF3_CF4-Florine_ICP_Etcher.md",
    "Test_Data_of_etching_SiO2_with_CHF3_CF4-Florine.md",
    "Test_Data_of_etching_SiO2_with_CHF3_CF4-ICP1.md",
    "Test_Data_of_etching_SiO2_with_CHF3_CF4.md",
    "Test_Data_of_etching_SiO2_with_CHF3_CF4_O2.md",
    "Test_Data_of_etching_SiO2_with_CHF3_CF4_O2_using_this_recipe_only_for_Fluorine_etch_o.md",
    "SiO2_Etching_Test_using_CF4_CHF3.md",
    "Logitech_WBS7_-_Procedure_for_Wax_Mounting_with_Spin-On_Crystalbond.md",
    "Logitech_WBS7_-_Procedure_for_Wax_Mounting_with_bulk_Crystalbond_Stick.md",
    "Measurements_and_Imaging_with_Amscope_Camera_-_Quickstart_Usage_Guide.md",
    "Wafer_Coating_Process_Traveler1.md",
    "Wafer_Scanning_Coating_Process_Traveler_combined_less_detailed.md",
}

# Explicit document-level Frozen Eval set for OEM manuals (stratified by equipment family!)
# Ensures EVERY equipment family has unseen sibling models in `kb_eval_frozen` for true
# cross-tool anti-hallucination & zero-leakage evaluation!
FROZEN_EVAL_OEM_EXACT = {
    # Dry Pumps (vs Edwards EPX/EXS/nXRi + Leybold SOGEVAC in train)
    "Leybold_DRYVAC_DV450_DV1200_Manual.pdf",
    "Edwards_QDP40_QDP80_Drystar_Pump_Manual.pdf",
    # Turbo Pumps (vs Pfeiffer HiPace 300/1500/Artisan + Agilent TV301SF in train)
    "Pfeiffer_HiPace_800M_Manual.pdf",
    "Leybold_TURBOVAC_Classic_Operating_Manual.pdf",
    # MFC & Valves (vs Horiba Z500/S48 + MKS 247D/Baratron + VAT 01/651 in train)
    "MKS_GSeries_GE50A_GM50A_MFC_Manual.pdf",
    "Horiba_SEC_N100_MFC_Manual.pdf",
    "VAT_Series_10_8_UHV_Gate_Valve_Manual.pdf",
    # Vacuum Gauges & Leak Detectors (vs Agilent XGS600/VS + INFICON VGC402 in train)
    "INFICON_VGC501_VGC502_VGC503_Manual.pdf",
    "Leybold_Phoenix_L300i_Leak_Detector_Manual.pdf",
    # RF Power (vs AE Cesar 1310 / MDX500 / MDX MIT in train)
    "AdvancedEnergy_RFX600_RF_Generator_Manual.pdf",
    # Chillers / Metrology / Cryo / Parametric Test (vs SMC HRS / Thermo Merlin / KLA Surfscan & P17 / Brooks 8200 / Keithley 4200 in train)
    "Thermo_NESLAB_ThermoFlex_Chiller_Manual.pdf",
    "KLA_Tencor_AlphaStep_DSeries_User_Manual.pdf",
    "Keysight_B1500A_User_Guide.pdf",
    "Brooks_CTI_OnBoard_IS1000_Cryopump_Manual.pdf",
    # SECS/GEM & CIM Standards (vs EdgeIntegration / Mitsubishi / Cimetrix others / Omron / SEMATECH in train)
    "GPD_Global_SECS_GEM_Standards_Guide.pdf",
    "Cimetrix_Introduction_to_SEMI_EDA_Interface_A_WhitePaper.pdf",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def prune_empty_dirs(root: Path):
    removed = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        p = Path(dirpath)
        if p == root:
            continue
        if any(part in SKIP_TOP_DIRS for part in p.relative_to(root).parts):
            continue
        if not any(p.iterdir()):
            p.rmdir()
            removed.append(p.relative_to(root).as_posix())
    return removed


def infer_metadata(rel: Path, sz: int):
    parts = rel.parts
    top = parts[0]
    sub = parts[1] if len(parts) > 2 else "(root)"
    ext = rel.suffix.lower() or "(no_ext)"

    # Doc type, citation anchor, RAGFlow template
    if top == "01_oem_manuals":
        if sub in ("secs_gem_standards", "semi_cim_sematech"):
            doc_type = "semi_standard"
        else:
            doc_type = "oem_manual"
        anchor = "page_num"
        tpl = "manual"
    elif top == "02_fab_sops_and_processes":
        doc_type = "equipment_sop"
        anchor = "page_num"
        tpl = "manual"
    elif top == "03_smartfab_fdc_yield_papers":
        doc_type = "smartfab_paper"
        anchor = "page_num"
        tpl = "paper"
    elif top == "05_fab_wikis_markdown":
        doc_type = "tool_wiki_md" if sub == "ucsb_nanofab_wiki" else "process_textbook_md"
        anchor = "section_heading"
        tpl = "naive"
    elif top == "06_chinese_fab_knowledge":
        doc_type = "zh_industry_overview" if sub == "zh_industry_overview" else "zh_engineering_pdf"
        anchor = "page_num"
        tpl = "book" if sz > 10 * 1024 * 1024 else "paper"
    elif top == "08_office_web_tabular_formats":
        if sub == "excel_xlsx":
            doc_type, anchor, tpl = "operational_excel", "sheet_row", "table"
        elif sub == "word_docx":
            doc_type, anchor, tpl = "fab_docx", "section_heading", "manual"
        elif sub == "ppt_pptx":
            doc_type, anchor, tpl = "training_pptx", "page_num", "presentation"
        elif sub == "json_structured":
            doc_type, anchor, tpl = "secs_gem_schema", "section_heading", "naive"
        else:
            doc_type, anchor, tpl = "bilingual_wiki_html", "section_heading", "naive"
    else:
        doc_type, anchor, tpl = "other", "section_heading", "naive"

    needs_chapter_split = (ext == ".pdf" and sz >= 10 * 1024 * 1024)
    return doc_type, anchor, tpl, needs_chapter_split


def assign_stratified_splits(records):
    """Deterministic document-level split: ~80% kb_train, ~20% kb_eval_frozen,
    explicitly stratified by OEM equipment family and balanced across every doc_type."""
    by_type = defaultdict(list)
    for r in records:
        if r["top_dir"] == "01_oem_manuals":
            r["split"] = "kb_eval_frozen" if Path(r["rel_path"]).name in FROZEN_EVAL_OEM_EXACT else "kb_train"
        elif r["doc_type"] in ("operational_excel", "secs_gem_schema"):
            r["split"] = "kb_train"
        else:
            by_type[r["doc_type"]].append(r)

    for dtype, grp in by_type.items():
        # Deterministic ordering by sha256 so split is 100% reproducible
        grp.sort(key=lambda x: x["sha256"])
        n = len(grp)
        eval_target = max(1, round(n * 0.20)) if n >= 4 else 0
        # Pick evenly spaced indices for eval
        eval_indices = set()
        if eval_target > 0:
            step = n / eval_target
            for i in range(eval_target):
                eval_indices.add(int((i + 0.5) * step))
        for idx, r in enumerate(grp):
            r["split"] = "kb_eval_frozen" if idx in eval_indices else "kb_train"


def main():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    rescued_log = []
    archived_r2_log = []

    # --- STEP 1: RESCUE HIGH-VALUE DATA FROM ARCHIVE ---
    # 1a. 7 Smart Fab 2026 arXiv papers
    for fn in RESCUE_SMARTFAB_2026:
        src = ARCHIVE_DIR / "07_open_textbooks_and_manuals" / fn
        dst = DATA_DIR / "03_smartfab_fdc_yield_papers" / "smartfab_2026_arxiv" / fn
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            rescued_log.append({"from": src.relative_to(ARCHIVE_DIR).as_posix(), "to": dst.relative_to(DATA_DIR).as_posix(), "group": "smartfab_2026_arxiv", "size_bytes": dst.stat().st_size})

    # 1b. 25 Curated FDC / PdM / Yield / Etch / Reliability / Metrology papers
    for sub, fn in RESCUE_FDC_YIELD_PAPERS:
        src = ARCHIVE_DIR / "03_domain_textbooks_papers" / sub / fn
        dst = DATA_DIR / "03_smartfab_fdc_yield_papers" / "fdc_pdm_yield_surveys" / sub / fn
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            rescued_log.append({"from": src.relative_to(ARCHIVE_DIR).as_posix(), "to": dst.relative_to(DATA_DIR).as_posix(), "group": "fdc_pdm_yield_surveys", "size_bytes": dst.stat().st_size})

    # 1c. 5 Chinese domestic equipment / foundry reports (isolated folder)
    for fn in RESCUE_ZH_INDUSTRY_REPORTS:
        src = ARCHIVE_DIR / "06_chinese_fab_knowledge" / "zh_fab_pdfs" / fn
        dst = DATA_DIR / "06_chinese_fab_knowledge" / "zh_industry_overview" / fn
        if src.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            rescued_log.append({"from": src.relative_to(ARCHIVE_DIR).as_posix(), "to": dst.relative_to(DATA_DIR).as_posix(), "group": "zh_industry_overview", "size_bytes": dst.stat().st_size})

    # --- STEP 2: ARCHIVE NON-RAGFLOW FRAGMENTS / CONFLICTS / STUBS ---
    def move_to_archive(fp: Path, category: str, reason: str):
        rel = fp.relative_to(DATA_DIR)
        sz = fp.stat().st_size
        dest = ARCHIVE_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(fp), str(dest))
        archived_r2_log.append({
            "rel_path": rel.as_posix(),
            "size_bytes": sz,
            "category": category,
            "reason": reason,
        })

    # 2a. SemiKongBench agent fragments (entire folder)
    sk_dir = DATA_DIR / "04_sft_and_eval_datasets"
    if sk_dir.exists():
        for fp in sorted(p for p in sk_dir.rglob("*") if p.is_file()):
            move_to_archive(fp, "non_ragflow_agent_fragments", "新方案取消多步工具调用 Agent，无手册结构的日志/邮件/YAML 碎片移至归档区")

    # 2b. 17 NIST / OSTI annual reports in semi_cim_sematech
    semi_dir = DATA_DIR / "01_oem_manuals" / "semi_cim_sematech"
    if semi_dir.exists():
        for fn in sorted(ARCHIVE_NIST_REPORTS):
            fp = semi_dir / fn
            if fp.exists():
                move_to_archive(fp, "nist_lab_annual_reports", "国家实验室项目年报与标样科研报告，无具体机台型号与排障规范")

    # 2c. Non-fab microscopy/TCAD & conflicting duplicate university SOPs
    sop_dir = DATA_DIR / "02_fab_sops_and_processes"
    if sop_dir.exists():
        for fp in sorted(p for p in sop_dir.rglob("*.pdf") if p.is_file()):
            if fp.name in ARCHIVE_SOPS_NONFAB_OR_CONFLICT:
                cat = "non_fab_microscope_or_tcad" if fp.name in ("Utah_Keyence_VHX5000_Optical_Inspection_Manual.pdf", "Stanford_TSUPREM4_IonImplant_Process_Manual.pdf") else "duplicate_conflicting_university_sop"
                rsn = "非晶圆厂量产机台（通用显微镜/TCAD仿真软件）" if cat == "non_fab_microscope_or_tcad" else "多校同机型重复 SOP（存在参数/步骤冲突，每类已保留最全 1-2 份权威代表）"
                move_to_archive(fp, cat, rsn)

    # 2d. UCSB duplicate draft notes & <1KB stub directory pages in cleanroom_process_md
    ucsb_dir = DATA_DIR / "05_fab_wikis_markdown" / "ucsb_nanofab_wiki"
    if ucsb_dir.exists():
        for fn in sorted(ARCHIVE_UCSB_DRAFTS):
            fp = ucsb_dir / fn
            if fp.exists():
                move_to_archive(fp, "ucsb_duplicate_drafts_misc", "重复刻蚀实验草稿、蜡粘片或相机指南等非核心机台文档")

    proc_md_dir = DATA_DIR / "05_fab_wikis_markdown" / "cleanroom_process_md"
    if proc_md_dir.exists():
        for fp in sorted(proc_md_dir.glob("*.md")):
            if fp.stat().st_size < 1000:
                move_to_archive(fp, "short_stub_markdown_lt1kb", "小于 1KB 的纯目录占位/极短概览页，信息密度过低")

    pruned_dirs = prune_empty_dirs(DATA_DIR)

    # --- STEP 3: FULL VALIDATION, METADATA ENRICHMENT & DOC-LEVEL SPLIT ---
    kept_records = []
    validation_issues = []
    seen_hashes = {}
    large_pdfs = []

    for dirpath, dirnames, filenames in os.walk(DATA_DIR):
        rel_dir = Path(dirpath).relative_to(DATA_DIR)
        if rel_dir.parts and rel_dir.parts[0] in SKIP_TOP_DIRS:
            dirnames[:] = []
            continue
        for fn in sorted(filenames):
            fp = Path(dirpath) / fn
            rel = fp.relative_to(DATA_DIR)
            if len(rel.parts) == 1 and fn in SKIP_ROOT_FILES:
                continue
            sz = fp.stat().st_size
            ext = fp.suffix.lower() or "(no_ext)"
            if sz == 0:
                validation_issues.append({"rel_path": rel.as_posix(), "issue": "empty_0_bytes"})
            if ext == ".pdf":
                with open(fp, "rb") as f:
                    if f.read(5) != b"%PDF-":
                        validation_issues.append({"rel_path": rel.as_posix(), "issue": "invalid_pdf_header"})
            elif ext == ".json":
                try:
                    json.loads(fp.read_text(encoding="utf-8"))
                except Exception as e:
                    validation_issues.append({"rel_path": rel.as_posix(), "issue": f"invalid_json:{e}"})

            h = sha256_file(fp)
            if h in seen_hashes:
                validation_issues.append({"rel_path": rel.as_posix(), "issue": f"duplicate_of:{seen_hashes[h]}"})
            seen_hashes[h] = rel.as_posix()

            doc_type, anchor, tpl, needs_split = infer_metadata(rel, sz)

            rec = {
                "rel_path": rel.as_posix(),
                "top_dir": rel.parts[0],
                "sub_dir": rel.parts[1] if len(rel.parts) > 2 else "(root)",
                "ext": ext,
                "size_bytes": sz,
                "size_mb": round(sz / (1024 * 1024), 3),
                "sha256": h,
                "doc_type": doc_type,
                "citation_anchor_type": anchor,
                "ragflow_parser_template": tpl,
                "needs_chapter_split": needs_split,
                "split": "kb_train",
            }
            kept_records.append(rec)

    assign_stratified_splits(kept_records)
    for r in kept_records:
        if r["needs_chapter_split"]:
            large_pdfs.append({
                "rel_path": r["rel_path"],
                "size_mb": round(r["size_bytes"] / (1024 * 1024), 2),
                "doc_type": r["doc_type"],
                "split": r["split"],
            })

    large_pdfs.sort(key=lambda x: -x["size_mb"])

    # Aggregate stats
    by_top = defaultdict(lambda: {"count": 0, "size_bytes": 0, "exts": Counter()})
    by_type = defaultdict(lambda: {"count": 0, "size_bytes": 0, "train": 0, "eval": 0})
    by_split = defaultdict(lambda: {"count": 0, "size_bytes": 0})
    by_anchor = Counter()

    for r in kept_records:
        by_top[r["top_dir"]]["count"] += 1
        by_top[r["top_dir"]]["size_bytes"] += r["size_bytes"]
        by_top[r["top_dir"]]["exts"][r["ext"]] += 1

        by_type[r["doc_type"]]["count"] += 1
        by_type[r["doc_type"]]["size_bytes"] += r["size_bytes"]
        if r["split"] == "kb_train":
            by_type[r["doc_type"]]["train"] += 1
        else:
            by_type[r["doc_type"]]["eval"] += 1

        by_split[r["split"]]["count"] += 1
        by_split[r["split"]]["size_bytes"] += r["size_bytes"]
        by_anchor[r["citation_anchor_type"]] += 1

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    total_bytes = sum(r["size_bytes"] for r in kept_records)

    manifest_ragflow = {
        "generated_at": now_str,
        "data_root": str(DATA_DIR),
        "archive_root": str(ARCHIVE_DIR),
        "summary": {
            "total_files": len(kept_records),
            "total_mb": round(total_bytes / (1024 * 1024), 2),
            "pdf_count": sum(1 for r in kept_records if r["ext"] == ".pdf"),
            "pdf_mb": round(sum(r["size_bytes"] for r in kept_records if r["ext"] == ".pdf") / (1024 * 1024), 2),
            "large_pdfs_gt10mb_count": len(large_pdfs),
            "validation_issues_count": len(validation_issues),
            "by_split": {
                k: {"count": v["count"], "size_mb": round(v["size_bytes"] / (1024 * 1024), 2)}
                for k, v in sorted(by_split.items())
            },
            "by_anchor_type": dict(by_anchor),
            "by_top_dir": {
                k: {
                    "count": v["count"],
                    "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                    "exts": dict(v["exts"]),
                }
                for k, v in sorted(by_top.items())
            },
            "by_doc_type": {
                k: {
                    "count": v["count"],
                    "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                    "kb_train": v["train"],
                    "kb_eval_frozen": v["eval"],
                }
                for k, v in sorted(by_type.items())
            },
        },
        "large_pdfs_for_toc_split": large_pdfs,
        "files": kept_records,
    }

    with open(DATA_DIR / "manifest_ragflow.json", "w", encoding="utf-8") as f:
        json.dump(manifest_ragflow, f, ensure_ascii=False, indent=2)

    # Write clean train / eval split lists
    train_paths = [r["rel_path"] for r in kept_records if r["split"] == "kb_train"]
    eval_paths = [r["rel_path"] for r in kept_records if r["split"] == "kb_eval_frozen"]

    (SPLITS_DIR / "kb_train_list.txt").write_text("\n".join(train_paths) + "\n", encoding="utf-8")
    (SPLITS_DIR / "kb_eval_frozen_list.txt").write_text("\n".join(eval_paths) + "\n", encoding="utf-8")

    # Round-2 audit log
    arch_by_cat = defaultdict(lambda: {"count": 0, "size_bytes": 0, "reason": "", "samples": []})
    for a in archived_r2_log:
        d = arch_by_cat[a["category"]]
        d["count"] += 1
        d["size_bytes"] += a["size_bytes"]
        d["reason"] = a["reason"]
        if len(d["samples"]) < 5:
            d["samples"].append(a["rel_path"])

    resc_by_grp = defaultdict(lambda: {"count": 0, "size_bytes": 0})
    for r in rescued_log:
        resc_by_grp[r["group"]]["count"] += 1
        resc_by_grp[r["group"]]["size_bytes"] += r["size_bytes"]

    r2_audit = {
        "generated_at": now_str,
        "rescued_total_count": len(rescued_log),
        "rescued_total_mb": round(sum(r["size_bytes"] for r in rescued_log) / (1024 * 1024), 2),
        "rescued_by_group": {
            k: {"count": v["count"], "size_mb": round(v["size_bytes"] / (1024 * 1024), 2)}
            for k, v in sorted(resc_by_grp.items())
        },
        "archived_r2_total_count": len(archived_r2_log),
        "archived_r2_total_mb": round(sum(a["size_bytes"] for a in archived_r2_log) / (1024 * 1024), 2),
        "archived_r2_by_category": {
            k: {
                "count": v["count"],
                "size_mb": round(v["size_bytes"] / (1024 * 1024), 2),
                "reason": v["reason"],
                "samples": v["samples"],
            }
            for k, v in sorted(arch_by_cat.items())
        },
        "final_summary": manifest_ragflow["summary"],
        "large_pdfs_for_toc_split": large_pdfs,
        "validation_issues": validation_issues,
        "pruned_empty_dirs": pruned_dirs,
    }

    r2_audit_path = REPORT_DIR / "cleaning_round2_audit_log.json"
    if len(rescued_log) == 0 and len(archived_r2_log) == 0 and r2_audit_path.exists():
        # Preserve original round-2 move log while refreshing final_summary & split info
        prev = json.loads(r2_audit_path.read_text(encoding="utf-8"))
        prev["generated_at"] = now_str
        prev["final_summary"] = manifest_ragflow["summary"]
        prev["large_pdfs_for_toc_split"] = large_pdfs
        prev["validation_issues"] = validation_issues
        r2_audit = prev

    with open(r2_audit_path, "w", encoding="utf-8") as f:
        json.dump(r2_audit, f, ensure_ascii=False, indent=2)

    print("=== ROUND-2 CLEANING & RESCUE COMPLETE ===")
    print(f"Rescued from archive: {len(rescued_log)} files | {r2_audit['rescued_total_mb']} MB")
    print(f"Archived in round 2:  {len(archived_r2_log)} files | {r2_audit['archived_r2_total_mb']} MB")
    print(f"FINAL RAGFlow Corpus: {len(kept_records)} files | {manifest_ragflow['summary']['total_mb']} MB")
    print(f"  PDFs: {manifest_ragflow['summary']['pdf_count']} files ({manifest_ragflow['summary']['pdf_mb']} MB), >=10MB TOC-split candidates: {len(large_pdfs)}")
    print(f"  Splits: kb_train={len(train_paths)} ({by_split['kb_train']['size_bytes']/1024/1024:.2f} MB) | kb_eval_frozen={len(eval_paths)} ({by_split['kb_eval_frozen']['size_bytes']/1024/1024:.2f} MB)")
    print(f"  Anchors: {dict(by_anchor)}")
    print(f"  Validation Issues: {len(validation_issues)} | Pruned Empty Dirs: {len(pruned_dirs)}")
    print("\n--- FINAL BY TOP DIR ---")
    for k, v in sorted(by_top.items()):
        print(f"  {k:34s}: {v['count']:3d} files | {v['size_bytes']/1024/1024:6.2f} MB | {dict(v['exts'])}")
    print("\n--- FINAL BY DOC TYPE (train / eval) ---")
    for k, v in sorted(by_type.items()):
        print(f"  {k:24s}: {v['count']:3d} files ({v['size_bytes']/1024/1024:6.2f} MB) | train={v['train']:3d}, eval={v['eval']:3d}")
    print("\n--- LARGE PDFs (>=10MB) FOR TOC CHAPTER SPLITTING ---")
    for lp in large_pdfs:
        print(f"  {lp['size_mb']:6.2f} MB | [{lp['split']:14s}] | {lp['rel_path']}")


if __name__ == "__main__":
    main()
