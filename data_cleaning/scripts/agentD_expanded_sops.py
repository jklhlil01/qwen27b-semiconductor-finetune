"""
Agent D: Expand university cleanroom SOPs, process recipes, and semiconductor lab
handbooks (PDF + Markdown) into:
    c:\\AAA\\semi\\llm\\data\\02_fab_sops_and_processes\\expanded_sops\\

Constraints:
- ONLY writes inside c:\\AAA\\semi\\llm\\data\\02_fab_sops_and_processes\\expanded_sops\\
- Verifies every PDF: %PDF- magic header, >= 15 KB, SHA-256 deduplicated against
  existing files in c:\\AAA\\semi\\llm\\data\\02_fab_sops_and_processes\\
- Exports clean Markdown with YAML frontmatter from public university cleanroom
  wikis / HTML SOP portals into expanded_sops\\cleanroom_md\\
- Saves JSON report to expanded_sops\\_agentD_report.json
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
import urllib3
from bs4 import BeautifulSoup, NavigableString, Tag

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

EXISTING_ROOT = Path(r"./data\02_fab_sops_and_processes")
OUTPUT_DIR = EXISTING_ROOT / "expanded_sops"
MD_DIR = OUTPUT_DIR / "cleanroom_md"
REPORT_PATH = OUTPUT_DIR / "_agentD_report.json"

MIN_PDF_BYTES = 15 * 1024  # >= 15 KB
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36 "
        "SemiconductorFabRAGBuilder/1.0"
    ),
    "Accept": "application/pdf,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

# Curated candidate PDFs discovered via search_web across all 7 required fab modules
PDF_SOURCES: list[dict[str, str]] = [
    # =========================================================================
    # 1. Ion Implantation & Rapid Thermal Annealing (RTA / RTP)
    # =========================================================================
    {
        "subdir": "rta_implant_thermal",
        "filename": "UBC_Annealsys_AS_ONE_RTP_SOP.pdf",
        "institution": "UBC Advanced Nanofabrication Facility",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Annealsys AS-ONE RTP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE0zge2deb9x8BoLu7EPcm6V_gGBVVoltoLX21mAV38mYBtssWaplFq94LV7mLYyfPgZxUEwZXzWcjZszUGfyyAF7VvI0dYkDzf2clW0QcO4t_k8mryPwtZRjsXKjgDsNem605-zhqepX0ePgv8hoWgR1pt23SkAisQ2Qsr9FU=",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "UCDavis_Annealsys_AS_One_RTP_SOP.pdf",
        "institution": "UC Davis CNM2",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Annealsys AS-One RTP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEvnbKIGrC_jOoLATh42Y0gyXlRzGiBqKzYOnFbgF7n2gEKSIiTQkDW8k2fGF4Y3vmw8TIL4UFcNEDPJyb6-k6RMDYvdruO3W75n9YSGHCrkvi0OH5C8DAH1ymgVIf4Q7VjDLvg5RtJ5JgYE8XmS9NgNEPwIW9YfpL6uYtWwYF2KJrZnOgcMmxt-3x2NTl9iaKpE71Ce0JdjOWzx5s=",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "TAMU_Allwin21_AccuThermo_AW610M_RTP_SOP.pdf",
        "institution": "Texas A&M University AggieFab",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Allwin21 AccuThermo AW610M RTP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFSSFcDQEpJD6geJtZWGIoWV2AHiy5iw0xPvimJ8V7jGoyKdLJgYC7LeQvlN-BtkAACbpyVRVkyIG_Ltd4lzEE0ZTShvI0R_fs5EB7jIsRNcdPx2SIzUluJuSuVX5f_90UvBvrRDtwUbPkrXEg7rpbuDW6UFo-FDmOYH547HA==",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "HKUST_Allwin21_AW610_RTP_SOP.pdf",
        "institution": "HKUST Nanosystem Fabrication Facility",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Allwin21 AW610 RTP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH6JG5DDWRNIkSDqR6mplIBOzFzN0WogSI4AwyhjSeogG6n3NjPr1LDkNBz_evAeKQIYW-FqVCIlUE4RUK7SKZ6fX3xjbdJhugbiLpEegiu2x-fC_arUowxyARsmNEIpgjX75N0dsQANE3JG6cMsZ2Gg1U=",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "Duke_SMIF_Jipelec_JetFirst100_RTA_SOP.pdf",
        "institution": "Duke University SMIF",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Jipelec JetFirst 100 RTA",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF8vKJD79kzfrQTFiQaahpYxxYsPxlgy5DfUnZl5Ff_hMCLRE8fuenudmMXcbybLt6kmVUT_utJNXk2xGtcs_8YaTyx8-1CEmAiC3lHFV_hjBrNbKilq3ovjLLJAfa5rE8t7OniVPmg7i8_SuhRUmUM5sDgJqDybJ4GEGNE5bRwjQf1WWn7nR02926gaG-ZaEHzIVFVtuQR",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "EPFL_JetFirst200_RTP_Manual.pdf",
        "institution": "EPFL CMi",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Jipelec JetFirst 200 RTP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFaIVidUofxKkJeJfEqEi0w7iw24xSGcjZ0uc2S50v2TrUX-wvIWRO60mBxKG82PNsrlpTp-ZuGV-PUecfmu2QccsJ1-FT2SMVB-EMYLFeQGQWl_jitUEiA5r3hhqHqiIF6CSLIjodtLxOvo2ebu2jkueZA1JTaPOYZBFM9HUaaVxs6-7E=",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "USC_Nanofab_RTA_SOP.pdf",
        "institution": "USC Nanofab",
        "module": "RTA / Rapid Thermal Processing",
        "tool_model": "Rapid Thermal Annealer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEhc8nnr1s6RdrNTvHfKDt0arfolhFvsobIHq44_DmrdLFRSmFixL5JY85E6-KOV4kdjkS1ompn_o19bKlAsOnpI1ZB9I7huMXcVUzqzLqeppEGG8FSrA_lTUgJ6gdcTK8ClUxnQfSLhlzayv271qCShdV501y-y-EA6YNgqLEu_AeQNZM1cYg=",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "RIT_SNL_Cleanroom_IonImplant_BF3_SOP.pdf",
        "institution": "Rochester Institute of Technology (RIT)",
        "module": "Ion Implantation & Cleanroom Safety",
        "tool_model": "SNL Ion Implanter / BF3 Safety SOP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHFKq9reAwt4L8ck47Czv7BaCRNJ7Q3vtsDBcU4qHU8J6r_Cq_V36IqLXRLVcFUfoYuWLqQMU7NTtH6iXeGgxbZBWXh0PTVuzkDbz68owsYo_oicE92smI1-q4UtuA43uYjMjB58TLY1VPNm-2gT5U2VLtTVQEul5w-0w3HOJ_hzTXASb-lsax08uFuA_0Oi-HAyyOo0iFtJB4xqMXg9hSlOOu2slQp-1MJp7TA_w2IJLGOBA==",
    },
    {
        "subdir": "rta_implant_thermal",
        "filename": "Stanford_TSUPREM4_IonImplant_Process_Manual.pdf",
        "institution": "Stanford University",
        "module": "Ion Implantation & Process Simulation",
        "tool_model": "TSUPREM-4 Process Simulation Manual",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFuitkPGI7Sbp2StmfagHlTSaW8cYsZGuwCB1GFOUkEWG9zqPAFjsJuWNkY2WKNMS6HhPVqmNVoIricYs1rDcvq8VndhP8q7yXd8ECr_x-2zZqwzpw5127r9TlK6GY9lAbuaIeezCrUQRYTtlpxSB6WYNug30pJ",
    },
    # =========================================================================
    # 2. Wet Etch / HF / BOE / Piranha / RCA1 & RCA2 Cleaning
    # =========================================================================
    {
        "subdir": "wet_clean_etch",
        "filename": "USC_Nanofab_HF_BOE_SOP.pdf",
        "institution": "USC Nanofab",
        "module": "Wet Etch / HF & BOE",
        "tool_model": "HF / BOE Acid Wet Bench",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHO6HP6elS-PloRssrE1XwylBtlzfFZdaBMoPFy7kPcGhW_YQSTADo1auyglWmoP6wV8AMg1C6b5Iy0UVPp7XeoRT9ugvCQOHyrH8IxfgHutfi_aImf6GzRda5FUKGt4h-tP3WuJ6Ic_Juj1eE-",
    },
    {
        "subdir": "wet_clean_etch",
        "filename": "CUNY_ASRC_RCA_Clean_SOP.pdf",
        "institution": "CUNY ASRC Nanofabrication Facility",
        "module": "Wet Clean / RCA-1 & RCA-2",
        "tool_model": "RCA Clean Wet Bench",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF7eTXUEO8XYCMpMIsEkEzFz5NbqUao6tFdl19TEEwd6g_oseAlanG_10DLGLCCtkq3CZRm9Hb3UcWTA6LseHgBgVMnfhhsrYFvGyYBavRNe-SLdbfi3mNTaHA2EO23zaDuOpE4MexkAqDC9tz7oPRlA5M5Kz0yKIFjolUPqij9u0a0FEkgQtluFsRJj66QYkRe5cGMtyKcUXONoZtOuL8Vdi95tLZAJMM1OyEzg9P8t7yK1Vl9xpnSFZpYKWnk",
    },
    {
        "subdir": "wet_clean_etch",
        "filename": "UChicago_Piranha_Solutions_SOP.pdf",
        "institution": "University of Chicago",
        "module": "Wet Clean / Piranha",
        "tool_model": "Acid/Base Piranha Wet Bench",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH9EQzXXZdYwPBtvdaRRnPWDrNZZ1ihaIAsOT298jURXBQqcEyHIUZ4s3Fav8OqLlzUK9xB86qniw77ukQ4JS1kMIhUgkNEyV_kWCHn4MBUaJdVJ3aPWuDYjWayxZoudUihxW2dQkrVqUSxOas6R9d-v1_ecvW-lzQEPb6yGZCk7KT_sGbW",
    },
    {
        "subdir": "wet_clean_etch",
        "filename": "BU_Photonics_Piranha_Clean_SOP.pdf",
        "institution": "Boston University Photonics Center",
        "module": "Wet Clean / Piranha",
        "tool_model": "Piranha Clean Wet Bench",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH2OWF8Ms8Lyx-9xGnbSUi7oI5dMrI0IQDkIdWjX4lafOvGXd7QZQtd471Biz3nWpEzjfTIepvuaUYRxzokwg87eEdS8Nsx7sCgHxHe3mzNEbWKM-1iHGUeHAs6jn1h9HYiS5eDKO0DaFV23SmRAYXn4_E-",
    },
    {
        "subdir": "wet_clean_etch",
        "filename": "UBC_Nanofab_Cleaning_Wet_Etching_Guidelines.pdf",
        "institution": "UBC Advanced Nanofabrication Facility",
        "module": "Wet Clean & Etch / RCA, Piranha, HF/BOE",
        "tool_model": "Wet Processing Benches",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEMMTK8HtAOD8WR2zNNhRgdJU5uxfolT-fUYfL2DEsOonabgm-5IIhIa9zlj4oZ5BibN6oiXv7P0E9pJHG6YBJ-iYqrOhd8TzbFA16-sxrOhYYDjnaFeb9BspZRsZeTYsHgiwojrG_rlAYOZuEv",
    },
    {
        "subdir": "wet_clean_etch",
        "filename": "UCI_INRF_HF_Wet_Bench_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Wet Etch / HF",
        "tool_model": "HF Acid Wet Bench",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHOcUqg5GOSfYVAyDi-HL2R17yvARUObAXdJdAIPCG0GySeqFyb-Ix-u7JC4XFN2vFH3H71ntx95aohweS8Si5IKZlq0FNjYrwxxn1PsUJH2ULsbYoXbnIgJMwrqdO-t3c9E1lZg8UP7jx9G9MzJDfxL5U=",
    },
    # =========================================================================
    # 3. Photolithography (Aligner, Stepper, Track, Spin-Coat, HMDS, Develop)
    # =========================================================================
    {
        "subdir": "photolithography",
        "filename": "UNL_MJB4_Mask_Aligner_SOP.pdf",
        "institution": "University of Nebraska-Lincoln NCMN",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "Suss MJB4 Mask Aligner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFcjlHfsscDZrBwNSrmFdNn3aKFGY_G82hHgw3_v6Ted2cK8BfQUNQ07HD-peOvtc1sR5SiG6MCfI6-16tdM-iuNmdPCPF3F7JM7Oix-8rUn1P682O8H6IZKTYxQb4owP5rILce-1sw7XEkhw2_G5WGLlVcISZHg4eu60EYjNGPsfpx20XyqzcScZMm9Un3B61HwnUXqbHHvgLhvxJSafrBXmtj_SWuI8t-4VqYjEtI34MzL9iihgZh-bOKpasDOrg=",
    },
    {
        "subdir": "photolithography",
        "filename": "Utah_Suss_MA1006_Mask_Aligner_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "Suss MA1006 Mask Aligner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFmofW0sc0OHfNUCqQ88a0_HwQdpeu4WUSlWGaCxiZZuI1PlakNi0QgLi4I1dMIxEp7o783PIvuXt5RiNx4dK6o6bfjgvGj74Q0BQCr7SSo7FlqvPqkj7Hx_lnkhQdQQ1Yjkku5Vl8efkbomXak2J0MDyLqlXBwgj8Exatw-NaJpifbajMZBZDCsiOISIo3cpnxohXy-GYdxgUtoWdVqIWaffZETQ7JDcX-7fK5OyhNfKbE5nfEAUNXHXpGNP4LpQ==",
    },
    {
        "subdir": "photolithography",
        "filename": "Harvard_CNS_ABM_Mask_Aligner_SOP.pdf",
        "institution": "Harvard CNS",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "AB-M Mask Aligner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEBAVNvBhPtaX8nB8TVp9tXgSaXqV24Ixq76tx3o-S2pq2fT6InMMnX9Im92sscy1TwQxVSUYKk1g5J2L7_2uDzyrd3cUOnuZGxFlC36Qdjf7alHvLdrf3sX2IROz0fj0fLhjm3xJNskf4fS3_ye9nicfbnz6DwbdlJMDRRt2BuPr4OWkifSlR5qg==",
    },
    {
        "subdir": "photolithography",
        "filename": "Harvard_CNS_KarlSuss_MA6_SOP028.pdf",
        "institution": "Harvard CNS",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "Karl Suss MA6 Mask Aligner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEQQzB0UePJ2qRjel1XxZCiayVs5aRErXMYNWIkMshnm30jTVV7cnfYPN3M1nZ5FlojF47FKlFZaEHpU1dbZ7i8_oRYw0c2MVFc1Y4H2-0wldS2AKfe_3y2CKItgRA28vjPAIphBLGhaFaw9wAjruth_C8yxSbyhvIxAzmpPnPl_FgYxGCBqFzb",
    },
    {
        "subdir": "photolithography",
        "filename": "NIST_KarlSuss_MA6_BA6_User_Manual_SOP.pdf",
        "institution": "NIST CNST NanoFab",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "Karl Suss MA6/BA6",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQExornnGRXMPWqZPlo6PcpoKFR79jN0XacjHTUOjNPERGpdwj4LoTvWTp--XwzJbAFj1GGAlpWbF4qH_1EeNUJJfYrMaNbTvVVwHZW2fE3Rzq9pihtorFDhiQt9zEOfCw=",
    },
    {
        "subdir": "photolithography",
        "filename": "UCI_INRF_KarlSuss_MA6_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Photolithography / Mask Aligner",
        "tool_model": "Karl Suss MA6 Mid/Deep UV Aligner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE7fqnj2a8MJ9R7UtEfnA7RWWvpXmDKzxB_R6b5Pa9PT8ENtMAL1CHgItpZQ13I_bCFVH5voIQV0qHMIBf-EHKUFB90Mnf_W5ZBmdVzoZkpiUeFQsborE79UxMvtFQ3cQpVLz35o8nA_Lbhe6oceQfrPFGXvP_BC4v9N9sbQsPvTbE=",
    },
    {
        "subdir": "photolithography",
        "filename": "UCI_INRF_Laurell_Photoresist_Spinner_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Photolithography / Spin Coating",
        "tool_model": "Laurell Photoresist Spinner",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFEQU9_skh5tkqorZxeAQSjVOiOSayGoUr9ysrVmzPuGmFSDHhfIfeL0ZPOYIj071_zHsMcm7Vbn7nHZfkCPMNIggCmHZh2lgRFu_rxu4s6z6c2V9qP3fgRNLh0Jd1UlKKtFD6PXmHwVZrbng_gOxejWEB_jizauqjDpFo=",
    },
    {
        "subdir": "photolithography",
        "filename": "ASU_Cee_Spinner_Hotplate_Combo_SOP.pdf",
        "institution": "Arizona State University NanoFab",
        "module": "Photolithography / Spin-Coat & Bake",
        "tool_model": "Cee Spinner / Hotplate Combo",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE7hO2AMnZ0brIpfLlSGJlj2Ii3BqOChbwqve8jXywcxtIsnauR1VePjRUfDP1SoB8Vdz6Jg2c6aD4bWM-SjGST8Et_cdHXfHmwxWvo_pxtoZGju87pBu5DEo5JcHsnvBMap6NRPccnmYz4oWtMjD1SpUYS_w98AjCkgEPyrZQS08QqOiU7tkw=",
    },
    {
        "subdir": "photolithography",
        "filename": "UFL_NRF_Lithography_Processes_HMDS_SOP.pdf",
        "institution": "University of Florida NRF",
        "module": "Photolithography / HMDS, Coat, Bake & Develop",
        "tool_model": "NRF Lithography Track & HMDS",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQExBm4qheZSWwgFakj5BmQAbVt9JI0T4lrz5pTCQiV3xeLycqM2bxTZntTylwhJ7LRruoZli5driTAUeqb3fdxZInAAHcs5qSkfwS2t4UeGINyoUGfzThPNDLIVU75mltfk45wN2Y0_0oA=",
    },
    {
        "subdir": "photolithography",
        "filename": "IAState_Photolithography_SpinCoat_HMDS_SOP.pdf",
        "institution": "Iowa State University",
        "module": "Photolithography / Spin-Coat & HMDS",
        "tool_model": "Photolithography Process SOP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH6bgtYcmDl-7qeIdR5Z4DQ2Npn9Sd7idxijRVTbX0M3Gs6GHro2LBdyo9uUKvAtxx5ign-x3pfnZB1AAzFophjcy5vSYU9jwsDKFD-Ac2N15YHcYZL3w_8slZsK6Ia3PBTWMJ62lehazSjEypWz0g0IpKnsg3cHjYFqz_AM87BqwDSxv-NWk6uJBlgGQZYViJbk_hnbpkA",
    },
    {
        "subdir": "photolithography",
        "filename": "NIST_YES_310TA_HMDS_VaporPrime_Manual.pdf",
        "institution": "NIST CNST NanoFab",
        "module": "Photolithography / HMDS Priming",
        "tool_model": "YES-310TA HMDS Vapor Prime Oven",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG7qwVz1U8Zcgxu7fiAYQHZ0LHIFTw2mfTEZRm57O3B8t66Escc5g6f6LNi9KKFuDxKVYIzo3ouff3Qsy6P0l0bmmB0IaCnUk84kdXVJbL8owuT0IrsQKlrBdakanf5isplhqMYFkaVNrO5enrAhB0nNaYpF2uWtYz0v8jullc=",
    },
    {
        "subdir": "photolithography",
        "filename": "Harvard_CNS_YES_HMDS_VaporPrime_SOP.pdf",
        "institution": "Harvard CNS",
        "module": "Photolithography / HMDS Priming",
        "tool_model": "YES HMDS Vapor Prime Oven (VPO-1)",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGJEZZpxcj98uE7372D3XIsR4uOZCnwQ-wBTCaQFLDkXspPmNcLnbYsbU7QThhLqI0srbBLCYHJVr12N5rTXNYTxxDnxmRlhNnQAUdmMCknXcqpp8S247BaoqKmtPq14nz3QMYyeFgxL695VoaUsw==",
    },
    {
        "subdir": "photolithography",
        "filename": "UKansas_YES_310TA_HMDS_Oven_SOP.pdf",
        "institution": "University of Kansas Adams Nanofab",
        "module": "Photolithography / HMDS Priming",
        "tool_model": "YES-310TA HMDS Oven",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHzQ0GbLqHr-w_FF9WslkbmdZYHvXhoIsGT8pjNxAzrQE6ubtPr8nbgdbvgxl2094uY7Csk07CoDsqHFVNbav8zGEOeCs3Xb_BYLpLd93iLHXgAcsVOkvqmaHr70kcrzjz3f3H0-z6raBsHV7yAQIGecnHyjzDNXXCRY1Q_nYwf3pROhueb5Q==",
    },
    {
        "subdir": "photolithography",
        "filename": "UCI_INRF_YES15_HMDS_Oven_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Photolithography / HMDS Priming",
        "tool_model": "YES-15 HMDS Vapor Prime Oven",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEnZ7F1h_LYlbj7DYFEjL2E-IUIPxsHK0MXlnE9gyUmCtAS9bhhCXSbavmqHek8lU2-M-GhP8LkSsOyAixOzhFcoP5XRUHAaU1iRDlBv-7ZUt-HWDbO96C9sVRq0EPZ9J1mnt8TsKlzA7Mtg_Z34Xya",
    },
    {
        "subdir": "photolithography",
        "filename": "Utah_Heidelberg_uPG101_DirectWrite_Manual.pdf",
        "institution": "Utah Nanofab",
        "module": "Photolithography / Maskless Direct Write",
        "tool_model": "Heidelberg uPG 101",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGLn896koKmDS7l4nw3Fxzagmx1uwXd5GqNsKxl4mnYk9i2neOEf9C2KJ_URzgIQ21I4S-CtWGtJQWk1CtZmbiz6xjozk4kE3zVOA9jmab0o0H0wKMTMNiK0yBm-3FvnbxsyZIXpDRO53Geq-2oXjjUHA7xdMoUvPlDFd7KVSQBb0OqWdFNpEonaogX_IM=",
    },
    # =========================================================================
    # 4. Plasma Etch (DRIE / Bosch / ICP / RIE / Ashing)
    # =========================================================================
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UNL_Oxford_PlasmaLab100_DRIE_SOP.pdf",
        "institution": "University of Nebraska-Lincoln NCMN",
        "module": "Plasma Etch / DRIE (Bosch)",
        "tool_model": "Oxford PlasmaLab 100 DRIE",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGkVR0qg84oVPGgqXepSZrUMSvjnxKDeyIT0GT8kGgzxtK_Ws1e8zhq82DezeQ_n3MX1HeFIDZGIa3Q9QwqDgixaivUf1blMrpg0xf03fRpysCNlh4wc3Gs8enktdZt6gKwAT3qZGhiGMQi4ISOnLrNyJFuT9QIjLrzlLNweJntc-V6tbnfIp_-xp2HtzzTOHZQtig2-GcqY9zJSnWQ3rjOeDlExTvkk1h0bjeFjv8ilY58ElzZnxQ5pkq1SgOSnOVy",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UPenn_SPTS_DRIE_SOP.pdf",
        "institution": "University of Pennsylvania Singh Center",
        "module": "Plasma Etch / DRIE (Bosch)",
        "tool_model": "SPTS Deep Reactive Ion Etcher",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH9c-XKs0y0zY-6e2irzGK1uS0DfFZ9nQqa0S-AFIVbATYCjkKuSytcqVAvYW8aBovLpS3RNItS1kMnKb5nSumzcw4YSrdL3TUr_fSIZxk7BOIoVQu0QABaYWoTHvDE6bA4GQUhM5RLBDFycrv7rTdOghS3_H23Xw-znjb54rrvU6h9NNwJxait_1Xc",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "MIT_CORAL_DRIE_STS_MMPLEX_SOP.pdf",
        "institution": "MIT.nano / MTL",
        "module": "Plasma Etch / DRIE (Bosch)",
        "tool_model": "STS Multiplex DRIE (MMPLEX)",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFo6aeUh5X2brz2JQO75dmDOV0EyXSjPdLZtSSmBXu9ohDnosTj-S58w_DJ7AI9tt_f7IVkRN8hrgZbpN9nT3LrmzvPFuSwrEupsxaflSjTc7--PEesFyaoczbFppFp1n0sRjLLxU9Jp7j1ZnrNGavwgg3-BE-zAw==",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "BNL_CFN_Oxford_PlasmaLab100_ICP_SOP.pdf",
        "institution": "Brookhaven National Laboratory CFN",
        "module": "Plasma Etch / ICP-RIE",
        "tool_model": "Oxford Plasmalab 100 ICP-RIE",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGOddvsdHt1PZCCgvWRwEGtPniNLHyYdNZlA7jVRuJecqNLnZxuVMje1gw21ub-BKMFDMVm2APFysTWJVzhd4tr5mZMKLjPsTrByGWES78GlrzFnX7zKRTNOtRz5xYbw1olFD5WO-zRNTbs9mNO6wUhgb3NuN6XokIoU84lRCewLoEoh5nXRCd4ii3t1_-JOxTezY5R5aDN2VH_E3z7AL-OasQ=",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UCBerkeley_Bosch_DRIE_STS_Process_Guide.pdf",
        "institution": "UC Berkeley Marvell NanoLab",
        "module": "Plasma Etch / DRIE (Bosch)",
        "tool_model": "STS Bosch DRIE Silicon Processing",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG0UsYRqnSpFEwsvOzaFbinvIpmchR-GUAhEL2ACe4fqndIkIgZMbgqm7SVEmEbBMdfVqfkQRoF8UzgBwp9FIQdMGDlQwWufqO3S0XAdSJnPhEFFv1Y4bFhtfuuK05WA2lfwPCoi7O11FE1vqj5M_srXmNeHhesGORheg1kdKewFHUe",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UCI_INRF_XeF2_Isotropic_Si_Etch_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Dry Etch / XeF2 Vapor Etch",
        "tool_model": "XeF2 Isotropic Silicon Etcher",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFIjHF8WFYoh2qI6PJCovqJtc4y56TaXJ9NJkRTzwO_VQEuaQbmx56xe8c8ejhVw3MVjG_quCo9FHCk3kHNDgTVvLsM3LpaeAsOABG8hkyNebJ7yNrWBjSELc-GotoGOkpKxr0q4FQW928VoOrN1m5nqicNQ2PeunsI0nr3Jg==",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UFL_NRF_Oxygen_Plasma_Asher_Descum_SOP.pdf",
        "institution": "University of Florida NRF",
        "module": "Plasma Etch / Oxygen Plasma Ashing & Descum",
        "tool_model": "Oxygen Plasma Asher",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGUXJbZqh3X4kodEO8_AKWi5sGd1v3ztLEFtn0eVgFTb9Vh5JmeLbRaLmBkk6xnlnHSNUGOxfzpMnMCAj62-lEzOm4lFjkIMPuabCoPrknSvwE0C88z0NOmVvCrzGbRDaHWPwOzgM_TGkc=",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "TAMU_Oxygen_Plasma_Asher_SOP.pdf",
        "institution": "Texas A&M University AggieFab",
        "module": "Plasma Etch / Oxygen Plasma Ashing",
        "tool_model": "O2 Plasma Asher",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFGFTMe40rzZElMNwc0Hsxq7bhupXYKATS7In8H0aadI7M50xoy9dtNdQxxDeHUM3SAVcMU3AiWISRaMCU443BlYRgO3jz5sbM-cDuatHKhJwiGHm7WxtZUjb3i5PS6tZ_CKYNFGzUQHbtAlY-Vye7-w3x7b1d57h0jsIjE3PeukNu4SYZBfxot3NllUmKbUHcS_hrwUyrv4g==",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "CUNY_ASRC_Oxygen_Plasma_Asher_SOP.pdf",
        "institution": "CUNY ASRC Nanofabrication Facility",
        "module": "Plasma Etch / Oxygen Plasma Ashing",
        "tool_model": "O2 Plasma Asher / Descum",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEGsCHmihEPmcBBXnyr15fK3BJxjtJ2T4olh1XP0grtCOazj3t5OlC5GNXyTf91rcQe-Ee_vSyY6q9rY07wn9HsYEF4k6M26QGtblv_BQVQb078NfAVMz4zTFlPkehgIlVLOwKhJ0Ofl5zBodEZkpAIWNg9f0yBgfo6agCom_GcDKtjAtd_LeFYTyU3tACOg8Uk4-VrqB_AnZjcTyscaHusXfnNu6v4zFF2hybJkRwikXL1z9Sjng2DPXEtDckHzHH_K51McFnOxdZJWo5hFbDXEUuI3gZe",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "UCI_O2_Plasma_Asher_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Plasma Etch / Oxygen Plasma Ashing",
        "tool_model": "Barrel / Downstream O2 Plasma Asher",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHit7hxyMjYS17S-8oCxwGac4muHt1dCSKk7Aw-AXRNNlrk4EcF5U5gevPBe8pl-ItC1Ix5jQmtWRoC8jLxu-xHj9SS2Gnbwux0saoofCUBMx4QFzlPKnXBMXoila7EagqnBFYdVJFV4tCWjDhJzE0FBFvBlPUF4bvJI4GfSZw3Xtj2qbd5DbcqR1IQp3rg8oDC0WvrWaIhaxeWp2z-z-7ArPaZo2FB9blw9LI=",
    },
    {
        "subdir": "plasma_etch_ashing",
        "filename": "USC_Nanofab_O2_Plasma_Asher_SOP.pdf",
        "institution": "USC Nanofab",
        "module": "Plasma Etch / Oxygen Plasma Ashing",
        "tool_model": "O2 Plasma Descum / Stripper",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGtORV7pXfxve-bZMWOLUBUr9061W6oMkEyuOIkaMxOleGOxv2XjcNPoCiKzbnLhX7sYKEtjpPE8iscWnqFDZUp3fbncguyJ7-_6rIqHlvMWpYHtwIIAH8loua0D6_k7Fz0jloE5ODXXKDHKt9vKfPSbaY=",
    },
    # =========================================================================
    # 5. CVD / PECVD / LPCVD / ALD / Oxidation Furnace
    # =========================================================================
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "ASU_Oxford_PECVD_SOP.pdf",
        "institution": "Arizona State University NanoFab",
        "module": "CVD / PECVD",
        "tool_model": "Oxford Plasmalab PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQECMZDrTpVDS651EhreQ-xNolpI4x6BUhBlEwWgbdFF7kfy_YwdhQIJS3nMD_WumLrbs3R0Zj5vylu7FZevMyE11EsYbVNBqW8txHZ0DjU4WYIoHMeQQf6xkR4JNhpiPo5JNAjbl_yp7YJe0Xjh70BZuLnMTzLpIILpB4wR0U79hCgy6SWc8G_ZJH4=",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "Utah_CTR_LPCVD_Furnace_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "CVD / LPCVD Furnace",
        "tool_model": "Expertech CTR LPCVD Furnace",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH5Hk0rjnIvmve4sj-OnO8co0BEjHChljzz_5IEhQ9-umLHOlfNtHsqXUV15xUe9uTJyN9VxKg-hJanDxusBnXVrotS-0NTxkx6bn2QW3TPezSW7-VB_LQGv2CYcmxpTnTod9ZRwQJw6hyr8hclXKug5fOpGWQqxweO7GN-E3gSF17T7Acdq8k2HQ7w9Q=",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "Utah_Nitride_LPCVD_Deposition_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "CVD / LPCVD Silicon Nitride",
        "tool_model": "LPCVD Nitride Tube Furnace",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHXUiWJdn34tSDaeS80ftKrKYmTUMcYasy09KVz7byZltC6-DJsWhma_lNzCWSUJXn3tc2g5fnJN5uANxogGdd5UfSf4RBI95SNmPfdx72Qq50iU4XZosdcVPCgRMbOeJ-tLKB-hQbVk53qio2jq94YRCkAG6d2L0uKcE5NP_aqbr1HH4BOwL0gq3Xr7RGxyPDq4qp64Th6YK8r2gapPXQ3khHrDqMMM4UvLsx1ClPgUb5TGt0nMslVUh1qWZZdPGkGAXemzXxluHh8GI-ZMned63MRlpbsFzwfik2QHoA9kc6HUwwy",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "Utah_MarkIV_Oxidation_Furnace_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "Thermal Oxidation Furnace",
        "tool_model": "Mark IV Tube Furnace",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGVzPlzC_Um0DXFR3J-BhCuuydX2dqPSs0XvOEW1uP0htiUQ7OsyneGLhgxQIA86nFbaF8pTZi_Jlb5krTtsKD8LfPhcUVV4lU2r9gbqjH7W6fpizmgjHmH7u8VNTbg1AMMg08e07CWNONGAUvLjuwTWikavo_plUJI0v7yfgwrXWr9LmLNOxJtDyANE2qQZNQe0wwDS1alpBeY5iww8-5JEvhTBCrNLTG6CTM3QX_CIoRJk4KdkyKGc37B6ddw5-PFhWsODybwlJVFkuahh1xl0HzvAEnCzLTZrYV5z91tAg==",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "NIST_Tystar_Oxidation_Diffusion_Furnace_Manual.pdf",
        "institution": "NIST CNST NanoFab",
        "module": "Thermal Oxidation & Diffusion Furnace",
        "tool_model": "Tystar Oxidation/Diffusion Furnace",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFGsZEHelHZFdJnyuujFDBW3OmbnawzTdualupp4-187dy3eYt1nkPz2ohkWINotKuftgVEu-gjpE9nMvjSYJlJifjpsiUChnTYquLtXr1C-OB6vnx-mQPRdVKwxltPzejlK5RCQTOjMzmhZg=",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "UW_Thermco_Oxidation_Furnace_SOP.pdf",
        "institution": "University of Washington",
        "module": "Thermal Oxidation Furnace",
        "tool_model": "Thermco Dry/Wet Oxidation Furnace",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHNPQIHx938mJu4muiwrw7kobU2DWU3Ux9MGIOqQ1Bk7udwsrhH-Fhzb5mCuSuVAkDVJ71J2CDrC6J2WnrsuWhuRQxhnyo1npTcfyGwaBDSrcGgaRl_t9QMjGFWs_PQGSKCpR--4cYZdXO_wctAOFOeRgm0rNCUJfBHAtIr19u93NY-J9KIakawe4XY4IcyjA==",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "UCI_INRF_BMR_HIDEP_PECVD_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "CVD / Low-Temperature PECVD",
        "tool_model": "BMR HIDEP PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFixlRlq_vc429j0SeNGa39zDlguhSUOpJVLfQPXAgYi13OXhDXeitm9AgO2BXrbB1jb-BjHTWyH73p4I-6uLwhGjrW0CEBcj2eweP5uRJdM9MTF24n164OfMYWCYMQ6wsZifUm8Z9XBUFbfB6Iv86kNbq3ixplKZhTAlyJ6A==",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "NotreDame_Savannah_S100_ALD_SOP.pdf",
        "institution": "University of Notre Dame Nanofab",
        "module": "Thin Film / ALD",
        "tool_model": "Cambridge NanoTech Savannah S-100 ALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGpbz5FaLLBDiNjkwQp1CmH9yDzPldzW6JjWmsYOFXCXeIIUZIrihOXn7RGVsErUGFyoHQuvXEWzIX5j9xoJvtXDys5icLaa_xdZOQKMgke8KEbyviISHUyKZr_aEn3wZJAmuSmT-caz2cJXRvTST--_YCuHN-oR6C6ni5Tv7tRO9GWuqg_",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "Harvard_CNS_Savannah_ALD_SOP.pdf",
        "institution": "Harvard CNS",
        "module": "Thin Film / ALD",
        "tool_model": "Cambridge NanoTech Savannah ALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFOVmi6V5MR8f3bzTn9xSgVoIAnXCTdU__-zLsZtwRwy4_bWbQ7iYYQH4nfm2PK7kT2AVdgdkY5yJpzP4xNk1m-iUb-61XSfB6BjWqcqeWvjE_6nbL4ktf_4nLMiIuMfbBogSqOxkDz4AHQXihNVab9bR5XzDTl3cSpZAHPOc_ckX6dw30S1tR_kmA31StVajfsDVE=",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "UArizona_Fiji_PEALD_SOP.pdf",
        "institution": "University of Arizona MNFC",
        "module": "Thin Film / Plasma-Enhanced ALD",
        "tool_model": "Fiji PEALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHkLvWOHJdyGXm9MlcaoVLkNdelVEtVdE5qlVjPeJemyQDBDTDBaSjLHcfOQDWbS8nTIsp-ZhbBcrVRIE_NXUM-1Wc479-kRaQNLmaOhWmvzjr-jU1PsRTdVcc-tDlQ4Gh36lU1qlJXD39sUWUvchVNxAASNzaIE-VsMje69ETvw7MoXZ4spzLkJFOvQzc=",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "UPenn_Savannah_S200_ALD_SOP.pdf",
        "institution": "University of Pennsylvania Singh Center",
        "module": "Thin Film / ALD",
        "tool_model": "Cambridge NanoTech Savannah S200 ALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE_1eepVhlpmPFREH6kHMErqKIetoafV2UFsOBwHxSlW0lBZajuwg1mNWGroVtQAY0KIe5yRCshLi6WFoVebD4brWORnt5SsxT5ogXoEPohCYoes_gor5ihnYNMSW_mq-zzTjwQooScf-B3GmfBLivDmdwN9hmmoKOyz-U6jbQbZFVSrcXuzGWKc0bJ",
    },
    {
        "subdir": "cvd_ald_oxidation",
        "filename": "UCI_INRF_Cambridge_ALD_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "Thin Film / ALD",
        "tool_model": "Cambridge NanoTech ALD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQErX2Lt5ixOFszkDvhDfb2MDMPgnHL0hsBL4Wrz6FXge44L-IihFOjM9V6Mefs1nZfM_l9-wDGzqiXg-YXYQ7e7mgkXh5_JjK20AwhOGZs5zGHUBT1VlAySVAIuo1agPHCKNWOnBLf9p-275_thnXTAfogb7sXWolffEqIHRFkmt28F",
    },
    # =========================================================================
    # 6. PVD Sputtering / E-beam Evaporation / Electroplating / CMP
    # =========================================================================
    {
        "subdir": "pvd_plating_cmp",
        "filename": "UPenn_Lesker_PVD75_EBeam_Evaporator_SOP.pdf",
        "institution": "University of Pennsylvania Singh Center",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "Kurt J. Lesker PVD75 E-Beam Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGXLYyOMcEUk-tSiOFRtQA3jE-oD6YGFUeWBegZO-Dy-KOMH3_-irG1-cn1bwEe2qZ8LobX5AupRd9-vJu67UJO6RiLTdqTYM2sehQIt-eNZEVzRXZcikWCBhS3JgPTmySYyofBs0agFlDtcYfkydXMp0a5",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "Utah_Denton_SJ20C_EBeam_Evaporator_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "Denton SJ20C E-Beam Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEY-bt8j942rsnSuh0w2zArKp2UhTbfPXSE7dXkJtPam_oBq4TCcg4efcWJvpjigdHxSKw4yacxTvnn2LZcbpKNrTdL5jOjIYWpIfVNfEnH87uhXAxNhG2M4RuMM9pACI7FNLNfbTUVGEjumcsnIJf7WGRZFrl1MeEzaxzm-71pjqMwm6Pny4PuXEo=",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "ASU_CHA_EBeam_Evaporator_SOP.pdf",
        "institution": "Arizona State University NanoFab",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "CHA Electron Beam Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEe9IeO7DGQeL8fkmGqZw0UxUESxF4muM2XDAgnzdJqUL0W6BoVP9xBBUljYwVtKDofX-3WcHsTRdDwA3Pa2Z5H3sqjIV-YV8m0ONiM8j7Ws3G5lBm9eFERzBWLVkWznerWumJ5YUY_SlU3cKYKY-5PuJ0B64U4LQZRcJguqDAPhw==",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "NotreDame_Oerlikon_EBeam_Evaporator_SOP.pdf",
        "institution": "University of Notre Dame Nanofab",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "Oerlikon E-Beam Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQESuekms0YFHbdKM5geE9-WdIwffR4so8E0kOcUqFAYeXYXGZV2gdu-boBp2ykQVHzVPC-e559xniXh0MzRGm4DB2QfoUsoZz2hUYnD6-ReBKSsOy3uK1gL_Gaogbrt2K2_2r6N67EXWvK7Nm1HwaltAUWYKF7JkV1fVfPFeTQM1WOuwJl9",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "UKansas_Thermionics_EBeam_Evaporator_SOP.pdf",
        "institution": "University of Kansas Adams Nanofab",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "Thermionics E-Beam Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFTnsUQkdqYvNF3nsYS__QkJ7YwFV_AdqiS0WR2C4rc7of5_YF6CJhSgkhvcUVReiXrj06q-iiGLJ2RgUF6qdw_LhT7uLFImHzrKq7CTIO0TLn-LmNXLGhnryuLKsUXl8G9HLXXbu7NOB3cEku8Xy5V2oWQqEBXx244r6Sm3GTMgrKc3heGjh-iEqmHW1r-k2VvCMG5_wEQFw8gl40h8I0R",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "UCI_INRF_CHA_Mark50_Evaporator_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "PVD / E-Beam Evaporation",
        "tool_model": "CHA Mark 50 Evaporator",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHrCquYLz6f4cXHE6E2EFo7_gR3IIDRoBZOMrPL4R_VvFKjoPES6bGSB6zYABE9My1m93S8doxOfGPbTvPeUvOXqmsSOqzapfvqKr-gpqwMqcYwoXLzCdxfcJwoI38_fAR4g5vi-PWRJ1DjrwJfw_jLLnE=",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "UCI_INRF_PerkinElmer_4400_Metal_Sputter_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "PVD / RF Sputtering (Metal)",
        "tool_model": "Perkin-Elmer 4400 RF Sputtering",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFDLJQlvvIRBaCAYBNeJpxaGLWw4Q89uOt_sbCNPp_uYEBW2JnfdqkdG3oVRdaglbM42K5RcHuQuYkmpgHnr9fwavZcuJZKS8K19b_rzv1mrneMCU4liEI9rVEMCk_1kAbfIW4v6JlTIhhsmeYXcz3EUBhfBOcTyc2wiJZcNdONlubvVoE_DLITKg==",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "UCI_INRF_PerkinElmer_2400_Dielectric_Sputter_SOP.pdf",
        "institution": "UC Irvine INRF",
        "module": "PVD / RF Sputtering (Dielectric)",
        "tool_model": "Perkin-Elmer 2400-8L RF Sputtering",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFtLZxglm7O6TsZQYOYEMtOvc5GUYP0_tSdesMLBz3uEAyWgVDf3EAkruSaREvYNFV3sjoFb-817FqQkmgkyGeKC9G_jqjl8ymvLEdL001ggTUzmV8F-1w7gXPzEvSEk_lkXvVvqAokbla4jmWfS4P7lYWw6gRQPWtnOlVR-4Tlipz5AKspaIy0umfj8Xov",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "Utah_Denton_635_Sputter_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "PVD / Sputtering",
        "tool_model": "Denton 635 Sputter System",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEoC7OTY7XlQtJsAMvOt8bgQOmLTa9qPlbD-Lc1WqaaHwj6v71nvEgK2hUzWRQfHzMAOTa6slZuHTn4fJPG_wLj6EFivPKE7j5nUorv_aoj_rOH42VGQea7Ln_Sjhxri8CqfuCPKsGZUs3Cjk43Z42udrEXbU_jRncXZIBXX3dYx4BYAkM=",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "MIT_RLE_Copper_Electroplating_SOP.pdf",
        "institution": "MIT RLE",
        "module": "Electroplating / Copper",
        "tool_model": "Acid Copper Electroplating Bath",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEgI8ShkvWfQn5GfTFtX-3igrirqsxuTqFw4M0f5Xruiy0-cwzGLrY0tZxMtdAUz-sfSdYfwQDWVyn2ml05d7Cm-8dmoQE629j44zN1RcvXckeOCOPvqwnkrgchz5tevZd2YbocE_l_uirXRy489M2WD5TNSu0Mq10_kWRkp5J2KSs3WZhO4gq2SUlQ",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "Stanford_SNF_Gold_Electroplating_SOP.pdf",
        "institution": "Stanford SNF",
        "module": "Electroplating / Gold",
        "tool_model": "Cyanide-Free Gold Electroplating",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHu6q6cjLRvsepKVJqQJM1ac22pRRQWsZ6mMSkuFfU_t9aKpvL1ISgI5xY2i2bko-0Bcczo57nkyyWh3zlgrCwnb7WNbQIH8l-0QFA5NwwD3XgBUPdtmxoong42viD9AqQvw0xGQhSHYv30zEUY5v7Axj47ftiJSZ5LBMQdgGwOQRpX_6I2Z9Q=",
    },
    {
        "subdir": "pvd_plating_cmp",
        "filename": "CNF_Chemical_Mechanical_Polishing_User_Guide.pdf",
        "institution": "Cornell NanoScale Facility (CNF)",
        "module": "CMP / Planarization",
        "tool_model": "CMP User Guide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHfxXX9AvbqbDwXMIowjrMke7OpkZLdh-PPWct8MadxxNsRT0m6L-319TDwie7eTQhpkmppzzMjutUjflLqn4ZVbr0z6s6nqii4k_opMzEpTKFGsGFQYbDy0F0QrAndd38JHzDyjSr867jgv2C_6TnZX-qRNtOSaH-wsGftRHWJ9hZlbyRIDwQyPB24u0iQ",
    },
    # =========================================================================
    # 7. Metrology (SEM, AFM, Profilometer, 4-Point Probe, C-V/I-V, Ellipsometry, Inspection)
    # =========================================================================
    {
        "subdir": "metrology",
        "filename": "Harvard_CNS_Veeco_NanoManV_AFM_SOP.pdf",
        "institution": "Harvard CNS",
        "module": "Metrology / AFM",
        "tool_model": "Veeco NanoMan V AFM",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF7PcGiuy0ig1MM5Rxo-txalgVY-cpcmpYDraeWnFzhbWf95EkSjGV3biT4rQuNmS7BYopG295-fz41B83LjVrGGqdE55CzyDZzYsiEfxB7nIwpjTaYsauxcBH0dkEbDmAxCrPDtYnWxWe16DcwqpalmA6ERqckqYuOqkg-qzF8onY5W0P2XAEhsiln",
    },
    {
        "subdir": "metrology",
        "filename": "NIST_Veeco_Dimension3000_AFM_SOP.pdf",
        "institution": "NIST CNST NanoFab",
        "module": "Metrology / AFM",
        "tool_model": "Veeco Dimension 3000 AFM",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGMDJ1xoae1HCe6mVqlifg19g20sHj8VTlxGAmeav3G3O1vtE5CLmfcgYTwvcaIVF6y7q7WL8I6ARXXIvC-RIep0V8gYm-sO1XV6BxdExHUrjUuCxlsgwAXl1ZYAIe8j2X5fUt3K83BZLmoxFhJJHvsMntWm29Akzk=",
    },
    {
        "subdir": "metrology",
        "filename": "WWU_AMSEC_AFM_Setup_Scan_SOP.pdf",
        "institution": "Western Washington University AMSEC",
        "module": "Metrology / AFM",
        "tool_model": "Atomic Force Microscope",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGYezWPCYg7DNY29Q8Lr6Q4V2cGHBh4UFAJmSvAHk0wDrT8c1XPvRrYzmQOmsWbhuDGt-socvfW59RlnMu8iB5T8RQnLuk4-gwp1ZKXfMRscI7HwnkaAEAYUExdq5YZagK3_pOEc--gDbMME7YstuuGKDTSHcxiI6Z-hAcW0kvPXR57wUPj",
    },
    {
        "subdir": "metrology",
        "filename": "UPenn_Micromanipulator_4060_IV_ProbeStation_SOP.pdf",
        "institution": "University of Pennsylvania Singh Center",
        "module": "Metrology / C-V & I-V Probe Station",
        "tool_model": "Micromanipulator 4060 + Keithley 2450",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFzTJI0uiM36gg-Da7rflkq2Z-TerVJqc0sQ8m9mk_FCMUVCXvMflQkujhfd_e6hQCUAD6HtpIf76TUns4DmlP280z9TIIBFvZVYxKEAYLBQ7zZ1_LNUrp6EFoefBfI7n-8i7w4ONPBoHoZ7FtxjLnzrhf1gMlf",
    },
    {
        "subdir": "metrology",
        "filename": "MIT_TRL_IV_ProbeStation_HP4156A_SOP.pdf",
        "institution": "MIT MTL / TRL",
        "module": "Metrology / I-V Probe Station",
        "tool_model": "Micromanipulator + HP-4156A Parameter Analyzer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHH39kNcG1PE9FNRUt0xjqxyPeCTN7WLNMi-Q5GhPccuW4qQWSs7Q53gay-y61ZQA6YFyqxzHcEjNtFD_uvDR60Cy_D11LOmzG6-C-uXLNjCBP_LHNRD73uPnkRI5fGMRmYp4zLijD2LqGC-DdDZZsau8gYxiWPAQ==",
    },
    {
        "subdir": "metrology",
        "filename": "KU_CV_IV_ProbeStation_Manual.pdf",
        "institution": "University of Copenhagen (QDev)",
        "module": "Metrology / C-V & I-V Probe Station",
        "tool_model": "CV-IV Probe Station (Keithley)",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE88gJwAEZ972mYsEk77R5tr8vDtA72OiVQJ-AHjxSm-y8OSzKeVyQqVVA4j1iahrMUejBCLzyVrk0u-6uI4_Ql73Wc18CNNzfYeK9Z8y-3P9zXxhHfItgwHXJ9K0yxA1IPCm1bpK6I4I8YTFUMtYdtLdqHxJS1peMX0WsjPFoR6RfHXDpM37BwRNWaoiH4VgSd551SghTfFKK7tmYfWBA=",
    },
    {
        "subdir": "metrology",
        "filename": "USC_Nanofab_4Point_Probe_SOP.pdf",
        "institution": "USC Nanofab",
        "module": "Metrology / Four-Point Probe",
        "tool_model": "Signatone Four-Point Probe",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHy9ztgYzc3qmlBnv3l3E55W0O1hCDKVJZPRsNkD8iXcYyCnMxofjB7zjr6bxlGzt5WWK6DbKqpSQtBKUij2QQwGeSTZNAgV0N0Vph99Kf9c6TN4i5M5WJZaBjpLjtvgVFV15KEDCENuyh-",
    },
    {
        "subdir": "metrology",
        "filename": "GMU_FourPoint_Probe_SOP.pdf",
        "institution": "George Mason University NFF",
        "module": "Metrology / Four-Point Probe",
        "tool_model": "Four-Point Probe",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQENiwxewyXo-Phmt_tk2_oHx0C0iwsg9szip7OBbnNxT6xBboO5WH-n7dc9D01xGgmbMEV5ywkc0yoobwKe_ZshR0qEagfXEfgLDBi6iLvgGoR3ntBHuCbOxxHo5IICh8clgfdS6yOmgUpAbKEDtCpRspr-cqTguzlmnKE=",
    },
    {
        "subdir": "metrology",
        "filename": "Utah_Tencor_Profilometer_SOP.pdf",
        "institution": "Utah Nanofab",
        "module": "Metrology / Stylus Profilometer",
        "tool_model": "Tencor Surface Profilometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFzMSFBNSzwEm92UQzXcqMtHXd3I7eziB1C6vtGw7lMBx8AknX4j8asRfVuxpzB80mOO6xKTSJyjpRvI_-_XP7Z99Y4ERurpijdCJXNWFBe6KhrqH-4PSuAS2DN42CNRYZoyikXeOKNe9iOykI9nd-ymytr-8JaGulNfEq_K4LCC1FiNqB3O_6cQDQ=",
    },
    {
        "subdir": "metrology",
        "filename": "Purdue_Profilometer_SOP.pdf",
        "institution": "Purdue University Birck Nanotechnology Center",
        "module": "Metrology / Profilometer",
        "tool_model": "Surface Profilometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEAUbEyKo6REsIaQv_Zu5mNZKd1liVzP9NPPgQrlC79Ey8sVIaaeNZuUe9k7s1vHJM9HP2xbG_Yh4pwaYvvRoQ27RRCaFZGCF6aSe6pwvf4Drg-6cag55CU8wYLsfb-ap8UA_RkzboWfsSkF5mhCQyJwVPIewW1Nn4kPjAz-Mfyz-epTFVnF66uDdiLmotiXi-uK0ohSiGSyzK80rGVMo_nfPQbk4ywQIy1fwX0wyDIdR4Nm0LzuPSnSenpcU2p-fxcharUqdx2l79sBvs=",
    },
    {
        "subdir": "metrology",
        "filename": "UCMerced_Profilometer_SOP.pdf",
        "institution": "UC Merced",
        "module": "Metrology / Profilometer",
        "tool_model": "Stylus/Optical Profilometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG3DAWArhEsXcHP3IyMm2Wu4Cf5HYr95tNeiUZC_edsp00YfHhZ53H7JEOWV7jQ7v5wPXV1StNIaSaLA1428WM2cPEB5g25GocqjFm8Y6xEz2SsFYAdo-Z97XwmDX9n8WHlcjHGTGRodSIPQRwGBxRJGphzrWL15ThTis9kQaKDFp_hWR0fIX1pRePLQH_zbzklwg==",
    },
    {
        "subdir": "metrology",
        "filename": "Yale_Profilometer_SOP.pdf",
        "institution": "Yale Cleanroom",
        "module": "Metrology / Profilometer",
        "tool_model": "Surface Profilometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGSRLXTdDI3X6ivm6DXwui7pHZYzbhQcuWI5qkZJ_S6XqZfcoaZAJWdn6Qmy5ruKqYkuTDhG7i9KO05sC2YXYfdbfgyAUueUTNkZnzKFekFQiOuJMG-NmPM_cSEfUPqoeJFvlaKokECwQ==",
    },
    {
        "subdir": "metrology",
        "filename": "MIT_Ellipsometer_SOP.pdf",
        "institution": "MIT.nano / MTL",
        "module": "Metrology / Spectroscopic Ellipsometry",
        "tool_model": "Spectroscopic Ellipsometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHYexqP4_qD8dbeFyaaLZ3yTtgbE9SOdqwU_5w_89v0PpBU2czgJD3B-Ll3PYDGjnoDm2O_9CScj6gJJ8Tt2gi4auPPiOSiWT-QaT3kB3vjEqqhVy3Xx6uRoiNJWZ2aniNgs4HgFq5ee2uH2SUd1T0ZXPSdQX5WFKitCTcA4K7olioo",
    },
    {
        "subdir": "metrology",
        "filename": "Utah_Keyence_VHX5000_Optical_Inspection_Manual.pdf",
        "institution": "Utah Nanofab",
        "module": "Metrology / Optical & Defect Inspection",
        "tool_model": "Keyence VHX-5000 Digital Microscope",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHUtBkDzy2VjSuOdnNHI64Dd5GMWEsZsbbYzUa1Z7e9WTjTF0NwcD8khfRdwKWv6H4AW_cwRIp9lKOZLHwRB0A2o0elhAMkj9rK3U9ZWkHwsJJiQobX_cGpF2onnQyAIcmtsKtGswgLNtLAlc5Wd2LlRCaHTOMyBXv5b-bKtUbgNKKvG3XtN6ni",
    },
    # =========================================================================
    # 8. Comprehensive Cleanroom Lab Handbooks
    # =========================================================================
    {
        "subdir": "lab_manuals",
        "filename": "NIST_CNST_NanoFab_Cleanroom_Lab_Manual.pdf",
        "institution": "NIST CNST NanoFab",
        "module": "Cleanroom Lab Handbook",
        "tool_model": "Facility-Wide Lab Manual",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHe95pr7yHaUc10Pd92DRMD4sDd6rSJnFYn19biX9u04uis4Lt4MRd8bJPZgsTlB3uE-e6-7nXaJl_m4EQITi5WiGt5Et_IWNkEghIEkShsfgTShRx5NEAHvE5RzenWnGIXg3Nr4sbBUfQ==",
    },
    {
        "subdir": "lab_manuals",
        "filename": "UCI_INRF_Laboratory_Safety_Manual.pdf",
        "institution": "UC Irvine INRF",
        "module": "Cleanroom Lab Handbook & Safety",
        "tool_model": "Facility-Wide Safety Manual",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHueh1mjOBpFHFrJdeIdgTCFMiCDVatrSsQNeqhETAWDZF626OzKwKXHVRzOHiZ5ZmZ1n-5CokpjCuxdde2SX7rn6msTtx4JHrxs9s-A89xaG3Mn5egHtZz4t8pgjbbaGAW5PPPswC4JqnyCyGuGxsYmunnnpg7icInleaBTvmzG8MLmxjjpPos5g==",
    },
    {
        "subdir": "lab_manuals",
        "filename": "NotreDame_Nanofab_Operations_Safety_Manual.pdf",
        "institution": "University of Notre Dame Nanofab",
        "module": "Cleanroom Lab Handbook & Safety",
        "tool_model": "Facility-Wide Operations Manual",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHSZ2FQf-EJLksJpZgqfgzYgCAdo26bFSxcKno5SCj0O1KhJtT4pKHD5A2_1hO2cvyLALtjoJzQXCfsLa-kqpWQ6qnvCB7m5cDRNJjyGu2xCocD6NaxCVkRFilxUlYbsqH8V6OG5ChUesrmB21NaFDj52uvRtPnXDkUVwuXCsNpOpNcD2DH84XA_wAxnb4fVce8uH6hIM4-",
    },
]

# Public university cleanroom HTML portals / MediaWiki / WordPress endpoints for Markdown export
HTML_PORTALS: list[dict[str, Any]] = [
    {
        "slug": "stanford_snf",
        "institution": "Stanford Nanofabrication Facility (SNF)",
        "type": "html_crawl",
        "seed_urls": [
            "https://snfguide.stanford.edu/",
            "https://snfguide.stanford.edu/processing-techniques",
            "https://snfguide.stanford.edu/equipment",
            "https://snfexfab.stanford.edu/",
            "https://snsf.stanford.edu/facilities/snf",
        ],
        "allowed_hosts": {"snfguide.stanford.edu", "snfexfab.stanford.edu", "snf.stanford.edu", "snsf.stanford.edu"},
        "path_keywords": ["process", "equip", "tool", "sop", "litho", "etch", "cvd", "ald", "oxid", "anneal", "rta", "clean", "wet", "metal", "metrolog", "implant", "furnace", "sputter", "evap", "gown", "safety", "lab"],
        "max_pages": 60,
    },
    {
        "slug": "utah_nanofab",
        "institution": "University of Utah Nanofab",
        "type": "wp_or_html",
        "wp_api": "https://www.nanofab.utah.edu/wp-json/wp/v2/pages",
        "seed_urls": [
            "https://www.nanofab.utah.edu/equipment/",
            "https://www.nanofab.utah.edu/capabilities/",
            "https://www.nanofab.utah.edu/policies-procedures/",
        ],
        "allowed_hosts": {"www.nanofab.utah.edu", "nanofab.utah.edu"},
        "path_keywords": ["equip", "sop", "litho", "etch", "furnace", "depos", "sputter", "evap", "ald", "pecvd", "lpcvd", "wet", "cmp", "metrolog", "capabilit", "clean", "process", "policy"],
        "max_pages": 60,
    },
    {
        "slug": "cornell_cnf",
        "institution": "Cornell NanoScale Facility (CNF)",
        "type": "html_crawl",
        "seed_urls": [
            "https://www.cnf.cornell.edu/equipment",
            "https://www.cnf.cornell.edu/lab-manual",
            "https://www.cnf.cornell.edu/policies",
            "https://cnf.cornell.edu/facilities/equipment",
        ],
        "allowed_hosts": {"www.cnf.cornell.edu", "cnf.cornell.edu", "www.cnfusers.cornell.edu"},
        "path_keywords": ["equip", "tool", "manual", "polic", "sop", "litho", "etch", "cvd", "ald", "furnace", "metal", "metrolog", "clean", "safety", "process"],
        "max_pages": 40,
    },
    {
        "slug": "gatech_ien",
        "institution": "Georgia Tech IEN / IMS Cleanroom",
        "type": "html_crawl",
        "seed_urls": [
            "https://matter-systems.gatech.edu/core-facilities/cleanroom",
            "https://matter-systems.gatech.edu/cleanroom-safety",
            "https://ien.gatech.edu/facilities/cleanroom",
        ],
        "allowed_hosts": {"matter-systems.gatech.edu", "ien.gatech.edu"},
        "path_keywords": ["cleanroom", "equip", "tool", "sop", "safety", "process", "litho", "etch", "depos", "characteriz", "metrolog", "fab"],
        "max_pages": 25,
    },
    {
        "slug": "penn_state_nanofab",
        "institution": "Penn State MRI Nanofabrication Lab",
        "type": "html_crawl",
        "seed_urls": [
            "https://www.mri.psu.edu/nanofabrication-lab",
            "https://www.mri.psu.edu/nanofabrication-lab/user-resources",
            "https://www.mri.psu.edu/nanofabrication-lab/capabilities",
        ],
        "allowed_hosts": {"www.mri.psu.edu", "mri.psu.edu"},
        "path_keywords": ["nanofab", "equip", "capabilit", "litho", "etch", "depos", "furnace", "safety", "user-resources", "process", "characteriz"],
        "max_pages": 25,
    },
    {
        "slug": "usc_nanofab_wiki",
        "institution": "USC Nanofab Wiki",
        "type": "mediawiki",
        "api_urls": [
            "https://wiki.nanofab.usc.edu/api.php",
            "https://wiki.nanofab.usc.edu/w/api.php",
        ],
        "base_url": "https://wiki.nanofab.usc.edu/index.php/",
        "max_pages": 120,
    },
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_filename(title: str, ext: str = ".md") -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", title).strip("_")
    return (s[:90] or "page") + ext


def collect_existing_hashes() -> dict[str, str]:
    """Hash all pre-existing files in 02_fab_sops_and_processes (excluding expanded_sops)."""
    hashes: dict[str, str] = {}
    if not EXISTING_ROOT.exists():
        return hashes
    for p in EXISTING_ROOT.rglob("*"):
        if not p.is_file():
            continue
        # Exclude expanded_sops so rerunning our script is idempotent
        try:
            p.relative_to(OUTPUT_DIR)
            continue
        except ValueError:
            pass
        if p.suffix.lower() == ".pdf":
            hashes[sha256_file(p)] = str(p)
    return hashes


def verify_pdf_file(path: Path) -> tuple[bool, int, str, str]:
    """Verify PDF magic header & >= 15 KB. Returns (ok, size, sha256, error)."""
    if not path.exists():
        return False, 0, "", "File missing"
    size = path.stat().st_size
    if size < MIN_PDF_BYTES:
        return False, size, "", f"File too small ({size} bytes < {MIN_PDF_BYTES})"
    with path.open("rb") as f:
        header = f.read(16)
    if not header.startswith(b"%PDF-"):
        return False, size, "", f"Not a PDF (magic={header[:32]!r})"
    return True, size, sha256_file(path), ""


def curl_download_pdf(url: str, dest: Path, timeout: int = 45) -> tuple[bool, str, str]:
    """Download URL via curl.exe -L (handles Windows TLS/proxy cleanly)."""
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "-k",
        "--max-redirs",
        "10",
        "--connect-timeout",
        "12",
        "--max-time",
        str(timeout),
        "-A",
        HEADERS["User-Agent"],
        "-w",
        "\n%{http_code}\t%{url_effective}",
        "-o",
        str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10)
        if proc.returncode != 0:
            if dest.exists():
                dest.unlink()
            return False, url, f"curl exit {proc.returncode}: {proc.stderr.strip()[:160]}"
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        tail = lines[-1] if lines else ""
        parts = tail.split("\t", 1)
        code = parts[0].strip() if parts else "0"
        final_url = parts[1].strip() if len(parts) > 1 else url
        if not code.startswith("2"):
            if dest.exists():
                dest.unlink()
            return False, final_url, f"HTTP {code}"
        return True, final_url, ""
    except Exception as exc:
        if dest.exists():
            dest.unlink()
        return False, url, f"{type(exc).__name__}: {exc}"


def download_one_pdf(
    item: dict[str, str],
    existing_hashes: dict[str, str],
) -> dict[str, Any]:
    subdir = OUTPUT_DIR / item["subdir"]
    subdir.mkdir(parents=True, exist_ok=True)
    dest = subdir / item["filename"]

    rec: dict[str, Any] = {
        "filename": item["filename"],
        "subdir": item["subdir"],
        "institution": item["institution"],
        "module": item["module"],
        "tool_model": item["tool_model"],
        "source_url": item["url"],
        "resolved_url": item["url"],
        "local_path": None,
        "size_bytes": 0,
        "sha256": None,
        "status": "failed",
        "error": None,
    }

    # Reuse already-downloaded valid PDF if present
    if dest.exists():
        ok_existing, sz_existing, h_existing, _ = verify_pdf_file(dest)
        if ok_existing:
            if h_existing in existing_hashes:
                dest.unlink()
                rec["status"] = "duplicate_existing"
                rec["sha256"] = h_existing
                rec["error"] = f"Duplicate of existing {existing_hashes[h_existing]}"
                return rec
            rec["local_path"] = str(dest)
            rec["size_bytes"] = sz_existing
            rec["sha256"] = h_existing
            rec["status"] = "ok"
            return rec
        dest.unlink()

    last_err = None
    for attempt in range(2):
        ok, final_url, err = curl_download_pdf(item["url"], dest, timeout=45)
        rec["resolved_url"] = final_url
        if not ok:
            last_err = err
            if "HTTP 404" in err or "HTTP 403" in err:
                break
            time.sleep(0.6)
            continue

        valid, size, digest, verr = verify_pdf_file(dest)
        if not valid:
            if dest.exists():
                dest.unlink()
            last_err = verr
            break

        rec["sha256"] = digest
        if digest in existing_hashes:
            if dest.exists():
                dest.unlink()
            rec["status"] = "duplicate_existing"
            rec["error"] = f"Duplicate of existing {existing_hashes[digest]}"
            return rec

        rec["local_path"] = str(dest)
        rec["size_bytes"] = size
        rec["status"] = "ok"
        rec["error"] = None
        return rec

    rec["error"] = last_err
    return rec


def html_to_markdown(soup_node: Tag) -> str:
    """Convert an HTML content container cleanly into readable Markdown."""
    # Remove unwanted tags
    for bad in soup_node.find_all(
        ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg", "button"]
    ):
        bad.decompose()

    lines: list[str] = []

    def walk(node: Tag | NavigableString) -> None:
        if isinstance(node, NavigableString):
            txt = re.sub(r"\s+", " ", str(node))
            if txt.strip():
                lines.append(txt.strip())
            return
        if not isinstance(node, Tag):
            return
        name = node.name.lower()
        if name in ("h1", "h2", "h3", "h4", "h5", "h6"):
            lvl = int(name[1])
            txt = " ".join(node.get_text(" ", strip=True).split())
            if txt:
                lines.append(f"\n{'#' * lvl} {txt}\n")
        elif name in ("p", "blockquote"):
            txt = " ".join(node.get_text(" ", strip=True).split())
            if txt:
                prefix = "> " if name == "blockquote" else ""
                lines.append(f"{prefix}{txt}\n")
        elif name in ("ul", "ol"):
            for idx, li in enumerate(node.find_all("li", recursive=False), 1):
                txt = " ".join(li.get_text(" ", strip=True).split())
                if txt:
                    bullet = f"{idx}." if name == "ol" else "-"
                    lines.append(f"{bullet} {txt}")
            lines.append("")
        elif name == "pre":
            code = node.get_text("\n", strip=True)
            if code:
                lines.append(f"\n```\n{code}\n```\n")
        elif name == "table":
            rows = []
            for tr in node.find_all("tr"):
                cells = [
                    " ".join(c.get_text(" ", strip=True).split()).replace("|", "/")
                    for c in tr.find_all(["th", "td"])
                ]
                if any(cells):
                    rows.append(cells)
            if rows:
                ncols = max(len(r) for r in rows)
                norm = [r + [""] * (ncols - len(r)) for r in rows]
                lines.append("")
                lines.append("| " + " | ".join(norm[0]) + " |")
                lines.append("| " + " | ".join(["---"] * ncols) + " |")
                for r in norm[1:]:
                    lines.append("| " + " | ".join(r) + " |")
                lines.append("")
        else:
            for child in node.children:
                walk(child)

    walk(soup_node)
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def wikitext_to_clean_md(wikitext: str) -> str:
    text = wikitext
    for level in (5, 4, 3, 2, 1):
        eq = "=" * level
        hashes = "#" * level
        text = re.sub(rf"(?m)^{eq}\s*(.+?)\s*{eq}\s*$", rf"{hashes} \1", text)
    text = re.sub(r"\[\[File:[^\]]+\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[Image:[^\]]+\]\]", "", text, flags=re.I)
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = text.replace("'''", "**").replace("''", "*")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_md_with_frontmatter(
    title: str,
    institution: str,
    source_slug: str,
    url: str,
    body: str,
    extraction_method: str,
) -> str:
    clean_title = title.replace('"', "'").replace("\n", " ").strip()
    now_iso = datetime.now(timezone.utc).isoformat()
    fm = (
        f"---\n"
        f'title: "{clean_title}"\n'
        f'institution: "{institution}"\n'
        f'source: "{source_slug}"\n'
        f'url: "{url}"\n'
        f'extraction_method: "{extraction_method}"\n'
        f'fetched_at: "{now_iso}"\n'
        f'format: "markdown"\n'
        f"---\n\n"
        f"# {clean_title}\n\n"
    )
    return fm + body.strip() + "\n"


def export_mediawiki_portal(
    cfg: dict[str, Any],
    seen_md_hashes: set[str],
    md_records: list[dict[str, Any]],
) -> dict[str, Any]:
    slug = cfg["slug"]
    inst = cfg["institution"]
    out_sub = MD_DIR / slug
    out_sub.mkdir(parents=True, exist_ok=True)

    working_api = None
    titles: list[str] = []
    for api_url in cfg["api_urls"]:
        try:
            r = requests.get(
                api_url,
                params={
                    "action": "query",
                    "list": "allpages",
                    "apnamespace": 0,
                    "apfilterredir": "nonredirects",
                    "aplimit": 50,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=20,
                verify=False,
            )
            if r.status_code == 200 and "query" in r.json():
                working_api = api_url
                break
        except Exception:
            continue

    if not working_api:
        return {
            "slug": slug,
            "institution": inst,
            "method": "mediawiki_api",
            "status": "unavailable",
            "pages_saved": 0,
            "bytes": 0,
        }

    apcontinue = None
    while len(titles) < cfg["max_pages"]:
        params: dict[str, Any] = {
            "action": "query",
            "list": "allpages",
            "apnamespace": 0,
            "apfilterredir": "nonredirects",
            "aplimit": 50,
            "format": "json",
        }
        if apcontinue:
            params["apcontinue"] = apcontinue
        try:
            r = requests.get(working_api, params=params, headers=HEADERS, timeout=20, verify=False)
            if r.status_code != 200:
                break
            data = r.json()
            for p in data.get("query", {}).get("allpages", []):
                titles.append(p["title"])
                if len(titles) >= cfg["max_pages"]:
                    break
            apcontinue = data.get("continue", {}).get("apcontinue")
            if not apcontinue:
                break
        except Exception:
            break

    saved = 0
    total_bytes = 0
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        try:
            r = requests.get(
                working_api,
                params={
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "titles": "|".join(batch),
                    "format": "json",
                },
                headers=HEADERS,
                timeout=25,
                verify=False,
            )
            if r.status_code != 200:
                continue
            pages_dict = r.json().get("query", {}).get("pages", {})
            for _, pdata in pages_dict.items():
                title = pdata.get("title", "")
                revs = pdata.get("revisions", [])
                if not revs:
                    continue
                rev0 = revs[0]
                content = rev0.get("slots", {}).get("main", {}).get("*") or rev0.get("*", "")
                body = wikitext_to_clean_md(content)
                if len(body) < 300:
                    continue
                url = cfg["base_url"] + urllib.parse.quote(title.replace(" ", "_"))
                md = format_md_with_frontmatter(title, inst, slug, url, body, "mediawiki_api")
                h = sha256_bytes(md.encode("utf-8"))
                if h in seen_md_hashes:
                    continue
                seen_md_hashes.add(h)
                dest = out_sub / safe_filename(title)
                dest.write_text(md, encoding="utf-8")
                sz = dest.stat().st_size
                saved += 1
                total_bytes += sz
                md_records.append(
                    {
                        "title": title,
                        "institution": inst,
                        "source": slug,
                        "url": url,
                        "local_path": str(dest),
                        "size_bytes": sz,
                        "sha256": h,
                    }
                )
        except Exception:
            continue

    return {
        "slug": slug,
        "institution": inst,
        "method": f"mediawiki_api ({working_api})",
        "status": "ok" if saved > 0 else "empty",
        "pages_saved": saved,
        "bytes": total_bytes,
    }


def export_wp_or_html_portal(
    cfg: dict[str, Any],
    seen_md_hashes: set[str],
    md_records: list[dict[str, Any]],
) -> dict[str, Any]:
    slug = cfg["slug"]
    inst = cfg["institution"]
    out_sub = MD_DIR / slug
    out_sub.mkdir(parents=True, exist_ok=True)

    saved = 0
    total_bytes = 0
    method_used = "html_crawl"

    # 1. Try WordPress REST API if configured
    if cfg.get("wp_api"):
        try:
            page_num = 1
            wp_items = []
            while len(wp_items) < cfg["max_pages"] and page_num <= 5:
                r = requests.get(
                    cfg["wp_api"],
                    params={"per_page": 50, "page": page_num},
                    headers=HEADERS,
                    timeout=20,
                    verify=False,
                )
                if r.status_code != 200:
                    break
                batch = r.json()
                if not isinstance(batch, list) or not batch:
                    break
                wp_items.extend(batch)
                page_num += 1
            if wp_items:
                method_used = f"wp_rest_api ({cfg['wp_api']})"
                for item in wp_items:
                    if saved >= cfg["max_pages"]:
                        break
                    raw_title = BeautifulSoup(
                        item.get("title", {}).get("rendered", ""), "html.parser"
                    ).get_text(" ", strip=True)
                    html_content = item.get("content", {}).get("rendered", "")
                    url = item.get("link", "")
                    if not raw_title or not html_content:
                        continue
                    soup = BeautifulSoup(html_content, "html.parser")
                    body = html_to_markdown(soup)
                    if len(body) < 350:
                        continue
                    md = format_md_with_frontmatter(raw_title, inst, slug, url, body, "wp_rest_api")
                    h = sha256_bytes(md.encode("utf-8"))
                    if h in seen_md_hashes:
                        continue
                    seen_md_hashes.add(h)
                    dest = out_sub / safe_filename(raw_title)
                    dest.write_text(md, encoding="utf-8")
                    sz = dest.stat().st_size
                    saved += 1
                    total_bytes += sz
                    md_records.append(
                        {
                            "title": raw_title,
                            "institution": inst,
                            "source": slug,
                            "url": url,
                            "local_path": str(dest),
                            "size_bytes": sz,
                            "sha256": h,
                        }
                    )
        except Exception:
            pass

    if saved >= 10:
        return {
            "slug": slug,
            "institution": inst,
            "method": method_used,
            "status": "ok",
            "pages_saved": saved,
            "bytes": total_bytes,
        }

    # 2. Shallow breadth-first HTML crawl over seed URLs + matching internal SOP/process links
    allowed_hosts = cfg["allowed_hosts"]
    keywords = cfg["path_keywords"]
    queue: list[str] = list(cfg["seed_urls"])
    visited: set[str] = set()
    max_pages = cfg["max_pages"]
    deadline = time.monotonic() + 45.0

    while queue and saved < max_pages and len(visited) < max_pages * 3 and time.monotonic() < deadline:
        url = queue.pop(0)
        url_norm = url.split("#")[0].rstrip("/")
        if url_norm in visited:
            continue
        visited.add(url_norm)
        try:
            r = requests.get(url, headers=HEADERS, timeout=(6, 12), allow_redirects=True, verify=False)
            if r.status_code != 200:
                continue
            ct = r.headers.get("Content-Type", "").lower()
            if "text/html" not in ct:
                continue
            soup = BeautifulSoup(r.text, "html.parser")

            # Discover child links matching keywords on allowed hosts
            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                if not href or href.startswith(("mailto:", "javascript:", "tel:")):
                    continue
                abs_url = urllib.parse.urljoin(r.url, href).split("#")[0]
                parsed = urllib.parse.urlparse(abs_url)
                if parsed.scheme not in ("http", "https"):
                    continue
                if parsed.netloc.lower() not in allowed_hosts:
                    continue
                low_path = (parsed.path + "?" + parsed.query).lower()
                if any(low_path.endswith(ext) for ext in (".pdf", ".jpg", ".png", ".gif", ".zip", ".doc", ".docx", ".xls", ".ppt", ".mp4", ".svg")):
                    continue
                if abs_url.rstrip("/") in visited:
                    continue
                if any(kw in low_path for kw in keywords):
                    if len(queue) < max_pages * 3:
                        queue.append(abs_url)

            # Extract title + main container
            title_tag = soup.find("h1") or soup.find("title")
            title = " ".join(title_tag.get_text(" ", strip=True).split()) if title_tag else r.url
            main = (
                soup.find("main")
                or soup.find("article")
                or soup.find(id=re.compile(r"(content|main|primary|wiki)", re.I))
                or soup.find(class_=re.compile(r"(entry-content|main-content|region-content|field--name-body|node__content)", re.I))
                or soup.body
            )
            if not main:
                continue
            body = html_to_markdown(main)
            if len(body) < 450:
                continue
            # Skip obvious login walls
            low_body = body.lower()
            if ("sign in" in low_body or "log in" in low_body) and len(body) < 1200 and "password" in low_body:
                continue

            md = format_md_with_frontmatter(title, inst, slug, r.url, body, "html_extract")
            h = sha256_bytes(md.encode("utf-8"))
            if h in seen_md_hashes:
                continue
            seen_md_hashes.add(h)
            fname = safe_filename(f"{len(md_records)+1:03d}_{title}")
            dest = out_sub / fname
            dest.write_text(md, encoding="utf-8")
            sz = dest.stat().st_size
            saved += 1
            total_bytes += sz
            md_records.append(
                {
                    "title": title,
                    "institution": inst,
                    "source": slug,
                    "url": r.url,
                    "local_path": str(dest),
                    "size_bytes": sz,
                    "sha256": h,
                }
            )
        except Exception:
            continue

    return {
        "slug": slug,
        "institution": inst,
        "method": method_used,
        "status": "ok" if saved > 0 else "unavailable_or_login_walled",
        "pages_saved": saved,
        "bytes": total_bytes,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MD_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Step 1: Hashing existing files in 02_fab_sops_and_processes ===")
    existing_hashes = collect_existing_hashes()
    print(f"Found {len(existing_hashes)} existing PDFs for SHA-256 deduplication.")

    print(f"\n=== Step 2: Downloading & verifying {len(PDF_SOURCES)} candidate cleanroom SOP PDFs ===", flush=True)
    pdf_results: list[dict[str, Any]] = []
    seen_new_hashes: dict[str, str] = {}

    with ThreadPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(download_one_pdf, src, existing_hashes): src for src in PDF_SOURCES}
        done_cnt = 0
        for fut in as_completed(futs):
            res = fut.result()
            pdf_results.append(res)
            done_cnt += 1
            tag = res["status"].upper()
            extra = f"({res['size_bytes']//1024} KB)" if res["status"] == "ok" else f"-> {res['error']}"
            print(f"  [{done_cnt:02d}/{len(PDF_SOURCES)}] [{tag}] {res['subdir']}/{res['filename']} {extra}", flush=True)

    # Secondary intra-batch SHA-256 dedup (if two URLs resolved to identical bytes)
    pdf_results.sort(key=lambda r: (r["subdir"], r["filename"]))
    for rec in pdf_results:
        if rec["status"] == "ok" and rec["sha256"]:
            h = rec["sha256"]
            if h in seen_new_hashes:
                # Delete duplicate file from disk
                p = Path(rec["local_path"])
                if p.exists():
                    p.unlink()
                rec["status"] = "duplicate_batch"
                rec["error"] = f"Duplicate of {seen_new_hashes[h]}"
                rec["local_path"] = None
                rec["size_bytes"] = 0
            else:
                seen_new_hashes[h] = rec["filename"]

    pdf_ok = [r for r in pdf_results if r["status"] == "ok"]
    pdf_dup = [r for r in pdf_results if r["status"].startswith("duplicate")]
    pdf_fail = [r for r in pdf_results if r["status"] == "failed"]
    pdf_bytes = sum(r["size_bytes"] for r in pdf_ok)

    print(
        f"PDFs summary: ok={len(pdf_ok)}, duplicates_skipped={len(pdf_dup)}, "
        f"failed={len(pdf_fail)}, total={pdf_bytes / (1024*1024):.2f} MB"
    )
    for r in pdf_ok:
        print(f"  [OK] {r['subdir']}/{r['filename']} ({r['size_bytes']//1024} KB)")
    for r in pdf_fail:
        print(f"  [FAIL] {r['filename']} -> {r['error']}")
    for r in pdf_dup:
        print(f"  [DUP] {r['filename']} -> {r['error']}")

    print("\n=== Step 3: Exporting public cleanroom HTML / MediaWiki SOP pages to Markdown ===")
    seen_md_hashes: set[str] = set()
    md_records: list[dict[str, Any]] = []
    portal_summaries: list[dict[str, Any]] = []

    for cfg in HTML_PORTALS:
        print(f"  Checking {cfg['institution']} ({cfg['slug']})...", flush=True)
        if cfg["type"] == "mediawiki":
            summary = export_mediawiki_portal(cfg, seen_md_hashes, md_records)
        else:
            summary = export_wp_or_html_portal(cfg, seen_md_hashes, md_records)
        portal_summaries.append(summary)
        print(
            f"    -> status={summary['status']}, method={summary['method']}, "
            f"saved={summary['pages_saved']} pages ({summary['bytes']/1024:.1f} KB)",
            flush=True,
        )

    md_bytes = sum(r["size_bytes"] for r in md_records)
    total_bytes = pdf_bytes + md_bytes

    by_subdir: dict[str, dict[str, Any]] = {}
    for r in pdf_ok:
        sd = r["subdir"]
        entry = by_subdir.setdefault(sd, {"count": 0, "size_bytes": 0})
        entry["count"] += 1
        entry["size_bytes"] += r["size_bytes"]

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(OUTPUT_DIR),
        "summary": {
            "pdfs_attempted": len(pdf_results),
            "pdfs_succeeded": len(pdf_ok),
            "pdfs_duplicates_skipped": len(pdf_dup),
            "pdfs_failed": len(pdf_fail),
            "pdf_size_bytes": pdf_bytes,
            "pdf_size_mb": round(pdf_bytes / (1024 * 1024), 2),
            "markdown_pages_exported": len(md_records),
            "markdown_size_bytes": md_bytes,
            "markdown_size_mb": round(md_bytes / (1024 * 1024), 2),
            "total_files_saved": len(pdf_ok) + len(md_records),
            "total_size_bytes": total_bytes,
            "total_size_mb": round(total_bytes / (1024 * 1024), 2),
            "pdfs_by_module_subdir": by_subdir,
        },
        "markdown_portals": portal_summaries,
        "pdfs": pdf_results,
        "markdown_files": md_records,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n=== Report saved to {REPORT_PATH} ===")
    print(
        f"TOTAL SAVED: {len(pdf_ok)} PDFs ({pdf_bytes/(1024*1024):.2f} MB) + "
        f"{len(md_records)} Markdown files ({md_bytes/(1024*1024):.2f} MB) = "
        f"{len(pdf_ok) + len(md_records)} files ({total_bytes/(1024*1024):.2f} MB)"
    )


if __name__ == "__main__":
    main()
