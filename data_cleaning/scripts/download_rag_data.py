import json
import os
import re
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE_DIR = Path(os.environ.get("SEMI_DATA_DIR", "./data"))

DIRS = [
    "01_oem_manuals/vacuum_pumps",
    "01_oem_manuals/rf_power_generators",
    "01_oem_manuals/gas_mfc_pressure_valves",
    "01_oem_manuals/secs_gem_standards",
    "02_fab_sops_and_processes/lithography",
    "02_fab_sops_and_processes/etch_and_cvd",
    "02_fab_sops_and_processes/cmp_pvd_metrology",
    "02_fab_sops_and_processes/cleanroom_safety",
    "03_domain_textbooks_papers",
    "04_sft_and_eval_datasets",
]

# Curated list of real, publicly accessible semiconductor OEM manuals, Fab SOPs & SECS/GEM standards
PDF_SOURCES = [
    # --- 01_oem_manuals / vacuum_pumps ---
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Edwards_EPX_HiVac_Dry_Pump_Manual_Alarms.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "EPX HiVac",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHlwKVuJzyP54PU7hYIIcR-Pk7mLqlq_uieYw6lXsr-AJXzBKA_kU0zom9-rOsOSsCa2ZNgXW1jnl79Za33yB9yxkuz31cOz1crewluT9CHdIKVsA16TQ2Z3eZhSrYtruSl1zRJyXRDAD6nkG2REWBfEAAqNSOlA3MINWbovXsO-Q-eajd4Kl5NG8_ocpFLRNkLzf5lzQH7dlOvgf--GNokQpS-dNSgxRTsN0NkHOaspA==",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Edwards_EXS_Dry_Screw_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "EXS Series",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG8fifYNFo_Mg0bRjJM1ApoLYbwhl0DdfFJyFEzqN0iE0EmMNHJXgAWQKqzVnpeq0txo9P9_llweiauJnYnF8QRqQW4RtNA5_MHPE2wMV5qYpjbJzzOnd6zeHllw623Xnvhz3z7KjZzSLpYsAioX9Y-p1UL37O_HH3sOEs=",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Edwards_QDP40_QDP80_Drystar_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "QDP40/QDP80",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE6jbKD7bydBS7OigXqLZtSbBYFa2heIw1M7LGqRVtMTxFcZonCpY7edwHaxe73wMocuRX5PV2YELYxQ-MLsRDNC5-3GWoNZcVy12HRlgXEW-oa25lEaQA6--rmMxzvGGAGmdiUmv7_hrhi-nH6kFrtqMuxbbAGaq90GdZmWA==",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Edwards_nXRi_Dry_Vacuum_Pump_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Dry Pump",
        "tool_model": "nXR30i-120i",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHZNqvLbOZn2_HoffYLLqjJ3qsrUcw236UecHJkDIQlb7r-L5GWMf2tNLrSr61lI9B-7tR8_b8k458On5MZLdgoC2GH9SLJJnzhBl1Yf21MVsioqIwp65wokhQiplBa56ap7RSwnkMQFNUpXda5XW6pEVEwADO_YbhL9WI9",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Edwards_Vacuum_Systems_Safety_Manual.pdf",
        "vendor": "Edwards Vacuum",
        "module": "Vacuum / Safety",
        "tool_model": "General Vacuum",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGkYs_wNGYsUgAgta8i7t62X9YNTQefq-XIIa_YrxTHswYKkhoB3J1reS_UDlWseu4tIIQ7hewCOV_vMPFglYBYWYxw1g9wjsEX4VOw8nhQhV8hKRpcJZFCoLGQ7y-JbWxPr4wp0mwEdWTnQgl-5WXRpKv4RqCfwQxm6qRkOPCsgJwA7wrTIf8_gHGHPRX1HZWIpsVl1smOxTOB19pdrMkL6QzPWO2ri2D-ku2kNHrTp2gv0qI58wEIN3WO6PIivChtKbY=",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Pfeiffer_HiPace_300_TC400_Manual_ErrorCodes.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 300 / TC 400",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHtI8_uxwmebKQoqpd843T5E8UZmgjkK1v4JntJ7nxus-0tGm1NiXRzBaO1orRBX4WYpZuwBcVfYV8IzmvvA3N657eegQbP_PcLEhJLikZrFfgQfNSHAkElMe6Xwlge_rDXW0rlTlvvNQyP7R2V9L1_bFVxUUK16gFneL-kOJAtoQo=",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Pfeiffer_HiPace_1500_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 1500",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHeIjw2Ppuyl47RV7lGTYy6_04Ki9kjHEeUgK8Gq7HM4-f6WNjxZ3jyD77o96dfFiRXCCDWGU9QyUxK5i4U5n62pv2fm-WhxwubuHrvbLISRGCralhigHyemsH22DmC6H2E3keRU3nB2UKH72Gf_7A=",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Pfeiffer_HiPace_800M_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace 800 M",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG9AT9NwNKDswbiQQbiHBhIn0ZRefKequin-JfuXMF2Y4eyhyBIgMFGdav_U40KihXp3Ix981FQvoc7L15jNjE3UNNcbLqZMl-C8eLd0lTrEvBvR5vnLgUXGtxBqWmSSLyZPSj4Po56AgWwl2ALFd4M4KEYi4C3pErm_863KBZHy7TuWcWYWE1yfZeHN18vPxpE",
    },
    {
        "category": "01_oem_manuals/vacuum_pumps",
        "filename": "Pfeiffer_HiPace_Artisan_Manual.pdf",
        "vendor": "Pfeiffer Vacuum",
        "module": "Vacuum / Turbo Pump",
        "tool_model": "HiPace Series",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE6XKHbqHRshrDUPieer0riBjtAPuWyiJ4ipnzkhFstagzyRoU_dicwBuFWfS-Upandbs7Xfh4s0dqucYzW4Yqfnnf417TW-VKRkMV_3oZY1056m76AZ8KYIrQbfb4iZkbk4-6A_i64be2FNvcfsdGZg_RBWlCdWI5AKpCCTFSOMlFHb9o=",
    },
    # --- 01_oem_manuals / rf_power_generators ---
    {
        "category": "01_oem_manuals/rf_power_generators",
        "filename": "AdvancedEnergy_MDX500_Magnetron_Drive_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF / DC Power (PVD/Etch)",
        "tool_model": "MDX 500",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG9MYGD87f4doRgFI3lOxXy8c6xgkuEkhNPUoApqcMSfgCgcEuqdKYHmutfIzB7d0QaXVUrhXDVbMmFBTmk8a3Htm4X4JJy8ZXSorYGql7lirWhsMXo-wDBLYt2cx-aqd7dSejxR-TfBcsuE4rOeBkKyA==",
    },
    {
        "category": "01_oem_manuals/rf_power_generators",
        "filename": "AdvancedEnergy_MDX_MIT_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF / DC Power (PVD/Etch)",
        "tool_model": "MDX Series",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEAWgUrVavF8pzxMI-oymsZxC84yb7pcVn5eKtm7N-GrAYbba9xDnKoCvxHKglx6yCy1o9hoyL75ks-SjsTrxuFs0jdGauqDF9CoIOd2Ij0AolgRA0o8upICq8ny5zemWdbgQIwQugfdf9-cgN_GCRgRxrKyrdUYhBTOBSQCnK3ySi60xmobGLbuAg=",
    },
    {
        "category": "01_oem_manuals/rf_power_generators",
        "filename": "AdvancedEnergy_Cesar_1310_RF_Generator_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF Power (Etch/CVD)",
        "tool_model": "Cesar 1310",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFd-uZv-ypV7z3GME82VXOiYGTY5ZL0OUdqtglcnfoYDZrZPQHWTqDXsNR37VK910Ty_9WJ9qxtB0QCxjgGi8KWy4Bqxuzh0NZqQaJp7SbJL1Zv-LiJG8G5Qf1z",
    },
    {
        "category": "01_oem_manuals/rf_power_generators",
        "filename": "AdvancedEnergy_RFX600_RF_Generator_Manual.pdf",
        "vendor": "Advanced Energy",
        "module": "RF Power (Etch/CVD)",
        "tool_model": "RFX 600",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHw1viCO7f492b4X2OtJtRJVK-Xzx5nHwJL2ac0G21aob8tXuoYisjt0s_EUNbq2c7iZ15A7JiFG1_OJeJpmQrP0NKoa3PqyjfeJCkmwDOlZcHv_VrR9-AYKaFyAiwbZVMyhKNdvRBpEtKbxc5opLvV5zV1XaxjpcAPiyu6iP2NzJoxQAoem7CDqFGUAwh2uN69pkuUZOw==",
    },
    # --- 01_oem_manuals / gas_mfc_pressure_valves ---
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "MKS_247D_FourChannel_MFC_Readout_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Gas Delivery / MFC",
        "tool_model": "Type 247D",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFfJMpzCsq3vXwrLsWA2BzsmYfSPya41zawnAr4BsltFaRzKZSxITktVlTHy_TGB2gU0LLwDTBQn2gDJHUp777iezlceZrGYDCU6ZIVSM8T6FUg09n3P5AvvMeiLnP5pbsGVZWtq3HEA3uR",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "MKS_GSeries_GE50A_GM50A_MFC_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Gas Delivery / MFC",
        "tool_model": "GE50A / GM50A",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHelp6CtFO_DprJjuFu32-rImqgtG19mvcZTDT3GBgsss4tx-rnZ5LkZwY8xMY2Zh6qBZ2NnNk7yAoq1yXLbQ-NBIMakxKpnfBGAdWRo9OM_HbjdFevyKtKy9c6ssuL6wwn18mdIza9uc7nqo7RHApz15iOQxHpa386_kgZiqGyb7gu4HY1yKrNTn1gG_SQ",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "MKS_Baratron_Pressure_Transducer_Manual.pdf",
        "vendor": "MKS Instruments",
        "module": "Chamber Pressure / Baratron",
        "tool_model": "Baratron 622A-629A",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQF3B-MLkM3LS949tSy0vq5iv4KtxPIe8lafJXXR1q_NJGVl9YGmQ2UuSWZBNULm0BYcBsg07oPTxPyBRSk2b6TV_nP9BkMBqrDSZMxK-n8WG1TN0jtLCz_zeWWBbvd2MkvpTwvGbXAlaLsVXWTcdXR4gqjb6ME4CiM3LQ==",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "Horiba_SEC_N100_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "SEC-N100",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHY_Zq7d0-paWW-FSwo234K8dY4ehd4ALYNBTN2JShFUJqWQ0O_d4lxTjQRVRWnZwVKxvSXzlFHRAzCg_q3Avm_fKCc9_Nx0LQ47QvRYkLkpggc4m3zbK3a7oJ9_duSHem-cHZg4xV11hlpK4aWWOULzClEHs1tnztP4j0On4nVesNTHYAWI4aq3nR3dOX6-7hJTHXMj5N5sVbDNk92Kw==",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "Horiba_S48_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "S48 Series",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQE7HHSrnPmlwkOBNkb4MPcQy8xw-H62L5gjHrHLqLNju22h-bpFkN31GCZNP5e4G1sjNrBwonssZxPAmbc_cjHyniYhWCOfZqA5gZ7O-K55EiB26vIhj9ZMZZ48V1ZJsYkC0QM6Vn-z7WbIC26RshAKLeE3M2ZYYx5p7U05stTnsQB-Dhr1eI0vNv88cdV9d_Rm5T8Wt_Tn1jQgpZTRHClFPtE2Qy-fZtxaPDSH5hA=",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "Horiba_SEC_Z500_MFC_Manual.pdf",
        "vendor": "Horiba STEC",
        "module": "Gas Delivery / MFC",
        "tool_model": "SEC-Z500",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQH2cNNWtmMsJZ0RW4D-zh90suo4rETp5GczC3LCr6G2-y9b_UxdfzW76dh0mn134SgWIdWAj9ZL1A7L54zxhy6hz8WJsc88P5Pawh-jzDejFXphXT4sZc2saHadPOhqXbo8SFpsNUFjkqy7RuhuNyg04kkXrQSoKFm8Gw-rLpgmqBkgPsesV-oKvQjYC1-XHSAaEzsZLwKty1CaqATR",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "VAT_Series_10_8_UHV_Gate_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Isolation Valve",
        "tool_model": "Series 10.8",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFGGqs_eqyTlfx_ssmZsutTd-k3ow6QT8TovY1mWesZA2NySPv5g8nI420Yb2Qo58j74nBx0DaMknod0r8M7V7pEGqXGxBrKTitrbdMPPrOI-GsSDI_raCWadzhrulwdRjqBn9CSfAmDQDu42XzP6l2iyZ3dQNkd708NepB0taYHa4t5CJMPGZI7nIP4L7VbXj3aab3XIs7oK4=",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "VAT_Series_651_Pendulum_Control_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Pressure Control Valve",
        "tool_model": "Series 651",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFNxgB4XEVUBbCW-pXJ6AXdkbL-vSjqikiUDM1ES49gC-a5oGb6KIwUOido7KUajgtl0daKQdrlYLBhBfXUmz-upyd87e-q_jUGX7oD2Z6E--NrbHnIyjk8y14btFY0kwvvjqIJybRxp0IeaKvcjUzm9xAZUkFZ8bOr",
    },
    {
        "category": "01_oem_manuals/gas_mfc_pressure_valves",
        "filename": "VAT_Series_01_Mini_UHV_Gate_Valve_Manual.pdf",
        "vendor": "VAT Valves",
        "module": "Chamber Isolation Valve",
        "tool_model": "Series 01",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHcQkaipR0S9wkewTdc9tM_P6XMPGCrCurukdzHWDC7L2NRf8xT4nejd8D4zDC7UGBoaLuX-uNjzzMnjRuW5_9nUNieKTDMrf1O6_9_IiRanmmr7-RWcWJ_LpEguZdlPY94VCTUEYz1SpFz7kbe8ru6rjs4IjrhOR_RGMz85b9aj63_k1LZTqJIB0c=",
    },
    # --- 01_oem_manuals / secs_gem_standards ---
    {
        "category": "01_oem_manuals/secs_gem_standards",
        "filename": "Mitsubishi_SECS_GEM_Interface_Manual.pdf",
        "vendor": "Mitsubishi Electric / SEMI",
        "module": "CIM / SECS-GEM (E5/E30)",
        "tool_model": "SECS/GEM",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFsPtROxqWfkZzPDrip2H90tllbapXVohQd3WSFXXa34pBmq5ZhK8tEIzXBZbaWqbiSA5XPc27qoPefABVbKTXtWmQmdmdiYhtW1wGHyZa9g1j6lWg0z07nMdjm5B9gOivuVUvuzAOK6Ahg5RUT_FNExIwDouzTmwDRwjyc5TTQs5uK2CqBU7uIqHtZp5qv",
    },
    {
        "category": "01_oem_manuals/secs_gem_standards",
        "filename": "GPD_Global_SECS_GEM_Standards_Guide.pdf",
        "vendor": "GPD Global / SEMI",
        "module": "CIM / SECS-GEM (E4/E5/E30)",
        "tool_model": "SECS/GEM",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFWpmDJBzjzGcmI0-GJaYKJExei5TstlDRQvIoeoVAvqpzqkZdg-95G5AkRc_OxL2WicHYou_y_uFRnlyT0JGlcYRhd32jtbJsoLkGDP7SunYzMwPutKfEctUaSNmWk8K24LOZTTaR59V53_R-kh6gzFA",
    },
    # --- 02_fab_sops_and_processes / lithography ---
    {
        "category": "02_fab_sops_and_processes/lithography",
        "filename": "CNF_ASML_300C_DUV_Stepper_InfoSheet.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHIMF-Txba-CKOBKXQlVbrusjGOYwpqyWwejnzKM7izZEzl3w8K9YJ905Ld1qEKe5MzosiMwl0T5LTljXxZkw9ZAjfi2nMYgCEdeQNQh0unF-ZG348ANx2rLD5LPRKALuTFbVkdeOUMWCXIaGKFaIPchXScITt2pM63HdjE71A8EjE48F4d6GQXuOgpOphSaN7Jk2E3KJeQUP4=",
    },
    {
        "category": "02_fab_sops_and_processes/lithography",
        "filename": "CNF_ASML_User_Operation_Guide_SOP.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG6hAF36bhL338fKTZANlhXHK0RpBGobjb4XcQ8DFnclKIHR5KNYiSBk87PzEDO7CCN3296gC15NKfLhatdQbEuZidqSJf1vcsxLawFjIvim_zZrV78BWGwxgJIQ98uFlgVJHgRXXUITIDuiEm7q89A7ZX-76W82q1RhUtjOeBqN8H0bSr1nZbzuugokIh1Fl9omDCXOpXYZ38elXb4Iw==",
    },
    {
        "category": "02_fab_sops_and_processes/lithography",
        "filename": "CNF_ASML_Job_CheatSheet.pdf",
        "vendor": "ASML (Cornell CNF)",
        "module": "Lithography",
        "tool_model": "ASML PAS 5500/300C",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGr4gd4SzguStLxWMLN0Ca2wvBm61B7O_cO55aBCTaghA8dG7qojxN_1k_jAUt64SYt67i9FrdbctCrKqIctQYBZKFW2ttMxt6OEiefvP43Fs3Hcq_4KBn3rhZWmwfF3xqStvTrjdO_cEMM8Mgst-6MfiC7LxpcNmEnSicB3MJNQwnG6_UJrBVfkBibzL5mX3sqv2f0N6WwzlwH_AamFunSUw==",
    },
    # --- 02_fab_sops_and_processes / etch_and_cvd ---
    {
        "category": "02_fab_sops_and_processes/etch_and_cvd",
        "filename": "CNF_GSI_PECVD_InfoSheet_SOP.pdf",
        "vendor": "GSI (Cornell CNF)",
        "module": "CVD / PECVD",
        "tool_model": "GSI PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGg2q0GhzIyzE-Z8AYPDqIjpDt9sejrs60jbqJy7UhVsDvotDhp357hELTC0kNynp7iwwyx2o_vABZ6ul3RGaUzgdYqsFBKi49DtSJP6IRuZbMqGMOiXJKbHF3zGzepEvI1ODkak_8YwWnqlS308TcAlRfSasvln8tJo3NwAvfaoMN51g7DevaVkBSe5TeZlpRQKuDK1ztGQfritaXVQ==",
    },
    {
        "category": "02_fab_sops_and_processes/etch_and_cvd",
        "filename": "CNF_Oxford_Cobra_ICP_Dielectric_Etch_SOP.pdf",
        "vendor": "Oxford Instruments (Cornell CNF)",
        "module": "Dry Etch / ICP",
        "tool_model": "Oxford Cobra ICP",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEC0SNuXY0ZDdRyzKPWFOxA-ceg9ik44roLPg5KohsJxuTkEZL3Q46OmkM1JhDsCFiZ-yz2LzXJ6gOKbsdpTUVXv8D0BdRkMJUBtBS9dCJt3ex-CNHToS_8UzL35DFL7TBhKkr9dRQlLULR",
    },
    {
        "category": "02_fab_sops_and_processes/etch_and_cvd",
        "filename": "Oxford_Basic_PECVD_SiH4_Process_Guidelines.pdf",
        "vendor": "Oxford Instruments",
        "module": "CVD / PECVD",
        "tool_model": "Plasmalab PECVD",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQGB6tOkjvBW-eEHNVjx2Q4jTYLHJ1j3AhU5AL6kknob5LPt_28euiPxARrlzZNaxAXkI4-ogIZZ7g22xZYGu7ZNN9eHrMz1qzMLc6UmjCTcxtyg_xlUdXOUeQt3qYliJClfVlUG2d_cnJPqugcZfmLcf_EZ42I=",
    },
    {
        "category": "02_fab_sops_and_processes/etch_and_cvd",
        "filename": "Stanford_Submicron_Metal_Patterning_LPCVD_RIE_SOP.pdf",
        "vendor": "Stanford SNF",
        "module": "LPCVD / Litho / RIE Etch",
        "tool_model": "Multi-tool Process Flow",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQEPLcOOtwCzHnxvEu_66G5m0pIiat-fRsvaBcoF6IdG3fU6S2kOr47CquuqyqTnBmPUiYdm0O44AazVuVWa-o49xcGaCVjKe5Xb1tlj-jPKosL-p0BZoU0odQl04kVqERDEaiqDHthMuCD5Guggp0St1cUnWVf5fiir1FaPMfsNEpJX",
    },
    # --- 02_fab_sops_and_processes / cmp_pvd_metrology ---
    {
        "category": "02_fab_sops_and_processes/cmp_pvd_metrology",
        "filename": "Utah_CMP_System_SOP.pdf",
        "vendor": "Utah Nanofab",
        "module": "CMP",
        "tool_model": "CMP System",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHdKrBtWuv88mf8QkJLmQufL0bxP8JGrt20FTpBZq-J9Z7cHHPggm9txX2Cv8Ao2c3hd-_ZoaGbcoO4QuB3O_saVCCk15EhytqIm9ERMDjho2jabmtcR8Op5ExeAy3u3er9PRGyr-Dt0pfbLG2F9LjP6wLh4JErYVIHjs2mwHoUer5jGQjioJubk_MzTD5FByPHdnzMivvPgm6HY8pN4YxUg-LBTbeMp6WnSoxaA05R8U_gMBRvU9ezZLRIt3A=",
    },
    {
        "category": "02_fab_sops_and_processes/cmp_pvd_metrology",
        "filename": "Utah_Gaertner_L117_Ellipsometer_SOP.pdf",
        "vendor": "Gaertner (Utah Nanofab)",
        "module": "Metrology / Thin Film",
        "tool_model": "L117 Ellipsometer",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQHrn8FVBjAVKB5t7VB-prNSUH234MowZhIUnBIlUSw-THyogMjKZXq2SZUUvoujsaPZgP6zHIhmfPxKgLHGH7-UMz-b_1yF5MTaK0WFlpw05Q4PFNXRKV__nsbvp_erd8UerrkkUkP1umVqKRpjkA99bbYroh0RxFDNoV80ITz_oX-TXRYUgKIz2fFJ3CCVPFaYjHCNrSDuzFkiDmlTD5qvRIOvlDMuwxq1WLMYdjGAM7qtOt3p68Vf-jYAaQMdTK2abKuaLyj8KTCN3FBGE_dRbLeyJS9VAlXBRdt92ArR585WHXa5u6_mkT_VCNnpJV2nHr5AEmU2gz6Axd-GLwpKs2M1",
    },
    {
        "category": "02_fab_sops_and_processes/cmp_pvd_metrology",
        "filename": "Utah_Denton_Sputter_PVD_SOP.pdf",
        "vendor": "Denton (Utah Nanofab)",
        "module": "PVD / Sputtering",
        "tool_model": "Denton Sputter",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFAuGtdTZDRQbEMZK5UCP3T06m4XktUb7bYcmARmsvHLT1sNBIBdR8oJECtAHlGoE1ZvIdTCGECIZhoWqbYf7ewRDKBHt836p52uDKctfwt4NwDJYV1hGPj7ZoJsjlRLQ8k62V_z78DnjKEk73nXMGCZQ0pLnEd-V03T--3tuEojOenyjmnpdBE",
    },
    {
        "category": "02_fab_sops_and_processes/cmp_pvd_metrology",
        "filename": "Utah_Disco_DAD3220_Dicing_Saw_SOP.pdf",
        "vendor": "DISCO (Utah Nanofab)",
        "module": "Back-end / Dicing",
        "tool_model": "DAD 3220",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG6iezuaPCnuKfqlTzj69BB_pFp_a4D-An3HSPBtP-_ov1oiQBmo3WYImCyfJgaGE75oHorJybD75Ogn_vmVvSeRMw5rNh1aCdDEf6yuzTckKARFkOLMMSEtfcfndt7a4bMvcqXLAphUHtNgEipeICpAg9lDZywlM4pcMP8pKaqy1-fuftmwHwqgn39qWbK",
    },
    # --- 02_fab_sops_and_processes / cleanroom_safety ---
    {
        "category": "02_fab_sops_and_processes/cleanroom_safety",
        "filename": "NIST_CNST_NanoFab_Cleanroom_Safety_Manual.pdf",
        "vendor": "NIST CNST",
        "module": "Cleanroom Safety & EHS",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFjdDJw5OIBNCuwnzOkQnl5Cg1W9bjiMRzOIrsNpz0PYHh1STjufbfMZOJjnAeSJXdZJW1arhuujPAOjAt36TYiclLHJ2dz4U54aYnRB9U-h-qPLoD4aYhF3rdxnXtFXxQHNoVDBCUcqQqwS48=",
    },
    {
        "category": "02_fab_sops_and_processes/cleanroom_safety",
        "filename": "CNF_Laboratory_Usage_and_Safety_Manual.pdf",
        "vendor": "Cornell CNF",
        "module": "Cleanroom Safety & EHS",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQG3coA5XxVALS_mKO0dHEZYVJbzvVAm9LZMUCFEbN-j83jvVtrdHGtZaY7Ugk6YR7CXaPGWaf8DmwwOzHLy7Nxat6HFWKcgVYYnTL_7tLa8bMDCizY-kOMdDJxkVo56epaYGwkaFndEUTgHI4frbI7e5A_0W10ZVkeZdunzSAg8fDLirQH9Sk2QgJ5t1A4=",
    },
    {
        "category": "02_fab_sops_and_processes/cleanroom_safety",
        "filename": "RIT_Semiconductor_Nanofabrication_Lab_Manual.pdf",
        "vendor": "RIT SMFL",
        "module": "Fab Operations & Safety",
        "tool_model": "Facility-Wide",
        "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/AUZIYQFMcTtqw1VP5w5qZbexcK3JgbXpUyv-Sj0L8O95FonrCS0roARLOHgYZ6yT1ZzqfWhMBEvRlpC66f0BG2_zgUQrBHpMQvh1PWM2122qN3N30pvQlFvGcj4yy8Z3gXonR9Pja3TgIWPVHXjRNYIZFt6vYIMtETVKCBfbSw==",
    },
]

ARXIV_QUERIES = [
    ("semiconductor_fault_detection_fdc", 'all:"semiconductor manufacturing" AND (all:"fault detection" OR all:"root cause")', 5),
    ("wafer_defect_llm_rag", 'all:"semiconductor" AND (all:"large language model" OR all:"retrieval-augmented" OR all:"wafer defect")', 5),
    ("plasma_etch_lithography_apc", '(all:"plasma etching" OR all:"photolithography") AND (all:"process control" OR all:"virtual metrology")', 4),
]

HF_DATASETS = [
    "sitloboi2012/SemiKong-Training-Dataset",
    "pentagoniac/SemiKong_Training_Datset",
    "SamuelChien821/semikongbench-100",
    "mkychsu/semiconductor_small",
    "code5312/etch-ai-automation-data",
]


def ensure_dirs():
    for d in DIRS:
        (BASE_DIR / d).mkdir(parents=True, exist_ok=True)


def curl_download(url: str, dest: Path, timeout: int = 45) -> tuple[bool, str, str]:
    """Download with curl.exe -L, return (ok, final_url, error_msg)."""
    cmd = [
        "curl.exe",
        "-sS",
        "-L",
        "--max-redirs", "10",
        "--connect-timeout", "15",
        "--max-time", str(timeout),
        "-A", "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36",
        "-w", "\n%{http_code}\t%{url_effective}",
        "-o", str(dest),
        url,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 10)
        if proc.returncode != 0:
            if dest.exists():
                dest.unlink()
            return False, "", f"curl exit {proc.returncode}: {proc.stderr.strip()[:200]}"
        tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        parts = tail.split("\t", 1)
        code = parts[0] if parts else "0"
        final_url = parts[1] if len(parts) > 1 else url
        if not code.startswith("2"):
            if dest.exists():
                dest.unlink()
            return False, final_url, f"HTTP {code}"
        if not dest.exists() or dest.stat().st_size < 1024:
            if dest.exists():
                dest.unlink()
            return False, final_url, "File too small (<1KB)"
        return True, final_url, ""
    except Exception as e:
        if dest.exists():
            dest.unlink()
        return False, "", str(e)


def is_valid_pdf(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            head = f.read(1024)
        return b"%PDF-" in head
    except Exception:
        return False


def download_pdfs(manifest: list):
    print("=== [1/3] Downloading OEM Manuals, Fab SOPs & SECS/GEM Standards ===")
    for item in PDF_SOURCES:
        dest = BASE_DIR / item["category"] / item["filename"]
        if dest.exists() and is_valid_pdf(dest):
            print(f"[SKIP-EXISTS] {item['filename']} ({dest.stat().st_size // 1024} KB)")
            manifest.append({
                **{k: v for k, v in item.items() if k != "url"},
                "local_path": str(dest),
                "size_bytes": dest.stat().st_size,
                "status": "ok",
            })
            continue

        ok, final_url, err = curl_download(item["url"], dest, timeout=60)
        if ok and is_valid_pdf(dest):
            size_kb = dest.stat().st_size // 1024
            print(f"[OK] {item['filename']} ({size_kb} KB) <- {final_url[:90]}")
            manifest.append({
                **{k: v for k, v in item.items() if k != "url"},
                "resolved_url": final_url,
                "local_path": str(dest),
                "size_bytes": dest.stat().st_size,
                "status": "ok",
            })
        else:
            if dest.exists():
                dest.unlink()
            reason = err if not ok else "Not a valid PDF (likely HTML landing page or login wall)"
            print(f"[FAIL] {item['filename']} -> {reason} (url={final_url[:90]})")
            manifest.append({
                **{k: v for k, v in item.items() if k != "url"},
                "resolved_url": final_url or item["url"],
                "local_path": None,
                "size_bytes": 0,
                "status": "failed",
                "error": reason,
            })


def download_arxiv_papers(manifest: list):
    print("\n=== [2/3] Downloading Open-Access arXiv Semiconductor Manufacturing / FDC / RAG Papers ===")
    out_dir = BASE_DIR / "03_domain_textbooks_papers"
    seen_ids = set()

    for tag, query, max_results in ARXIV_QUERIES:
        api_url = (
            "https://export.arxiv.org/api/query?"
            + urllib.parse.urlencode({
                "search_query": query,
                "start": 0,
                "max_results": max_results,
                "sortBy": "relevance",
                "sortOrder": "descending",
            })
        )
        tmp_xml = out_dir / f"_tmp_{tag}.xml"
        ok, _, err = curl_download(api_url, tmp_xml, timeout=30)
        if not ok:
            print(f"[FAIL-ARXIV-API] {tag}: {err}")
            continue
        try:
            tree = ET.parse(tmp_xml)
            root = tree.getroot()
            ns = {"atom": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("atom:entry", ns):
                id_url = entry.findtext("atom:id", "", ns).strip()
                arxiv_id = id_url.split("/abs/")[-1].replace("/", "_")
                if not arxiv_id or arxiv_id in seen_ids:
                    continue
                seen_ids.add(arxiv_id)
                title = re.sub(r"\s+", " ", entry.findtext("atom:title", "", ns)).strip()
                safe_title = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")[:60]
                pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
                fname = f"arXiv_{arxiv_id}_{safe_title}.pdf"
                dest = out_dir / fname
                if dest.exists() and is_valid_pdf(dest):
                    print(f"[SKIP-EXISTS] {fname}")
                else:
                    ok2, final_url, err2 = curl_download(pdf_url, dest, timeout=60)
                    if ok2 and is_valid_pdf(dest):
                        print(f"[OK] {fname} ({dest.stat().st_size // 1024} KB)")
                    else:
                        if dest.exists():
                            dest.unlink()
                        print(f"[FAIL] {fname}: {err2 or 'invalid PDF'}")
                        continue
                manifest.append({
                    "category": "03_domain_textbooks_papers",
                    "filename": fname,
                    "vendor": "arXiv",
                    "module": tag,
                    "tool_model": title,
                    "resolved_url": pdf_url,
                    "local_path": str(dest),
                    "size_bytes": dest.stat().st_size,
                    "status": "ok",
                })
                time.sleep(0.5)
        except Exception as e:
            print(f"[FAIL-ARXIV-PARSE] {tag}: {e}")
        finally:
            if tmp_xml.exists():
                tmp_xml.unlink()


def download_hf_datasets(manifest: list):
    print("\n=== [3/3] Downloading HuggingFace Semiconductor Datasets ===")
    hf_root = BASE_DIR / "04_sft_and_eval_datasets"
    for repo in HF_DATASETS:
        safe_repo = repo.replace("/", "__")
        repo_dir = hf_root / safe_repo
        repo_dir.mkdir(parents=True, exist_ok=True)

        # Fetch file list from HuggingFace API (recursive)
        api_url = f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true"
        tmp_json = repo_dir / "_tree.json"
        ok, _, err = curl_download(api_url, tmp_json, timeout=30)
        if not ok:
            print(f"[FAIL-HF] {repo}: {err}")
            manifest.append({
                "category": "04_sft_and_eval_datasets",
                "filename": safe_repo,
                "vendor": "HuggingFace",
                "module": "SFT / Eval Dataset",
                "tool_model": repo,
                "resolved_url": f"https://huggingface.co/datasets/{repo}",
                "local_path": None,
                "size_bytes": 0,
                "status": "failed",
                "error": err,
            })
            continue
        try:
            entries = json.loads(tmp_json.read_text(encoding="utf-8", errors="ignore"))
        except Exception as e:
            print(f"[FAIL-HF-JSON] {repo}: {e}")
            tmp_json.unlink(missing_ok=True)
            continue
        finally:
            tmp_json.unlink(missing_ok=True)

        # Download parquet / json / jsonl / csv / md files up to 150MB per repo
        total_bytes = 0
        downloaded_files = []
        allowed_ext = (".parquet", ".jsonl", ".json", ".csv", ".txt", ".md")
        for entry in entries:
            if entry.get("type") != "file":
                continue
            path = entry.get("path", "")
            size = entry.get("size", 0) or 0
            if not path.lower().endswith(allowed_ext):
                continue
            if size > 120 * 1024 * 1024:
                print(f"[SKIP-LARGE] {repo}/{path} ({size // (1024*1024)} MB)")
                continue
            if total_bytes + size > 200 * 1024 * 1024:
                print(f"[SKIP-CAP] {repo}/{path} (repo cap reached)")
                continue

            file_dest = repo_dir / path
            file_dest.parent.mkdir(parents=True, exist_ok=True)
            dl_url = f"https://huggingface.co/datasets/{repo}/resolve/main/{urllib.parse.quote(path)}"
            if file_dest.exists() and file_dest.stat().st_size > 100:
                print(f"[SKIP-EXISTS] {repo}/{path}")
                ok_f = True
            else:
                ok_f, _, err_f = curl_download(dl_url, file_dest, timeout=120)
                if ok_f:
                    print(f"[OK-HF] {repo}/{path} ({file_dest.stat().st_size // 1024} KB)")
                else:
                    print(f"[FAIL-HF-FILE] {repo}/{path}: {err_f}")
                    continue
            if ok_f:
                fsize = file_dest.stat().st_size
                total_bytes += fsize
                downloaded_files.append(str(file_dest))

        manifest.append({
            "category": "04_sft_and_eval_datasets",
            "filename": safe_repo,
            "vendor": "HuggingFace",
            "module": "SFT / Eval Dataset",
            "tool_model": repo,
            "resolved_url": f"https://huggingface.co/datasets/{repo}",
            "local_path": str(repo_dir),
            "files_count": len(downloaded_files),
            "size_bytes": total_bytes,
            "status": "ok" if downloaded_files else "empty",
        })


def main():
    ensure_dirs()
    manifest = []
    download_pdfs(manifest)
    download_arxiv_papers(manifest)
    download_hf_datasets(manifest)

    manifest_path = BASE_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    ok_items = [m for m in manifest if m["status"] == "ok"]
    fail_items = [m for m in manifest if m["status"] != "ok"]
    total_mb = sum(m.get("size_bytes", 0) for m in ok_items) / (1024 * 1024)
    print(f"\n=== DONE: {len(ok_items)} succeeded, {len(fail_items)} failed/empty, total {total_mb:.2f} MB ===")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
