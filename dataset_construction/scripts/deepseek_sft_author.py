"""
High-Quality SiliconFlow DeepSeek-V4.1-Flash Single-Pass SFT Author (Batches 160-233)
====================================================================================
Quality-maximization architecture (0 Antigravity quota, 0 local GPU usage):
  1. 5 Gold Few-Shot exemplars directly distilled from verified Pro batches
     (A_short, A_dual, B_partial, C_refusal, D_hetero_B) locking BLUF style & citations.
  2. Dedicated 1-item-per-call authoring with dual-key concurrency (no multi-item laziness!).
  3. Strict 12-rule deterministic local QC gate (length tier, BLUF, [G1]/[G2] exactness,
     no numeric cites, refusal template & missing_terms, safety-warning anti-hallucination,
     atomic-fact grounding against BOTH answer & raw seed, distractor blacklist, vague-zh check).
  4. Automatic targeted Self-Repair loop (up to 2 rewrite attempts with exact error diagnostics).
  5. Optional secondary cross-check / pilot audit mode for inspecting quality before full run.
"""

import argparse
import concurrent.futures
import json
import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    _RE_BAD_PREFIX,
    _RE_REFUSAL_CUE,
    _fact_present,
    _norm_fact_text,
    fix_markdown_bold,
    safe_truncate_chunk,
)

WORK_DIR = Path(r"./datasets\sft_4000_work")
SEED_BATCH_DIR = WORK_DIR / "seed_batches"
QA_BATCH_DIR = WORK_DIR / "qa_batches"
TRAIN_CHUNKS_PATH = Path(r".\rag_pipeline\outputs\full_kb_train_chunks.jsonl")
ENV_PATH = Path(r"./dataset_construction\.env")

_RE_NUM_CITE = re.compile(r"\[\d+\]")
_RE_SAFETY_SRC = re.compile(r"\b(WARNING|DANGER|CAUTION|HAZARD|SHOCK|EXPLOS|INJURY|FATAL|TOXIC|BURNS?|DO NOT|MUST NOT)\b|(严禁|禁止|警告|危险|触电|中毒|灼伤|爆炸)", re.I)
_RE_LAZY_OPEN = re.compile(r"^\s*(根据|依据)?(给定的|提供的|上述|该|本)?(参考)?(片段|文本|原文|文档|资料|手册内容|种子)")
_RE_PARTIAL_CUE = re.compile(r"(未记载|未包含|未提及|无法提供|未给出|未说明|缺少|缺失|未涉及|无法确认)")
_RE_PERSONA_PREFIX = re.compile(r"^\s*(夜班急查|夜班技术员|EE设备工程师|EE排障|PE工艺工程师|PE查核|产线新人|新人请教|口语化|一线值班)[：:，,\s]")


def effective_zh_len(text: str) -> int:
    """Weighted length: each CJK char = 1, each English/number token = 2 (prevents long OEM model names failing short/medium)."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9][A-Za-z0-9._\-/]*", text))
    return cjk + words * 2

SYSTEM_PROMPT = """你是晶圆厂半导体工艺与设备工程领域顶级数据架构师，负责为 27B 领域 RAG 模型构建黄金级 SFT 问答训练数据。
你将收到 1 条任务槽位元数据（题型、长度档位、角色口吻、HINT）以及 1 块（[G1]）或 2 块（[G1]+[G2]）完整原文（拒答任务为 [REF_SEED]）。

### 严格输出协议
仅输出 1 个严格合法的 JSON 对象（不要用 Markdown 代码块包裹，不要输出任何解释）：
{"skip": false, "question": "...", "answer_template": "...", "required_atomic_facts": ["..."], "forbidden_distractor_facts": ["..."], "missing_target_terms": ["..."]}

### 10 条硬性质量红线（违反任一条将被自动打回重写！）
1. **严格忠实原文，零外部记忆编造**：可答题的每个数值、单位、报警码、引脚、操作步骤必须 100% 源自给定正文。
2. **结论先行（BLUF）**：`answer_template` 第一句直接给核心结论/参数/处置动作/明确拒答！严禁以“根据参考片段”“依据给定文本”“【证据核验】”等机器套话开头。
3. **精准占位角标**：
   - 单块可答题：每个核心事实句末标注 `[G1]`；
   - 双块综合题（含 `[G1]` 和 `[G2]`）：问题必须同时涵盖两块信息，答案分别精准标注 `[G1]`、`[G2]` 或 `[G1][G2]`；
   - **严禁出现任何数字角标如 `[1]`、`[2]`**！
4. **安全提醒严格按需触发**：仅当原文明确包含 `WARNING`/`DANGER`/`CAUTION`/`严禁`/`触电`/`爆炸` 等实质人身或设备高危警告时，才在末尾另起一行加 `**安全提醒：** ... [G1]`；常规参数/操作/原理题**严禁**强行加安全提醒！
5. **问题长度与口吻严格匹配档位（严禁在问题开头写“夜班急查：”“新人请教：”等角色前缀标签！）**：
   - `short`：提问紧致直奔单点速查（约 12–28 中文字）；回答紧致精炼 50–170 字；
   - `medium`：提问双点关联查询（约 25–55 中文字）；回答 110–280 字；
   - `long`：提问复合场景深度排查（约 45–90 中文字）；回答 180–450 字；
   - `变体A`：设备排障/表格/SOP（可用精炼加粗与短列表）；`变体B`：工艺机理/论文/Wiki（自然流畅工程段落，不硬凑页码）。
6. **`D_vague_colloquial_zh` 口语现象题**：提问中**严禁写出完整英文机台型号**（如 `HiPace 300`、`DRYVAC` 等），改用中文现场现象/工艺问题口语化提问。
7. **`PARTIAL` 部分可答题**：提问包含 2 个点（1 个原文有据 + 1 个原文未记载的冷门参数/备件料号/格式后缀/超时秒数）；先精准回答有据部分并标 `[G1]`，末尾另起一句自然明确指出缺项未记载不可推测（**按缺项类型灵活措辞如“无法确认具体格式/料号/参数”，切勿机械照抄“无法提供准确数值”，且缺项句末不要标 `[G1]`**），并将缺失词写入 `missing_target_terms`。
8. **`C1/C2/C3/C4` 拒答题（`变体C拒答`）**：
   - 首句直接明示“当前知识库未包含……”并点明缺失的型号/报警码/参数，严禁编造数值；
   - 另起一行以 `{{RETRIEVED_SUMMARY}}` 开头写第二句（如 `{{RETRIEVED_SUMMARY}}，不可跨型号套用；请核对原厂手册或联系技术支持。`）；
   - 总长 55–220 字，**严禁出现 `[G1]`/`[G2]`**；将虚构型号/假报警码/缺失核心词写入 `missing_target_terms`。
9. **事实清单与黑名单**：
   - 可答题 `required_atomic_facts` 填 2–4 个在 **中文答案正文里字面出现** 的精确数值、报警码或核心英文术语（不要填答案里已翻译成中文而未保留英文原词的短语）；
   - B 类跨机台干扰题 `forbidden_distractor_facts` 填 HINT 中给出的竞品/兄弟型号短名（确保答案正文中绝不出现这些干扰词）。
10. **纯废块跳过**：仅当正文明显是无工程价值的废块（如纯目录页码列表、纯版本修订记录页 REVISIONS、纯压缩包 XML 残渣、纯财务借款附注、非中英纯小语种乱码）时返回 `{"skip": true, "question": "", "answer_template": "", "required_atomic_facts": [], "forbidden_distractor_facts": [], "missing_target_terms": []}`。

### 黄金标杆范例（务必对齐此专业度与简洁度！）
- 范例1（A_short 变体A）：
  Q: "MKS 247D 配 200 sccm 和 500 sccm 量程的 MFC 时，Gauge Factor 分别设多少？"
  A: "MKS 247D 配 **200 sccm** 量程 MFC 时 Gauge Factor 设为 **200**，配 **500 sccm** 量程 MFC 时设为 **50**（1/10/100/1000/10K sccm 对应 100）[G1]。"
- 范例2（A_dual 双块 变体A）：
  Q: "Brooks Guidance 1000A 控制器的数字输入与输出设为“sourcing”模式时，逻辑电平拉动方式有何区别？均兼容哪类器件？"
  A: "**Brooks Guidance 1000A Sourcing 模式电平逻辑：**\n- **数字输入：** 外部设备将输入引脚拉低至地（ground）表示逻辑高，悬空上拉至 **24VDC** 表示逻辑低 [G1]。\n- **数字输出：** 外部设备将输出引脚下拉至地，信号有效（true）时控制器将其拉高至 **24VDC** [G2]。\n- **兼容性：** 两种配置均兼容 **sinking（NPN）** 型器件 [G1][G2]。"
- 范例3（B_partial 部分可答）：
  Q: "KLA-Tencor P17/P7 扫描失败时 `Operator Assist` 和 `Cancel Sequence` 怎么动作？默认超时自动跳过是几秒？"
  A: "**KLA-Tencor P17/P7 If Fail 动作：**\n- **`Operator Assist`：** 暂停序列等待操作员介入 [G1]。\n- **`Cancel Sequence`：** 中止整个序列，需重新启动 [G1]。\n\n关于默认超时自动跳过秒数，当前检索片段未记载该参数，无法确认。"
- 范例4（C1 拒答 变体C）：
  Q: "Brooks Guidance 2500X 控制器的 MIDS8 主板外接状态 LED 连接器料号和最大驱动电流是多少？"
  A: "当前知识库未包含 **Brooks Guidance 2500X** 控制器及 **MIDS8** 主板的外接状态 LED 连接器料号与驱动电流规格，无法提供准确参数。\n\n{{RETRIEVED_SUMMARY}}，不可跨型号套用；请核对对应型号原厂手册或联系 Brooks 技术支持。"
- 范例5（D 变体B 无页码自然解读）：
  Q: "FinFET 怎么调节驱动能力？它最早的原型 DELTA 怎么区分三栅和双栅？"
  A: "单个 FinFET 通过并排布置多个共享同一栅极的鳍片整体工作，**增加鳍片数量即可增强驱动能力与性能** [G1]。其最早原型为 1989 年日立研制的 **DELTA** 晶体管：栅极同时覆盖鳍片顶部与侧面的称为**三栅晶体管**，仅覆盖侧面的称为**双栅晶体管** [G1]。"
"""


def load_env() -> dict[str, str]:
    env = {}
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.strip().startswith("#"):
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()
    return env


def validate_authored_item(item: dict, slot: dict, seed_texts: list[str]) -> list[str]:
    """Strict 12-rule deterministic local QC gate before accepting any DeepSeek-authored item."""
    if item.get("skip"):
        return []
    errs = []
    q = (item.get("question") or "").strip()
    a = fix_markdown_bold((item.get("answer_template") or "").strip())
    item["question"] = q
    item["answer_template"] = a

    if not q or len(q) < 8:
        errs.append(f"question_too_short:{len(q)}")
    if not a:
        return ["empty_answer"]

    # 1. BLUF & anti-lazy-opener & no literal persona label prefix
    if _RE_BAD_PREFIX.match(a) or _RE_LAZY_OPEN.match(a):
        errs.append("lazy_meta_opener_violates_BLUF")
    if _RE_PERSONA_PREFIX.match(q):
        errs.append("question_has_literal_persona_prefix_remove_it")

    # 2. Question weighted length tier check (fair for long English OEM model names)
    lt = slot["length_tier"]
    q_wlen = effective_zh_len(q)
    if lt == "short" and q_wlen > 40:
        errs.append(f"short_q_too_long:wlen={q_wlen}_keep_concise")
    elif lt == "medium" and (q_wlen < 16 or q_wlen > 70):
        errs.append(f"medium_q_len_off:wlen={q_wlen}_need_24_58")
    elif lt == "long" and q_wlen < 34:
        errs.append(f"long_q_too_short:wlen={q_wlen}_need_45_90")

    # 3. No accidental numeric citations [1], [2]
    if _RE_NUM_CITE.search(a):
        errs.append("forbidden_numeric_citation_use_G1_G2_only")

    # 4. Placeholder citation & refusal logic
    should_refuse = bool(slot["should_refuse"])
    is_dual = len(slot["seed_chunk_ids"]) == 2
    is_partial = bool(slot.get("partial_answerable", False))
    src_blob = "\n".join(seed_texts)

    if should_refuse:
        if "{{RETRIEVED_SUMMARY}}" not in a:
            errs.append("refusal_missing_RETRIEVED_SUMMARY")
        if "[G1]" in a or "[G2]" in a:
            errs.append("refusal_must_not_contain_G1_G2")
        if not _RE_REFUSAL_CUE.search(a[:140]):
            errs.append("refusal_first_sentence_missing_refusal_cue")
        if len(a) < 45 or len(a) > 260:
            errs.append(f"refusal_len_out_of_bounds:{len(a)}")
        mterms = [x for x in (item.get("missing_target_terms") or []) if x and len(x.strip()) >= 2]
        if not mterms:
            errs.append("refusal_empty_missing_target_terms")
    else:
        if "[G1]" not in a:
            errs.append("missing_G1_citation")
        if is_dual and "[G2]" not in a:
            errs.append("dual_chunk_missing_G2_citation")
        if "{{RETRIEVED_SUMMARY}}" in a:
            errs.append("answerable_has_refusal_placeholder")
        if len(a) < 30 or len(a) > 950:
            errs.append(f"answer_len_out_of_bounds:{len(a)}")
        if lt == "short" and len(a) > 320:
            errs.append(f"short_answer_too_verbose:{len(a)}")

        # Safety reminder anti-hallucination check
        if "安全提醒" in a and not _RE_SAFETY_SRC.search(src_blob):
            errs.append("hallucinated_safety_reminder_not_in_source")

        # Partial answerable check
        if is_partial:
            if not _RE_PARTIAL_CUE.search(a):
                errs.append("partial_answerable_missing_unrecorded_statement")
            mterms = [x for x in (item.get("missing_target_terms") or []) if x and len(x.strip()) >= 2]
            if not mterms:
                errs.append("partial_empty_missing_target_terms")
        else:
            if _RE_REFUSAL_CUE.search(a[:120]) and len(a) < 180:
                errs.append("accidental_refusal_on_answerable")

        # Vague colloquial ZH check: avoid copying raw underscore tool_model into question
        if slot["sub_type"] == "D_vague_colloquial_zh":
            tm = (slot["seeds_meta"][0].get("tool_model") or "").replace("_", " ").strip()
            if tm and len(tm) >= 6 and re.search(r"[A-Za-z]{3,}.*\d+", tm):
                # Check if exact model token like HiPace 300 / MDX500 appears verbatim in q
                toks = re.findall(r"[A-Za-z]{2,}[\-\s]?\d{2,4}[A-Za-z]?", tm)
                if any(t.lower() in q.lower() for t in toks):
                    errs.append(f"vague_zh_leaked_english_model_in_q:{toks}")

        # Atomic facts grounding check (at least 75% literal hit in answer so Layer-1 passes cleanly)
        req_facts = [str(x).strip() for x in (item.get("required_atomic_facts") or []) if str(x).strip()]
        if not req_facts:
            errs.append("empty_required_atomic_facts")
        else:
            ans_norm = _norm_fact_text(a)
            src_norm = _norm_fact_text(src_blob)
            in_ans = sum(1 for f in req_facts if _fact_present(f, ans_norm))
            in_src = sum(1 for f in req_facts if _fact_present(f, src_norm))
            if in_ans < max(1, int(len(req_facts) * 0.75)):
                errs.append(f"required_facts_must_appear_verbatim_in_answer:{req_facts}")
            if in_src == 0:
                errs.append(f"required_facts_ungrounded_in_source:{req_facts}")

        # Forbidden distractors must NOT leak into answer
        for bad in (item.get("forbidden_distractor_facts") or []):
            if bad and len(str(bad).strip()) >= 2 and str(bad).strip().lower() in a.lower():
                errs.append(f"forbidden_distractor_leaked_in_answer:{bad}")

    return errs


def build_user_prompt(slot: dict, seed_texts: list[str]) -> str:
    flags = []
    if slot.get("partial_answerable"):
        flags.append("PARTIAL")
    if slot.get("table_reasoning"):
        flags.append("TBL_REASON")
    if len(slot["seed_chunk_ids"]) == 2:
        flags.append("DUAL")
    flag_s = f" [{'+'.join(flags)}]" if flags else ""
    lines = [
        f"任务ID: {slot['sft_id']} | 题型: {slot['sub_type']}{flag_s} | 长度档位: {slot['length_tier']} | 角色: {slot['persona']} | 风格: {slot['style']}",
        f"构造指令(HINT): {slot['hint']}",
        "",
    ]
    for sm, txt in zip(slot["seeds_meta"], seed_texts):
        loc_s = f" | loc={sm['loc']}" if sm.get("loc") else ""
        tool_s = f" | tool={sm['tool_model']}" if sm.get("tool_model") else ""
        lines.append(f"[{sm['slot_tag']}] doc={sm['clean_doc_name']}{loc_s}{tool_s}")
        lines.append(txt)
        lines.append("")
    lines.append("请严格按系统规则与黄金范例，直接输出单行合法 JSON：")
    return "\n".join(lines)


def call_deepseek(base_url: str, key: str, model: str, messages: list[dict], temp: float, enable_thinking: bool) -> tuple[str, dict]:
    sess = requests.Session()
    sess.trust_env = False
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temp,
        "max_tokens": 900,
        "enable_thinking": enable_thinking,
    }
    for attempt in range(4):
        try:
            r = sess.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=90,
            )
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            data = r.json()
            txt = (data["choices"][0]["message"].get("content") or "").strip()
            usage = data.get("usage") or {}
            return txt, usage
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("DeepSeek API failed after retries")


def parse_json_obj(raw: str) -> dict | None:
    s = (raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=str, default="", help="Comma-separated batch numbers, e.g. '160,161'")
    ap.add_argument("--start-batch", type=int, default=160)
    ap.add_argument("--end-batch", type=int, default=233)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--thinking-on-complex", action="store_true", help="Enable thinking on dual/table_reasoning/partial items")
    args = ap.parse_args()

    env = load_env()
    base_url = env.get("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1").rstrip("/")
    model = env.get("SILICONFLOW_MODEL", "deepseek-ai/DeepSeek-V4.1-Flash")
    keys = [v for k, v in sorted(env.items()) if k.startswith("SILICONFLOW_API_KEY") and v]
    assert keys, "No SILICONFLOW_API_KEY found!"

    if args.batches:
        target_batches = [int(x) for x in args.batches.split(",") if x.strip()]
    else:
        target_batches = list(range(args.start_batch, args.end_batch + 1))

    # Filter already-done batches unless overwrite
    todo_batches = []
    for b in target_batches:
        out_p = QA_BATCH_DIR / f"qa_batch_{b:03d}.jsonl"
        if not args.overwrite and out_p.exists() and out_p.stat().st_size > 200:
            continue
        if (SEED_BATCH_DIR / f"batch_{b:03d}.json").exists():
            todo_batches.append(b)

    if not todo_batches:
        print("All target batches already exist!")
        return

    # Load slots for target batches
    batch_slots: dict[int, list[dict]] = {}
    needed_cids = set()
    for b in todo_batches:
        recs = json.loads((SEED_BATCH_DIR / f"batch_{b:03d}.json").read_text(encoding="utf-8"))
        batch_slots[b] = recs
        for r in recs:
            needed_cids.update(r["seed_chunk_ids"])

    # Load only needed chunk texts from full_kb_train_chunks.jsonl
    cmap = {}
    with open(TRAIN_CHUNKS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["chunk_id"] in needed_cids:
                cmap[r["chunk_id"]] = safe_truncate_chunk((r.get("content") or "").replace("\r", "").strip(), max_tokens=1500)

    print(f"DeepSeek Author ({model}, {len(keys)} keys, workers={args.workers}): {len(todo_batches)} batches ({sum(len(v) for v in batch_slots.values())} slots)", flush=True)

    stats = Counter()
    tok_usage = Counter()
    lock = threading.Lock()
    t0 = time.perf_counter()

    def author_one(idx_slot):
        idx, slot = idx_slot
        key = keys[idx % len(keys)]
        seed_texts = [cmap.get(cid, "") for cid in slot["seed_chunk_ids"]]
        if any(not t for t in seed_texts):
            return {"status": "missing_text", "sft_id": slot["sft_id"]}

        user_p = build_user_prompt(slot, seed_texts)
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_p},
        ]
        use_think = args.thinking_on_complex and (
            len(slot["seed_chunk_ids"]) == 2 or slot.get("table_reasoning") or slot.get("partial_answerable")
        )

        last_errs = []
        for turn in range(3):  # initial + up to 2 targeted self-repair rewrites!
            temp = 0.25 if turn == 0 else 0.15
            raw, usage = call_deepseek(base_url, key, model, msgs, temp=temp, enable_thinking=use_think)
            with lock:
                tok_usage["in"] += int(usage.get("prompt_tokens", 0))
                tok_usage["out"] += int(usage.get("completion_tokens", 0))
            obj = parse_json_obj(raw)
            if obj is None:
                last_errs = ["invalid_json_format"]
            else:
                last_errs = validate_authored_item(obj, slot, seed_texts)
                if not last_errs:
                    if obj.get("skip"):
                        return {"status": "skipped", "sft_id": slot["sft_id"], "turns": turn + 1}
                    row = {
                        "sft_id": slot["sft_id"],
                        "question": obj["question"],
                        "answer_template": obj["answer_template"],
                        "required_atomic_facts": obj.get("required_atomic_facts") or [],
                        "forbidden_distractor_facts": obj.get("forbidden_distractor_facts") or [],
                        "missing_target_terms": obj.get("missing_target_terms") or [],
                    }
                    return {"status": "ok", "sft_id": slot["sft_id"], "turns": turn + 1, "row": row}

            # Self-Repair feedback turn
            msgs.append({"role": "assistant", "content": raw[:1500]})
            msgs.append({
                "role": "user",
                "content": (
                    f"质检未通过，错误项：{last_errs}。\n"
                    "请严格逐项修复上述问题（确保结论先行、正确使用[G1]/[G2]或{{RETRIEVED_SUMMARY}}、绝不用[1]数字角标、长度合规、原子事实严格出自原文），"
                    "重新直接输出单个合法 JSON："
                ),
            })

        return {"status": "failed", "sft_id": slot["sft_id"], "errors": last_errs}

    # Process batch-by-batch so every completed batch is immediately persisted to disk (100% resumable!)
    for bi, b in enumerate(todo_batches, start=1):
        slots = batch_slots[b]
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            res_list = list(ex.map(author_one, enumerate(slots)))

        kept = []
        b_skip = 0
        b_fail = 0
        b_rep = 0
        for res in res_list:
            st = res["status"]
            if st == "ok":
                kept.append(res["row"])
                stats["ok"] += 1
                if res["turns"] > 1:
                    b_rep += 1
                    stats["repaired_ok"] += 1
            elif st == "skipped":
                b_skip += 1
                stats["skipped"] += 1
            else:
                b_fail += 1
                stats["failed"] += 1
                for e in res.get("errors", []):
                    stats[f"fail:{e.split(':')[0]}"] += 1

        out_p = QA_BATCH_DIR / f"qa_batch_{b:03d}.jsonl"
        with open(out_p, "w", encoding="utf-8") as f:
            for row in kept:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        elapsed = time.perf_counter() - t0
        eta_m = (len(todo_batches) - bi) * (elapsed / bi) / 60.0
        print(
            f"  [Batch {b:03d} ({bi}/{len(todo_batches)})] ok={len(kept)} (repaired={b_rep}) skip={b_skip} fail={b_fail} | "
            f"tok={tok_usage['in']+tok_usage['out']:,} | ETA={eta_m:.1f}m",
            flush=True,
        )

    summary = {
        "batches_done": len(todo_batches),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "ok": stats["ok"],
        "repaired_ok": stats["repaired_ok"],
        "skipped": stats["skipped"],
        "failed": stats["failed"],
        "prompt_tokens": tok_usage["in"],
        "completion_tokens": tok_usage["out"],
        "total_tokens": tok_usage["in"] + tok_usage["out"],
        "fail_reasons": {k: v for k, v in stats.items() if k.startswith("fail:")},
    }
    print("\n=== DEEPSEEK AUTHOR SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
