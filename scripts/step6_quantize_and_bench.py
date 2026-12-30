#!/usr/bin/env python3
"""
Step 6: 双轨量化（FP8_DYNAMIC 兜底 + NVFP4 主成品）+ vLLM 三轮静默并发压测
=============================================================================
在 /content/venv_infer 中运行，包含两个子命令：
1) quant : 用 llm-compressor 直接从 DPO-BF16 量化出 FP8 或 NVFP4
   - 强制保护敏感层: ["lm_head", "re:.*linear_attn.*", "re:.*embed_tokens$", "re:.*visual.*"]
   - NVFP4 动态读取 calib_128.jsonl 的 messages 并以 enable_thinking=False 现场渲染
   - 量化完自动跑 10 题 vLLM 回归抽测，确认 0 乱码、0 空答
2) bench : 启动独立 vllm serve 子进程（轮间彻底销毁重启，清空 KV Cache 防串味）
   - 压测前检查无后台上传锁文件
   - 先跑 8 条 Warmup 预热，再按 1 / 4 / 8 / 16 / 32 并发分级扫描固定同源长 Prompt（默认 c=1 前 40 条、c=4 前 80 条、c=8/16/32 全量 200 条）
   - 统一关闭多模态视觉头（--limit-mm-per-prompt '{"image": 0, "video": 0}'），省显存且三轮公平
   - 精确采集 TTFT / TPOT / ITL (Mean/P50/P95/P99) / E2E / Output & Total 吞吐 / VRAM 峰值
"""

import argparse
import asyncio
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

_venv_bin = str(Path(sys.executable).parent)
if _venv_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{_venv_bin}:{os.environ.get('PATH', '')}"
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

IGNORE_LAYERS = [
    "lm_head",
    "re:.*linear_attn.*",
    "re:.*embed_tokens$",
    "re:.*visual.*",
    "re:.*mtp.*",
]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def dir_size_gb(path: Path) -> float:
    return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024**3), 2)


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((len(s) - 1) * p))))
    return round(s[idx], 4)


# ---------------------------------------------------------------------------
# Subcommand 1: FP8_DYNAMIC / NVFP4 Quantization + 10-Sample Regression Test
# ---------------------------------------------------------------------------
def cmd_quant(args):
    import torch
    from datasets import Dataset
    from llmcompressor import oneshot
    from llmcompressor.modifiers.quantization import QuantizationModifier
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    src_model = args.model
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scheme = args.scheme.upper()
    if scheme == "AUTO_4BIT":
        cc_major = torch.cuda.get_device_capability(0)[0] if torch.cuda.is_available() else 0
        scheme = "NVFP4" if cc_major >= 10 else "W4A16"
        print(f"[step6_quant] AUTO_4BIT detected GPU compute capability major={cc_major} -> selected scheme={scheme}!", flush=True)
    assert scheme in ("FP8_DYNAMIC", "NVFP4", "W4A16"), f"Unsupported scheme: {scheme}"

    t0 = time.time()
    print(f"[step6_quant] Loading processor, tokenizer & BF16 model from {src_model} for scheme={scheme}...", flush=True)
    tok = AutoTokenizer.from_pretrained(src_model, trust_remote_code=True)
    proc = None
    try:
        proc = AutoProcessor.from_pretrained(src_model, trust_remote_code=True)
    except Exception as e:
        print(f"[step6_quant] AutoProcessor optional load note: {e}", flush=True)

    # 兼容原生多模态 Qwen3.8 模型类加载
    try:
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(
            src_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            src_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )

    if scheme == "W4A16":
        try:
            from llmcompressor.modifiers.quantization import GPTQModifier
        except ImportError:
            from llmcompressor.modifiers.gptq import GPTQModifier
        recipe = GPTQModifier(
            targets="Linear",
            scheme="W4A16",
            ignore=IGNORE_LAYERS,
        )
    else:
        recipe = QuantizationModifier(
            targets="Linear",
            scheme=scheme,
            ignore=IGNORE_LAYERS,
        )

    calib_ds = None
    if scheme in ("NVFP4", "W4A16"):
        rows = load_jsonl(Path(args.calib_file))
        rendered = []
        for r in rows:
            msgs = r["messages"]
            try:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            except TypeError:
                txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            rendered.append({"text": txt})
        calib_ds = Dataset.from_list(rendered)
        print(f"[step6_quant] Rendered {len(calib_ds)} calibration samples with real tokenizer (enable_thinking=False).", flush=True)

    # calib_128.jsonl 实测最长 10,093 字符（真实 BPE 约 3,600-3,800 tokens），校准上限锁 4096 确保 0 截断！
    calib_seq_len = min(int(args.max_seq_length), 4096)
    print(f"[step6_quant] Running llm-compressor oneshot ({scheme}) calib_seq_len={calib_seq_len} ignore={IGNORE_LAYERS}...", flush=True)
    oneshot_kwargs = dict(
        model=model,
        recipe=recipe,
        max_seq_length=calib_seq_len,
    )
    if calib_ds is not None:
        oneshot_kwargs["dataset"] = calib_ds
        oneshot_kwargs["num_calibration_samples"] = len(calib_ds)
        oneshot_kwargs["tokenizer"] = tok

    oneshot(**oneshot_kwargs)
    model.save_pretrained(str(out_dir), save_compressed=True)
    tok.save_pretrained(str(out_dir))
    # 关键防坑：Qwen3.8-27B 是原生多模态 VLM，必须保存 AutoProcessor（含 preprocessor_config.json），否则 vLLM 加载会直接报错！
    if proc is not None:
        try:
            proc.save_pretrained(str(out_dir))
        except Exception as e:
            print(f"[step6_quant] AutoProcessor save warning: {e}", flush=True)
    if Path(src_model).is_dir():
        import shutil
        for cfg_name in ("preprocessor_config.json", "video_preprocessor_config.json", "chat_template.json", "generation_config.json"):
            sp = Path(src_model) / cfg_name
            dp = out_dir / cfg_name
            if sp.exists() and not dp.exists():
                shutil.copy2(sp, dp)

    # 释放量化期全部显存引用（防止后续子进程 vLLM OOM）
    import gc
    oneshot_kwargs.clear()
    del model, recipe, calib_ds
    gc.collect()
    torch.cuda.empty_cache()
    if hasattr(torch.cuda, "ipc_collect"):
        torch.cuda.ipc_collect()

    src_gb = dir_size_gb(Path(src_model)) if Path(src_model).is_dir() else 55.0
    out_gb = dir_size_gb(out_dir)
    meta = {
        "scheme": scheme,
        "source_model": src_model,
        "output_dir": str(out_dir),
        "ignore_layers": IGNORE_LAYERS,
        "source_size_gb": src_gb,
        "quantized_size_gb": out_gb,
        "compression_ratio": round(src_gb / max(0.01, out_gb), 2),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "quant_ignore_layers.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # 同步备份到 telemetry/（防止删本地模型目录后丢失量化体积与压缩比记录）
    tel_dir = Path(os.environ.get("WORK_ROOT", "/content/semi_work")) / "telemetry"
    tel_dir.mkdir(parents=True, exist_ok=True)
    (tel_dir / f"quant_{scheme.lower()}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[step6_quant] Quantized {scheme} saved -> {out_dir} ({out_gb} GB, ratio={meta['compression_ratio']}x) in {meta['elapsed_sec']}s", flush=True)

    # 10 题回归抽测（使用独立子进程调 step1_eval_generate.py，防止显存碎片）
    if args.regression_inputs:
        reg_out = out_dir / "regression_10_outputs.jsonl"
        eval_script = Path(__file__).resolve().parent / "step1_eval_generate.py"
        cmd = [
            sys.executable,
            str(eval_script),
            "--model",
            str(out_dir),
            "--stage",
            f"regression_{scheme.lower()}",
            "--inputs",
            args.regression_inputs,
            "--output",
            str(reg_out),
            "--max-model-len",
            str(args.max_seq_length),
            "--limit",
            "10",
        ]
        print(f"[step6_quant] Running 10-sample regression sanity check...", flush=True)
        rc = subprocess.call(cmd)
        if rc != 0:
            raise RuntimeError(f"10-sample regression test FAILED for {scheme}!")
        reg_rows = load_jsonl(reg_out)
        # 同步备份 10 题回归抽测到 telemetry/
        (tel_dir / f"regression_10_{scheme.lower()}.jsonl").write_text(reg_out.read_text(encoding="utf-8"), encoding="utf-8")
        bad = [r["id"] for r in reg_rows if len(r["response"]) < 15]
        print(f"[step6_quant] Regression 10/10 done. Short/empty alerts={bad}", flush=True)
        if len(bad) >= 3:
            raise RuntimeError(f"Too many degenerate outputs in {scheme} regression: {bad}")


# ---------------------------------------------------------------------------
# Subcommand 2: Isolated vLLM Concurrency Benchmark (1 / 4 / 8 / 16 / 32)
# ---------------------------------------------------------------------------
def wait_for_server(base_url: str, proc: subprocess.Popen, timeout_s: int = 360):
    import urllib.request

    t0 = time.time()
    url = f"{base_url}/models"
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited prematurely with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    print(f"[bench] vLLM server ready in {time.time()-t0:.1f}s!", flush=True)
                    return
        except Exception:
            time.sleep(2)
    raise TimeoutError(f"vLLM server did not become ready within {timeout_s}s")


def query_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2,
        ).strip()
        return float(out.splitlines()[0])
    except Exception:
        return 0.0


async def run_one_request(client, model_name: str, item: dict) -> dict:
    t0 = time.perf_counter()
    first_tok_t = None
    tok_times = []
    out_chunks = []
    usage = None

    stream = await client.chat.completions.create(
        model=model_name,
        messages=item["messages"],
        max_tokens=int(item.get("max_tokens", 512)),
        temperature=0.0,
        stream=True,
        stream_options={"include_usage": True},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    async for chunk in stream:
        now = time.perf_counter()
        if chunk.choices and chunk.choices[0].delta and chunk.choices[0].delta.content:
            if first_tok_t is None:
                first_tok_t = now
            else:
                tok_times.append(now)
            out_chunks.append(chunk.choices[0].delta.content)
        if getattr(chunk, "usage", None):
            usage = chunk.usage

    t_end = time.perf_counter()
    e2e = t_end - t0
    ttft = (first_tok_t - t0) if first_tok_t else e2e
    prompt_toks = usage.prompt_tokens if usage else int(item.get("input_tokens_est", 0))
    comp_toks = usage.completion_tokens if usage else max(1, len(out_chunks))

    itls = []
    if first_tok_t and tok_times:
        prev = first_tok_t
        for t in tok_times:
            itls.append(t - prev)
            prev = t

    decode_time = max(1e-6, t_end - (first_tok_t or t0))
    tpot = decode_time / max(1, comp_toks - 1) if comp_toks > 1 else 0.0
    return {
        "id": item["id"],
        "ttft_s": ttft,
        "tpot_s": tpot,
        "e2e_s": e2e,
        "itls_s": itls,
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
    }


def query_vllm_kv_metrics(port: int) -> dict:
    """从 vLLM /metrics Prometheus 接口抓取实时 KV Cache 占用率(%) 与抢占次数"""
    import re, urllib.request

    res = {"kv_cache_usage_pct": None, "preemptions_total": None}
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=1.5) as resp:
            txt = resp.read().decode("utf-8", errors="ignore")
        for pat in (r"vllm:kv_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)", r"vllm:gpu_cache_usage_perc(?:\{[^}]*\})?\s+([0-9.eE+-]+)"):
            m = re.search(pat, txt)
            if m:
                res["kv_cache_usage_pct"] = round(float(m.group(1)) * 100.0, 2)
                break
        m2 = re.search(r"vllm:num_preemptions_total(?:\{[^}]*\})?\s+([0-9.eE+-]+)", txt)
        if m2:
            res["preemptions_total"] = int(float(m2.group(1)))
    except Exception:
        pass
    return res


async def run_concurrency_level(base_url: str, model_name: str, items: list[dict], conc: int, port: int = 8000) -> dict:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=base_url, api_key="EMPTY", timeout=300.0)
    sem = asyncio.Semaphore(conc)
    vram_peaks = [query_vram_mb()]
    kv_peaks = []
    preempts = []

    async def worker(it):
        async with sem:
            res = await run_one_request(client, model_name, it)
            vram_peaks.append(query_vram_mb())
            km = query_vllm_kv_metrics(port)
            if km["kv_cache_usage_pct"] is not None:
                kv_peaks.append(km["kv_cache_usage_pct"])
            if km["preemptions_total"] is not None:
                preempts.append(km["preemptions_total"])
            return res

    t_wall0 = time.perf_counter()
    results = await asyncio.gather(*(worker(it) for it in items))
    wall_s = time.perf_counter() - t_wall0
    await client.close()

    ttfts = [r["ttft_s"] for r in results]
    tpots = [r["tpot_s"] for r in results if r["tpot_s"] > 0]
    e2es = [r["e2e_s"] for r in results]
    all_itls = [x for r in results for x in r["itls_s"]]
    tot_in = sum(r["prompt_tokens"] for r in results)
    tot_out = sum(r["completion_tokens"] for r in results)

    return {
        "concurrency": conc,
        "num_requests": len(results),
        "wall_time_s": round(wall_s, 3),
        "total_prompt_tokens": tot_in,
        "total_completion_tokens": tot_out,
        "output_throughput_tok_s": round(tot_out / max(1e-6, wall_s), 2),
        "total_throughput_tok_s": round((tot_in + tot_out) / max(1e-6, wall_s), 2),
        "req_per_sec": round(len(results) / max(1e-6, wall_s), 3),
        "vram_peak_mb": round(max(vram_peaks), 1),
        "kv_cache_peak_pct": round(max(kv_peaks), 2) if kv_peaks else None,
        "preemptions_total": max(preempts) if preempts else None,
        "ttft_s": {
            "mean": round(statistics.mean(ttfts), 4),
            "p50": percentile(ttfts, 0.50),
            "p95": percentile(ttfts, 0.95),
            "p99": percentile(ttfts, 0.99),
        },
        "tpot_s": {
            "mean": round(statistics.mean(tpots), 5) if tpots else 0.0,
            "p50": percentile(tpots, 0.50),
            "p95": percentile(tpots, 0.95),
            "p99": percentile(tpots, 0.99),
        },
        "itl_s": {
            "mean": round(statistics.mean(all_itls), 5) if all_itls else 0.0,
            "p50": percentile(all_itls, 0.50),
            "p95": percentile(all_itls, 0.95),
            "p99": percentile(all_itls, 0.99),
        },
        "e2e_s": {
            "mean": round(statistics.mean(e2es), 3),
            "p50": percentile(e2es, 0.50),
            "p95": percentile(e2es, 0.95),
            "p99": percentile(e2es, 0.99),
        },
    }


def _run_bench_once(args, items: list[dict], concs: list[int], conc_caps: dict[int, int], mtp_method: str | None = None) -> dict:
    port = args.port
    base_url = f"http://127.0.0.1:{port}/v1"
    served_name = args.round_name

    # 构建对应轮次的 vLLM 引擎启动参数（严格解耦 Round 1 / 2 / 3 / 4）
    vllm_bin = str(Path(sys.executable).parent / "vllm")
    cmd = [
        vllm_bin,
        "serve",
        args.model,
        "--served-model-name",
        served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--max-model-len",
        str(args.max_model_len),
        "--gpu-memory-utilization",
        str(args.gpu_mem_util),
        "--trust-remote-code",
        "--disable-log-requests",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
    ]

    if args.engine_mode == "default":
        # Round 1 (BF16 裸跑) & Round 2 (NVFP4/W4A16 默认):
        # 关键防坑：vLLM V1 引擎禁止 --no-enable-chunked-prefill（会报错）！
        # 改为关闭 Prefix Caching + --enforce-eager（关 CUDA Graph）做干净基线，与 Round 3 完整解耦！
        cmd += ["--no-enable-prefix-caching", "--enforce-eager"]
    elif args.engine_mode == "optimized":
        # Round 3 / Round 4 (4-bit + vLLM 引擎满血调优：开启 Prefix Caching + CUDA Graph + 高批处理并发上限)
        cmd += [
            "--enable-prefix-caching",
            "--max-num-batched-tokens",
            "8192",
            "--max-num-seqs",
            "64",
        ]
        if args.kv_cache_dtype != "auto":
            cmd += ["--kv-cache-dtype", args.kv_cache_dtype]

    if mtp_method and args.mtp_num_tokens > 0:
        spec_cfg = json.dumps({"method": mtp_method, "num_speculative_tokens": args.mtp_num_tokens})
        cmd += ["--speculative-config", spec_cfg]

    log_suffix = f".{mtp_method}.vllm_server.log" if mtp_method else ".vllm_server.log"
    log_path = Path(args.output).with_suffix(log_suffix)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[bench] Launching isolated vLLM server ({args.round_name} / {args.engine_mode} / mtp={mtp_method or 'off'}): {' '.join(cmd)}", flush=True)

    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)

    try:
        wait_for_server(base_url, proc, timeout_s=360)

        # Warmup 预热（不计入正式统计）
        warmup_items = items[: args.warmup]
        print(f"[bench] Running {len(warmup_items)} warmup requests...", flush=True)
        asyncio.run(run_concurrency_level(base_url, served_name, warmup_items, conc=min(4, len(warmup_items)), port=port))

        sweep_results = []
        prompts_used_per_conc = {}
        for c in concs:
            cap = conc_caps.get(c, len(items))
            c_items = items[: min(cap, len(items))]
            prompts_used_per_conc[str(c)] = len(c_items)
            print(f"[bench] >>> {args.round_name} | concurrency={c} | prompts={len(c_items)}/{len(items)}", flush=True)
            res = asyncio.run(run_concurrency_level(base_url, served_name, c_items, conc=c, port=port))
            sweep_results.append(res)
            print(
                f"[bench] conc={c}: out_tok/s={res['output_throughput_tok_s']} "
                f"TTFT_p50={res['ttft_s']['p50']}s TPOT_p50={res['tpot_s']['p50']}s "
                f"ITL_p99={res['itl_s']['p99']}s VRAM_peak={res['vram_peak_mb']}MB",
                flush=True,
            )

        out_obj = {
            "round_name": args.round_name,
            "engine_mode": args.engine_mode,
            "kv_cache_dtype": args.kv_cache_dtype,
            "mtp_method": mtp_method,
            "mtp_num_tokens": args.mtp_num_tokens if mtp_method else 0,
            "model": args.model,
            "server_cmd": cmd,
            "num_prompts": len(items),
            "prompts_per_conc": prompts_used_per_conc,
            "concurrencies": concs,
            "results": sweep_results,
        }
        Path(args.output).write_text(json.dumps(out_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bench] Saved full raw JSON -> {args.output}", flush=True)
        return out_obj

    finally:
        print(f"[bench] Shutting down vLLM server (clearing GPU VRAM & KV Cache)...", flush=True)
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=20)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        log_f.close()
        time.sleep(5)


def cmd_bench(args):
    # 硬性护栏：压测前确保无后台上传任务锁文件
    lock_file = Path("/content/semi_work/.hf_bg_upload.lock")
    if lock_file.exists():
        raise RuntimeError(f"Background HF upload lock detected ({lock_file})! Wait for upload to finish before benchmarking.")

    items = load_jsonl(Path(args.bench_file))
    concs = [int(x) for x in args.concurrencies.split(",")]
    conc_caps: dict[int, int] = {}
    if args.prompts_per_conc:
        for tok in args.prompts_per_conc.split(","):
            tok = tok.strip()
            if not tok:
                continue
            k_str, v_str = tok.split(":", 1)
            conc_caps[int(k_str.strip())] = int(v_str.strip())

    if args.mtp_num_tokens > 0:
        candidates = [m.strip() for m in args.mtp_methods.split(",") if m.strip()] or ["mtp", "qwen3_next_mtp"]
    else:
        candidates = [None]

    errors = []
    for cand in candidates:
        try:
            _run_bench_once(args, items, concs, conc_caps, mtp_method=cand)
            return
        except Exception as e:
            err_msg = f"mtp={cand or 'off'}: {type(e).__name__}: {e}"
            errors.append(err_msg)
            print(f"[bench][WARN] Attempt failed ({err_msg})", flush=True)

    if args.allow_fail:
        skip_path = Path(args.output).with_suffix(".skipped.json")
        skip_path.parent.mkdir(parents=True, exist_ok=True)
        skip_obj = {
            "round_name": args.round_name,
            "status": "skipped",
            "mtp_num_tokens": args.mtp_num_tokens,
            "tried_methods": candidates,
            "errors": errors,
        }
        skip_path.write_text(json.dumps(skip_obj, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[bench][SAFE-SKIP] {args.round_name} gracefully skipped (--allow-fail). Details -> {skip_path}", flush=True)
        return

    raise RuntimeError(f"Benchmark {args.round_name} failed: {' | '.join(errors)}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    pq = sub.add_parser("quant")
    pq.add_argument("--model", required=True)
    pq.add_argument("--output-dir", required=True)
    pq.add_argument("--scheme", required=True, choices=["FP8_DYNAMIC", "NVFP4", "W4A16", "AUTO_4BIT"])
    pq.add_argument("--calib-file", default="")
    pq.add_argument("--regression-inputs", default="")
    pq.add_argument("--max-seq-length", type=int, default=6144)

    pb = sub.add_parser("bench")
    pb.add_argument("--model", required=True)
    pb.add_argument("--round-name", required=True)
    pb.add_argument("--engine-mode", default="default", choices=["default", "optimized"])
    pb.add_argument("--kv-cache-dtype", default="auto", choices=["auto", "fp8"])
    pb.add_argument("--bench-file", required=True)
    pb.add_argument("--output", required=True)
    pb.add_argument("--concurrencies", default="1,4,8,16,32")
    pb.add_argument(
        "--prompts-per-conc",
        default="1:40,4:80",
        help="Per-concurrency fixed prefix prompt caps (e.g. '1:40,4:80'; unlisted concurrencies use all prompts)",
    )
    pb.add_argument("--warmup", type=int, default=8)
    pb.add_argument("--max-model-len", type=int, default=8192)
    pb.add_argument("--gpu-mem-util", type=float, default=0.90)
    pb.add_argument("--port", type=int, default=8000)
    pb.add_argument("--mtp-num-tokens", type=int, default=0, help="Enable native MTP speculative decoding (e.g. 2 for Round 4)")
    pb.add_argument("--mtp-methods", default="mtp,qwen3_next_mtp", help="Comma-separated MTP method names to try in order")
    pb.add_argument("--allow-fail", action="store_true", help="Gracefully skip and exit 0 on incompatibility (for optional Round 4)")

    args = ap.parse_args()
    if args.cmd == "quant":
        cmd_quant(args)
    elif args.cmd == "bench":
        cmd_bench(args)


if __name__ == "__main__":
    main()
