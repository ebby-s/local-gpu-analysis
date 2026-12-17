#!/usr/bin/env python3
"""Turn raw llamaperf reports into observation rows for the efficiency model.

Only `run_kind == "plain"` reports are used: one request at a time, no
speculative decoding, nothing offloaded.  Reports from multi-GPU "plain" runs
are kept only when their throughput is consistent with serial single-user work
(efficiency <= 1.25 versus the single-user ideal); rows that exceed that are
almost certainly tensor-parallel and are skipped because this study is pure PP.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph

RAW = ph.INF / "data" / "raw" / "llamaperf"
OUT = ph.INF / "data" / "curated" / "llamaperf_plain.csv"

SLUG_TO_SKU = {
    "tesla-p40-24gb": "p40_24gb", "tesla-p100-16gb": "p100_16gb_pcie",
    "v100-16gb": "v100_16gb_sxm2", "v100-32gb": "v100_32gb_sxm2",
    "amd-mi50-16gb": "mi50_16gb", "amd-mi50-32gb": "mi50_32gb",
    "rtx-a4000-16gb": "rtx_a4000_16gb", "rtx-3090": "rtx_3090_24gb",
    "rtx-3090-ti": "rtx_3090_ti_24gb", "rtx-4090": "rtx_4090_24gb",
    "rtx-5090": "rtx_5090_32gb", "rtx-5060-ti-16gb": "rtx_5060_ti_16gb",
    "rtx-5080": "rtx_5080_16gb", "rtx-4080": "rtx_4080_16gb",
    "rtx-4080-super": "rtx_4080_super_16gb", "rtx-4070-ti-super": "rtx_4070_ti_super_16gb",
    "rtx-4060-ti-16gb": "rtx_4060_ti_16gb", "rtx-a5000": "rtx_a5000_24gb",
    "rtx-a6000-48gb": "rtx_a6000_48gb", "quadro-rtx-6000": "quadro_rtx_6000_24gb",
    "a40-48gb": "a40_48gb", "l40s": "l40s_48gb", "t4-16gb": "t4_16gb",
    "rx-6800-16gb": "rx_6800_16gb", "rx-6800-xt-16gb": "rx_6800_xt_16gb",
    "rx-6900-xt-16gb": "rx_6900_xt_16gb", "rx-7800-xt-16gb": "rx_7800_xt_16gb",
    "rx-7900-xt": "rx_7900_xt_20gb", "rx-7900-xtx": "rx_7900_xtx_24gb",
    "rx-9070": "rx_9070_16gb", "rx-9070-xt-16gb": "rx_9070_xt_16gb",
    "rx-9060-xt-16gb": "rx_9060_xt_16gb",
    "rtx-3060-12gb": "rtx_3060_12gb", "rtx-3080-20gb": "rtx_3080_20gb",
    "rtx-3080-ti": "rtx_3080_ti_12gb", "rtx-2080-ti-22gb": "rtx_2080_ti_22gb",
}


def norm_model(fam, text, params, active):
    t = (text or "").lower()
    fam = (fam or "").lower()
    if fam == "qwen3-8":
        if "flash-next" in t or (params and params >= 100 and active and active <= 10):
            return "qwen3.8-flash-next"
        if (params and 20 <= params <= 30) or "27b" in t:
            return "qwen3.8-27b"
        return None
    if fam == "qwen4":
        if (params and 30 <= params <= 40) or (active and active <= 4):
            return "qwen3.6-35b-a3b"
        return None
    if fam == "qwen3-6":
        if (active and active <= 4 and params and 30 <= params <= 40) or ("35b" in t and "a3b" in t):
            return "qwen3.6-35b-a3b"
        if params and 20 <= params <= 30:
            return "qwen3.6-27b"
        return None
    if fam == "qwen3-5":
        if params and params >= 100:
            return "qwen3.5-122b-a10b"
        if params and params < 2:
            return "qwen3.5-0.8b"
        if params and 8 <= params <= 10:
            return "qwen3.5-9b"
        if params and 24 <= params <= 28:
            return "qwen3.5-27b"
        return None
    if fam == "gemma-4":
        if active and 3 <= active <= 5 and params and 24 <= params <= 28:
            return "gemma-4-26b-a4b"
        if params and 30 <= params <= 32:
            return "gemma-4-31b"
        if params and 11 <= params <= 13:
            return "gemma-4-12b"
        return None
    if fam == "deepseek-v4-1-flash":
        return "deepseek-v4.1-flash"
    if fam == "deepseek-v4-flash":
        return "deepseek-v4-flash"
    if fam == "glm-5-3":
        return "glm-5.3-flash"
    if fam in ("kimi-k2-5", "kimi-k2-6") and params and params >= 900:
        return "kimi-k2.5-1000b"
    if fam == "inkling-2-mini":
        return "inkling-2-mini-26b"
    if fam == "ornith1-5" and params and params >= 30:
        return "ornith-1.5-35b-a3b"
    if fam in ("qwen3", "qwen3-coder"):
        if active and params and 28 <= params <= 32:
            return "qwen3-30b-a3b"
        if params and 31 <= params <= 34:
            return "qwen3-32b"
        if params and 7 <= params <= 9:
            return "qwen3-8b"
        return None
    if fam in ("qwen2-5-coder", "qwen2-5"):
        if params and 13 <= params <= 15:
            return "qwen2.5-coder-14b"
        return None
    if fam == "gpt-oss":
        if params and params <= 25:
            return "gpt-oss-20b"
        if params and params >= 100:
            return "gpt-oss-120b"
        return None
    if fam in ("llama-3", "llama-3-2") and params and 7 <= params <= 9:
        return "llama3.1-8b"
    if fam in ("bonsai-2", "bonsai", "bonsai-2-5") and params and 20 <= params <= 30:
        return "bonsai-2-27b"
    return None


def norm_quant(q):
    if q is None:
        return None
    s = str(q).strip().lower()
    if not s:
        return None
    # explicit bpw strings
    m = re.search(r"(\d+(?:\.\d+)?)\s*bpw", s)
    if m:
        b = float(m.group(1))
        if b <= 2.1:
            return "IQ1_M"
        if b <= 3.0:
            return "IQ2_M"
        if b <= 3.8:
            return "IQ3_S"
        if b <= 4.2:
            return "Q3_K_XL"
        if b <= 5.1:
            return "Q4_K_M"
        if b <= 6.2:
            return "Q5_K_M"
        if b <= 7.5:
            return "Q6_K"
        return "Q8_0"
    # bare "3" is ambiguous; skip
    if re.fullmatch(r"\d(\.\d+)?", s):
        return None
    # remove parentheticals / spaces
    c = re.sub(r"\(.*?\)", "", s).strip()
    if any(k in c for k in ("q4", "4bit", "4-bit", "int4", "w4a", "awq", "gptq", "exl3 4")):
        if "q4_k_m" in c or "q4_k_xl" in c or "q4-ish" in c or c == "q4":
            return "Q4_K_M"
        if "q4_0" in c:
            return "Q4_0"
        if "q4_k_s" in c:
            return "Q4_K_S"
        if "iq4_xs" in c:
            return "IQ4_XS"
        return "Q4_K_M"
    if "q8" in c or "int8" in c or "fp8" in c or "8q" in c:
        return "Q8_0"
    if "q6" in c or c == "q5/q6":
        return "Q6_K"
    if any(k in c for k in ("q5", "iq5")):
        return "Q5_K_M"
    if any(k in c for k in ("q3", "iq3", "3bit", "3-bit")):
        if "3.05" in c:
            return "IQ3_S"
        return "Q3_K_M"
    if "iq2" in c or "q2" in c or "2-bit" in c or "2bit" in c or c == "xxs":
        return "IQ2_XS"
    if any(k in c for k in ("q1", "1bit", "iq1")):
        return "IQ1_S"
    if "nvfp4" in c or "mxfp4" in c or c == "fp4":
        return "NVFP4"
    if "ternary" in c:
        return "T2"
    if "bf16" in c or "fp16" in c:
        return "BF16"
    if c in ("q4", "q5", "q6", "q8", "iq4", "iq3", "iq2"):
        return {"q4": "Q4_K_M", "q5": "Q5_K_M", "q6": "Q6_K", "q8": "Q8_0", "iq4": "IQ4_XS", "iq3": "IQ3_S", "iq2": "IQ2_XS"}[c]
    return None


def norm_engine(engine):
    e = (engine or "").lower()
    if not e:
        return "other"
    if "ninfer" in e:
        return "ninfer"
    if any(k in e for k in ("strata", "carnelian", "maya", "basalt", "project maya")):
        return "strata"
    if any(k in e for k in ("llama", "ollama", "lm studio", "kobold", "colibri")):
        return "ggml"
    return "other"


def main():
    gpus = ph.load_gpus()
    models = ph.load_models()
    out = []
    stats = Counter()
    seen = set()
    for p in sorted(RAW.glob("*.json")):
        if p.name.startswith("_"):
            continue
        raw = json.loads(p.read_text())
        slug = raw["slug"]
        sku = SLUG_TO_SKU.get(slug)
        if not sku or sku not in gpus:
            stats["unmapped_gpu"] += 1
            continue
        gpu = gpus[sku]
        for r in raw["reports"]:
            if r.get("run_kind") != "plain":
                stats[f"run_kind_{r.get('run_kind')}"] += 1
                continue
            pp = r.get("prompt_tokens_per_second")
            gen = r.get("generation_tokens_per_second")
            if pp is None and gen is None:
                stats["no_speed"] += 1
                continue
            mk = norm_model(r.get("model_family_slug"), r.get("model"), r.get("parameters_b"), r.get("active_parameters_b"))
            if not mk or mk not in models:
                stats["unmapped_model"] += 1
                continue
            q = norm_quant(r.get("quant"))
            if not q:
                stats["unmapped_quant"] += 1
                continue
            try:
                ph.quant_bpw(q)
            except Exception:
                stats["bad_quant"] += 1
                continue
            engine = norm_engine(r.get("engine"))
            n_gpu = int(r.get("gpu_count") or 1)
            ctx = r.get("context_length")
            ctx = int(ctx) if ctx else None
            prompt = ctx if ctx else 512
            output = 128
            key = (sku, mk, q, engine, n_gpu, ctx, pp, gen, r.get("url"))
            if key in seen:
                continue
            seen.add(key)
            notes = f"llamaperf report; model={r.get('model')}; engine={r.get('engine')}; gpu_count={n_gpu}; reported_on={r.get('reported_on')}; quant={r.get('quant')}"
            # Prefill observation
            if pp is not None and pp > 0:
                ideal = ph.pipeline_predict(models[mk], gpu, q, "auto", engine, n_gpu, prompt, prompt, eta_models=None)
                eta = float(pp) / ideal["prefill_tps"]
                if eta <= 1.25:
                    out.append({
                        "source": "llamaperf community", "source_url": r.get("url"), "gpu_sku": sku, "n_gpus": n_gpu,
                        "engine": engine, "model_key": mk, "quant": q, "prompt_tokens": prompt, "output_tokens": output,
                        "context_tokens": ctx or 0, "batch": 1, "kv_quant": "auto", "prefill_tps": float(pp), "decode_tps": "",
                        "speculative": "none", "fit": "yes", "notes": notes,
                    })
                    stats["kept_prefill"] += 1
                else:
                    stats["skip_prefill_likely_tp"] += 1
            # Decode observation
            if gen is not None and gen > 0:
                dctx = ctx if ctx else 512
                ideal = ph.pipeline_predict(models[mk], gpu, q, "auto", engine, n_gpu, 512, dctx, eta_models=None)
                eta = float(gen) / ideal["decode_tps_per_user"]
                if eta <= 1.25:
                    out.append({
                        "source": "llamaperf community", "source_url": r.get("url"), "gpu_sku": sku, "n_gpus": n_gpu,
                        "engine": engine, "model_key": mk, "quant": q, "prompt_tokens": 512, "output_tokens": output,
                        "context_tokens": dctx, "batch": 1, "kv_quant": "auto", "prefill_tps": "", "decode_tps": float(gen),
                        "speculative": "none", "fit": "yes", "notes": notes,
                    })
                    stats["kept_decode"] += 1
                else:
                    stats["skip_decode_likely_tp"] += 1
    df = pd.DataFrame(out)
    cols = ["source", "source_url", "gpu_sku", "n_gpus", "engine", "model_key", "quant", "prompt_tokens", "output_tokens",
            "context_tokens", "batch", "kv_quant", "prefill_tps", "decode_tps", "speculative", "fit", "notes"]
    df = df.reindex(columns=cols).drop_duplicates()
    df.to_csv(OUT, index=False)
    print(f"wrote {len(df)} llamaperf observation candidates -> {OUT}")
    print("stats:", dict(stats))
    print("gpus:\n", df.gpu_sku.value_counts().to_string())
    print("models:\n", df.model_key.value_counts().head(25).to_string())
    print("engines:", df.engine.value_counts().to_dict())


if __name__ == "__main__":
    main()
