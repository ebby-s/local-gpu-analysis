#!/usr/bin/env python3
"""Build the normalised inference observation table from curated and live data."""
from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph

INF = ph.INF
RAW_LLMSPEED = INF / "data" / "raw" / "llmspeed" / "llm-speed-runs-2026-11-06.csv"
CURATED = INF / "data" / "curated" / "old_gpu_observations.csv"
LLAMAPERF = INF / "data" / "curated" / "llamaperf_plain.csv"
OUT = INF / "data" / "processed" / "observations.csv"


def _num(x):
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)) or x == "":
            return None
        return float(x)
    except Exception:
        return None


def make_obs(
    source, source_url, gpu_sku, model_key, engine, quant, kv_quant,
    prompt_tokens, output_tokens, context_tokens, batch, actual_tps, target,
    gpus, models, extra=None, n_gpus=1,
):
    gpu = gpus[gpu_sku]
    model = models[model_key]
    prompt_tokens = float(prompt_tokens or 0)
    context_tokens = float(context_tokens or 0)
    batch = int(batch or 1)
    n_gpus = int(n_gpus or 1)
    met = ph.model_metrics(model, gpu, quant, kv_quant, prompt_tokens, context_tokens, batch)
    # Single-user ceiling for a multi-GPU plain run, using the serial-stage
    # pipeline ceiling (the same ideal work as one GPU for stages=1).
    stages = max(1, min(n_gpus, int(model["layers"])))
    if target == "prefill":
        ceiling = ph.pipeline_predict(model, gpu, quant, kv_quant, engine, stages, prompt_tokens, prompt_tokens, eta_models=None)["prefill_tps"] if n_gpus > 1 else met["prefill_ceiling_tps"]
    else:
        ceiling = ph.pipeline_predict(model, gpu, quant, kv_quant, engine, stages, prompt_tokens, context_tokens, eta_models=None)["decode_tps_per_user"] if n_gpus > 1 else met["decode_ceiling_total_tps"]
    eta = float(actual_tps) / ceiling if ceiling > 0 else float("nan")
    rec = {
        "source": source, "source_url": source_url, "target": target,
        "gpu_sku": gpu_sku, "gpu_family": gpu["gpu_family"], "vendor": gpu["vendor"],
        "model_key": model_key, "engine": engine, "quant": quant, "bpw": met["bpw"],
        "kv_quant": kv_quant, "prompt_tokens": prompt_tokens, "output_tokens": float(output_tokens or 0),
        "context_tokens": context_tokens, "batch": batch, "n_gpus": n_gpus,
        "actual_tps": float(actual_tps), "ceiling_tps": ceiling, "eta": eta,
        "bound": met["prefill_bound"] if target == "prefill" else met["decode_bound"],
        "kv_read_to_weight": (met["kv_read_bytes_per_token"] / max(met["active_weight_bytes_decode"], 1.0)) if target == "decode" else math.nan,
    }
    if extra:
        rec.update(extra)
    return rec


def main() -> None:
    gpus = ph.load_gpus()
    models = ph.load_models()
    obs: list[dict] = []

    # ---------------- curated old-GPU benchmark reports ----------------
    cur = pd.read_csv(CURATED)
    skipped = Counter()
    for _, r in cur.iterrows():
        if str(r.get("speculative", "none")).lower() not in ("none", "nan", ""):
            skipped["curated_speculative"] += 1
            continue
        if str(r.get("fit", "yes")).lower() != "yes":
            skipped["curated_not_fit"] += 1
            continue
        if r["gpu_sku"] not in gpus or r["model_key"] not in models:
            skipped["curated_unknown_entity"] += 1
            continue
        try:
            ph.quant_bpw(str(r["quant"]))
        except Exception:
            skipped["curated_unknown_quant"] += 1
            continue
        base = dict(
            source=r["source"], source_url=r["source_url"], gpu_sku=r["gpu_sku"],
            model_key=r["model_key"], engine=r["engine"], quant=str(r["quant"]),
            kv_quant=str(r.get("kv_quant", "auto") or "auto"),
            prompt_tokens=r.get("prompt_tokens"), output_tokens=r.get("output_tokens"),
            context_tokens=r.get("context_tokens"), batch=r.get("batch", 1),
            n_gpus=int(r.get("n_gpus", 1) or 1),
        )
        p = _num(r.get("prefill_tps"))
        d = _num(r.get("decode_tps"))
        if p and p > 0:
            obs.append(make_obs(actual_tps=p, target="prefill", gpus=gpus, models=models, extra={"notes": r.get("notes", "")}, **base))
        if d and d > 0:
            obs.append(make_obs(actual_tps=d, target="decode", gpus=gpus, models=models, extra={"notes": r.get("notes", "")}, **base))

    # ---------------- llm-speed snapshot ----------------
    llm = pd.read_csv(RAW_LLMSPEED)
    llm = llm[llm["runtime"].isin(["llama.cpp", "ollama"])].copy()
    llm = llm[llm["workload"].isin(["chat-short", "chat-long"])].copy()
    rows = []
    for _, r in llm.iterrows():
        sku = ph.resolve_gpu_label(str(r["hardware"]), gpus)
        if not sku:
            skipped["llmspeed_gpu"] += 1
            continue
        mk = ph.resolve_model(str(r["model"]), models)
        if not mk:
            skipped["llmspeed_model"] += 1
            continue
        qlabel = str(r["quant"]) if pd.notna(r["quant"]) else ""
        if not qlabel.strip():
            m = re.search(r"(UD-)?(IQ[0-9]_[A-Z0-9_]+|Q[0-9]_[A-Z0-9_]+|T[0-9]_0|MXFP4|Q4_K_M|Q3_K_M)", str(r["model"]))
            qlabel = m.group(0) if m else ""
        try:
            ph.quant_bpw(qlabel)
        except Exception:
            skipped["llmspeed_quant"] += 1
            continue
        r["quant"] = qlabel
        engine = "ggml"
        rows.append({
            "source": "llm-speed", "source_url": r["run_url"], "gpu_sku": sku, "model_key": mk,
            "engine": engine, "quant": str(r["quant"]), "kv_quant": "auto",
            "workload": r["workload"], "prompt_tokens": int(round(float(r["prompt_tokens"]))),
            "output_tokens": int(round(float(r["output_tokens"]))) if pd.notna(r["output_tokens"]) else 0,
            "batch": int(r["batch_size"]), "prefill_tps": r["prefill_tps"], "decode_tps": r["decode_tps"],
            "date": r["date"], "provenance": r["source"],
        })
    ld = pd.DataFrame(rows)
    if len(ld):
        group_cols = ["gpu_sku", "model_key", "engine", "quant", "workload", "prompt_tokens", "output_tokens", "batch"]
        agg = ld.groupby(group_cols, dropna=False).agg(
            prefill_tps=("prefill_tps", "median"), decode_tps=("decode_tps", "median"),
            source_url=("source_url", "first"), date=("date", "max"), n=("date", "size"),
        ).reset_index()
        for _, r in agg.iterrows():
            ctx = r["prompt_tokens"] if r["workload"] == "chat-long" else min(r["prompt_tokens"], 1024)
            kvq = "auto"
            # capacity screen: reject clearly offloaded/partial-resident runs
            fit = ph.capacity_fit(models[r["model_key"]], gpus[r["gpu_sku"]], r["quant"], kvq, max(ctx, r["prompt_tokens"]), batch=1)
            if not fit["fits"]:
                skipped["llmspeed_over_vram"] += 1
                continue
            base = dict(
                source="llm-speed", source_url=r["source_url"], gpu_sku=r["gpu_sku"], model_key=r["model_key"],
                engine="ggml", quant=r["quant"], kv_quant=kvq, prompt_tokens=r["prompt_tokens"],
                output_tokens=r["output_tokens"], context_tokens=ctx, batch=r["batch"],
                extra={"notes": f"llm-speed median of {int(r['n'])} row(s); {r['workload']}", "source_date": r["date"]},
            )
            p = _num(r["prefill_tps"])
            d = _num(r["decode_tps"])
            if p and p > 0:
                obs.append(make_obs(actual_tps=p, target="prefill", gpus=gpus, models=models, **base))
            if d and d > 0:
                obs.append(make_obs(actual_tps=d, target="decode", gpus=gpus, models=models, **base))

    # ---------------- llamaperf plain community reports ----------------
    if LLAMAPERF.exists():
        lp = pd.read_csv(LLAMAPERF)
        for _, r in lp.iterrows():
            if str(r.get("fit", "yes")).lower() != "yes":
                skipped["llamaperf_not_fit"] += 1
                continue
            if r["gpu_sku"] not in gpus or r["model_key"] not in models:
                skipped["llamaperf_unknown_entity"] += 1
                continue
            try:
                ph.quant_bpw(str(r["quant"]))
            except Exception:
                skipped["llamaperf_unknown_quant"] += 1
                continue
            base = dict(
                source="llamaperf community", source_url=r["source_url"], gpu_sku=r["gpu_sku"],
                model_key=r["model_key"], engine=r["engine"], quant=str(r["quant"]),
                kv_quant=str(r.get("kv_quant", "auto") or "auto"), prompt_tokens=r.get("prompt_tokens"),
                output_tokens=r.get("output_tokens"), context_tokens=r.get("context_tokens"),
                batch=r.get("batch", 1), n_gpus=int(r.get("n_gpus", 1) or 1),
                extra={"notes": r.get("notes", "")},
            )
            p = _num(r.get("prefill_tps"))
            d = _num(r.get("decode_tps"))
            if p and p > 0:
                obs.append(make_obs(actual_tps=p, target="prefill", gpus=gpus, models=models, **base))
            if d and d > 0:
                obs.append(make_obs(actual_tps=d, target="decode", gpus=gpus, models=models, **base))

    df = pd.DataFrame(obs)
    # This study is single-user only: drop concurrency/batch > 1 rows.
    n_before = len(df)
    df = df[df["batch"] == 1].copy()
    skipped["single_user_filter_batch_gt_1"] = n_before - len(df)
    # clean and order
    df.insert(0, "obs_id", range(len(df)))
    df = df.sort_values(["target", "gpu_sku", "model_key", "source"]).reset_index(drop=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)

    print(f"wrote {len(df)} observations -> {OUT}")
    print("targets:", df["target"].value_counts().to_dict())
    print("sources:\n", df["source"].value_counts().to_string())
    print("gpus:\n", df["gpu_sku"].value_counts().to_string())
    print("models:\n", df["model_key"].value_counts().to_string())
    print("engines:", df["engine"].value_counts().to_dict())
    print("skipped:", dict(skipped))
    for t in ("prefill", "decode"):
        s = df[df["target"] == t]
        print(t, "eta quantiles:", s["eta"].quantile([0.0, 0.1, 0.5, 0.9, 1.0]).round(3).to_dict())
        print(t, ">1 eta:", int((s["eta"] > 1).sum()), "of", len(s))


if __name__ == "__main__":
    main()
