#!/usr/bin/env python3
"""Single-user, pipeline-parallel predictor for quantized LLMs on old GPUs."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import joblib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph

MODEL_PATH = ph.INF / "models" / "efficiency_models.joblib"


def min_stages_to_fit(model, gpu, quant, kv_quant, context, prompt):
    for s in range(1, int(model["layers"]) + 1):
        if all(
            ph.capacity_fit(ph.scaled_model(model, f), gpu, quant, kv_quant, max(context, prompt), 1)["fits"]
            for f in ph.stage_fractions(int(model["layers"]), s)
        ):
            return s
    return None


def predict(args):
    gpus = ph.load_gpus()
    models = ph.load_models()
    if args.model not in models:
        raise SystemExit(f"unknown model {args.model!r}; choose from: {', '.join(sorted(models))}")
    if args.gpu not in gpus:
        raise SystemExit(f"unknown GPU {args.gpu!r}; choose from: {', '.join(sorted(gpus))}")
    mm = joblib.load(MODEL_PATH)
    cal = ph.load_calibration()
    model, gpu = models[args.model], gpus[args.gpu]
    stages = args.stages
    auto_stages = stages <= 0
    if auto_stages:
        stages = min_stages_to_fit(model, gpu, args.quant, args.kv_quant, args.context_tokens, args.prompt_tokens)
        if stages is None:
            raise SystemExit("model cannot fit even with one layer per stage")
    r = ph.pipeline_predict(
        model, gpu, args.quant, args.kv_quant, args.engine, stages, args.prompt_tokens, args.context_tokens,
        eta_models=mm, pcie_gen=args.pcie_gen, pcie_lanes=args.pcie_lanes, cross_numa_boundaries=args.cross_numa,
        calibration=cal,
    )
    for key, base in (("prefill", r["prefill_tps"]), ("decode", r["decode_tps_per_user"])):
        q = mm[key].residual_q
        r[f"{key}_tps_p10"] = base * math.exp(q["p10"])
        r[f"{key}_tps_p90"] = base * math.exp(q["p90"])
    r.update({
        "model": args.model, "gpu": args.gpu, "quant": args.quant, "engine": args.engine,
        "prompt_tokens": args.prompt_tokens, "context_tokens": args.context_tokens,
        "stages_auto_selected": auto_stages,
    })
    r["min_stages_to_fit"] = min_stages_to_fit(model, gpu, args.quant, args.kv_quant, args.context_tokens, args.prompt_tokens)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="glm-5.3-flash")
    ap.add_argument("--gpu", default="v100_32gb_sxm2")
    ap.add_argument("--quant", default="IQ2_XXS")
    ap.add_argument("--kv-quant", default="auto")
    ap.add_argument("--engine", default="ggml", choices=ph.ENGINES)
    ap.add_argument("--stages", type=int, default=0, help="pipeline stages; 0 = minimum that fits")
    ap.add_argument("--prompt-tokens", type=int, default=2048)
    ap.add_argument("--context-tokens", type=int, default=8192)
    ap.add_argument("--pcie-gen", type=float, default=3.0)
    ap.add_argument("--pcie-lanes", type=int, default=8)
    ap.add_argument("--cross-numa", type=int, default=0, help="number of cross-NUMA stage boundaries")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    r = predict(args)
    if args.json:
        print(json.dumps(r, indent=2))
        return
    s = r["stages"]
    print(f"ONE USER: {args.model} {args.quant} on {s}x {args.gpu} ({args.engine}, PCIe {args.pcie_gen:g} x{args.pcie_lanes})")
    print(f"  weights: {r['weights_gb']:.1f} GB | pipeline VRAM: {r['aggregate_vram_gb']:.0f} GB | min stages to fit: {r['min_stages_to_fit']}")
    print(f"  prefill (2k prompt): {r['prefill_tps']:.0f} tok/s ({r['prefill_tps_p10']:.0f}-{r['prefill_tps_p90']:.0f} 80% interval); TTFT ~{r['prefill_ttft_s']:.2f} s")
    print(f"  decode (8k context): {r['decode_tps_per_user']:.1f} tok/s ({r['decode_tps_p10']:.1f}-{r['decode_tps_p90']:.1f}); {r['decode_ms_per_token_per_user']:.1f} ms/token")
    if r.get("calibration_applied"):
        ca = r["calibration_applied"]
        print(f"  extrapolation calibration applied: reference anchor eta {ca['prefill_anchor_observed_eta']*100:.0f}% (raw model {ca['prefill_anchor_base_eta']*100:.1f}%), cap {ca['prefill_eta_cap']*100:.0f}%")
    print(f"  stage VRAM fit at context: {r['fits_all_stages_at_context']} (max stage need {r['max_stage_need_gb']:.1f} GB / {r['stage_vram_gb']:.0f} GB)")
    if not r["fits_all_stages_at_context"]:
        print("  WARNING: at least one stage does not fit. Use --stages 0 for the minimum fitting pipeline.")
    elif s > (r["min_stages_to_fit"] or s):
        print("  NOTE: one user cannot overlap stages; extra stages beyond the minimum add latency, not throughput.")


if __name__ == "__main__":
    main()
