#!/usr/bin/env python3
"""Build charts and REPORT.md for the single-user old-GPU inference study."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph

INF = ph.INF
CHARTS = INF / "charts"
CHARTS.mkdir(exist_ok=True)
OBS = pd.read_csv(INF / "data" / "processed" / "observations.csv")
OOF = pd.read_csv(INF / "data" / "processed" / "oof_predictions.csv")
METRICS = json.loads((INF / "data" / "processed" / "model_metrics.json").read_text())
GPUS = ph.load_gpus()
MODELS = ph.load_models()
MM = joblib.load(INF / "models" / "efficiency_models.joblib")
CAL = ph.load_calibration()

SELECTED = ["p40_24gb", "p100_16gb_pcie", "mi50_32gb", "v100_16gb_sxm2", "v100_32gb_sxm2", "titan_rtx_24gb", "rtx_a4000_16gb", "rtx_3090_24gb", "rtx_4090_24gb"]
COLORS = {"ggml": "#1f77b4", "ninfer": "#2ca02c", "strata": "#d62728"}


def fmt(x, nd=0):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "–"
    if nd == 0:
        return f"{x:,.0f}"
    return f"{x:,.{nd}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def min_stages_to_fit(model, gpu, quant, kv_quant, context, prompt):
    for s in range(1, int(model["layers"]) + 1):
        fracs = ph.stage_fractions(int(model["layers"]), s)
        if all(ph.capacity_fit(ph.scaled_model(model, f), gpu, quant, kv_quant, max(context, prompt), 1)["fits"] for f in fracs):
            return s
    return None


def target_run(model_key, quant, stages, gpu_key, engine="ggml", prompt=2048, context=8192, lanes=8, gen=3.0, cross=0, ideal=False, calibration="default"):
    cal = CAL if calibration == "default" else calibration
    return ph.pipeline_predict(
        MODELS[model_key], GPUS[gpu_key], quant, "auto", engine, stages, prompt, context,
        eta_models=None if ideal else MM, pcie_gen=gen, pcie_lanes=lanes, cross_numa_boundaries=cross,
        calibration=cal,
    )


def chart_achieved_vs_ceiling():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, target in zip(axes, ("prefill", "decode")):
        d = OBS[OBS.target == target]
        for eng in sorted(d.engine.unique()):
            s = d[d.engine == eng]
            ax.scatter(s.ceiling_tps, s.actual_tps, s=22, alpha=0.65, label=f"{eng} (n={len(s)})", color=COLORS.get(eng, "#888"))
        lo = max(min(d.ceiling_tps.min(), d.actual_tps.min()) * 0.6, 1)
        hi = max(d.ceiling_tps.max(), d.actual_tps.max()) * 1.8
        ax.plot([lo, hi], [lo, hi], "k--", lw=1, label="theoretical ceiling (100%)")
        med = d.eta.median()
        ax.plot([lo, hi], [lo * med, hi * med], "k:", lw=1, label=f"median achieved = {med*100:.0f}%")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("roofline ceiling (tokens/s)")
        ax.set_ylabel("measured single-user (tokens/s)")
        ax.set_title("Prefill" if target == "prefill" else "Decode")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Single-user achieved throughput vs. same-GPU roofline")
    fig.tight_layout()
    fig.savefig(CHARTS / "achieved_vs_ceiling.png", dpi=170)
    plt.close(fig)


def chart_model_validation():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, target in zip(axes, ("prefill", "decode")):
        d = OOF[OOF.target == target]
        for eng in sorted(d.engine.unique()):
            s = d[d.engine == eng]
            ax.scatter(s.actual_tps, s.pred_tps_oof, s=22, alpha=0.65, label=eng, color=COLORS.get(eng, "#888"))
        lo = max(min(d.actual_tps.min(), d.pred_tps_oof.min()) * 0.6, 1)
        hi = max(d.actual_tps.max(), d.pred_tps_oof.max()) * 1.8
        ax.plot([lo, hi], [lo, hi], "k--", lw=1)
        ax.plot([lo, hi], [lo * 0.5, hi * 0.5], "k:", lw=0.8, alpha=0.6)
        ax.plot([lo, hi], [lo * 2, hi * 2], "k:", lw=0.8, alpha=0.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        m = METRICS[target]["chosen_cv"]
        ax.set_title(f"{target.title()} — grouped CV: MdAPE {m['mdape_pct']:.0f}% (ceiling only {METRICS[target]['roofline_baseline']['mdape_pct']:.0f}%)")
        ax.set_xlabel("measured (tokens/s)")
        ax.set_ylabel("out-of-fold prediction (tokens/s)")
        ax.grid(alpha=0.25, which="both")
        ax.legend(fontsize=7)
    fig.suptitle("Out-of-fold predictions, grouped by GPU (dotted = factor 2)")
    fig.tight_layout()
    fig.savefig(CHARTS / "model_validation.png", dpi=170)
    plt.close(fig)


def chart_pipeline_scaling():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    stages = [1, 2, 4, 8]
    for ax, metric, title in ((axes[0], "decode_tps_per_user", "Single-user decode tok/s"), (axes[1], "prefill_tps", "Single-user prefill tok/s")):
        for gpu, color, marker in (("rtx_3090_24gb", "#2ca02c", "o"), ("rtx_4090_24gb", "#d62728", "s")):
            ys = []
            for s in stages:
                r = target_run("qwen3.8-27b", "IQ3_S", s, gpu)
                ys.append(r[metric])
            ax.plot(stages, ys, marker=marker, color=color, label=GPUS[gpu]["name"])
            ax.set_xscale("log", base=2); ax.set_yscale("log")
            ax.set_xticks(stages); ax.set_xticklabels([str(s) for s in stages])
            ax.set_xlabel("pipeline stages (one GPU per stage)")
            ax.set_title(title)
            ax.grid(alpha=0.25, which="both")
            ax.legend(fontsize=7)
    fig.suptitle("One user, no overlap: extra pipeline stages add hops, not speed (Qwen3.8-27B IQ3_S)")
    fig.tight_layout()
    fig.savefig(CHARTS / "pipeline_scaling.png", dpi=170)
    plt.close(fig)


def chart_target_predictions():
    rows = []
    for gpu in SELECTED:
        for mk, q, label in (("glm-5.3-flash", "IQ2_XXS", "GLM-5.3-Flash IQ2"), ("deepseek-v4.1-flash", "UD-IQ1_S", "DeepSeek-V4.1-Flash UD-IQ1")):
            s = min_stages_to_fit(MODELS[mk], GPUS[gpu], q, "auto", 8192, 2048)
            r = target_run(mk, q, s, gpu)
            rows.append({
                "gpu": GPUS[gpu]["name"].replace("Tesla ", "").replace("NVIDIA ", ""),
                "model": label, "prefill": r["prefill_tps"], "decode": r["decode_tps_per_user"],
            })
    d = pd.DataFrame(rows)
    gpus = [GPUS[g]["name"].replace("Tesla ", "").replace("NVIDIA ", "") for g in SELECTED]
    models = list(d.model.unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.0))
    for ax, metric, title in ((axes[0], "prefill", "Single-user prefill tok/s"), (axes[1], "decode", "Single-user decode tok/s")):
        y = np.arange(len(gpus)); h = 0.38
        for i, m in enumerate(models):
            vals = [d[(d.gpu == g) & (d.model == m)][metric].iloc[0] for g in gpus]
            ax.barh(y + (i - 0.5) * h, vals, height=h, label=m)
        ax.set_yticks(y); ax.set_yticklabels(gpus, fontsize=8)
        ax.invert_yaxis(); ax.set_title(title); ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=7)
    fig.suptitle("Single-user predictions at the minimum stage count that fits (llama.cpp-class engine, PCIe 3 x8)")
    fig.tight_layout()
    fig.savefig(CHARTS / "target_predictions.png", dpi=170)
    plt.close(fig)


def main():
    chart_achieved_vs_ceiling()
    chart_model_validation()
    chart_pipeline_scaling()
    chart_target_predictions()

    lines = []
    lines.append("# Single-user inference performance of old GPUs on quantized LLMs")
    lines.append("")
    lines.append("**Scope:** one user, one sequence, prefill and decode; old/used GPUs; quantized 1–4 bit LLMs; pipeline parallelism only "
                 "(one GPU per stage, no TP/EP). Batch is always 1. With one user, pipeline stages cannot overlap work: every token "
                 "traverses all stages in series, so a pipeline buys **VRAM capacity, not speed**.")
    lines.append("")
    lines.append("## TL;DR")
    lines.append("")
    lines.append(f"- **{len(OBS)} single-user observations** ({int((OBS.target=='prefill').sum())} prefill, {int((OBS.target=='decode').sum())} decode, all batch=1) "
                 f"from {OBS.source.nunique()} campaigns, {OBS.gpu_sku.nunique()} GPU models, {OBS.model_key.nunique()} model descriptors, "
                 f"{OBS.engine.nunique()} engine families.")
    lines.append("- The roofline plus a learned efficiency factor cuts grouped-GPU CV error from "
                 f"{METRICS['prefill']['roofline_baseline']['mdape_pct']:.0f}% to {METRICS['prefill']['chosen_cv']['mdape_pct']:.0f}% MdAPE for prefill, and from "
                 f"{METRICS['decode']['roofline_baseline']['mdape_pct']:.0f}% to {METRICS['decode']['chosen_cv']['mdape_pct']:.0f}% for decode.")
    lines.append(f"- Single-user decode reaches a median **{OBS[OBS.target=='decode'].eta.median()*100:.0f}%** of its same-GPU bandwidth/compute roofline; "
                 f"prefill reaches only **{OBS[OBS.target=='prefill'].eta.median()*100:.0f}%** of its arithmetic/memory roofline. Decode is close to a physical limit; "
                 "prefill on old cards is dominated by kernel efficiency.")
    lines.append("- For a model that does not fit one card, the best pipeline is the **minimum number of stages that fits**. Extra stages do not raise throughput "
                 "and only add point-to-point latency. A 4×V100 pipeline behaves like one V100 with more VRAM, not like four V100s.")
    lines.append("- PCIe 3.0 x4–x16 and two NUMA nodes are a small latency term because only a hidden-state activation crosses each boundary. "
                 "With one user there is no microbatch overlap to hide it, so it is a percentile-level effect, not a throughput multiplier.")
    c_anchor = CAL["prefill"]["deepseek-v4.1-flash"]
    lines.append("- Target 320B/748B models at 1–3 bit are extrapolations from data up to 40B. The DeepSeek prefill extrapolation was checked "
                 "against a measured 12× V100 build (1.57k tok/s at 1K, 3.27k at 8K, 4.48k at 32K and above) and calibrated: the raw model's median efficiency there was "
                 f"{c_anchor['base_model_eta_median']*100:.0f}% vs {c_anchor['observed_eta_median']*100:.0f}% measured.")
    lines.append("")
    lines.append("## 1. Evidence and sources")
    lines.append("")
    src = (OBS.groupby("source").agg(observations=("obs_id", "size"), gpus=("gpu_sku", "nunique"), models=("model_key", "nunique"), engines=("engine", "nunique"))
           .reset_index().sort_values("observations", ascending=False))
    lines.append(md_table(src))
    lines.append("")
    lines.append("Each processed row carries its source URL. Hand-curated rows are in `data/curated/old_gpu_observations.csv`; structured community rows are in "
                 "`data/curated/llamaperf_plain.csv` (raw responses under `data/raw/llamaperf/`); the CC-BY llm-speed snapshot is in `data/raw/llmspeed/`. "
                 "Multi-request/concurrency rows are dropped (batch is always 1).")
    lines.append("")
    lines.append("- **NInfer campaign pages** and **akivajp's 4090 bench** give current engine behaviour on V100, TITAN RTX, RTX 3090/4090 and MI50, "
                 "including depth sweeps, for llama.cpp-class and tuned engines.")
    lines.append("- **DmNep, BatchOne, ComputingForGeeks, Zenn, AgileSoftware and sixvolts** add llama.cpp measurements on P40, P100, V100, A4000 and MI50. "
                 "Several are one-run community studies; they are treated as lower-weight evidence.")
    lines.append("- **llamaperf** is the largest single-user source: 264 plain (no speculation, no offload, one request) observations spanning 29 GPUs and 20 model "
                 "descriptors, from its public MCP read server. Rows are down-weighted (0.4) because they are community reports with heterogeneous benchmarks; rows that "
                 "look tensor-parallel (η>1.25 against the serial-work ideal) are excluded.")
    lines.append("- **llm-speed 2026-11-06** contributes deduplicated RTX 3090/4090/A4000 single-user chat rows that fit in VRAM.")
    lines.append("- Speculative-decoding and offloaded/partially-resident rows are excluded. Sources differ on KV precision, so KV format is an explicit "
                 "row attribute and defaults to 0.5× BF16 when unspecified. See [`SOURCES.md`](SOURCES.md).")
    lines.append("")
    lines.append("## 2. Model")
    lines.append("")
    lines.append("The model is a **roofline with a learned efficiency factor**, fitted on single-user data only.")
    lines.append("")
    lines.append("```")
    lines.append("active weight bytes = active_params × effective_bits_per_weight / 8")
    lines.append("decode bytes/token = active weight bytes + KV read at context + recurrent state")
    lines.append("decode seconds/token = max(bytes / VRAM_BW, FLOPs_per_token / quant_compute)")
    lines.append("single-user decode tok/s = 1 / seconds_per_token")
    lines.append("")
    lines.append("prefill tokens/s = min( compute_ceiling, L × VRAM_BW / bytes_touched(L) )")
    lines.append("bytes_touched(L) = min(total weight bytes, prefill_active_weight_bytes × L) + KV writes + activations")
    lines.append("efficiency η = measured single-user rate / ceiling")
    lines.append("```")
    lines.append("")
    lines.append("Effective bpw includes quant metadata (Q4_K_M≈4.8, IQ2_XXS≈2.2, UD-IQ1_S≈2.5, Q8≈8.5, FP4≈4.25). "
                 "The compute ceiling uses the quantized-kernel rate for the architecture: FP16 on Volta/P100, DP4A-equivalent on P40, INT8 tensor on Turing+, "
                 "and the matrix/vector FP16 rate on AMD. Attention is layer-aware: growing-cache full-attention layers, sparse/window-capped read limits, "
                 "and fixed recurrent-state linear-attention layers (GDN/KDA) are charged separately. DeepSeek-V4.1-Flash uses its published sparse CSA2/CED "
                 "cache approximation; GLM-5.3-Flash uses 34 KDA layers + 11 sparse-MLA layers; Qwen3.8-Flash-Next uses 36 GDN + 12 QSA layers.")
    lines.append("")
    lines.append("The statistical layer fits `log(η)` separately for prefill and decode using log bandwidth, log compute, ridge point, active/total weight bytes, "
                 "MoE flag, KV bytes/token, context, prompt size, full-vs-linear attention fraction, recurrent state, attention FLOP share, effective bpw, "
                 "engine and GPU-family indicators, with llamaperf rows weighted at 0.4 and llm-speed at 0.75. Validation holds out whole GPU SKUs. Ridge and gradient boosting are "
                 "compared per target; the grouped-CV winner is used (both targets currently select gradient boosting).")
    lines.append("")
    lines.append("## 3. Achieved vs theoretical limits")
    lines.append("")
    lines.append("![Achieved vs roofline](charts/achieved_vs_ceiling.png)")
    lines.append("")
    rows = []
    for target in ("prefill", "decode"):
        d = OBS[OBS.target == target]
        for eng in sorted(d.engine.unique()):
            s = d[d.engine == eng]
            rows.append({
                "Target": target, "Engine": eng, "n": len(s),
                "η median": f"{s.eta.median()*100:.0f}%",
                "η p10–p90": f"{s.eta.quantile(.1)*100:.0f}–{s.eta.quantile(.9)*100:.0f}%",
                "Median ceiling (tok/s)": fmt(s.ceiling_tps.median()),
                "Median measured (tok/s)": fmt(s.actual_tps.median()),
                "Memory-bound share": f"{(s.bound=='memory').mean()*100:.0f}%",
            })
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("")
    n_gt = int((OBS[OBS.target == "decode"].eta > 1).sum()); n_dec = int((OBS.target == "decode").sum())
    lines.append("Decode is memory-bandwidth-bound in almost every observation and sits near 60% of the roofline for llama.cpp-class engines; tuned engines vary widely. "
                 "Prefill is far below the arithmetic roofline on llama.cpp-class stacks while tuned engines (NInfer, Strata, custom vLLM/SGLang forks, and the generic "
                 "'other' bucket) reach much higher efficiency. That engine spread is the single largest source of prefill uncertainty. "
                 "A compute-only prefill estimate is a loose upper bound on old cards.")
    lines.append("")
    lines.append(f"{n_gt} of {n_dec} decode rows have η>1, mostly long-context or compressed-KV runs where the default KV assumption is too conservative; training clips η below 1. "
                 "The roofline is a physical accounting tool, not a byte-exact model of every KV layout.")
    lines.append("")
    lines.append("## 4. Model validation")
    lines.append("")
    lines.append("![Model validation](charts/model_validation.png)")
    lines.append("")
    rows = []
    for target in ("prefill", "decode"):
        m = METRICS[target]
        for name, label in (("roofline_baseline", "roofline only"), ("ridge", "ridge"), ("gbdt", "gradient boosting"), ("chosen_cv", f"chosen: {m['chosen']}")):
            r = m[name]
            rows.append({"Target": target, "Model": label, "MdAPE": f"{r['mdape_pct']:.1f}%", "Within factor 2": f"{r['factor2_pct']:.1f}%", "Within ±50% (factor 1.5)": f"{r['within_50pct']:.1f}%", "Bias (log ratio)": f"{r['bias_log_ratio']:+.2f}"})
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("")
    for target in ("prefill", "decode"):
        q = MM[target].residual_q
        lines.append(f"- **{target.title()}** 80% prediction interval multiplier from out-of-fold residuals: ×{math.exp(q['p10']):.2f} to ×{math.exp(q['p90']):.2f}.")
    lines.append("- Intervals are global; several engines and GPU/model pairs have only a handful of rows, community labels are noisy, and target models exceed the training size range, so their true uncertainty is wider than these global quantiles.")
    lines.append("")
    lines.append("## 5. Single-user pipeline predictions")
    lines.append("")
    lines.append("### Large-model extrapolation check: 12× V100 DeepSeek-V4.1-Flash")
    lines.append("")
    lines.append("The efficiency model is trained on models up to 40B (plus community rows for larger models, mostly at lower efficiency). Its raw extrapolation to the "
                 "748B DeepSeek-V4.1-Flash prefill is biased low: median 11% of the serial-work roofline, versus a public, directly measured 12× V100-SXM2-32GB build "
                 "(PP3×TP4, NVFP4 experts, tuned 1Cat-vLLM) reading 1K tokens at 1,567 tok/s, 8K at 3,267, 32K at 4,478, 64K at 4,697, 128K at 4,670 and 256K at 4,518 tok/s "
                 "(53–77% of the same serial-work roofline). The target is therefore calibrated: at each prompt length the reference V100/ggml efficiency is pinned to the "
                 "measured anchor curve, and other GPUs/engines inherit the model's relative efficiency. Note the anchor uses four-way tensor parallelism inside each pipeline "
                 "stage; that helps it reach its measured prefill and is a reminder that the absolute calibrated number is an efficiency envelope for this target, not a proof "
                 "that a pure-PP stack matches a tuned TP build.")
    lines.append("")
    rows = []
    anchors = pd.read_csv(INF / "data" / "curated" / "pipeline_anchors.csv")
    for _, a in anchors.iterrows():
        L = int(a["prompt_tokens"])
        raw = ph.pipeline_predict(MODELS[a["model_key"]], GPUS[a["gpu_sku"]], a["quant"], "auto", "ggml", int(a["n_gpus"]), L, int(a["context_tokens"]), eta_models=MM, calibration=None)
        cal = ph.pipeline_predict(MODELS[a["model_key"]], GPUS[a["gpu_sku"]], a["quant"], "auto", "ggml", int(a["n_gpus"]), L, int(a["context_tokens"]), eta_models=MM, calibration=CAL)
        ideal = ph.pipeline_predict(MODELS[a["model_key"]], GPUS[a["gpu_sku"]], a["quant"], "auto", "ggml", int(a["n_gpus"]), L, int(a["context_tokens"]), eta_models=None)
        rows.append({
            "Prompt tokens": f"{L:,}", "Measured tok/s": f"{a['prefill_tps']:,.0f}",
            "Ideal serial tok/s": fmt(ideal["prefill_tps"]),
            "Observed η": f"{a['prefill_tps']/ideal['prefill_tps']*100:.0f}%",
            "Raw model tok/s": fmt(raw["prefill_tps"]),
            "Calibrated tok/s": fmt(cal["prefill_tps"]),
        })
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("")
    c = CAL["prefill"]["deepseek-v4.1-flash"]
    lines.append(f"Calibration: at each prompt length the reference V100/ggml prefill efficiency is pinned to the measured anchor curve and other GPUs/engines inherit the model's relative efficiency, capped at "
                 f"{c['eta_cap']*100:.0f}%. Raw median η at the anchor was {c['base_model_eta_median']*100:.1f}% versus a measured "
                 f"{c['observed_eta_median']*100:.0f}% (range {c['observed_eta_min']*100:.0f}–{c['observed_eta_max']*100:.0f}%). "
                 "The anchor uses a heavily tuned engine with a speculative drafter on decode (decode is excluded from calibration); "
                 "its prefill is a cold read and applies to this 748B MoE. This is one target-specific correction, not a general licence to scale every model up.")
    lines.append("")
    lines.append("### Target models at the best (minimum) stage count")
    lines.append("")
    for mk, q, label in (("glm-5.3-flash", "IQ2_XXS", "GLM-5.3-Flash, IQ2_XXS"), ("deepseek-v4.1-flash", "UD-IQ1_S", "DeepSeek-V4.1-Flash, UD-IQ1_S")):
        rows = []
        for gpu in SELECTED:
            g = GPUS[gpu]
            s = min_stages_to_fit(MODELS[mk], g, q, "auto", 8192, 2048)
            r = target_run(mk, q, s, gpu)
            ideal = target_run(mk, q, s, gpu, ideal=True)
            rows.append({
                "GPU": g["name"].replace("Tesla ", ""), "min S": s,
                "Prefill tok/s": fmt(r["prefill_tps"]), "TTFT s": fmt(r["prefill_ttft_s"], 2),
                "Decode tok/s/user": fmt(r["decode_tps_per_user"], 1),
                "Ideal decode tok/s/user": fmt(ideal["decode_tps_per_user"], 1),
                "% of ideal decode": f"{r['decode_tps_per_user']/max(ideal['decode_tps_per_user'],1e-9)*100:.0f}%",
                "Stage GB need": fmt(r["max_stage_need_gb"], 1),
            })
        lines.append(f"**{label}** — minimum stage count that fits at 8k context, 2k prompt, llama.cpp-class engine, PCIe 3 x8.")
        lines.append("")
        lines.append(md_table(pd.DataFrame(rows)))
        lines.append("")
    lines.append("**Read `min S` as the capacity requirement, not a speed knob.** A stage needs weights for its layers + context KV + 0.8 GB workspace. "
                 "For GLM-5.3-Flash IQ2 a 16 GB card needs 7 stages and a 24 GB card needs 5; V100 32 GB and MI50 32 GB need 3. "
                 "For DeepSeek UD-IQ1 (233 GB file) 16 GB cards need 20 stages, 24 GB cards 14, and 32 GB V100/MI50 need 8. "
                 "These counts include layer granularity: 40 layers split over 16 stages leaves 3-layer stages that no longer fit 16 GB. "
                 "TTFT is the cold prefill time for a 2k prompt; decode is one token at 8k context.")
    lines.append("")
    lines.append("![Target predictions](charts/target_predictions.png)")
    lines.append("")
    lines.append("### Engine and interconnect sensitivity")
    lines.append("")
    rows = []
    for gpu in ("v100_32gb_sxm2", "rtx_3090_24gb", "rtx_4090_24gb"):
        s = min_stages_to_fit(MODELS["glm-5.3-flash"], GPUS[gpu], "IQ2_XXS", "auto", 8192, 2048)
        for eng in ("ggml", "ninfer", "strata"):
            r = target_run("glm-5.3-flash", "IQ2_XXS", s, gpu, engine=eng)
            rows.append({"GPU": GPUS[gpu]["name"], "min S": s, "Engine": eng, "Prefill tok/s": fmt(r["prefill_tps"]), "Decode tok/s/user": fmt(r["decode_tps_per_user"], 1)})
    lines.append("GLM-5.3-Flash IQ2_XXS at each GPU's minimum stage count. Engine effects are learned from much smaller models in this corpus: "
                 "NInfer/Strata rows are concentrated on V100/TITAN/3090/4090, and Strata has only one 4090 study. Treat these as directional what-ifs, not guarantees.")
    lines.append("")
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("")
    rows = []
    s_v = min_stages_to_fit(MODELS["glm-5.3-flash"], GPUS["v100_32gb_sxm2"], "IQ2_XXS", "auto", 8192, 2048)
    for gen, lanes, cross, name in ((3.0, 4, 0, "PCIe 3 x4"), (3.0, 8, 0, "PCIe 3 x8"), (3.0, 16, 0, "PCIe 3 x16"), (3.0, 4, 1, "PCIe 3 x4 + 1 cross-NUMA")):
        r = target_run("glm-5.3-flash", "IQ2_XXS", s_v, "v100_32gb_sxm2", gen=gen, lanes=lanes, cross=cross)
        rows.append({"Link": name, "Prefill tok/s": fmt(r["prefill_tps"]), "Prefill TTFT s": fmt(r["prefill_ttft_s"], 3), "Decode tok/s/user": fmt(r["decode_tps_per_user"], 1)})
    lines.append("Interconnect is a small additive term: only `(S−1)` point-to-point hidden-state transfers occur, never an all-reduce or expert all-to-all. "
                 "For decode, a single token's activation is tiny, so x4 versus x16 is nearly invisible; for a 2k-token prefill chunk, a x4 link is visible "
                 "but secondary to HBM and compute. One cross-NUMA hop adds a fixed latency, so assigning contiguous stages to GPUs on the same NUMA node is worthwhile.")
    lines.append("")
    lines.append(md_table(pd.DataFrame(rows)))
    lines.append("")
    lines.append("### What more stages do to one user")
    lines.append("")
    lines.append("![Pipeline scaling](charts/pipeline_scaling.png)")
    lines.append("")
    lines.append("For a model that already fits (Qwen3.8-27B IQ3_S), adding stages makes both single-user decode and single-user prefill slightly **slower**: "
                 "no overlap is possible with one user, while every extra boundary adds a transfer. The aggregate work is unchanged. "
                 "Stages are therefore a capacity device: use the minimum that fits, place adjacent stages on the same NUMA node, and stop. "
                 "A second concurrent user would be needed before pipeline overlap or microbatching could help throughput, and this study deliberately excludes that case.")
    lines.append("")
    lines.append("## 6. Limitations")
    lines.append("")
    lines.append("- **Target model extrapolation.** Training models top out at 40B; GLM-5.3-Flash is 320B and DeepSeek-V4.1-Flash is 748B. DeepSeek prefill is anchored to one tuned 12×V100 build (scalar efficiency correction); GLM and the GPU ranking at that scale remain unanchored. The anchor's decode uses DSpark and is not used.")
    lines.append("- **1–2 bit data are thin.** IQ1/IQ2/Q2 measurements exist mostly on RTX 3090/4090 and V100; P40/P100/MI50 low-bit behaviour is inferred.")
    lines.append("- **Model descriptors are approximate.** Gemma's local/global pattern, Qwen's hybrid layout, DeepSeek's CED/CSA2 and Qwen Flash-Next's QSA are simplified into effective full/linear/capped-cache terms.")
    lines.append("- **Software moves fast, community labels are noisy.** The corpus is a late-2026 snapshot with one-run reports; quant strings, model variants, KV formats and engine names are normalized heuristically. The 264 llamaperf rows are down-weighted but still add noise.")
    lines.append("- **One user, homogeneous GPUs.** No tensor/expert parallelism, no speculative decoding, no prefix caching, no multi-user batching, and no mixed-GPU stage assignment.")
    lines.append("")
    lines.append("## 7. Reproduce")
    lines.append("")
    lines.append("```bash")
    lines.append("pip install -r inference/requirements.txt")
    lines.append("python3 inference/src/build_gpu_specs.py")
    lines.append("python3 inference/src/fetch_llamaperf.py   # uses cached raw JSON unless --refresh")
    lines.append("python3 inference/src/ingest_llamaperf.py")
    lines.append("python3 inference/src/build_dataset.py")
    lines.append("python3 inference/src/fit_model.py")
    lines.append("python3 inference/src/build_report.py")
    lines.append("python3 inference/src/predict.py --model glm-5.3-flash --quant IQ2_XXS --gpu v100_32gb_sxm2 --stages 3 --prompt-tokens 2048 --context-tokens 8192")
    lines.append("```")
    lines.append("")
    lines.append("Files: `config/` (GPU and model metadata), `data/curated/` (old-GPU reports), `data/raw/` (llm-speed snapshot), "
                 "`data/processed/` (single-user observations, out-of-fold predictions, metrics), `models/efficiency_models.joblib`, `src/` (physics, fitting, reporting, predictor).")
    (INF / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("wrote", INF / "REPORT.md", "and charts")


if __name__ == "__main__":
    main()
