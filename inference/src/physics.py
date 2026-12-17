#!/usr/bin/env python3
"""Physics layer: quantized LLM inference rooflines and pipeline-parallel composition.

Everything is intentionally transparent.  The statistical model in model.py only
learns the fraction of these ceilings that real stacks achieve; it never predicts
tokens/s from scratch.
"""
from __future__ import annotations

import copy
import json
import math
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
INF = ROOT / "inference"
CONFIG = INF / "config"
DATA = INF / "data"

FAMILIES = ["Pascal", "Volta", "Turing", "Ampere", "Ada", "Blackwell", "Vega", "RDNA2", "RDNA3", "RDNA4", "CDNA1", "CDNA2"]
ENGINES = ["ggml", "ninfer", "strata", "other"]


def load_json(name: str) -> Any:
    return json.loads((CONFIG / name).read_text())


def load_gpus() -> dict[str, dict]:
    return {g["sku"]: g for g in load_json("gpu_inference_specs.json")}


def load_models() -> dict[str, dict]:
    return {m["key"]: m for m in load_json("model_specs.json")}


def load_calibration() -> dict:
    p = INF / "models" / "calibration.json"
    return json.loads(p.read_text()) if p.exists() else {}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9.]+", "-", s.lower().replace("_", "-")).strip("-")


def resolve_model(name: str, models: dict[str, dict]) -> str | None:
    label = _norm(name)
    best = None
    for key, spec in models.items():
        candidates = [key] + spec.get("aliases", [])
        for a in candidates:
            an = _norm(a)
            if an and (an == label or an in label or label in an):
                # prefer the longest alias to avoid "qwen3" style accidents
                if best is None or len(an) > best[0]:
                    best = (len(an), key)
    return best[1] if best else None


def resolve_gpu_label(label: str, gpus: dict[str, dict]) -> str | None:
    s = label.strip().lower()
    # multi-GPU labels are not single-GPU observations
    if re.match(r"^\d+x", s) or "2x " in s or "3x " in s:
        return None
    direct = [
        ("rtx 3090 (24gb)", "rtx_3090_24gb"),
        ("rtx 4090 (24gb)", "rtx_4090_24gb"),
        ("rtx a4000 (16gb)", "rtx_a4000_16gb"),
        ("a40 (45gb)", "a40_48gb"),
        ("l40s (45gb)", "l40s_48gb"),
        ("rtx 5090 (32gb)", "rtx_5090_32gb"),
        ("rtx 5080 (16gb)", "rtx_5080_16gb"),
        ("rtx a5000", "rtx_a5000_24gb"),
        ("rtx 6000 ada", "rtx_6000_ada_48gb"),
    ]
    for prefix, sku in direct:
        if s.startswith(prefix) and sku in gpus:
            return sku
    return None


# ---------------------------------------------------------------------------
# Quantization
# ---------------------------------------------------------------------------
# Ordered: more specific patterns first.  Values are effective bits per stored
# weight including typical scales/zeros/metadata, not nominal bit width.
QUANT_RULES: list[tuple[str, float]] = [
    (r"^bf16$|^bfloat16$|^f16$|^fp16$", 16.0),
    (r"mxfp8|nvfp8|^fp8|w8a8|^q8", 8.5),
    (r"^q6|iq6", 6.6),
    (r"^q5|ud-q5|iq5", 5.6),
    (r"q4_k_m|q4_k_xl|ud-q4_k|^q4_k", 4.8),
    (r"q4_0|q4_1|^q4$|4bit|iq4|q4_k_s", 4.5),
    (r"mxfp4|nvfp4|^fp4|w4a4|w4a16", 4.25),
    (r"q3_k_xl|ud-q3|q3_k_m|q3_k", 3.9),
    (r"iq3_s|iq3_xs|iq3_xxs|q3_0", 3.45),
    (r"q2_k|iq2_m|q2_0|^q2", 2.7),
    (r"iq2_xs|iq2_xxs|ud-iq2", 2.35),
    (r"^iq1|^q1", 1.8),
    (r"^t2$|ternary", 2.0),
    (r"q6_k", 6.6),
    (r"q5_k", 5.6),
    (r"q8_0", 8.5),
]
QUANT_LABELS = [
    ("T2", 2.0), ("UD-IQ1_S", 2.5), ("IQ1_S", 1.8), ("IQ1_M", 1.9), ("IQ2_XXS", 2.2), ("IQ2_XS", 2.4),
    ("IQ2_M", 2.7), ("Q2_K", 2.9), ("Q2_0", 2.4), ("UD-Q2_K_XL", 2.8), ("Q3_K_S", 3.4),
    ("IQ3_XXS", 3.1), ("IQ3_XS", 3.4), ("IQ3_S", 3.5), ("IQ3_M", 3.7), ("Q3_K_M", 3.9),
    ("Q3_K_XL", 4.0), ("UD-Q3_K_XL", 4.0), ("UD-Q3_K_M", 3.9), ("IQ4_XS", 4.3), ("IQ4_NL", 4.5),
    ("Q4_0", 4.5), ("Q4_K_S", 4.6), ("Q4_K_M", 4.8), ("UD-Q4_K_XL", 4.8), ("Q4_K_XL", 4.8),
    ("MXFP4", 4.25), ("NVFP4", 4.25), ("FP4", 4.25), ("Q5_K_M", 5.6), ("Q5_K_XL", 5.7),
    ("Q6_K", 6.6), ("Q8_0", 8.5), ("MXFP8", 8.5), ("FP8", 8.5), ("BF16", 16.0),
]


def quant_bpw(quant: str) -> float:
    q = quant.strip().lower()
    compact = re.sub(r"[^a-z0-9.]+", "", q)
    # exact-ish table first
    for label, bpw in QUANT_LABELS:
        if re.sub(r"[^a-z0-9.]+", "", label.lower()) == compact:
            return bpw
    for pat, bpw in QUANT_RULES:
        if re.search(pat, q):
            return bpw
    m = re.search(r"(\d+(?:\.\d+)?)\s*bit", q)
    if m:
        return float(m.group(1)) + 0.5
    raise ValueError(f"unknown quantization: {quant!r}")


KV_SCALE_RULES = [
    (r"bf16|f16|fp16|^1\.?0?$", 1.0),
    (r"q8|fp8|int8|rk8", 0.53),
    (r"q4|fp4|rk4|int4", 0.28),
    (r"auto|default|unknown|^$", 0.50),
]


def kv_scale(kv_quant: str | None) -> float:
    q = (kv_quant or "auto").strip().lower()
    for pat, val in KV_SCALE_RULES:
        if re.search(pat, q):
            return val
    return 0.5


# ---------------------------------------------------------------------------
# Model view and roofline
# ---------------------------------------------------------------------------
def scaled_model(model: dict, fraction: float = 1.0) -> dict:
    """A contiguous layer subset occupying `fraction` of the model."""
    if abs(fraction - 1.0) < 1e-12:
        return model
    m = copy.deepcopy(model)
    for k in ("total_params_b", "active_params_decode_b", "active_params_prefill_b"):
        m[k] = float(m[k]) * fraction
    a = m["attention"]
    a["full_layers"] = a["full_layers"] * fraction
    a["linear_layers"] = a["linear_layers"] * fraction
    a["kv_bytes_per_token_bf16"] = a["kv_bytes_per_token_bf16"] * fraction
    a["recurrent_state_bytes"] = a["recurrent_state_bytes"] * fraction
    m["_fraction"] = fraction
    return m


def _attn_flops_per_token(m: dict, context_tokens: float, kv_read_cap: int | None, prefill: bool) -> float:
    a = m["attention"]
    full_layers = float(a["full_layers"])
    linear_layers = float(a["linear_layers"])
    q = float(a["full_q_heads_per_layer"]) * float(a["full_head_dim"])
    cap = kv_read_cap if kv_read_cap is not None else float("inf")
    L = max(float(context_tokens), 1.0)
    if prefill:
        # average causal context seen by a token in a prompt of length L
        if L <= cap:
            leff = L / 2.0
        else:
            leff = cap - (cap * cap) / (2.0 * L)
        full_flops = 4.0 * full_layers * q * leff
    else:
        leff = min(L, cap)
        full_flops = 4.0 * full_layers * q * leff
    linear_flops = 4.0 * linear_layers * float(a["linear_heads_per_layer"]) * float(a["linear_key_dim"]) * float(a["linear_value_dim"])
    return max(full_flops + linear_flops, 0.0)


def model_metrics(
    model: dict,
    gpu: dict,
    quant: str,
    kv_quant: str = "auto",
    prompt_tokens: float = 512,
    context_tokens: float = 0,
    batch: int = 1,
    prefill_tokens: float | None = None,
) -> dict:
    """Compute weight/KV bytes, FLOPs, and physical ceilings for one GPU.

    `prefill_tokens` is the prompt size for a prefill roofline and defaults to
    `prompt_tokens`.
    """
    bpw = quant_bpw(quant)
    bw = float(gpu["bandwidth_gbs"]) * 1e9  # bytes/s
    p = float(gpu["quant_compute_tflops"]) * 1e12  # FLOP/s
    total_w = float(model["total_params_b"]) * 1e9 * bpw / 8.0
    active_pre_w = float(model["active_params_prefill_b"]) * 1e9 * bpw / 8.0
    active_dec_w = float(model["active_params_decode_b"]) * 1e9 * bpw / 8.0
    a = model["attention"]
    ks = kv_scale(kv_quant)
    kv_per_token = float(a["kv_bytes_per_token_bf16"]) * ks
    state = float(a["recurrent_state_bytes"])
    # A cap is a read cap (sparse/top-k or sliding window).  For capacity we
    # still charge the full context except for explicit sliding-window models.
    cap = a.get("kv_read_cap_tokens")
    dec_ctx = max(float(context_tokens or 0), float(prompt_tokens or 0))
    dec_ctx_effective = min(dec_ctx, float(cap)) if cap else dec_ctx
    kv_read = kv_per_token * dec_ctx_effective + state

    # ---- decode (total output tokens/s for the batch, and per-user rate) ----
    attn_dec = _attn_flops_per_token(model, dec_ctx, cap, prefill=False)
    flops_token_dec = 2.0 * float(model["active_params_decode_b"]) * 1e9 + attn_dec
    dec_bytes = active_dec_w + batch * kv_read
    t_mem_dec = dec_bytes / bw
    t_comp_dec = batch * flops_token_dec / p
    t_dec = max(t_mem_dec, t_comp_dec)
    decode_ceiling_total = batch / t_dec
    decode_ceiling_user = 1.0 / t_dec

    # ---- prefill ----
    L = float(prefill_tokens if prefill_tokens is not None else prompt_tokens)
    attn_pre = _attn_flops_per_token(model, L, cap, prefill=True)
    flops_token_pre = 2.0 * float(model["active_params_prefill_b"]) * 1e9 + attn_pre
    touched_w = min(total_w, active_pre_w * max(L, 1.0))
    kv_write = L * kv_per_token
    # activation/HBM traffic is tiny compared with weights; only include a
    # per-token hidden-state read/write allowance (two hidden vectors/token).
    act_per_token = 4.0 * float(model["hidden_size"])
    pre_bytes = touched_w + kv_write + L * act_per_token
    pre_mem_tps = L * bw / max(pre_bytes, 1.0)
    pre_comp_tps = p / max(flops_token_pre, 1.0)
    prefill_ceiling = min(pre_mem_tps, pre_comp_tps)
    prefill_bound = "compute" if pre_comp_tps <= pre_mem_tps else "memory"
    decode_bound = "memory" if t_mem_dec >= t_comp_dec else "compute"

    return {
        "bpw": bpw, "kv_scale": ks, "total_weight_bytes": total_w,
        "active_weight_bytes_decode": active_dec_w, "active_weight_bytes_prefill": active_pre_w,
        "kv_bytes_per_token_effective": kv_per_token, "kv_read_bytes_per_token": kv_read,
        "recurrent_state_bytes": state, "decode_context_tokens": dec_ctx_effective,
        "decode_bytes_per_step": dec_bytes, "decode_flops_per_token": flops_token_dec,
        "decode_ceiling_total_tps": decode_ceiling_total, "decode_ceiling_user_tps": decode_ceiling_user,
        "decode_bound": decode_bound,
        "prefill_touched_weight_bytes": touched_w, "prefill_bytes": pre_bytes,
        "prefill_flops_per_token": flops_token_pre,
        "prefill_ceiling_tps": prefill_ceiling, "prefill_bound": prefill_bound,
        "prefill_ttft_ceiling_s": L / prefill_ceiling if prefill_ceiling > 0 else float("inf"),
        "attn_flops_per_token_prefill": attn_pre, "attn_flops_per_token_decode": attn_dec,
        "kv_growth_pct": 100.0 * kv_per_token * dec_ctx_effective / max(dec_bytes, 1.0),
    }


def capacity_fit(model: dict, gpu: dict, quant: str, kv_quant: str, context_tokens: float, batch: int = 1, overhead_gb: float = 0.8) -> dict:
    bpw = quant_bpw(quant)
    weights_gb = float(model["total_params_b"]) * 1e9 * bpw / 8.0 / 1e9
    a = model["attention"]
    ks = kv_scale(kv_quant)
    ctx = float(context_tokens or 0)
    kv_per_tok = float(a["kv_bytes_per_token_bf16"]) * ks
    # sparse attention caches still grow with context; sliding-window caps do not.
    # Our target specs use cap for read; charge full context (conservative) here.
    kv_gb = kv_per_tok * ctx * batch / 1e9 + float(a["recurrent_state_bytes"]) * batch / 1e9
    need = weights_gb + kv_gb + overhead_gb
    vram = float(gpu["vram_gb"])
    return {"weights_gb": weights_gb, "kv_gb": kv_gb, "need_gb": need, "vram_gb": vram, "fits": need <= vram}


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------
def feature_dict(
    model: dict,
    gpu: dict,
    quant: str,
    kv_quant: str,
    engine: str,
    prompt_tokens: float,
    context_tokens: float,
    batch: int,
    workload: str,
) -> tuple[dict[str, float], dict]:
    met = model_metrics(model, gpu, quant, kv_quant, prompt_tokens, context_tokens, batch)
    a = model["attention"]
    bpw = met["bpw"]
    full_frac = float(a["full_layers"]) / max(float(a["full_layers"]) + float(a["linear_layers"]), 1e-9)
    active = met["active_weight_bytes_prefill"] if workload == "prefill" else met["active_weight_bytes_decode"]
    if workload == "prefill":
        kv_read_equiv = float(a["kv_bytes_per_token_bf16"]) * met["kv_scale"] * max(float(prompt_tokens), 1.0)
        tokens = met["prefill_flops_per_token"]
        attn_share = met["attn_flops_per_token_prefill"] / max(tokens, 1.0)
        weight_ratio = (kv_read_equiv + float(a["recurrent_state_bytes"])) / max(active, 1.0)
        job_size = max(float(prompt_tokens), 1.0)
    else:
        kv_read_equiv = met["kv_read_bytes_per_token"]
        tokens = met["decode_flops_per_token"] / max(batch, 1)
        attn_share = (tokens - 2.0 * float(model["active_params_decode_b"]) * 1e9) / max(tokens, 1.0)
        weight_ratio = batch * met["kv_read_bytes_per_token"] / max(active, 1.0)
        job_size = float(batch)
    ridge = (float(gpu["quant_compute_tflops"]) * 1e12) / (float(gpu["bandwidth_gbs"]) * 1e9)
    f: dict[str, float] = {
        "log_bw": math.log(float(gpu["bandwidth_gbs"])),
        "log_compute": math.log(float(gpu["quant_compute_tflops"])),
        "log_ridge": math.log(max(ridge, 1e-6)),
        "log_active_bytes": math.log(max(active, 1.0)),
        "log_total_bytes": math.log(max(met["total_weight_bytes"], 1.0)),
        "active_fraction": float(model["active_params_decode_b"]) / max(float(model["total_params_b"]), 1e-9),
        "log_kv_bytes_per_token": math.log1p(float(a["kv_bytes_per_token_bf16"]) * met["kv_scale"]),
        "log_context": math.log1p(max(float(context_tokens or 0), float(prompt_tokens or 0))),
        "log_prompt_tokens": math.log1p(max(float(prompt_tokens or 0), 1.0)),
        "log_batch": math.log1p(max(batch - 1, 0)),
        "log_job_size": math.log(max(job_size, 1.0)),
        "full_attention_fraction": full_frac,
        "log_recurrent_state": math.log1p(float(a["recurrent_state_bytes"])),
        "log_bpw": math.log(bpw),
        "moe": 1.0 if model.get("moe") else 0.0,
        "log_weight_kv_ratio": math.log(max(weight_ratio, 1e-9)),
        "attention_flop_share": min(max(attn_share, 0.0), 1.0),
        "log_attn_flops_per_token": math.log1p(met["attn_flops_per_token_prefill"] if workload == "prefill" else met["attn_flops_per_token_decode"]),
    }
    for e in ENGINES:
        f[f"engine_{e}"] = 1.0 if engine == e else 0.0
    fam = gpu.get("gpu_family", "other")
    for fam_name in FAMILIES:
        f[f"family_{fam_name}"] = 1.0 if fam == fam_name else 0.0
    return f, met


def feature_names() -> list[str]:
    # deterministic key order
    dummy_model = {
        "total_params_b": 10.0, "active_params_decode_b": 10.0, "active_params_prefill_b": 10.0,
        "layers": 10, "hidden_size": 4096, "moe": False,
        "attention": {"full_layers": 10, "linear_layers": 0, "full_q_heads_per_layer": 8, "full_head_dim": 128,
                      "kv_bytes_per_token_bf16": 1024, "kv_read_cap_tokens": None, "linear_heads_per_layer": 0,
                      "linear_key_dim": 0, "linear_value_dim": 0, "recurrent_state_bytes": 0},
    }
    g = {"bandwidth_gbs": 100, "quant_compute_tflops": 10, "gpu_family": "Ampere"}
    f, _ = feature_dict(dummy_model, g, "Q4_K_M", "bf16", "ggml", 512, 0, 1, "decode")
    return list(f.keys())


# ---------------------------------------------------------------------------
# Pipeline parallelism
# ---------------------------------------------------------------------------
def stage_fractions(layers: int, stages: int) -> list[float]:
    """Contiguous layer partition as equal as possible in layer count."""
    if stages < 1:
        raise ValueError("stages must be >= 1")
    if stages > layers:
        raise ValueError(f"pure pipeline parallelism cannot use {stages} stages for {layers} layers")
    base, rem = divmod(layers, stages)
    counts = [base + (1 if i < rem else 0) for i in range(stages)]
    return [c / layers for c in counts]


def p2p_time(tokens: int, model: dict, pcie_gen: float, pcie_lanes: int, cross_numa: bool = False, act_bytes: float = 2.0) -> dict:
    # PCIe per-lane encoded bandwidth (GB/s), one direction: ~0.985 GB/s per lane for Gen3
    per_lane = {3.0: 0.985, 4.0: 1.97, 5.0: 3.94}.get(float(pcie_gen), 0.985)
    bw_gbs = per_lane * pcie_lanes * 0.8  # achievable fraction
    nbytes = tokens * float(model["hidden_size"]) * act_bytes
    base_us = 4.0  # fixed launch/handoff cost in microseconds
    if cross_numa:
        base_us += 12.0
    transfer_us = (nbytes / (bw_gbs * 1e9)) * 1e6
    return {"bytes": nbytes, "bw_gbs": bw_gbs, "time_s": (transfer_us + base_us) * 1e-6, "latency_us": transfer_us + base_us}


def pipeline_predict(
    model: dict,
    gpu: dict,
    quant: str,
    kv_quant: str,
    engine: str,
    stages: int,
    prompt_tokens: int,
    context_tokens: int,
    eta_models: dict | None = None,
    pcie_gen: float = 3.0,
    pcie_lanes: int = 16,
    cross_numa_boundaries: int = 0,
    calibration: dict | None = None,
) -> dict:
    """Single-user pipeline predictor (one GPU per stage, no TP/EP).

    With one user there are no concurrent microbatches to overlap.  Every token
    traverses all stages in series, so stage times add.  A pipeline therefore
    buys VRAM capacity, not throughput: adding stages only adds the P2P hop at
    each new boundary.  Prefill processes the whole prompt at each stage in
    turn; decode processes one token per stage in turn.
    """
    fracs = stage_fractions(int(model["layers"]), stages)
    if eta_models:
        eta_p = eta_models["prefill"].predict_one(
            feature_dict(model, gpu, quant, kv_quant, engine, prompt_tokens, prompt_tokens, 1, "prefill")[0]
        )
        eta_d = eta_models["decode"].predict_one(
            feature_dict(model, gpu, quant, kv_quant, engine, prompt_tokens, context_tokens, 1, "decode")[0]
        )
    else:
        eta_p = eta_d = 1.0

    calibration_applied = None
    if calibration and eta_models:
        cal = calibration.get("prefill", {}).get(model.get("key", ""))
        if cal:
            # Large-model extrapolation correction.  The model trained on
            # <=40B data underpredicts 748B MoE prefill and its prompt-length
            # trend is unreliable.  Pin the *reference* V100/ggml efficiency to
            # the directly measured 12xV100 anchor curve, and carry other
            # GPUs/engines through the model's relative efficiency at that
            # prompt length.  No GPU can exceed the observed anchor envelope.
            rows = cal.get("rows") or []
            if rows:
                xs = [math.log(max(float(r["prompt_tokens"]), 1.0)) for r in rows]
                base_ys = [math.log(max(float(r["base_model_eta"]), 1e-6)) for r in rows]
                obs_ys = [math.log(max(float(r["observed_eta"]), 1e-6)) for r in rows]
                order = sorted(range(len(xs)), key=lambda i: xs[i])
                xs = [xs[i] for i in order]; base_ys = [base_ys[i] for i in order]; obs_ys = [obs_ys[i] for i in order]
                x = min(max(math.log(max(float(prompt_tokens), 1.0)), xs[0]), xs[-1])
                def interp(xv, ys):
                    for j in range(len(xs) - 1):
                        if xs[j] <= xv <= xs[j + 1]:
                            w = (xv - xs[j]) / max(xs[j + 1] - xs[j], 1e-12)
                            return ys[j] * (1 - w) + ys[j + 1] * w
                    return ys[-1]
                base_ref = math.exp(interp(x, base_ys))
                obs_ref = math.exp(interp(x, obs_ys))
                eta_p = min(eta_p * (obs_ref / max(base_ref, 1e-9)), float(cal["eta_cap"]))
                calibration_applied = {
                    "prefill_anchor_observed_eta": obs_ref, "prefill_anchor_base_eta": base_ref,
                    "prefill_relative_scale": obs_ref / max(base_ref, 1e-9), "prefill_eta_cap": float(cal["eta_cap"]),
                }

    # ---------- prefill: the single prompt traverses stage 0, 1, ... in order ----------
    pre_times = []
    for i, frac in enumerate(fracs):
        sm = scaled_model(model, frac)
        cross = i < cross_numa_boundaries
        met_p = model_metrics(sm, gpu, quant, kv_quant, prompt_tokens, prompt_tokens, 1, prefill_tokens=prompt_tokens)
        t = prompt_tokens / max(met_p["prefill_ceiling_tps"] * eta_p, 1e-9)
        if i < stages - 1:
            t += p2p_time(prompt_tokens, model, pcie_gen, pcie_lanes, cross_numa=cross)["time_s"]
        pre_times.append(t)
    pre_makespan = sum(pre_times)
    prefill_tps_total = prompt_tokens / pre_makespan
    prefill_ttft = pre_makespan

    # ---------- decode: one token traverses stage 0, 1, ... in order ----------
    dec_times_by_m = []
    for i, frac in enumerate(fracs):
        sm = scaled_model(model, frac)
        cross = i < cross_numa_boundaries
        met_d = model_metrics(sm, gpu, quant, kv_quant, prompt_tokens, context_tokens, 1)
        t_dec_stage = 1.0 / max(met_d["decode_ceiling_user_tps"] * eta_d, 1e-9)
        if i < stages - 1:
            t_dec_stage += p2p_time(1, model, pcie_gen, pcie_lanes, cross_numa=cross)["time_s"]
        dec_times_by_m.append(t_dec_stage)

    decode_step_time = sum(dec_times_by_m)
    decode_tps_total = 1.0 / decode_step_time
    per_user = decode_tps_total  # one user
    weights_gb = float(model["total_params_b"]) * 1e9 * quant_bpw(quant) / 8.0 / 1e9
    total_cap = float(gpu["vram_gb"]) * stages
    stage_needs = []
    for frac in fracs:
        c = capacity_fit(scaled_model(model, frac), gpu, quant, kv_quant, max(context_tokens, prompt_tokens), batch=1)
        stage_needs.append(c)
    fits_all_stages = all(c["fits"] for c in stage_needs)
    max_stage_need = max(c["need_gb"] for c in stage_needs)
    return {
        "stages": stages, "stage_fractions": fracs,
        "stage_eta_prefill": [eta_p] * stages, "stage_eta_decode": [eta_d] * stages,
        "prefill_stage_times_s": pre_times, "prefill_makespan_s": pre_makespan,
        "prefill_tps": prefill_tps_total, "prefill_ttft_s": prefill_ttft,
        "decode_stage_times_s": dec_times_by_m, "decode_step_time_s": decode_step_time,
        "decode_tps_total": decode_tps_total, "decode_tps_per_user": per_user,
        "decode_ms_per_token_per_user": 1000.0 / max(per_user, 1e-12),
        "weights_gb": weights_gb, "aggregate_vram_gb": total_cap,
        "fits_all_stages_at_context": fits_all_stages,
        "fits_aggregate_weights": weights_gb <= total_cap * 0.98,
        "max_stage_need_gb": max_stage_need, "stage_vram_gb": float(gpu["vram_gb"]),
        "pcie": {"gen": pcie_gen, "lanes": pcie_lanes, "cross_numa_boundaries": cross_numa_boundaries},
        "calibration_applied": calibration_applied,
    }
