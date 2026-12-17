#!/usr/bin/env python3
"""Build the used-GPU gaming value analysis for London (eBay UK price snapshot).

Reads:
  config/gpu_specs.json                    (shared with the parent LLM study)
  config/gaming_benchmarks.json            (per-SKU benchmark mapping, proxies, caveats)
  data/curated/toms_hardware_*.csv         (Tom's Hardware GPU hierarchy tables)
  data/processed/price_summary_by_sku.csv  (consumer-card eBay UK aggregate snapshot, 15-17 Dec 2026)

Writes:
  data/processed/gpu_gaming_comparison.csv / .xlsx
  data/processed/gpu_gaming_comparison_main.csv
  data/processed/gpu_gaming_comparison_low_sample.csv
  data/processed/benchmark_fit_summary.json
  charts/*.png
  REPORT.md
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
CURATED = ROOT / "data" / "curated"
PROC = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
REPORT = ROOT / "REPORT.md"
SNAPSHOT = "15–17 December 2026"
BENCH_UPDATED = "18 November 2026"
BENCH_ACCESSED = "17 December 2026"

SHORT = {
    "radeon_vii_16gb": "Radeon VII 16GB",
    "rx_6800_16gb": "RX 6800 16GB",
    "rx_6800_xt_16gb": "RX 6800 XT 16GB",
    "rx_6900_xt_16gb": "RX 6900 XT 16GB",
    "rx_9060_xt_16gb": "RX 9060 XT 16GB",
    "rx_6950_xt_16gb": "RX 6950 XT 16GB",
    "rx_7800_xt_16gb": "RX 7800 XT 16GB",
    "rx_9070_16gb": "RX 9070 16GB",
    "rx_7900_xt_20gb": "RX 7900 XT 20GB",
    "rx_9070_xt_16gb": "RX 9070 XT 16GB",
    "titan_rtx_24gb": "Titan RTX 24GB",
    "rtx_4060_ti_16gb": "RTX 4060 Ti 16GB",
    "rtx_4070_ti_super_16gb": "RTX 4070 Ti SUPER 16GB",
    "rtx_4080_16gb": "RTX 4080 16GB",
    "rx_7900_xtx_24gb": "RX 7900 XTX 24GB",
    "rtx_3090_24gb": "RTX 3090 24GB",
    "rtx_4080_super_16gb": "RTX 4080 SUPER 16GB",
    "rtx_5070_ti_16gb": "RTX 5070 Ti 16GB",
    "rtx_3090_ti_24gb": "RTX 3090 Ti 24GB",
    "rtx_5080_16gb": "RTX 5080 16GB",
    "rtx_4090_24gb": "RTX 4090 24GB",
    "rtx_4090_48gb_modded": "RTX 4090 48GB (modded)",
    "rtx_5090_32gb": "RTX 5090 32GB",
    "rtx_5060_ti_16gb": "RTX 5060 Ti 16GB",
    "gtx_1070_ti": "GTX 1070 Ti 8GB",
    "gtx_1660_super": "GTX 1660 SUPER 6GB",
    "gtx_1660_ti": "GTX 1660 Ti 6GB",
    "gtx_1080": "GTX 1080 8GB",
    "gtx_1080_ti": "GTX 1080 Ti 11GB",
    "rtx_2060": "RTX 2060 6/12GB",
    "rtx_2060_super": "RTX 2060 SUPER 8GB",
    "rtx_2070": "RTX 2070 8GB",
    "rtx_2070_super": "RTX 2070 SUPER 8GB",
    "rtx_2080": "RTX 2080 8GB",
    "rtx_2080_super": "RTX 2080 SUPER 8GB",
    "rtx_2080_ti": "RTX 2080 Ti 11GB",
    "rtx_3050": "RTX 3050 8GB",
    "rtx_3060_12gb": "RTX 3060 12GB",
    "rtx_3060_ti": "RTX 3060 Ti 8GB",
    "rtx_3070": "RTX 3070 8GB",
    "rtx_3070_ti": "RTX 3070 Ti 8GB",
    "rtx_3080": "RTX 3080 10/12GB",
    "rtx_3080_ti": "RTX 3080 Ti 12GB",
    "rtx_4060": "RTX 4060 8GB",
    "rtx_4060_ti_8gb": "RTX 4060 Ti 8GB",
    "rtx_4070": "RTX 4070 12GB",
    "rtx_4070_super": "RTX 4070 SUPER 12GB",
    "rtx_4070_ti": "RTX 4070 Ti 12GB",
    "rtx_5050": "RTX 5050 8GB",
    "rtx_5060": "RTX 5060 8GB",
    "rtx_5060_ti_8gb": "RTX 5060 Ti 8GB",
    "rtx_5070": "RTX 5070 12GB",
    "rx_vega_56": "RX Vega 56 8GB",
    "rx_vega_64": "RX Vega 64 8GB",
    "rx_5600_xt": "RX 5600 XT 6GB",
    "rx_5700": "RX 5700 8GB",
    "rx_5700_xt": "RX 5700 XT 8GB",
    "rx_6600": "RX 6600 8GB",
    "rx_6600_xt": "RX 6600 XT 8GB",
    "rx_6650_xt": "RX 6650 XT 8GB",
    "rx_6700_xt": "RX 6700 XT 12GB",
    "rx_6750_xt": "RX 6750 XT 12GB",
    "rx_7600": "RX 7600 8GB",
    "rx_7600_xt": "RX 7600 XT 16GB",
    "rx_7700_xt": "RX 7700 XT 12GB",
    "rx_7900_gre": "RX 7900 GRE 16GB",
    "rx_9060_xt_8gb": "RX 9060 XT 8GB",
    "rx_9070_gre": "RX 9070 GRE 12GB",
    "titan_xp_12gb": "Titan Xp 12GB",
    "titan_x_pascal_12gb": "Titan X Pascal 12GB",
}
COLORS = {"NVIDIA": "#5b8c00", "AMD": "#d62839"}
SCENARIOS = [
    ("1080p", "idx_1080p", "value_1080p", "1080p Ultra raster"),
    ("1440p", "idx_1440p", "value_1440p", "1440p Ultra raster"),
    ("4k", "idx_4k", "value_4k", "4K Ultra raster"),
    ("rt_1440p", "idx_rt_1440p", "value_rt_1440p", "1440p Ultra ray tracing"),
    ("competitive_1080p", "idx_competitive_1080p", "value_competitive_1080p", "Competitive 1080p (Medium, modeled)"),
]


def norm_name(value: str) -> str:
    return (
        str(value)
        .replace("GeForce ", "")
        .replace("Radeon ", "")
        .replace("Nvidia ", "")
        .strip()
    )


def load_benchmarks() -> dict[str, pd.DataFrame]:
    files = {
        "cur_raster": "toms_hardware_2026_raster.csv",
        "cur_rt": "toms_hardware_2026_rt.csv",
        "leg_raster": "toms_hardware_2022_2024_raster.csv",
        "leg_rt": "toms_hardware_2022_2024_rt.csv",
    }
    out = {}
    for key, filename in files.items():
        df = pd.read_csv(CURATED / filename)
        df["key"] = df["gpu_name"].map(norm_name)
        out[key] = df
    return out


def fit_quadratic(x: np.ndarray, y: np.ndarray) -> dict:
    coeff = np.polyfit(x, y, 2)
    pred = np.polyval(coeff, x)
    return {
        "coeff": [float(c) for c in coeff],
        "n": int(len(x)),
        "mae": float(np.abs(pred - y).mean()),
        "max_abs_error": float(np.abs(pred - y).max()),
    }


def compute_fits(bench: dict[str, pd.DataFrame]) -> dict:
    fits = {"raster": {}, "rt": {}, "competitive": {}, "impute": {}}

    # Raster: legacy 2022-24 percentages -> 2026 percentages (both normalised to their
    # suite's flagship = 100), using cards present in both tables.
    overlap = bench["cur_raster"].merge(bench["leg_raster"], on="key", suffixes=("_cur", "_leg"))
    for res in ["1080p", "1440p", "4k"]:
        col_cur, col_leg = f"raster_{res}_pct_cur", f"raster_{res}_pct_leg"
        d = overlap.dropna(subset=[col_cur, col_leg])
        fits["raster"][res] = fit_quadratic(d[col_leg].to_numpy(float), d[col_cur].to_numpy(float))

    # Ray tracing: same approach using the two RT tables.
    overlap_rt = bench["cur_rt"].merge(bench["leg_rt"], on="key", suffixes=("_cur", "_leg"))
    for res in ["1080p", "1440p", "4k"]:
        col_cur, col_leg = f"rt_{res}_pct_cur", f"rt_{res}_pct_leg"
        d = overlap_rt.dropna(subset=[col_cur, col_leg])
        fits["rt"][res] = fit_quadratic(d[col_leg].to_numpy(float), d[col_cur].to_numpy(float))

    # Legacy tables omit 4K raster for several 6-8GB cards and omit RT 1440p for RTX 2060.
    # Fit those missing legacy cells from the lower resolution, then bridge to 2026 scale.
    d_r4k = bench["leg_raster"].dropna(subset=["raster_1440p_pct", "raster_4k_pct"])
    fits["impute"]["raster_4k_from_1440p"] = fit_quadratic(
        d_r4k["raster_1440p_pct"].to_numpy(float), d_r4k["raster_4k_pct"].to_numpy(float)
    )
    d_rt1440 = bench["leg_rt"].dropna(subset=["rt_1080p_pct", "rt_1440p_pct"])
    fits["impute"]["rt_1440p_from_1080p"] = fit_quadratic(
        d_rt1440["rt_1080p_pct"].to_numpy(float), d_rt1440["rt_1440p_pct"].to_numpy(float)
    )

    # Competitive 1080p proxy: Tom's 1080p Medium is CPU-limited relative to 1080p Ultra.
    # Fit legacy Medium as a function of legacy Ultra, then use the inverse of the
    # legacy->current 1080p bridge to map 2026-only cards back to legacy-equivalent Ultra.
    leg = bench["leg_raster"].dropna(subset=["raster_1080p_pct", "raster_1080p_medium_pct"]).copy()
    leg = leg[(leg["raster_1080p_pct"] > 0) & (leg["raster_1080p_medium_pct"] > 0)]
    f_med = np.polyfit(
        leg["raster_1080p_pct"].to_numpy(float),
        leg["raster_1080p_medium_pct"].to_numpy(float),
        2,
    )
    pred_med = np.polyval(f_med, leg["raster_1080p_pct"].to_numpy(float))
    xs = np.linspace(1, 140, 28000)
    ys = np.polyval(fits["raster"]["1080p"]["coeff"], xs)
    # Keep the monotonic part of the legacy->current curve.
    mono_mask = np.concatenate([[True], np.diff(ys) > 0])
    xs_mono, ys_mono = xs[mono_mask], ys[mono_mask]

    def inv_legacy_ultra(idx_current: float) -> float:
        if pd.isna(idx_current):
            return np.nan
        if idx_current <= ys_mono[0]:
            return float(xs_mono[0])
        if idx_current >= ys_mono[-1]:
            # Linear extrapolation from the last two points.
            slope = (ys_mono[-1] - ys_mono[-2]) / (xs_mono[-1] - xs_mono[-2])
            return float(xs_mono[-1] + (idx_current - ys_mono[-1]) / slope)
        return float(np.interp(idx_current, ys_mono, xs_mono))

    x5090_legacy_equiv = inv_legacy_ultra(100.0)
    med5090 = float(np.polyval(f_med, x5090_legacy_equiv))
    fits["competitive"] = {
        "medium_vs_ultra_coeff": [float(c) for c in f_med],
        "n": int(len(leg)),
        "mae": float(np.abs(pred_med - leg["raster_1080p_medium_pct"].to_numpy(float)).mean()),
        "max_abs_error": float(np.abs(pred_med - leg["raster_1080p_medium_pct"].to_numpy(float)).max()),
        "x5090_legacy_equiv_1080p_ultra": float(x5090_legacy_equiv),
        "predicted_5090_medium_pct_on_4090_scale": float(med5090),
    }
    return fits


def score_target(
    target: str,
    bench: dict[str, pd.DataFrame],
    fits: dict,
    cfg_rt_supported: bool | None,
) -> dict:
    key = norm_name(target)
    cur_r = bench["cur_raster"].set_index("key")
    leg_r = bench["leg_raster"].set_index("key")
    cur_rt = bench["cur_rt"].set_index("key")
    leg_rt = bench["leg_rt"].set_index("key")

    out: dict = {}
    out["fps_1080p"] = np.nan
    out["fps_1440p"] = np.nan
    out["fps_4k"] = np.nan
    out["fps_rt_1080p"] = np.nan
    out["fps_rt_1440p"] = np.nan
    out["fps_rt_4k"] = np.nan
    out["raster_era"] = None
    out["rt_era"] = None
    out["raster_4k_imputed"] = False
    out["rt_1440p_imputed"] = False

    if key in cur_r.index:
        r = cur_r.loc[key]
        out["idx_1080p"] = float(r["raster_1080p_pct"])
        out["idx_1440p"] = float(r["raster_1440p_pct"])
        out["idx_4k"] = float(r["raster_4k_pct"])
        out["fps_1080p"] = float(r["raster_1080p_fps"]) if pd.notna(r["raster_1080p_fps"]) else np.nan
        out["fps_1440p"] = float(r["raster_1440p_fps"]) if pd.notna(r["raster_1440p_fps"]) else np.nan
        out["fps_4k"] = float(r["raster_4k_fps"]) if pd.notna(r["raster_4k_fps"]) else np.nan
        out["raster_era"] = "2026"
    elif key in leg_r.index:
        r = leg_r.loc[key]
        out["idx_1080p"] = float(np.polyval(fits["raster"]["1080p"]["coeff"], r["raster_1080p_pct"])) if pd.notna(r["raster_1080p_pct"]) else np.nan
        out["idx_1440p"] = float(np.polyval(fits["raster"]["1440p"]["coeff"], r["raster_1440p_pct"])) if pd.notna(r["raster_1440p_pct"]) else np.nan
        raw_4k = r["raster_4k_pct"]
        if pd.isna(raw_4k) and pd.notna(r["raster_1440p_pct"]):
            raw_4k = float(np.polyval(fits["impute"]["raster_4k_from_1440p"]["coeff"], r["raster_1440p_pct"]))
            out["raster_4k_imputed"] = True
        out["idx_4k"] = float(np.polyval(fits["raster"]["4k"]["coeff"], raw_4k)) if pd.notna(raw_4k) else np.nan
        out["raster_era"] = "2022-24 bridged"
    else:
        raise KeyError(f"No raster benchmark row for target {target!r}")

    # Ray tracing
    rt_available = (cfg_rt_supported is not False) and (key in cur_rt.index or key in leg_rt.index)
    if cfg_rt_supported is False:
        rt_available = False
    if rt_available and key in cur_rt.index:
        r = cur_rt.loc[key]
        out["idx_rt_1080p"] = float(r["rt_1080p_pct"])
        out["idx_rt_1440p"] = float(r["rt_1440p_pct"])
        out["idx_rt_4k"] = float(r["rt_4k_pct"]) if pd.notna(r["rt_4k_pct"]) else np.nan
        out["fps_rt_1080p"] = float(r["rt_1080p_fps"]) if pd.notna(r["rt_1080p_fps"]) else np.nan
        out["fps_rt_1440p"] = float(r["rt_1440p_fps"]) if pd.notna(r["rt_1440p_fps"]) else np.nan
        out["fps_rt_4k"] = float(r["rt_4k_fps"]) if pd.notna(r["rt_4k_fps"]) else np.nan
        out["rt_era"] = "2026"
    elif rt_available and key in leg_rt.index:
        r = leg_rt.loc[key]
        out["idx_rt_1080p"] = float(np.polyval(fits["rt"]["1080p"]["coeff"], r["rt_1080p_pct"])) if pd.notna(r["rt_1080p_pct"]) else np.nan
        raw_rt1440 = r["rt_1440p_pct"]
        if pd.isna(raw_rt1440) and pd.notna(r["rt_1080p_pct"]):
            raw_rt1440 = float(np.polyval(fits["impute"]["rt_1440p_from_1080p"]["coeff"], r["rt_1080p_pct"]))
            out["rt_1440p_imputed"] = True
        out["idx_rt_1440p"] = float(np.polyval(fits["rt"]["1440p"]["coeff"], raw_rt1440)) if pd.notna(raw_rt1440) else np.nan
        out["idx_rt_4k"] = float(np.polyval(fits["rt"]["4k"]["coeff"], r["rt_4k_pct"])) if pd.notna(r["rt_4k_pct"]) else np.nan
        out["rt_era"] = "2022-24 bridged"
    else:
        if cfg_rt_supported:
            raise KeyError(f"Config says RT supported but no RT benchmark row for {target!r}")
        out["idx_rt_1080p"] = np.nan
        out["idx_rt_1440p"] = np.nan
        out["idx_rt_4k"] = np.nan
        out["rt_era"] = None

    # Competitive 1080p proxy
    comp = fits["competitive"]
    med5090 = comp["predicted_5090_medium_pct_on_4090_scale"]
    if key in leg_r.index and pd.notna(leg_r.loc[key, "raster_1080p_medium_pct"]):
        med = float(leg_r.loc[key, "raster_1080p_medium_pct"])
        out["idx_competitive_1080p"] = 100.0 * med / med5090
        out["competitive_basis"] = "measured legacy 1080p Medium (bridged)"
    else:
        # Invert the legacy->current 1080p bridge, then predict legacy 1080p Medium.
        coeff = fits["raster"]["1080p"]["coeff"]
        xs = np.linspace(1, 140, 28000)
        ys = np.polyval(coeff, xs)
        mono = np.concatenate([[True], np.diff(ys) > 0])
        xs_m, ys_m = xs[mono], ys[mono]
        idx = out["idx_1080p"]
        if pd.isna(idx):
            out["idx_competitive_1080p"] = np.nan
            out["competitive_basis"] = "unavailable"
        else:
            if idx <= ys_m[0]:
                u = xs_m[0]
            elif idx >= ys_m[-1]:
                slope = (ys_m[-1] - ys_m[-2]) / (xs_m[-1] - xs_m[-2])
                u = xs_m[-1] + (idx - ys_m[-1]) / slope
            else:
                u = float(np.interp(idx, ys_m, xs_m))
            med = float(np.polyval(comp["medium_vs_ultra_coeff"], u))
            out["idx_competitive_1080p"] = 100.0 * med / med5090
            out["competitive_basis"] = "modeled from 1080p Ultra"
    return out


def load_and_compute() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    specs = pd.DataFrame(json.loads((CONFIG / "gpu_specs.json").read_text()))
    prices = pd.read_csv(PROC / "price_summary_by_sku.csv")
    d = prices.merge(specs, on="sku", how="inner")
    d["name"] = d["name"].fillna(d["sku"])
    d["short"] = d["sku"].map(SHORT).fillna(d["name"])
    d["price"] = d["median_delivered_gbp"].astype(float)
    d["uk_median"] = np.where(d["n_uk"] >= 3, d["median_uk_item_gbp"], np.nan)

    bench = load_benchmarks()
    fits = compute_fits(bench)
    cfg = json.loads((CONFIG / "gaming_benchmarks.json").read_text())
    sku_cfg = cfg["sku_benchmarks"]

    rows = []
    for _, r in d.iterrows():
        sku = r["sku"]
        if sku not in sku_cfg:
            raise KeyError(f"No gaming benchmark config for {sku}")
        c = sku_cfg[sku]
        base = {k: r[k] for k in [
            "sku", "name", "short", "vendor", "architecture", "release_year", "vram_gb",
            "memory_type", "bus_bits", "bandwidth_gbs", "tdp_w", "form_factor", "cooling",
            "n", "n_uk", "n_shipping_known", "n_collection", "n_best_offer",
            "median_item_gbp", "median_delivered_gbp", "uk_median", "min_item_gbp",
            "max_item_gbp", "min_total_gbp", "max_total_gbp", "spec_source",
        ]}
        base["price"] = float(r["median_delivered_gbp"])
        base["benchmark_mode"] = c["mode"]
        base["benchmark_target_gpu"] = c.get("target_gpu")
        base["proxy_of"] = c.get("proxy_of")
        base["benchmark_evidence"] = c["evidence"]
        base["practical_gaming"] = c["practical"]
        base["gaming_notes"] = c["notes"]
        if c["status"] != "scored":
            raise ValueError(f"Non-scored SKU {sku} should not be in the consumer-card analysis")
        base["scored"] = True
        base["rt_supported"] = c.get("rt_supported")
        for col in [
            "idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1080p", "idx_rt_1440p", "idx_rt_4k",
            "idx_competitive_1080p", "fps_1080p", "fps_1440p", "fps_4k",
            "fps_rt_1080p", "fps_rt_1440p", "fps_rt_4k", "raster_era", "rt_era", "competitive_basis",
        ]:
            base[col] = None
        base["raster_4k_imputed"] = False
        base["rt_1440p_imputed"] = False
        sc = score_target(c["target_gpu"], bench, fits, c.get("rt_supported"))
        if c.get("scale") is not None:
            scale = float(c["scale"])
            for col in ["idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1080p", "idx_rt_1440p", "idx_rt_4k", "idx_competitive_1080p"]:
                if pd.notna(sc.get(col)):
                    sc[col] = float(sc[col]) * scale
        if c.get("mode") == "proxy":
            for col in ["fps_1080p", "fps_1440p", "fps_4k", "fps_rt_1080p", "fps_rt_1440p", "fps_rt_4k"]:
                sc[col] = np.nan
        base.update(sc)
        base["rt_supported"] = bool(c.get("rt_supported", False))
        rows.append(base)

    df = pd.DataFrame(rows)
    # Coerce numeric / nullable flags
    for col in ["idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1080p", "idx_rt_1440p", "idx_rt_4k",
                "idx_competitive_1080p", "fps_1080p", "fps_1440p", "fps_4k",
                "fps_rt_1080p", "fps_rt_1440p", "fps_rt_4k"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["rt_supported"] = df["rt_supported"].astype("boolean")
    df["raster_4k_imputed"] = df["raster_4k_imputed"].astype(bool)
    df["rt_1440p_imputed"] = df["rt_1440p_imputed"].astype(bool)

    df["main"] = df["scored"] & (df["n"] >= 3)
    df["low_sample"] = df["scored"] & (df["n"] < 3)
    df["status"] = np.select(
        [df["main"], df["low_sample"]],
        ["ranked", "low_sample"],
        default="not_scored",
    )

    # Value metrics = index points per £100 delivered.
    for _, idx_col, val_col, _ in SCENARIOS:
        df[val_col] = np.where(df["scored"], df[idx_col].astype(float) / df["price"] * 100.0, np.nan)
    # Extra 1080p RT and 4K RT value columns for the CSV table.
    for idx_col, val_col in [("idx_rt_1080p", "value_rt_1080p"), ("idx_rt_4k", "value_rt_4k")]:
        df[val_col] = np.where(df["scored"], df[idx_col].astype(float) / df["price"] * 100.0, np.nan)

    # Combined gaming performance score: geometric mean of available scenario performance
    # indices from the previous sections (1080p, 1440p, 4K, RT 1440p, competitive 1080p).
    # Cards without hardware RT use the four raster/competitive scenarios.
    comb_cols = ["idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1440p", "idx_competitive_1080p"]
    def _combined_score(row):
        vals = [float(row[c]) for c in comb_cols if pd.notna(row[c]) and float(row[c]) > 0]
        if not vals:
            return np.nan
        return float(np.exp(np.mean(np.log(vals))))
    df["combined_score"] = np.nan
    scored_mask = df["scored"] & df["idx_1080p"].notna()
    df.loc[scored_mask, "combined_score"] = df.loc[scored_mask].apply(_combined_score, axis=1)

    main = df[df["main"]].copy()
    # Normalised value indices across ranked cards (best = 100)
    for _, _, val_col, _ in SCENARIOS:
        valid = main[val_col].dropna()
        mx = float(valid.max()) if not valid.empty else np.nan
        idx_col = "value_idx_" + val_col.replace("value_", "")
        df[idx_col] = np.where(df["scored"], df[val_col] / mx * 100.0, np.nan)

    # Balanced raster + competitive score (normalised to ranked-card maxima; computed for all scored cards so low-sample cards can be plotted as hollow points)
    comp_cols = ["value_idx_1080p", "value_idx_1440p", "value_idx_4k", "value_idx_competitive_1080p"]
    df["balanced"] = np.nan
    mask_all = df["scored"] & df[comp_cols].notna().all(axis=1)
    df.loc[mask_all, "balanced"] = df.loc[mask_all, comp_cols].astype(float).product(axis=1) ** (1.0 / len(comp_cols))

    # Balanced RT score (1440p raster + 1440p RT) among RT-capable ranked cards
    df["balanced_rt"] = np.nan
    rt_mask = df["main"] & df["idx_rt_1440p"].notna() & df["value_1440p"].notna()
    if rt_mask.any():
        v1440_max = float(df.loc[rt_mask, "value_1440p"].max())
        vrt_max = float(df.loc[rt_mask, "value_rt_1440p"].max())
        rt_all = df["scored"] & df["idx_rt_1440p"].notna() & df["value_1440p"].notna()
        df.loc[rt_all, "balanced_rt"] = np.sqrt(
            (df.loc[rt_all, "value_1440p"] / v1440_max * 100.0)
            * (df.loc[rt_all, "value_rt_1440p"] / vrt_max * 100.0)
        )

    # Ranks among ranked cards
    rank_specs = [
        ("rank_1080p", "value_1080p"),
        ("rank_1440p", "value_1440p"),
        ("rank_4k", "value_4k"),
        ("rank_rt_1440p", "value_rt_1440p"),
        ("rank_competitive_1080p", "value_competitive_1080p"),
        ("rank_balanced", "balanced"),
        ("rank_balanced_rt", "balanced_rt"),
    ]
    for rank_col, val_col in rank_specs:
        df[rank_col] = np.nan
        valid = df["main"] & df[val_col].notna()
        if valid.any():
            df.loc[valid, rank_col] = df.loc[valid, val_col].rank(ascending=False, method="min")
    df["rank_price"] = np.nan
    df.loc[df["main"], "rank_price"] = df.loc[df["main"], "price"].rank(ascending=True, method="min")
    for rank_col, _ in rank_specs + [("rank_price", "price")]:
        df[rank_col] = df[rank_col].astype("Int64")

    df = df.sort_values(["main", "balanced", "price"], ascending=[False, False, True]).reset_index(drop=True)
    main = df[df["main"]].sort_values("balanced", ascending=False).reset_index(drop=True)
    low = df[df["low_sample"]].copy()

    fit_summary = {
        "price_snapshot": cfg["price_snapshot"],
        "price_snapshot_note": cfg.get("price_snapshot_note"),
        "scope_note": cfg.get("scope_note"),
        "benchmark_sources": cfg["benchmark_sources"],
        "raster_legacy_to_2026": fits["raster"],
        "rt_legacy_to_2026": fits["rt"],
        "legacy_imputation": fits["impute"],
        "competitive_1080p_model": fits["competitive"],
        "notes": "Quadratic fits on cards present in both Tom's Hardware tables; legacy missing 4K raster / RT 1440p cells imputed from lower-resolution legacy rows. Index base: RTX 5090 = 100.",
    }
    return df, main, low, fit_summary


def save_tables(df: pd.DataFrame, main: pd.DataFrame, low: pd.DataFrame, fit_summary: dict) -> None:
    out_cols = [
        "sku", "name", "short", "vendor", "architecture", "release_year", "vram_gb", "memory_type",
        "bus_bits", "bandwidth_gbs", "tdp_w", "form_factor", "cooling",
        "status", "scored", "main", "low_sample",
        "n", "n_uk", "n_shipping_known", "n_collection", "n_best_offer",
        "median_item_gbp", "median_delivered_gbp", "uk_median", "min_item_gbp", "max_item_gbp",
        "min_total_gbp", "max_total_gbp",
        "benchmark_mode", "benchmark_target_gpu", "proxy_of", "benchmark_evidence",
        "practical_gaming", "rt_supported", "raster_4k_imputed", "rt_1440p_imputed", "gaming_notes",
        "idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1080p", "idx_rt_1440p", "idx_rt_4k",
        "idx_competitive_1080p", "combined_score",
        "fps_1080p", "fps_1440p", "fps_4k", "fps_rt_1080p", "fps_rt_1440p", "fps_rt_4k",
        "value_1080p", "value_1440p", "value_4k", "value_rt_1080p", "value_rt_1440p", "value_rt_4k",
        "value_competitive_1080p",
        "value_idx_1080p", "value_idx_1440p", "value_idx_4k", "value_idx_rt_1440p",
        "value_idx_competitive_1080p", "balanced", "balanced_rt",
        "rank_1080p", "rank_1440p", "rank_4k", "rank_rt_1440p", "rank_competitive_1080p",
        "rank_balanced", "rank_balanced_rt", "rank_price", "spec_source",
    ]
    for col in out_cols:
        if col not in df.columns:
            df[col] = np.nan
    df[out_cols].to_csv(PROC / "gpu_gaming_comparison.csv", index=False)
    main[out_cols].to_csv(PROC / "gpu_gaming_comparison_main.csv", index=False)
    low[out_cols].to_csv(PROC / "gpu_gaming_comparison_low_sample.csv", index=False)
    not_scored_path = PROC / "gpu_gaming_not_scored.csv"
    if not_scored_path.exists():
        not_scored_path.unlink()
    (PROC / "benchmark_fit_summary.json").write_text(json.dumps(fit_summary, indent=2))

    xlsx = PROC / "gpu_gaming_comparison.xlsx"
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            main[out_cols].to_excel(xw, sheet_name="Ranked", index=False)
            low[out_cols].to_excel(xw, sheet_name="Low sample", index=False)
            # Quote-friendly summary sheet
            summary_rows = []
            for label, value in [
                ("Price snapshot", fit_summary["price_snapshot"]),
                ("Benchmark source updated", BENCH_UPDATED),
                ("Benchmark source accessed", BENCH_ACCESSED),
                ("Ranked cards (n>=3)", len(main)),
                ("Low-sample scored cards (n<3)", len(low)),
                ("Scope", "Consumer desktop gaming cards faster than GTX 1070; server/workstation cards excluded"),
                ("Index base", "GeForce RTX 5090 = 100"),
            ]:
                summary_rows.append({"metric": label, "value": value})
            pd.DataFrame(summary_rows).to_excel(xw, sheet_name="Summary", index=False)
            from openpyxl.styles import Alignment, Font, PatternFill
            from openpyxl.utils import get_column_letter

            for ws in xw.book.worksheets:
                ws.freeze_panes = "A2"
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="1F4E78")
                    cell.alignment = Alignment(vertical="center", wrap_text=True)
                for col in ws.columns:
                    letter = get_column_letter(col[0].column)
                    max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                    ws.column_dimensions[letter].width = min(max(10, max_len + 2), 70)
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        if isinstance(c.value, float):
                            c.number_format = "#,##0.00"
    except Exception as exc:  # noqa: BLE001
        print("Excel export skipped:", exc)


# ---------------------------------------------------------------------------
# Static charts
# ---------------------------------------------------------------------------

def annotate(ax, x, y, text, offset, ha="left", va="bottom", fontsize=7.2):
    ax.annotate(
        text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
        fontsize=fontsize, color="#1b1b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72),
        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=2),
    )


def scatter_gaming(ax, data: pd.DataFrame, y_col: str, size_col: str = "vram_gb",
                   include_low: bool = True):
    plot_df = data[data["scored"]].copy()
    if not include_low:
        plot_df = plot_df[plot_df["main"]]
    for _, r in plot_df.iterrows():
        is_main = bool(r["main"])
        is_proxy = r["benchmark_mode"] == "proxy"
        marker = "D" if is_proxy else "o"
        color = COLORS.get(r["vendor"], "#777777")
        size = float(r[size_col]) * 9 + 32
        if is_main:
            ax.scatter(
                r["price"], r[y_col], s=size, marker=marker, color=color,
                edgecolor="white", linewidth=0.8, alpha=0.82, zorder=3,
            )
        else:
            ax.scatter(
                r["price"], r[y_col], s=size * 0.85, marker=marker, facecolor="none",
                edgecolor=color, linewidth=1.4, alpha=0.9, zorder=4,
            )


def vendor_marker_handles(colors=COLORS):
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["NVIDIA"], markeredgecolor="white", markersize=10, label="NVIDIA — measured (circle)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=colors["AMD"], markeredgecolor="white", markersize=10, label="AMD — measured (circle)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=colors["NVIDIA"], markeredgecolor="white", markersize=9, label="NVIDIA — proxy estimate (diamond)"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=colors["AMD"], markeredgecolor="white", markersize=9, label="AMD — proxy estimate (diamond)"),
        Line2D([0], [0], marker="o", color=colors["NVIDIA"], markerfacecolor="none", markersize=8, label="Hollow = low sample (n < 3)"),
    ]
    return handles


def style_static_cost_ax(ax, y_col: str, title: str, y_title: str, y_max: float = 106):
    ax.set_xscale("log")
    ax.set_xlim(180, 9000)
    ax.set_ylim(0, y_max)
    ax.set_xlabel("Median delivered used price on eBay UK to London (GBP, log scale)")
    ax.set_ylabel(y_title)
    ax.set_title(title)
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.35)
    ax.set_xticks([200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500])
    ax.set_xticklabels(["£200", "£300", "£500", "£750", "£1k", "£1.5k", "£2k", "£3k", "£5k", "£7.5k"])


def make_charts(df: pd.DataFrame, main: pd.DataFrame) -> None:
    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "figure.dpi": 150,
    })

    chart_specs = [
        ("idx_1080p", "raster_1080p_vs_price.png", "1080p Ultra raster performance vs delivered cost",
         "Relative raster index (RTX 5090 = 100)", "1080p"),
        ("idx_1440p", "raster_1440p_vs_price.png", "1440p Ultra raster performance vs delivered cost",
         "Relative raster index (RTX 5090 = 100)", "1440p"),
        ("idx_4k", "raster_4k_vs_price.png", "4K Ultra raster performance vs delivered cost",
         "Relative raster index (RTX 5090 = 100)", "4K"),
        ("idx_rt_1440p", "rt_1440p_vs_price.png", "1440p Ultra ray-tracing performance vs delivered cost",
         "Relative RT index (RTX 5090 = 100)", "1440p RT"),
    ]
    for y_col, filename, title, y_title, label in chart_specs:
        plot_df = df[df["scored"] & df[y_col].notna()].copy()
        fig, ax = plt.subplots(figsize=(11.5, 7.2))
        # Constant value reference lines: index = value * price / 100
        xs = np.geomspace(180, 9000, 300)
        for k in [2, 5, 10, 20]:
            ys = k * xs / 100.0
            mask = (ys >= 2) & (ys <= 104)
            if mask.any():
                ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
                if mask.sum() > 1:
                    ax.text(xs[mask][-1] * 0.97, ys[mask][-1] * 1.015, f"{k} pts/£100",
                            fontsize=6.8, color="#666666", ha="right", va="bottom")
        scatter_gaming(ax, plot_df, y_col)
        # label a few leaders (top value + flagship + one proxy)
        lead = plot_df[plot_df["main"]].sort_values("value_" + y_col.replace("idx_", ""), ascending=False).head(3)
        extra = plot_df[plot_df["sku"].isin(["rtx_5090_32gb", "rtx_4090_24gb", "rtx_2080_ti", "rx_vega_56", "gtx_1080"])]
        labelled = set()
        offsets = [(8, 10), (-8, -16), (8, -16), (-8, 14), (8, 16)]
        for j, (_, r) in enumerate(pd.concat([lead, extra]).drop_duplicates("sku").iterrows()):
            if r["sku"] in labelled:
                continue
            labelled.add(r["sku"])
            off = offsets[j % len(offsets)]
            annotate(ax, r["price"], r[y_col], r["short"], off,
                     ha="right" if off[0] < 0 else "left",
                     va="top" if off[1] < 0 else "bottom")
        style_static_cost_ax(ax, y_col, f"{title} — used GPUs delivered to London, {SNAPSHOT}", y_title)
        ax.legend(handles=vendor_marker_handles(), loc="upper left", fontsize=7.2, frameon=True, title="Symbols", title_fontsize=8)
        fig.text(0.01, 0.012, "Circles = measured Tom's Hardware data; diamonds = proxy estimates; hollow = low-sample cards (n<3). Dashed lines = constant index points per £100 (2, 5, 10, 20).", fontsize=7.0, color="#555555")
        fig.tight_layout(rect=[0, 0.025, 1, 1])
        fig.savefig(CHARTS / filename, bbox_inches="tight")
        plt.close(fig)

    # Combined gaming score vs delivered price
    plot_df = df[df["scored"] & df["combined_score"].notna()].copy()
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    xs = np.geomspace(180, 9000, 300)
    for k in [2, 5, 10, 20]:
        ys = k * xs / 100.0
        mask = (ys >= 2) & (ys <= 104)
        if mask.any():
            ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
            if mask.sum() > 1:
                ax.text(xs[mask][-1] * 0.97, ys[mask][-1] * 1.015, f"{k} pts/£100",
                        fontsize=6.8, color="#666666", ha="right", va="bottom")
    scatter_gaming(ax, plot_df, "combined_score")
    lead_comb = plot_df[plot_df["main"]].sort_values("combined_score", ascending=False).head(4)
    extra_comb = plot_df[plot_df["sku"].isin(["rtx_2080_ti", "rtx_2080", "rx_9070_xt_16gb", "titan_xp_12gb", "rx_vega_56"])]
    labelled = set()
    offsets = [(8, 10), (-8, -16), (8, -16), (-8, 14), (8, 16), (-8, 24)]
    for j, (_, r) in enumerate(pd.concat([lead_comb, extra_comb]).drop_duplicates("sku").iterrows()):
        if r["sku"] in labelled:
            continue
        labelled.add(r["sku"])
        off = offsets[j % len(offsets)]
        annotate(ax, r["price"], r["combined_score"], r["short"], off,
                 ha="right" if off[0] < 0 else "left",
                 va="top" if off[1] < 0 else "bottom")
    style_static_cost_ax(
        ax, "combined_score",
        f"Combined gaming score vs delivered cost — used GPUs delivered to London, {SNAPSHOT}",
        "Combined gaming score (RTX 5090 = 100)",
    )
    ax.legend(handles=vendor_marker_handles(), loc="upper left", fontsize=7.2, frameon=True, title="Symbols", title_fontsize=8)
    fig.text(0.01, 0.012, "Combined score = geometric mean of the scenario performance indices (1080p, 1440p, 4K, RT 1440p, competitive 1080p; no-RT cards use raster/competitive only). Circles = measured; diamonds = proxy estimates; hollow = low-sample cards (n<3). Dashed lines = constant combined score per £100.", fontsize=6.8, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "combined_score_vs_price.png", bbox_inches="tight")
    plt.close(fig)
    # Remove the retired charts if present
    for old_name in ["competitive_1080p_vs_price.png", "balanced_vs_price.png"]:
        old_path = CHARTS / old_name
        if old_path.exists():
            old_path.unlink()

    # Value leaders multi-panel
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2))
    panels = [
        ("value_1440p", "1440p raster: index points per £100", "{:.2f}"),
        ("value_4k", "4K raster: index points per £100", "{:.2f}"),
        ("value_rt_1440p", "1440p ray tracing: points per £100", "{:.2f}"),
        ("value_competitive_1080p", "Competitive 1080p: points per £100", "{:.2f}"),
    ]
    for ax, (col, title, fmt) in zip(axes.flat, panels):
        sub = main[main[col].notna()].copy()
        top = sub.nlargest(12, col).sort_values(col)
        colors = top["vendor"].map(COLORS)
        bars = ax.barh(top["short"], top[col], color=colors, alpha=0.88, edgecolor="white")
        for bar, (_, r) in zip(bars, top.iterrows()):
            ax.text(bar.get_width() * 1.015, bar.get_y() + bar.get_height() / 2,
                    fmt.format(r[col]) + ("*" if r["benchmark_mode"] == "proxy" else ""),
                    va="center", ha="left", fontsize=7.0, color="#222222")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, top[col].max() * 1.28)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_xlabel("")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["NVIDIA"], label="NVIDIA"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["AMD"], label="AMD"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Top 12 used GPUs by gaming value scenario (eBay UK delivered to London, {SNAPSHOT})",
                 fontsize=14, fontweight="bold", y=1.015)
    fig.text(0.5, 0.004, "Ranked cards (n ≥ 3) only. * = proxy estimate. Higher is better. RT panel excludes cards without hardware ray tracing.",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.965])
    fig.savefig(CHARTS / "value_leaders.png", bbox_inches="tight")
    plt.close(fig)

    # Balanced rankings (two panels: raster+competitive and RT-capable balanced_rt)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 7.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    ax = axes[0]
    top = main.nlargest(20, "balanced").sort_values("balanced")
    colors = top["vendor"].map(COLORS)
    bars = ax.barh(top["short"], top["balanced"], color=colors, alpha=0.88, edgecolor="white")
    for bar, (_, r) in zip(bars, top.iterrows()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{r['balanced']:.1f} (£{r['price']:,.0f})" + ("*" if r["benchmark_mode"] == "proxy" else ""),
                va="center", fontsize=7.4, color="#222222")
    ax.set_xlim(0, 118)
    ax.set_xlabel("Balanced score (geomean of 1080p/1440p/4K/competitive value indices; best = 100)")
    ax.set_title("Raster + competitive balanced value (top 20)")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
    ax.tick_params(axis="y", labelsize=7.6)

    ax = axes[1]
    rtsub = main[main["balanced_rt"].notna()].copy()
    top_rt = rtsub.nlargest(15, "balanced_rt").sort_values("balanced_rt")
    colors_rt = top_rt["vendor"].map(COLORS)
    bars = ax.barh(top_rt["short"], top_rt["balanced_rt"], color=colors_rt, alpha=0.88, edgecolor="white")
    for bar, (_, r) in zip(bars, top_rt.iterrows()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{r['balanced_rt']:.1f} (£{r['price']:,.0f})" + ("*" if r["benchmark_mode"] == "proxy" else ""),
                va="center", fontsize=7.4, color="#222222")
    ax.set_xlim(0, 118)
    ax.set_xlabel("RT-capable balanced score (1440p raster + 1440p RT value; best = 100)")
    ax.set_title("Ray-tracing-capable balanced value (top 15)")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
    ax.tick_params(axis="y", labelsize=7.6)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["NVIDIA"], label="NVIDIA"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["AMD"], label="AMD"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.suptitle(f"Best balanced gaming value — used eBay GPUs delivered to London, {SNAPSHOT}",
                 fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, 0.005, "Ranked cards only. * = proxy estimate. Scores combine per-£ value indices; they do not price in cooling, adapters, PSU, noise, software or CPU limits.",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 0.965])
    fig.savefig(CHARTS / "balanced_ranking.png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def money(x: float) -> str:
    if pd.isna(x):
        return "—"
    return f"£{x:,.0f}" if x >= 100 else f"£{x:,.2f}"


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    align = align or ["---"] * len(headers)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    return "\n".join(out)


def fmt_idx(v: float, nd: int = 1) -> str:
    return "—" if pd.isna(v) else f"{v:,.{nd}f}"


def fmt_val(v: float, nd: int = 2) -> str:
    return "—" if pd.isna(v) else f"{v:,.{nd}f}"


def make_report(df: pd.DataFrame, main: pd.DataFrame, low: pd.DataFrame, fit_summary: dict) -> None:
    by = {r["sku"]: r for _, r in df.iterrows()}
    summary = json.loads((PROC / "sample_summary.json").read_text())

    n_main = len(main)
    n_low = len(low)
    n_offers = int(summary["unique_offers"])
    total_clean = int(summary["clean_listings"])

    def ev_label(r):
        mode = r["benchmark_mode"]
        if mode == "measured_current":
            return "Measured (2026)"
        if mode == "measured_legacy":
            return "Measured (2022–24, bridged)"
        if mode == "proxy":
            return "Proxy estimate"
        return "Not scored"

    def pick_list(sub: pd.DataFrame) -> str:
        return " / ".join(f"{r['short']} ({money(r['price'])})" for _, r in sub.iterrows())

    # Top value tables for each scenario
    scenario_tables = {}
    for scen_key, idx_col, val_col, scen_label in SCENARIOS:
        sub = main[main[idx_col].notna()].sort_values(val_col, ascending=False).head(12)
        rows = []
        for _, r in sub.iterrows():
            rows.append([
                r["short"], r["vendor"], money(r["price"]), str(int(r["n"])),
                fmt_idx(r[idx_col]), fmt_val(r[val_col]),
                f"£{r['price'] / r[idx_col]:,.2f}" if pd.notna(r[idx_col]) and r[idx_col] > 0 else "—",
                ev_label(r),
                r["practical_gaming"],
            ])
        scenario_tables[scen_key] = md_table(
            ["GPU", "Vendor", "Delivered £", "n", "Index", "Points per £100", "£ per index point", "Evidence", "Practical"],
            rows,
            ["---", "---", "---:", "---:", "---:", "---:", "---:", "---", "---"],
        )

    # Balanced top 20
    bal_rows = []
    for _, r in main.head(20).iterrows():
        bal_rows.append([
            f"{int(r['rank_balanced'])}. {r['short']}", r["vendor"], money(r["price"]), str(int(r["n"])),
            fmt_idx(r["idx_1080p"]), fmt_idx(r["idx_1440p"]), fmt_idx(r["idx_4k"]),
            fmt_idx(r["idx_rt_1440p"]), fmt_idx(r["idx_competitive_1080p"]),
            f"{r['balanced']:.1f}", "—" if pd.isna(r["balanced_rt"]) else f"{r['balanced_rt']:.1f}",
            ev_label(r),
        ])
    balanced_table = md_table(
        ["Rank / GPU", "Vendor", "Delivered £", "n", "1080p", "1440p", "4K", "RT 1440p", "Competitive", "Balanced", "Balanced RT", "Evidence"],
        bal_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # RT balanced top 12
    rtsub = main[main["balanced_rt"].notna()].sort_values("balanced_rt", ascending=False).head(12)
    rt_bal_rows = []
    for _, r in rtsub.iterrows():
        rt_bal_rows.append([
            r["short"], r["vendor"], money(r["price"]), fmt_idx(r["idx_1440p"]), fmt_idx(r["idx_rt_1440p"]),
            fmt_val(r["value_1440p"]), fmt_val(r["value_rt_1440p"]), f"{r['balanced_rt']:.1f}", ev_label(r),
        ])
    rt_balanced_table = md_table(
        ["GPU", "Vendor", "Delivered £", "1440p index", "RT 1440p index", "1440p pts/£100", "RT pts/£100", "Balanced RT", "Evidence"],
        rt_bal_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # Low-sample / proxy table
    low_rows = []
    for _, r in pd.concat([main[main["benchmark_mode"] == "proxy"], low]).drop_duplicates("sku").iterrows():
        low_rows.append([
            r["short"], money(r["price"]), str(int(r["n"])), r["benchmark_target_gpu"],
            fmt_idx(r["idx_1080p"]), fmt_idx(r["idx_1440p"]), fmt_idx(r["idx_4k"]),
            fmt_idx(r["idx_rt_1440p"]), fmt_idx(r["idx_competitive_1080p"]),
            r["status"], ev_label(r), r["gaming_notes"],
        ])
    low_table = md_table(
        ["GPU", "Delivered £", "n", "Benchmark / proxy", "1080p", "1440p", "4K", "RT 1440p", "Competitive", "Status", "Evidence", "Why / caveat"],
        low_rows,
        ["---", "---:", "---:", "---", "---:", "---:", "---:", "---:", "---:", "---", "---", "---"],
    )

    # Full ranked table
    full_rows = []
    for _, r in main.iterrows():
        full_rows.append([
            r["short"], r["vendor"], money(r["price"]), str(int(r["n"])), str(int(r["vram_gb"])),
            fmt_idx(r["idx_1080p"]), fmt_idx(r["idx_1440p"]), fmt_idx(r["idx_4k"]),
            fmt_idx(r["idx_rt_1440p"]), fmt_idx(r["idx_competitive_1080p"]),
            fmt_val(r["value_1440p"]), fmt_val(r["value_rt_1440p"]), fmt_val(r["value_competitive_1080p"]),
            f"{r['balanced']:.1f}",
            "—" if pd.isna(r["balanced_rt"]) else f"{r['balanced_rt']:.1f}",
            ev_label(r),
        ])
    full_table = md_table(
        ["GPU", "Vendor", "Delivered £", "n", "VRAM GB", "1080p", "1440p", "4K", "RT 1440p", "Comp.", "1440p pts/£100", "RT pts/£100", "Comp. pts/£100", "Balanced", "Balanced RT", "Evidence"],
        full_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # Fit stats
    fit_rows = []
    for res, label in [("1080p", "1080p"), ("1440p", "1440p"), ("4k", "4K")]:
        f = fit_summary["raster_legacy_to_2026"][res]
        fit_rows.append(["Legacy raster → 2026", label, str(f["n"]), f"{f['mae']:.2f}", f"{f['max_abs_error']:.2f}"])
    for res, label in [("1080p", "1080p"), ("1440p", "1440p"), ("4k", "4K")]:
        f = fit_summary["rt_legacy_to_2026"][res]
        fit_rows.append(["Legacy RT → 2026", label, str(f["n"]), f"{f['mae']:.2f}", f"{f['max_abs_error']:.2f}"])
    for key, label in [("raster_4k_from_1440p", "Legacy 4K raster from 1440p"), ("rt_1440p_from_1080p", "Legacy RT 1440p from 1080p")]:
        f = fit_summary["legacy_imputation"][key]
        fit_rows.append(["Missing legacy cell imputation", label, str(f["n"]), f"{f['mae']:.2f}", f"{f['max_abs_error']:.2f}"])
    comp = fit_summary["competitive_1080p_model"]
    fit_rows.append(["Competitive 1080p model", "Medium vs Ultra", str(comp["n"]), f"{comp['mae']:.2f}", f"{comp['max_abs_error']:.2f}"])
    fit_table = md_table(
        ["Bridge / model", "Resolution", "Overlap n", "MAE (index pts)", "Max abs error"],
        fit_rows,
        ["---", "---", "---:", "---:", "---:"],
    )

    # Key cards across generations
    key_skus = [
        "gtx_1080_ti", "gtx_1080", "titan_xp_12gb", "titan_x_pascal_12gb",
        "rtx_2080", "rtx_2080_super", "rtx_2080_ti", "rtx_3080", "rtx_3070",
        "rtx_4070_ti", "rtx_5090_32gb",
        "rx_vega_56", "rx_vega_64", "rx_5700_xt", "rx_6600_xt", "rx_6700_xt",
        "rx_6750_xt", "rx_6800_xt_16gb", "rx_6900_xt_16gb", "rx_7800_xt_16gb",
        "rx_7900_xtx_24gb", "rx_9070_16gb", "rx_9070_xt_16gb",
    ]
    key_rows = []
    for sku in key_skus:
        if sku not in by:
            continue
        r = by[sku]
        key_rows.append([
            r["short"], r["vendor"], money(r["price"]), str(int(r["n"])), str(int(r["vram_gb"])),
            fmt_idx(r["idx_1080p"]), fmt_idx(r["idx_1440p"]), fmt_idx(r["idx_4k"]),
            fmt_idx(r["idx_rt_1440p"]), fmt_idx(r["idx_competitive_1080p"]),
            fmt_idx(r["combined_score"]),
            "—" if pd.isna(r["balanced"]) else f"{r['balanced']:.1f}",
            "—" if pd.isna(r["balanced_rt"]) else f"{r['balanced_rt']:.1f}",
            ev_label(r),
        ])
    key_table = md_table(
        ["GPU", "Vendor", "Delivered £", "n", "VRAM GB", "1080p", "1440p", "4K", "RT 1440p", "Comp.", "Combined", "Balanced", "Balanced RT", "Evidence"],
        key_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # Practical picks (dynamic selections)
    top_raster = main.sort_values("value_1440p", ascending=False)
    top_4k = main.sort_values("value_4k", ascending=False)
    top_rt = main.dropna(subset=["value_rt_1440p"]).sort_values("value_rt_1440p", ascending=False)
    top_comp = main.sort_values("value_competitive_1080p", ascending=False)
    budget_250 = main[main["price"] < 250].sort_values("value_1440p", ascending=False)
    budget_400 = main[main["price"] < 400].sort_values("value_1440p", ascending=False)
    nvidia = main[main["vendor"] == "NVIDIA"]
    nvidia_rt = nvidia[nvidia["value_rt_1440p"].notna()].sort_values("value_rt_1440p", ascending=False)
    amd_rt = main[(main["vendor"] == "AMD") & (main["value_rt_1440p"].notna())].sort_values("value_rt_1440p", ascending=False)
    nvidia_raster = nvidia.sort_values("value_1440p", ascending=False)
    worst = main.sort_values("balanced", ascending=True).head(5)

    picks_rows = [
        ["Best budget value under £250 (1440p raster)", pick_list(budget_250.head(3)),
         "Cheap older consumer cards now beat the entry-level options on £/frame; check power, age and no-RT caveats for Pascal/GTX 16/RDNA 1 cards."],
        ["Best value under £400 (1440p raster)", pick_list(budget_400.head(3)),
         "Mid-range used cards: strong 1080p/1440p raster value without flagship pricing. Balance against RT capability if you play RT titles."],
        ["Best overall 1440p raster value", pick_list(top_raster.head(3)),
         "Highest index points per £100 at 1440p Ultra. Check board condition, cooler and PSU; older high-TDP cards can be cheap per frame but hot/power-hungry."],
        ["Best 4K raster value", pick_list(top_4k.head(3)),
         "High-resolution value leaders. For 4K with ray tracing, prioritise the RT ranking below instead."],
        ["Best ray-tracing value (1440p RT)", pick_list(top_rt.head(3)),
         "RT-capable cards only. RDNA 4 and newer GeForce cards have much stronger RT than older RDNA 2/Turing cards; Pascal/GTX 16/RDNA 1/Vega have no hardware RT."],
        ["Best Nvidia value (CUDA / RT / DLSS)", f"{pick_list(nvidia_raster.head(2))} (raster) · {pick_list(nvidia_rt.head(2))} (RT)",
         "Nvidia options if you need CUDA, DLSS or stronger RT; usually less £/raster than AMD at the same price in this snapshot."],
        ["Best competitive/high-FPS 1080p value", pick_list(top_comp.head(4)),
         "At 1080p Medium the GPU differences compress because the CPU becomes the limit. Spend the savings on a fast CPU and high-refresh monitor; this is a modeled CPU-limited proxy."],
        ["Avoid for pure gaming value", pick_list(worst),
         "Lowest balanced value scores in this snapshot (flagship pricing or old/expensive cards). Pay only if you need the absolute fastest card or a specific feature."],
    ]
    picks_table = md_table(["Need / scenario", "Pick(s) with delivered median", "Why / caveat"], picks_rows, ["---", "---", "---"])

    def fmt_top(sub, col):
        return "; ".join(f"{r['short']} ({r[col]:.1f} pts/£100, {money(r['price'])})" for _, r in sub.head(6).iterrows())

    best_balanced = main.iloc[0]
    r2080ti = by.get("rtx_2080_ti")
    top_rt_name = top_rt.iloc[0]
    best_nv_rt = nvidia_rt.iloc[0]
    best_amd_rt = amd_rt.iloc[0]

    report = f"""# Used GPU value for gaming in London — consumer cards (eBay UK delivered prices)

**Price snapshot:** {SNAPSHOT} · **Market:** eBay UK used Buy-It-Now listings delivered to London (SW1A 1AA) · **Currency:** GBP  
**Gaming benchmarks:** Tom's Hardware GPU Benchmarks Hierarchy 2026 (updated {BENCH_UPDATED}; accessed {BENCH_ACCESSED}) plus the 2022–2024 hierarchy pages for older cards  
**Scope:** **consumer desktop gaming cards only**, faster than a GTX 1070 per Tom's Hardware hierarchy. {n_main} ranked consumer GPUs with ≥3 qualifying used offers, plus {n_low} low-sample cards. Server/workstation cards (Tesla, Quadro, RTX A-series, RTX 2000/6000 Ada, Radeon Pro/Instinct MI-series, A30/A40/A100, L4/L40S, CMP) are removed. Aggregate consumer price snapshot: {total_clean} cleaned listings / {n_offers} unique offers.

![1440p raster performance vs price](charts/raster_1440p_vs_price.png)

## 1. Executive summary

- **The best gaming value in this consumer snapshot is in used mid-range and older consumer cards, not flagships.** At **1440p raster**, the value leaders are {fmt_top(top_raster, 'value_1440p')}. The best balanced raster+competitive value is **{best_balanced['short']} at {money(best_balanced['price'])}** (balanced score {best_balanced['balanced']:.1f}).
- **Cheaper consumer cards now dominate the budget end.** Under £250, the strongest 1440p raster value cards are {pick_list(budget_250.head(3))}; under £400, {pick_list(budget_400.head(3))}. These are real consumer desktop cards with active cooling and display outputs — no server-card caveats (but older cards lack hardware ray tracing and may be power-hungry).
- **Ray tracing changes the ranking.** At **1440p RT**, the leaders are {fmt_top(top_rt, 'value_rt_1440p')}. The best Nvidia RT value is **{best_nv_rt['short']} at {money(best_nv_rt['price'])}** ({best_nv_rt['value_rt_1440p']:.2f} RT pts/£100); the best AMD RT value is **{best_amd_rt['short']} at {money(best_amd_rt['price'])}** ({best_amd_rt['value_rt_1440p']:.2f} RT pts/£100). Pascal (GTX 10-series), GTX 16-series, Vega and RDNA 1 (RX 5000) cards do not have hardware RT and are excluded from RT rankings.
- **At 4K raster**, the leaders are {fmt_top(top_4k, 'value_4k')}. High-resolution buyers should compare these against the RT ranking: newer RDNA 4/Ada/Blackwell cards hold value better once ray tracing is switched on.
- **For competitive/high-FPS 1080p**, the index is deliberately CPU-limited (Tom's 1080p Medium hierarchy). The leaders are {fmt_top(top_comp, 'value_competitive_1080p')}. Differences between mid-range and flagship GPUs shrink sharply in this scenario — do not buy a flagship GPU for 1080p competitive play alone; a fast CPU, high-refresh monitor and stable 1% lows matter more.
- **Important cross-generation cards are included and visible:** e.g. **RTX 2080 Ti 11GB** at {money(r2080ti['price']) if r2080ti is not None else '—'} (1440p index {r2080ti['idx_1440p']:.1f}, RT value {r2080ti['value_rt_1440p']:.2f} pts/£100, balanced {r2080ti['balanced']:.1f}) and **Titan Xp 12GB** at {money(by['titan_xp_12gb']['price'])} are included alongside GTX 1080 Ti, RTX 20/30/40/50-series and AMD RX Vega/5000/6000/7000/9000 cards. See the key-cards table in §2.
- **Consumer scope / exclusions.** All server and workstation products have been removed from the analysis (Tesla V100/P40/P100/T4, Quadro RTX 6000/8000, RTX A4000/A4500/A5000/A6000, RTX 2000/6000 Ada, Radeon Pro VII, Instinct MI50/MI100/MI210, A30/A40/A100, L4/L40S, CMP 100HX). Consumer cards at or below GTX 1070 are also excluded. GTX 1660 Super/Ti and RTX 3050 are included as marginal "faster than GTX 1070" cases per Tom's hierarchy.
- **Price caveat:** prices combine retained consumer cards from the 15 Dec 2026 parent snapshot with additional consumer cards scraped on 17 Dec 2026 using the same eBay UK London-delivery method. These are active **asking** prices for used Buy-It-Now listings, not confirmed sold prices; import VAT/duty is excluded. The snapshot is dated and volatile.

## 2. Scenarios and how to read the numbers

All performance numbers are **relative indices with GeForce RTX 5090 = 100** on Tom's Hardware's test suite; they are not guaranteed FPS in any specific game. Higher is faster. A **value score** is:

`index points per £100 delivered = relative index ÷ median delivered price × 100`

For example, an index of 50 at £500 gives 10.0 index points per £100; the same index at £1,000 gives 5.0. The inverse, **£ per index point**, is shown in the scenario tables.

| Scenario | What it represents | Source / construction |
|---|---|---|
| **1080p** | 1080p Ultra raster, mainstream 1080p gaming | Tom's 2026 raster table; direct percentage vs RTX 5090 = 100 |
| **1440p** | 1440p Ultra raster, sweet-spot high-quality gaming | Tom's 2026 raster table |
| **4K** | 4K Ultra raster, high-resolution / GPU-bound gaming | Tom's 2026 raster table |
| **RT 1440p** | 1440p Ultra with ray tracing enabled | Tom's 2026 RT table; legacy RT cards bridged to 2026 scale |
| **Competitive 1080p** | CPU-limited high-FPS esports/competitive settings (1080p Medium proxy) | Tom's 1080p Medium hierarchy (legacy test suite); 2026-only cards modeled from 1080p Ultra; normalized to RTX 5090 = 100 |

**Important:** RT 1440p is the primary ray-tracing metric in this report. Cards without hardware ray tracing (Pascal GTX 10-series, Titan Xp/Titan X Pascal, GTX 1660 Super/Ti, Vega 56/64, RDNA 1 RX 5600/5700/5700 XT, Radeon VII) show `—`. FPS columns from Tom's current suite are included in the CSV for measured 2026 cards, but the analysis ranks on relative indices so cards from different test-suite generations can be compared.

### Key cards across generations (consumer cards only)

{key_table}

## 3. Raster gaming value

### 1080p Ultra

![1080p raster vs price](charts/raster_1080p_vs_price.png)

{scenario_tables['1080p']}

### 1440p Ultra

![1440p raster vs price](charts/raster_1440p_vs_price.png)

{scenario_tables['1440p']}

### 4K Ultra

![4K raster vs price](charts/raster_4k_vs_price.png)

{scenario_tables['4k']}

**Raster takeaways.** The cheapest value cards in this snapshot are older consumer cards: {pick_list(budget_250.head(3))}. Among newer architectures, {pick_list(top_raster[top_raster['release_year'] >= 2020].head(3))} lead 1440p raster value. The RX 6800 XT/6900 XT/6950 XT and RX 9070/9070 XT remain strong per-pound raster options, while RTX 4060 Ti 16GB is a solid Nvidia raster pick. Flagships (RTX 4090/5090, RTX 5080) sit far right with much lower value scores.

## 4. Ray tracing value (1440p Ultra)

![1440p ray tracing vs price](charts/rt_1440p_vs_price.png)

{scenario_tables['rt_1440p']}

**Ray-tracing takeaways.** The RT value leaders are {pick_list(top_rt.head(4))}. **{top_rt_name['short']}** at {money(top_rt_name['price'])} tops the RT value ranking; **{best_amd_rt['short']}** at {money(best_amd_rt['price'])} is the best AMD RT value ({best_amd_rt['value_rt_1440p']:.2f} RT pts/£100). Older RDNA 2 cards (RX 6800/6800 XT/6900 XT/6950 XT) remain usable for RT but fall behind RDNA 4 and newer Nvidia cards per pound; Turing RTX 20-series cards are cheap but much slower in RT than modern cards. RT performance depends heavily on the game, upscaling/denoiser and frame-generation settings.

## 5. Combined gaming score vs delivered price

![Combined gaming score vs price](charts/combined_score_vs_price.png)

**How the combined score works:** this is a **performance score, not divided by price**. Each GPU gets relative performance indices from the previous sections — **1080p Ultra raster, 1440p Ultra raster, 4K Ultra raster, 1440p Ultra ray tracing and competitive 1080p** (RTX 5090 = 100). The combined gaming score is the geometric mean of those available indices; cards without hardware ray tracing use the four raster/competitive scenarios. The RTX 5090 is therefore 100 by construction. The plot shows this combined score against delivered cost in the same style as the previous performance plots (log cost axis, VRAM-scaled bubbles, vendor colors, measured circles, proxy diamonds and hollow low-sample markers). Dotted lines are constant combined score per £100 for reference.

**Reading the plot:** cards near the upper-left give the most combined performance per pound; cards further right cost more for their performance; no-RT cards are scored on raster/competitive performance only. Section 6 reports the balanced **value** rankings (per-£ indices), which also include the competitive 1080p proxy.

## 6. Balanced value rankings

**Balanced (raster + competitive)** combines the normalised per-£ value indices for 1080p, 1440p, 4K and competitive 1080p (geometric mean; best card = 100). **Balanced RT** combines 1440p raster and 1440p RT value among RT-capable cards.

![Balanced rankings](charts/balanced_ranking.png)

{balanced_table}

### Ray-tracing-capable balanced value

{rt_balanced_table}

## 7. Practical picks by scenario

{picks_table}

**Budget notes.** The cheapest ranked consumer cards in this snapshot are {pick_list(main.sort_values('price').head(5))}. At the other end, the most expensive ranked cards are {pick_list(main.sort_values('price', ascending=False).head(4))}; these carry a steep flagship premium and low value scores. For 1080p/1440p raster, the £150–£400 used market now offers strong value; for RT, spend at the modern RDNA 4 / RTX 40/50 tier rather than old Pascal/RDNA 1 cards.

## 8. Low-sample cards, legacy bridging and imputation

{low_table}

**Legacy-row bridging.** Many consumer cards in this snapshot (GTX 1070 Ti/1080/1080 Ti, GTX 1660 Super/Ti, RTX 20-series, Vega 56/64, RX 5600/5700/5700 XT, RX 6800, RX 7900 GRE, Titan RTX, Radeon VII) appear in Tom's 2022–2024 tables but not the 2026 tables. Their percentages were mapped to the 2026 scale using quadratic fits on cards present in both suites. Some legacy rows omit 4K raster or RT 1440p; those cells were imputed from the lower-resolution legacy row before bridging. Fit errors are small but not zero; treat those rows as approximate. The fit summary is in `data/processed/benchmark_fit_summary.json`.

{fit_table}

**Competitive model.** Tom's 2026 hierarchy does not publish a 1080p Medium row, so the competitive index uses the 2022–2024 1080p Medium hierarchy as a CPU-limited proxy. Legacy cards use their actual 1080p Medium percentages normalised to the predicted RTX 5090 Medium point; 2026-only cards are mapped from 1080p Ultra to legacy-equivalent Ultra and then through the fitted Medium-vs-Ultra relationship. This is an **estimate of relative competitive behaviour**, not a per-game FPS benchmark.

## 9. Consumer scope and exclusions

- **Removed server/workstation cards:** Tesla V100 (16/32GB, SXM2/PCIe), V100S, P40, P100, T4; Quadro RTX 6000/8000; RTX A4000/A4500/A5000/A6000; RTX 2000 Ada / RTX 6000 Ada; Radeon Pro VII; AMD Instinct MI50 16/32GB, MI100, MI210; NVIDIA A30, A40, A100 40/80GB, L4, L40S; CMP 100HX-210. These are not consumer gaming cards and are excluded from the price table, rankings and charts.
- **Included consumer cards:** all NVIDIA GeForce / AMD Radeon desktop consumer cards in this eBay UK snapshot that are faster than a GTX 1070 per Tom's hierarchy — from GTX 1070 Ti, GTX 1660 Super/Ti, GTX 1080/1080 Ti and Vega 56/64, through RTX 20/30/40/50-series and RX 5000/6000/7000/9000-series, up to RTX 5090 and RX 7900 XTX/9070 XT. GTX 1660 Super/Ti and RTX 3050 are included as marginal cases just above the GTX 1070 baseline.
- **Excluded slower cards:** GTX 1070 and below (e.g., GTX 1060/1650/1660 non-Super, RX 580/590, GTX 980 Ti) are outside the "faster than GTX 1070" brief and are not included.
- **Completeness check:** all consumer NVIDIA GeForce / AMD Radeon rows in Tom's 2026 and 2022–2024 hierarchy faster than GTX 1070 are represented, including Titan Xp, Titan X Pascal, GTX 1080 Ti, RTX 2080 Ti, RTX 20/30/40/50-series and AMD RX Vega/5000/6000/7000/9000 cards. **RX 6700 10GB (non-XT)** returned no qualifying used London listings in this snapshot, so it could not be priced; RX 6700 XT is included. GTX 1660 Super/Ti and RTX 3050 are included as marginal cases just above GTX 1070.
- **Low sample:** cards with n < 3 qualifying offers are shown as hollow markers and excluded from rankings. The low-sample cards here are RX 7900 GRE 16GB (n=1), RX 9070 GRE 12GB (n=1), Titan X Pascal 12GB (n=2) and the modded RTX 4090 48GB (n=1, proxy estimate from RTX 4090).

## 10. Full ranked table ({n_main} consumer cards with ≥3 qualifying offers)

Sorted by balanced value. Index base: RTX 5090 = 100. “Comp.” = competitive 1080p proxy. `pts/£100` = index points per £100 delivered.

{full_table}

## 11. Methodology, sources and caveats

**Price snapshot.** Consumer desktop GPU listings on eBay UK used Buy-It-Now, delivery context London (SW1A 1AA), GBP, snapshot {SNAPSHOT}. Retained consumer cards (≥16GB models) come from the 15 Dec 2026 parent snapshot; additional consumer cards were scraped on 17 Dec 2026 using the same eBay UK search, inclusion/exclusion rules, pre-owned filter, parts/faulty/box-only exclusion and duplicate-offer collapse. `median_delivered_gbp` = median of item price + visible postage to London; asking prices, not sold prices; import VAT/duty/handling excluded; low-sample cards (n < 3) are not ranked. Public files contain only aggregate price statistics and aggregate benchmark rows — no seller identifiers, listing-level records, item URLs or raw HTML captures.

**Benchmark source.** Tom's Hardware GPU Benchmarks Hierarchy 2026 (page 1, updated {BENCH_UPDATED}; accessed {BENCH_ACCESSED}) for the 2026 raster and ray-tracing tables; Tom's Hardware 2022–2024 hierarchy (page 2) for older cards and the 1080p Medium competitive proxy. The exact parsed tables are in `data/curated/` with source URLs and access metadata; only aggregate GPU-level rows are stored. Tom's reporting uses a GeForce RTX 5090 = 100% scale for the 2026 tables and RTX 4090 = 100% for the legacy tables.

**Combined score.** The section 5 score is the geometric mean of the available scenario performance indices (1080p, 1440p, 4K, RT 1440p, competitive 1080p); no-RT cards use the four raster/competitive scenarios. It is a performance score (RTX 5090 = 100) and is not divided by price.

**Indices, bridging and imputation.** Tom's 2026 and 2022–2024 tables use different game mixes and settings, so raw FPS from the two suites are not directly comparable. We use each table's relative percentages (flagship = 100), bridge legacy-only cards to the 2026 scale with quadratic fits on overlapping cards, and impute missing legacy 4K raster / RT 1440p cells from the lower-resolution legacy row using quadratic fits. Fit statistics are in the table above and `data/processed/benchmark_fit_summary.json`; columns `raster_4k_imputed` and `rt_1440p_imputed` flag affected rows in the CSV. FPS values from the 2026 suite are included in the CSV for measured cards for reference.

**Ray tracing.** The RT scenario uses Tom's ray-tracing hierarchy at 1440p Ultra (RTX 5090 = 100%). Cards with no hardware RT are excluded from RT rankings and the RT balanced score. RT performance depends heavily on the game, upscaling/frame-generation settings and denoiser; the RT index is a broad relative ranking, not a guarantee in any specific title.

**Competitive proxy.** The competitive index is modeled from Tom's 1080p Medium hierarchy, which is CPU-limited compared with 1080p Ultra and therefore a better proxy for high-FPS competitive settings than flagship 4K or RT scores. It compresses GPU differences at the top end. It does not measure 1% lows, CPU model, driver overhead or per-game esports FPS. Treat it as “how much GPU headroom per pound” for competitive play, and pair it with a fast CPU.

**Proxy estimates.** The modded RTX 4090 48GB uses the RTX 4090 benchmark; **Titan Xp 12GB** and **Titan X Pascal 12GB** use the bridged GTX 1080 Ti row scaled by 1.057× / 0.97× respectively (Tom's legacy Titan Xp score is 61.1% vs 57.8% for GTX 1080 Ti; Titan X Pascal has the same 3584 cores with slightly lower clocks). They are marked as diamonds in charts and `Proxy estimate` in the CSV. All other cards use direct Tom's Hardware benchmark rows (2026 or legacy bridged).

**Data caveats / limitations.**
- Asking-price medians, not sold prices; low n for several cards (e.g., RX 7900 GRE n=1, RX 9070 GRE n=1, RX 5600 XT n=5, RX 7600 n=5, RX 7700 XT n=5); asking prices in this snapshot are volatile.
- Brand-new low-volume consumer launches (RTX 5050/5060, RX 9060 XT 8GB, RX 7600/7600 XT) have small used-market samples; medians may move quickly.
- Tom's benchmark hierarchy is an aggregate review-suite average; individual game results, settings, drivers, API (DX12/Vulkan), upscaling (DLSS/FSR), frame generation and CPU pairing can change individual-game performance.
- GPU-only comparison: it does not price in PSU, case fit, noise, power cost, warranty or CPU cost for competitive play.
- Legacy bridges, missing-cell imputation and the competitive proxy are approximations, not direct measurements in the 2026 suite. Older cards may also have driver-support differences in newer games.

## 12. Files and reproducibility

- `README.md` — project overview and quick-start.
- `REPORT.md` — this report.
- `gpu_gaming_analysis.ipynb` — executed interactive Plotly notebook (performance vs cost for 1080p, 1440p, 4K, RT 1440p and competitive 1080p; combined gaming score vs price; key tables; 3D value plot).
- `gpu_gaming_analysis_interactive.html` — self-contained offline HTML of the notebook charts (Plotly.js inlined).
- `SOURCES.md` — source URLs, extraction notes and benchmark/proxy methodology detail.
- `charts/` — static PNG charts referenced here: `raster_1080p_vs_price.png`, `raster_1440p_vs_price.png`, `raster_4k_vs_price.png`, `rt_1440p_vs_price.png`, `combined_score_vs_price.png`, `value_leaders.png`, `balanced_ranking.png`.
- `data/processed/gpu_gaming_comparison.csv` / `.xlsx` — all {len(df)} consumer SKUs with prices, benchmark indices, value metrics, ranks and notes.
- `data/processed/gpu_gaming_comparison_main.csv` — {n_main} ranked consumer cards (n ≥ 3).
- `data/processed/gpu_gaming_comparison_low_sample.csv` — {n_low} low-sample consumer cards.
- `data/processed/benchmark_fit_summary.json` — bridging/model coefficients and fit errors.
- `data/processed/price_summary_by_sku.csv`, `sample_summary.json` — aggregate consumer price snapshot.
- `config/gpu_specs.json` — consumer GPU specs metadata.
- `config/gaming_benchmarks.json` — per-SKU benchmark mapping, proxy target, evidence labels and caveats.
- `data/curated/toms_hardware_*.csv`, `sources.json` — parsed benchmark tables and source metadata.
- `src/build_analysis.py` — rebuilds tables, workbook, charts and this report.

Reproduce (from this directory):

```bash
python3 src/build_analysis.py
jupyter nbconvert --to notebook --execute --inplace gpu_gaming_analysis.ipynb
```
"""
    REPORT.write_text(report)

def main() -> None:
    df, main, low, fit_summary = load_and_compute()
    save_tables(df, main, low, fit_summary)
    make_charts(df, main)
    make_report(df, main, low, fit_summary)
    print(f"Wrote {PROC / 'gpu_gaming_comparison.csv'}, .xlsx, charts and {REPORT}")
    print(f"Consumer SKUs: {len(df)}; ranked: {len(main)}; low-sample: {len(low)}")
    print("\nTop 15 balanced (raster+competitive):")
    cols = ["short", "vendor", "price", "n", "idx_1080p", "idx_1440p", "idx_4k", "idx_rt_1440p",
            "idx_competitive_1080p", "balanced", "balanced_rt", "benchmark_mode"]
    print(main[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("\nTop 10 1440p RT value:")
    print(main.dropna(subset=["value_rt_1440p"]).sort_values("value_rt_1440p", ascending=False)[
        ["short", "price", "idx_rt_1440p", "value_rt_1440p", "balanced_rt", "benchmark_mode"]
    ].head(10).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
