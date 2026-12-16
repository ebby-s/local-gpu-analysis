#!/usr/bin/env python3
"""Merge China Xianyu price medians with audited GPU specs, compute value metrics, charts, workbook and report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from china_report import make_report

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
REPORT = ROOT / "REPORT.md"
SNAPSHOT = "16 December 2026"
QUOTE_WINDOW = "30 November - 16 December 2026"

COLORS = {"NVIDIA": "#5b8c00", "AMD": "#d62839"}


def load_and_compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = pd.DataFrame(json.loads((ROOT / "config" / "gpu_specs_china.json").read_text()))
    prices = pd.read_csv(PROC / "price_summary_by_sku.csv")
    fx = json.loads((ROOT / "config" / "fx_rates.json").read_text())
    d = prices.merge(specs, on="sku", how="inner", validate="one_to_one")
    missing = sorted(set(prices["sku"]) - set(specs["sku"]))
    if missing:
        raise SystemExit(f"price rows missing specs: {missing}")

    d["name"] = d["name"].fillna(d["sku"])
    d["short"] = d["short"].fillna(d["name"])
    d["modded"] = d["modded"].astype(bool)
    d["price"] = d["price_cny"].astype(float)
    d["main"] = (d["n"] >= 3)
    d["price_gbp"] = d["price"] * float(fx["gbp_per_cny"])
    d["price_usd"] = d["price"] * float(fx["usd_per_cny"])
    d["price_per_gb_cny"] = d["price"] / d["vram_gb"]

    # Best dense compute among FP16, BF16, TF32 and FP32 (no 2:4 sparsity).
    # Ties keep the earlier format in priority order FP16 > BF16 > TF32 > FP32.
    def select_compute(row):
        candidates = [
            ("FP16", row.get("fp16_dense_tflops"), row.get("fp16_basis")),
            ("BF16", row.get("bf16_dense_tflops"), "BF16 Tensor Core/Matrix dense"),
            ("TF32", row.get("tf32_dense_tflops"), "TF32 Tensor Core dense"),
            ("FP32", row.get("fp32_dense_tflops"), "FP32 vector (CUDA/stream processors)"),
        ]
        best = None
        for fmt, value, basis in candidates:
            if pd.notna(value) and (best is None or float(value) > best[1] + 1e-9):
                best = (fmt, float(value), basis)
        if best is None:
            raise ValueError(f"No dense compute value for {row.get('sku')}")
        return pd.Series({"compute_format": best[0], "compute_dense_tflops": best[1], "compute_basis": best[2]})

    d = pd.concat([d, d.apply(select_compute, axis=1)], axis=1)

    # Value ratios, expressed per CNY 1,000 so the numbers are easy to read.
    d["bw_per_1000cny"] = d["bandwidth_gbs"] / d["price"] * 1000
    d["compute_per_1000cny"] = d["compute_dense_tflops"] / d["price"] * 1000
    d["gb_per_1000cny"] = d["vram_gb"] / d["price"] * 1000
    d["cny_per_100gbs"] = d["price"] / (d["bandwidth_gbs"] / 100)
    d["cny_per_tflops"] = d["price"] / d["compute_dense_tflops"]
    d["tflops_per_w"] = d["compute_dense_tflops"] / d["tdp_w"]
    d["gbps_per_w"] = d["bandwidth_gbs"] / d["tdp_w"]

    main = d[d["main"]].copy()
    for col in ["bw_per_1000cny", "compute_per_1000cny", "gb_per_1000cny"]:
        main[col + "_idx"] = main[col] / main[col].max() * 100
    main["balanced"] = np.sqrt(main["bw_per_1000cny_idx"] * main["compute_per_1000cny_idx"])
    main["rank_balanced"] = main["balanced"].rank(ascending=False, method="min").astype(int)
    main["rank_bw_value"] = main["bw_per_1000cny"].rank(ascending=False, method="min").astype(int)
    main["rank_compute_value"] = main["compute_per_1000cny"].rank(ascending=False, method="min").astype(int)
    main["rank_vram_value"] = main["gb_per_1000cny"].rank(ascending=False, method="min").astype(int)
    main["rank_price"] = main["price"].rank(ascending=True, method="min").astype(int)
    main["rank_price_per_gb"] = main["price_per_gb_cny"].rank(ascending=True, method="min").astype(int)

    d = d.merge(
        main[[
            "sku", "bw_per_1000cny_idx", "compute_per_1000cny_idx", "gb_per_1000cny_idx", "balanced",
            "rank_balanced", "rank_bw_value", "rank_compute_value", "rank_vram_value", "rank_price", "rank_price_per_gb",
        ]],
        on="sku", how="left",
    )
    d = d.sort_values(["main", "rank_balanced", "price"], ascending=[False, True, True]).reset_index(drop=True)
    main = main.sort_values("balanced", ascending=False).reset_index(drop=True)
    return d, main


def save_tables(d: pd.DataFrame, main: pd.DataFrame) -> None:
    out_cols = [
        "sku", "name", "short", "vendor", "architecture", "release_year", "vram_gb", "memory_type",
        "bus_bits", "bandwidth_gbs", "fp16_dense_tflops", "fp16_basis", "fp16_vector_tflops",
        "bf16_dense_tflops", "tf32_dense_tflops", "fp32_dense_tflops", "compute_format",
        "compute_dense_tflops", "compute_basis", "tdp_w",
        "form_factor", "cooling", "modded", "main", "price_kind", "n", "price_cny", "price_low_cny",
        "price_high_cny", "price_gbp", "price_usd", "price_per_gb_cny", "quote_date", "quote_age_days",
        "price_usd_vramglass", "source_sku", "source_name", "source", "source_url", "source_note",
        "bw_per_1000cny", "compute_per_1000cny", "gb_per_1000cny", "cny_per_100gbs", "cny_per_tflops",
        "tflops_per_w", "gbps_per_w", "bw_per_1000cny_idx", "compute_per_1000cny_idx", "gb_per_1000cny_idx",
        "balanced", "rank_balanced", "rank_bw_value", "rank_compute_value", "rank_vram_value", "rank_price",
        "rank_price_per_gb", "llm_notes", "spec_source",
    ]
    d[out_cols].to_csv(PROC / "gpu_comparison.csv", index=False)
    d[d["main"]][out_cols].to_csv(PROC / "gpu_comparison_main.csv", index=False)
    d[~d["main"]][out_cols].to_csv(PROC / "gpu_comparison_low_sample.csv", index=False)

    # Update sample summary with derived comparison counts.
    summary = json.loads((PROC / "sample_summary.json").read_text())
    summary.update({
        "ranked_cards": int(main.shape[0]),
        "reference_only_cards": int((~d["main"]).sum()),
        "main_listing_observations": int(main["n"].sum()),
        "main_median_price_cny": float(main["price"].median()),
        "main_price_range_cny": [float(main["price"].min()), float(main["price"].max())],
        "main_median_price_gbp": float(main["price_gbp"].median()),
        "balanced_method": "geometric mean of bandwidth-per-CNY1000 index and peak-dense-compute-per-CNY1000 index (best of FP16/BF16/TF32/FP32), each scaled to best=100; ranked cards only",
        "value_ratio_units": "GB/s per CNY 1,000; peak dense compute TFLOPS per CNY 1,000 (best of FP16/BF16/TF32/FP32); GB VRAM per CNY 1,000",
    })
    (PROC / "sample_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")

    xlsx = PROC / "gpu_comparison.xlsx"
    excluded_path = PROC / "excluded_models.csv"
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            d[d["main"]][out_cols].to_excel(xw, sheet_name="Main comparison", index=False)
            d[~d["main"]][out_cols].to_excel(xw, sheet_name="Reference mods", index=False)
            summary_rows = [
                {"metric": k, "value": (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v)}
                for k, v in summary.items()
            ]
            pd.DataFrame(summary_rows).to_excel(xw, sheet_name="Sample summary", index=False)
            if excluded_path.exists():
                pd.read_csv(excluded_path).to_excel(xw, sheet_name="Excluded products", index=False)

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
                    ws.column_dimensions[letter].width = min(max(11, max_len + 2), 70)
                for row in ws.iter_rows(min_row=2):
                    for c in row:
                        if isinstance(c.value, float):
                            c.number_format = "#,##0.00"
    except Exception as exc:  # noqa: BLE001
        print("Excel export skipped:", exc)


def annotate(ax, x, y, text, offset, ha="left", va="bottom", fontsize=7.2):
    ax.annotate(
        text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
        fontsize=fontsize, color="#1b1b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72),
        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=2),
    )


def fy(v: float) -> str:
    return f"¥{v:,.0f}"


def make_charts(d: pd.DataFrame, main: pd.DataFrame) -> None:
    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 12,
        "axes.titleweight": "bold", "axes.labelsize": 10, "figure.dpi": 150,
    })
    by = d.set_index("sku")

    # ---------- 1. Bandwidth vs price ----------
    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    for vendor, g in main.groupby("vendor"):
        ax.scatter(g["price"], g["bandwidth_gbs"], s=g["vram_gb"] * 9 + 35, alpha=0.80,
                   color=COLORS[vendor], edgecolor="white", linewidth=0.8, label=vendor, zorder=3)
    # reference-only cards as hollow diamonds
    for vendor, g in d[~d["main"]].groupby("vendor"):
        ax.scatter(g["price"], g["bandwidth_gbs"], s=g["vram_gb"] * 9 + 35, marker="D", facecolors="none",
                   edgecolors=COLORS[vendor], linewidth=1.7, label=f"{vendor} - reference only", zorder=4)
    xs = np.geomspace(1000, 150000, 400)
    for k, ymax in [(20, 700), (50, 1400), (100, 2000), (200, 2000), (400, 2000)]:
        ys = k * xs / 1000
        mask = (ys >= min(150, 0.09 * k)) & (ys <= ymax) & (xs <= 150000)
        if not mask.any():
            continue
        ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
    offsets = {
        "v100_16gb_xianyu": (8, 12), "tesla_t10_16gb": (8, -18), "mi50_32gb": (8, 14),
        "rtx_2080_ti_22gb_mod": (-8, -20), "rx_7900_xtx_24gb": (8, -22),
        "rtx_3090_24gb": (-8, 14), "mi100_32gb": (-8, 14), "rtx_4080_super_32gb_mod": (-8, -24),
        "rtx_3090_48gb_mod": (-8, 14), "rtx_4090_48gb_mod": (-8, 20),
        "rtx_5090_32gb": (8, 12), "a100_80gb_pcie": (-8, 22), "rtx_pro_6000_blackwell_96gb": (-8, 14),
    }
    for sku, off in offsets.items():
        if sku not in by.index:
            continue
        r = by.loc[sku]
        label = "RTX 4090 24GB / 4090 48GB (ref)" if sku == "rtx_4090_48gb_mod" else r["short"]
        annotate(ax, r["price"], r["bandwidth_gbs"], label, off,
                 ha="right" if off[0] < 0 else "left", va="top" if off[1] < 0 else "bottom")
    ax.set_xscale("log")
    ax.set_xlim(950, 170000)
    ax.set_ylim(150, 2050)
    ax.set_xlabel("Median Xianyu asking price (CNY, log scale)")
    ax.set_ylabel("VRAM bandwidth (GB/s)")
    ax.set_title(f"VRAM bandwidth vs price: Xianyu China active listings, {SNAPSHOT}")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.35)
    ticks = [1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000, 100000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["¥1k", "¥2k", "¥3k", "¥5k", "¥7.5k", "¥10k", "¥15k", "¥20k", "¥30k", "¥50k", "¥100k"])
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["NVIDIA"], markersize=11, label="NVIDIA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["AMD"], markersize=11, label="AMD"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#666666", markersize=9, label="reference-only mod"),
    ]
    size_handles = [
        plt.scatter([], [], s=gb * 9 + 35, color="#777777", alpha=0.5, edgecolor="white", label=f"{gb} GB")
        for gb in [16, 24, 32, 48, 80]
    ]
    leg1 = ax.legend(handles=handles, loc="upper left", frameon=True, title="Vendor", fontsize=7.5)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="lower right", frameon=True, title="VRAM", fontsize=7.5,
              labelspacing=1.2, borderpad=0.7)
    fig.text(0.01, 0.01,
             f"43 tracked cards with ≥3 valid Xianyu listings plus 2 reference-only modded cards. Dashed lines = 20, 50, 100, 200 and 400 GB/s per CNY 1,000; higher/left is better. Asking prices, not sold prices; shipping/import costs excluded.",
             fontsize=7.0, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "bandwidth_vs_price.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 2. Peak dense compute vs price ----------
    fig, ax = plt.subplots(figsize=(11.8, 7.6))
    for vendor, g in main.groupby("vendor"):
        ax.scatter(g["price"], g["compute_dense_tflops"], s=g["vram_gb"] * 8 + 35, alpha=0.80,
                   color=COLORS[vendor], edgecolor="white", linewidth=0.8, label=vendor, zorder=3)
    for vendor, g in d[~d["main"]].groupby("vendor"):
        ax.scatter(g["price"], g["compute_dense_tflops"], s=g["vram_gb"] * 8 + 35, marker="D", facecolors="none",
                   edgecolors=COLORS[vendor], linewidth=1.7, label=f"{vendor} - reference only", zorder=4)
    xs = np.geomspace(1000, 150000, 400)
    for k in [1, 3, 10, 30, 100]:
        ys = k * xs / 1000
        mask = (ys >= 0.1) & (ys <= 700) & (xs <= 150000)
        ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
    offsets = {
        "p40_24gb": (8, 8), "v100_16gb_xianyu": (8, 12), "tesla_t10_16gb": (8, -18),
        "rtx_2080_ti_22gb_mod": (-8, -20), "rx_9070_xt_16gb": (8, 14),
        "rtx_3090_24gb": (-8, -20), "rtx_3090_48gb_mod": (8, -20),
        "rtx_4090_48gb_mod": (-8, 18), "rtx_4090d_48gb_mod": (8, 14),
        "rtx_5090_d_32gb": (8, -18), "l40s_48gb": (8, 14),
        "rtx_5090_32gb": (8, 14), "a100_80gb_pcie": (-8, -24),
        "rtx_pro_6000_blackwell_96gb": (-8, 14),
    }
    for sku, off in offsets.items():
        if sku not in by.index:
            continue
        r = by.loc[sku]
        label = "RTX 4090 24GB / 4090 48GB (ref)" if sku == "rtx_4090_48gb_mod" else r["short"]
        annotate(ax, r["price"], r["compute_dense_tflops"], label, off,
                 ha="right" if off[0] < 0 else "left", va="top" if off[1] < 0 else "bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(950, 170000)
    ax.set_ylim(0.10, 800)
    ax.set_xlabel("Median Xianyu asking price (CNY, log scale)")
    ax.set_ylabel("Peak dense compute (TFLOPS, log scale)")
    ax.set_title(f"Peak dense compute vs price (best of FP16/BF16/TF32/FP32): Xianyu China active listings, {SNAPSHOT}")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.35)
    ticks = [1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000, 30000, 50000, 100000]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["¥1k", "¥2k", "¥3k", "¥5k", "¥7.5k", "¥10k", "¥15k", "¥20k", "¥30k", "¥50k", "¥100k"])
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500])
    ax.set_yticklabels(["0.2", "0.5", "1", "2", "5", "10", "20", "50", "100", "200", "500"])
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["NVIDIA"], markersize=11, label="NVIDIA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["AMD"], markersize=11, label="AMD"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="none", markeredgecolor="#666666", markersize=9, label="reference-only mod"),
    ]
    size_handles = [
        plt.scatter([], [], s=gb * 8 + 35, color="#777777", alpha=0.5, edgecolor="white", label=f"{gb} GB")
        for gb in [16, 24, 32, 48, 80]
    ]
    leg1 = ax.legend(handles=handles, loc="upper left", frameon=True, title="Vendor", fontsize=7.5)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="lower right", frameon=True, title="VRAM", fontsize=7.5,
              labelspacing=1.2, borderpad=0.7)
    fig.text(0.01, 0.01,
             "Peak dense compute = max of FP16, BF16, TF32 and FP32 (no 2:4 sparsity). Dashed lines = 1, 3, 10, 30 and 100 TFLOPS per CNY 1,000. P40 uses FP32 (11.76 TFLOPS); its FP16 rate is 0.183 TFLOPS (1:64).",
             fontsize=7.0, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "fp16_vs_price.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 3. Value leaders, three panels ----------
    fig, axes = plt.subplots(1, 3, figsize=(17.2, 7.6))
    panels = [
        ("bw_per_1000cny", "Bandwidth per CNY 1,000\n(GB/s per ¥1,000)", "{:.0f}"),
        ("compute_per_1000cny", "Peak dense compute per CNY 1,000\n(TFLOPS per ¥1,000)", "{:.2f}"),
        ("gb_per_1000cny", "VRAM per CNY 1,000\n(GB per ¥1,000)", "{:.2f}"),
    ]
    for ax, (col, title, fmt) in zip(axes, panels):
        top = main.nlargest(12, col).sort_values(col)
        colors = top["vendor"].map(COLORS)
        bars = ax.barh(top["short"], top[col], color=colors, alpha=0.88, edgecolor="white")
        for bar, (_, r) in zip(bars, top.iterrows()):
            if r["modded"]:
                bar.set_hatch("//")
            ax.text(bar.get_width() * 1.015, bar.get_y() + bar.get_height() / 2,
                    fmt.format(r[col]), va="center", ha="left", fontsize=7.2, color="#222222")
        ax.set_title(title, fontsize=10.0)
        ax.set_xlim(0, top[col].max() * 1.26)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
        ax.tick_params(axis="y", labelsize=7.6)
        ax.set_xlabel("")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["NVIDIA"], label="NVIDIA"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["AMD"], label="AMD"),
        plt.Rectangle((0, 0), 1, 1, facecolor="#999999", hatch="//", edgecolor="white", label="modded card"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle(f"Top 12 used GPUs by value metric (Xianyu China, {SNAPSHOT})", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, 0.005,
             "Main table: 43 cards with ≥3 valid Xianyu listings. Modded cards are hatched. High ratios are better; prices are asking medians, not sold prices.",
             ha="center", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS / "value_leaders.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 4. Balanced value ranking ----------
    top = main.nlargest(20, "balanced").sort_values("balanced")
    fig, ax = plt.subplots(figsize=(11.5, 8.2))
    colors = top["vendor"].map(COLORS)
    bars = ax.barh(top["short"], top["balanced"], color=colors, alpha=0.88, edgecolor="white")
    for bar, (_, r) in zip(bars, top.iterrows()):
        if r["modded"]:
            bar.set_hatch("//")
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{r['balanced']:.1f}  ({fy(r['price'])})", va="center", fontsize=7.8, color="#222222")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Balanced value score (geometric mean of bandwidth-per-¥1,000 and peak-dense-compute-per-¥1,000 indices; best = 100)")
    ax.set_title(f"Best balanced price/performance for LLM inference\n(Xianyu China active listings, {SNAPSHOT})")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
    fig.text(0.01, 0.01,
             "Score balances decode-relevant bandwidth per yuan and compute-relevant peak dense compute per yuan (best of FP16/BF16/TF32/FP32). It does not price software support, cooling, adapters, modding risk or warranty.",
             fontsize=7.3, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "balanced_ranking.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    d, main_df = load_and_compute()
    save_tables(d, main_df)
    make_charts(d, main_df)
    make_report(d, main_df, ROOT, SNAPSHOT, QUOTE_WINDOW)
    print(f"Loaded {len(d)} cards: {len(main_df)} ranked + {(~d['main']).sum()} reference-only")
    cols = ["sku", "short", "modded", "price_cny", "bandwidth_gbs", "compute_dense_tflops", "compute_format", "vram_gb",
            "bw_per_1000cny", "compute_per_1000cny", "gb_per_1000cny", "balanced", "rank_balanced"]
    print("\nTop 20 balanced:")
    print(main_df.head(20)[cols].to_string(index=False))
    print("\nTop 10 by bandwidth/¥1,000:")
    print(main_df.nlargest(10, "bw_per_1000cny")[["sku", "price_cny", "bw_per_1000cny", "rank_balanced"]].to_string(index=False))
    print("\nTop 10 by peak dense compute/¥1,000:")
    print(main_df.nlargest(10, "compute_per_1000cny")[["sku", "price_cny", "compute_dense_tflops", "compute_format", "compute_per_1000cny", "rank_balanced"]].to_string(index=False))
    print("\nTop 10 by GB/¥1,000:")
    print(main_df.nlargest(10, "gb_per_1000cny")[["sku", "price_cny", "gb_per_1000cny", "rank_balanced"]].to_string(index=False))


if __name__ == "__main__":
    main()
