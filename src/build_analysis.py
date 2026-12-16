#!/usr/bin/env python3
"""Merge specs with eBay price medians, compute value metrics, charts, Excel, report."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
CHARTS = ROOT / "charts"
REPORT = ROOT / "REPORT.md"
SNAPSHOT = "15 December 2026"

SHORT = {
    "v100_16gb_sxm2": "V100 SXM2 16GB",
    "mi50_16gb": "MI50 16GB",
    "p100_16gb_pcie": "P100 PCIe 16GB",
    "p40_24gb": "P40 24GB",
    "radeon_vii_16gb": "Radeon VII 16GB",
    "v100_16gb_pcie": "V100 PCIe 16GB",
    "rx_6800_16gb": "RX 6800 16GB",
    "radeon_pro_vii_16gb": "Radeon Pro VII 16GB",
    "rx_6800_xt_16gb": "RX 6800 XT 16GB",
    "t4_16gb": "Tesla T4 16GB",
    "rtx_4060_ti_16gb": "RTX 4060 Ti 16GB",
    "rx_6900_xt_16gb": "RX 6900 XT 16GB",
    "rx_9060_xt_16gb": "RX 9060 XT 16GB",
    "mi50_32gb": "MI50 32GB",
    "rx_6950_xt_16gb": "RX 6950 XT 16GB",
    "rx_7800_xt_16gb": "RX 7800 XT 16GB",
    "v100_32gb_sxm2": "V100 SXM2 32GB",
    "rx_9070_16gb": "RX 9070 16GB",
    "rtx_5060_ti_16gb": "RTX 5060 Ti 16GB",
    "rx_7900_xt_20gb": "RX 7900 XT 20GB",
    "rx_9070_xt_16gb": "RX 9070 XT 16GB",
    "v100_32gb_pcie": "V100 PCIe 32GB",
    "rtx_2000_ada_16gb": "RTX 2000 Ada 16GB",
    "titan_rtx_24gb": "Titan RTX 24GB",
    "v100s_32gb": "V100S PCIe 32GB",
    "rtx_4070_ti_super_16gb": "RTX 4070 Ti SUPER 16GB",
    "quadro_rtx_6000_24gb": "Quadro RTX 6000 24GB",
    "rtx_a4000_16gb": "RTX A4000 16GB",
    "rtx_4080_16gb": "RTX 4080 16GB",
    "rx_7900_xtx_24gb": "RX 7900 XTX 24GB",
    "rtx_3090_24gb": "RTX 3090 24GB",
    "rtx_4080_super_16gb": "RTX 4080 SUPER 16GB",
    "rtx_5070_ti_16gb": "RTX 5070 Ti 16GB",
    "rtx_a4500_20gb": "RTX A4500 20GB",
    "rtx_3090_ti_24gb": "RTX 3090 Ti 24GB",
    "mi100_32gb": "MI100 32GB",
    "rtx_5080_16gb": "RTX 5080 16GB",
    "quadro_rtx_8000_48gb": "Quadro RTX 8000 48GB",
    "rtx_a5000_24gb": "RTX A5000 24GB",
    "a30_24gb": "NVIDIA A30 24GB",
    "l4_24gb": "NVIDIA L4 24GB",
    "rtx_4090_24gb": "RTX 4090 24GB",
    "mi210_64gb": "MI210 64GB",
    "a40_48gb": "NVIDIA A40 48GB",
    "rtx_a6000_48gb": "RTX A6000 48GB",
    "rtx_5090_32gb": "RTX 5090 32GB",
    "a100_40gb_pcie": "A100 40GB PCIe",
    "a100_80gb_pcie": "A100 80GB PCIe",
    "rtx_6000_ada_48gb": "RTX 6000 Ada 48GB",
    "l40s_48gb": "L40S 48GB",
    "rtx_4090_48gb_modded": "RTX 4090 48GB (modded)",
}
for k in SHORT:
    SHORT[k] = SHORT[k]

COLORS = {"NVIDIA": "#5b8c00", "AMD": "#d62839"}


def load_and_compute() -> tuple[pd.DataFrame, pd.DataFrame]:
    specs = pd.DataFrame(json.loads((ROOT / "config" / "gpu_specs.json").read_text()))
    prices = pd.read_csv(PROC / "price_summary_by_sku.csv")
    d = prices.merge(specs, on="sku", how="inner")
    d["name"] = d["name"].fillna(d["sku"])
    d["short"] = d["sku"].map(SHORT).fillna(d["name"])
    d["price"] = d["median_delivered_gbp"]
    d["main"] = (d["n"] >= 3) & (d["sku"] != "rtx_4090_48gb_modded")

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

    d["bw_per_gbp"] = d["bandwidth_gbs"] / d["price"]
    d["compute_per_gbp"] = d["compute_dense_tflops"] / d["price"]
    d["gb_per_100gbp"] = d["vram_gb"] / d["price"] * 100
    d["gbp_per_100gbs"] = d["price"] / (d["bandwidth_gbs"] / 100)
    d["gbp_per_tflops"] = d["price"] / d["compute_dense_tflops"]
    d["tflops_per_w"] = d["compute_dense_tflops"] / d["tdp_w"]
    d["gbps_per_w"] = d["bandwidth_gbs"] / d["tdp_w"]
    d["uk_median"] = np.where(d["n_uk"] >= 3, d["median_uk_item_gbp"], np.nan)
    d["uk_note"] = np.where(
        d["n_uk"] >= 3, "UK-only median available", "UK-only n=" + d["n_uk"].astype(str)
    )
    main = d[d["main"]].copy()
    for col in ["bw_per_gbp", "compute_per_gbp", "gb_per_100gbp"]:
        main[col + "_idx"] = main[col] / main[col].max() * 100
    main["balanced"] = np.sqrt(main["bw_per_gbp_idx"] * main["compute_per_gbp_idx"])
    main["rank_balanced"] = main["balanced"].rank(ascending=False, method="min").astype(int)
    main["rank_bw_value"] = main["bw_per_gbp"].rank(ascending=False, method="min").astype(int)
    main["rank_compute_value"] = main["compute_per_gbp"].rank(ascending=False, method="min").astype(int)
    main["rank_vram_value"] = main["gb_per_100gbp"].rank(ascending=False, method="min").astype(int)
    main["rank_price"] = main["price"].rank(ascending=True, method="min").astype(int)
    d = d.merge(
        main[
            [
                "sku", "bw_per_gbp_idx", "compute_per_gbp_idx", "gb_per_100gbp_idx", "balanced",
                "rank_balanced", "rank_bw_value", "rank_compute_value", "rank_vram_value", "rank_price",
            ]
        ],
        on="sku",
        how="left",
    )
    d = d.sort_values(["main", "rank_balanced", "price"], ascending=[False, True, True])
    return d, main.sort_values("balanced", ascending=False).reset_index(drop=True)


def save_tables(d: pd.DataFrame, main: pd.DataFrame) -> None:
    out_cols = [
        "sku", "name", "short", "vendor", "architecture", "release_year", "vram_gb", "memory_type",
        "bus_bits", "bandwidth_gbs", "fp16_dense_tflops", "fp16_basis", "fp16_vector_tflops",
        "bf16_dense_tflops", "tf32_dense_tflops", "fp32_dense_tflops", "compute_format",
        "compute_dense_tflops", "compute_basis", "tdp_w",
        "form_factor", "cooling", "main", "n", "n_uk", "n_shipping_known", "n_collection", "n_best_offer",
        "median_item_gbp", "median_delivered_gbp", "uk_median", "min_item_gbp", "max_item_gbp",
        "min_total_gbp", "max_total_gbp", "bw_per_gbp", "compute_per_gbp", "gb_per_100gbp", "gbp_per_100gbs",
        "gbp_per_tflops", "tflops_per_w", "gbps_per_w", "bw_per_gbp_idx", "compute_per_gbp_idx",
        "gb_per_100gbp_idx", "balanced", "rank_balanced", "rank_bw_value", "rank_compute_value",
        "rank_vram_value", "rank_price", "llm_notes", "spec_source",
    ]
    d[out_cols].to_csv(PROC / "gpu_comparison.csv", index=False)
    d[d["main"]][out_cols].to_csv(PROC / "gpu_comparison_main.csv", index=False)
    d[~d["main"]][out_cols].to_csv(PROC / "gpu_comparison_low_sample.csv", index=False)

    # Excel workbook
    xlsx = PROC / "gpu_comparison.xlsx"
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            d[d["main"]][out_cols].to_excel(xw, sheet_name="Main comparison", index=False)
            d[~d["main"]][out_cols].to_excel(xw, sheet_name="Low sample", index=False)
            summary_rows = [{"metric": k, "value": v} for k, v in json.loads((PROC / "sample_summary.json").read_text()).items() if not isinstance(v, (dict, list))]
            pd.DataFrame(summary_rows).to_excel(xw, sheet_name="Sample summary", index=False)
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


def annotate(ax, x, y, text, offset, ha="left", va="bottom", fontsize=7.5):
    ax.annotate(
        text, (x, y), xytext=offset, textcoords="offset points", ha=ha, va=va,
        fontsize=fontsize, color="#1b1b1b",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.72),
        arrowprops=dict(arrowstyle="-", color="#777777", lw=0.6, shrinkA=0, shrinkB=2),
    )


def make_charts(d: pd.DataFrame, main: pd.DataFrame) -> None:
    CHARTS.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "figure.dpi": 150,
        }
    )

    # ---------- 1. Bandwidth vs delivered price ----------
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    for vendor, g in main.groupby("vendor"):
        ax.scatter(
            g["price"], g["bandwidth_gbs"], s=g["vram_gb"] * 11 + 35, alpha=0.78,
            color=COLORS[vendor], edgecolor="white", linewidth=0.8, label=vendor, zorder=3,
        )
    xs = np.geomspace(120, 24000, 400)
    for k, ymax in [(0.25, 700), (0.5, 1100), (1.0, 1400), (2.0, 1500), (4.0, 1300)]:
        ys = k * xs
        mask = (ys >= 180) & (ys <= ymax) & (xs <= 24000)
        ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
        xi, yi = xs[mask][-1], ys[mask][-1]
        ax.text(xi * 0.96, yi * 1.015, f"{k:g} GB/s per £", fontsize=7, color="#666666", ha="right", va="bottom")
    offsets = {
        "v100_16gb_sxm2": (8, 16), "mi50_16gb": (2, -26), "radeon_vii_16gb": (-4, 18),
        "p100_16gb_pcie": (-4, -26), "v100_16gb_pcie": (-8, -26), "p40_24gb": (8, -24),
        "mi50_32gb": (8, 16), "v100_32gb_sxm2": (-8, -28), "v100_32gb_pcie": (10, 12),
        "v100s_32gb": (-8, 18), "mi100_32gb": (8, 14), "rx_9070_xt_16gb": (-8, -26),
        "rx_7900_xtx_24gb": (10, -28), "rtx_3090_24gb": (8, 16), "rtx_4090_24gb": (8, 16),
        "a100_40gb_pcie": (-8, -26), "rtx_5090_32gb": (8, 14), "a100_80gb_pcie": (-8, -28),
        "mi210_64gb": (8, 10),
    }
    for sku, off in offsets.items():
        row = main[main["sku"] == sku]
        if row.empty:
            continue
        r = row.iloc[0]
        annotate(ax, r["price"], r["bandwidth_gbs"], SHORT[sku], off,
                 ha="right" if off[0] < 0 else "left", va="top" if off[1] < 0 else "bottom")
    ax.set_xscale("log")
    ax.set_xlim(120, 30000)
    ax.set_ylim(150, 2000)
    ax.set_xlabel("Median delivered used price on eBay UK to London (GBP, log scale)")
    ax.set_ylabel("VRAM bandwidth (GB/s)")
    ax.set_title("VRAM bandwidth per pound: used GPUs delivered to London, 15 Dec 2026")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.35)
    ax.set_xticks([150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000])
    ax.set_xticklabels(["£150", "£200", "£300", "£500", "£750", "£1k", "£1.5k", "£2k", "£3k", "£5k", "£7.5k", "£10k", "£20k"])
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["NVIDIA"], markersize=11, label="NVIDIA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["AMD"], markersize=11, label="AMD"),
    ]
    size_handles = [
        plt.scatter([], [], s=gb * 11 + 35, color="#777777", alpha=0.5, edgecolor="white", label=f"{gb} GB")
        for gb in [16, 24, 32, 48, 80]
    ]
    leg1 = ax.legend(handles=handles, loc="upper left", frameon=True, title="Vendor", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="lower right", frameon=True, title="VRAM", fontsize=8, labelspacing=1.25, borderpad=0.7)
    fig.text(0.01, 0.01, "48 GPUs with ≥3 qualifying used Buy-It-Now offers. Dashed lines = constant GB/s per £; higher/left is better.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "bandwidth_vs_price.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 2. Peak dense compute vs delivered price ----------
    fig, ax = plt.subplots(figsize=(11.5, 7.4))
    for vendor, g in main.groupby("vendor"):
        ax.scatter(
            g["price"], g["compute_dense_tflops"], s=g["vram_gb"] * 9 + 35, alpha=0.78,
            color=COLORS[vendor], edgecolor="white", linewidth=0.8, label=vendor, zorder=3,
        )
    xs = np.geomspace(120, 24000, 400)
    for k in [0.01, 0.03, 0.1, 0.3, 1.0]:
        ys = k * xs
        mask = (ys >= 0.1) & (ys <= 650) & (xs <= 24000)
        ax.plot(xs[mask], ys[mask], ls="--", lw=0.8, color="#9a9a9a", alpha=0.65, zorder=1)
    offsets = {
        "v100_16gb_sxm2": (8, 14), "v100_16gb_pcie": (-8, -26), "rx_9070_xt_16gb": (8, 16),
        "rx_9070_16gb": (-8, 18), "v100_32gb_sxm2": (-8, -26), "rtx_3090_24gb": (8, -26),
        "rtx_4090_24gb": (-8, 14), "rtx_5090_32gb": (8, 14), "mi100_32gb": (8, 16),
        "mi50_32gb": (-8, -26), "mi50_16gb": (8, 10), "p100_16gb_pcie": (8, 12),
        "p40_24gb": (-8, -20), "a100_80gb_pcie": (8, 14), "a100_40gb_pcie": (-8, -26),
    }
    for sku, off in offsets.items():
        row = main[main["sku"] == sku]
        if row.empty:
            continue
        r = row.iloc[0]
        annotate(ax, r["price"], r["compute_dense_tflops"], SHORT[sku], off,
                 ha="right" if off[0] < 0 else "left", va="top" if off[1] < 0 else "bottom")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(120, 30000)
    ax.set_ylim(0.10, 750)
    ax.set_xlabel("Median delivered used price on eBay UK to London (GBP, log scale)")
    ax.set_ylabel("Peak dense compute (TFLOPS, log scale)")
    ax.set_title("Peak dense compute per pound (best of FP16/BF16/TF32/FP32): used GPUs delivered to London, 15 Dec 2026")
    ax.grid(True, which="both", ls=":", lw=0.5, alpha=0.35)
    ax.set_xticks([150, 200, 300, 500, 750, 1000, 1500, 2000, 3000, 5000, 7500, 10000, 20000])
    ax.set_xticklabels(["£150", "£200", "£300", "£500", "£750", "£1k", "£1.5k", "£2k", "£3k", "£5k", "£7.5k", "£10k", "£20k"])
    ax.set_yticks([0.2, 1, 3, 10, 30, 100, 300])
    ax.set_yticklabels(["0.2", "1", "3", "10", "30", "100", "300"])
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["NVIDIA"], markersize=11, label="NVIDIA"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS["AMD"], markersize=11, label="AMD"),
    ]
    size_handles = [
        plt.scatter([], [], s=gb * 9 + 35, color="#777777", alpha=0.5, edgecolor="white", label=f"{gb} GB")
        for gb in [16, 24, 32, 48, 80]
    ]
    leg1 = ax.legend(handles=handles, loc="upper left", frameon=True, title="Vendor", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="lower right", frameon=True, title="VRAM", fontsize=8, labelspacing=1.25, borderpad=0.7)
    fig.text(0.01, 0.01, "Peak dense compute = max of FP16, BF16, TF32 and FP32 (no 2:4 sparsity). Dashed lines = 0.01, 0.03, 0.1, 0.3 and 1.0 TFLOPS per £ (bottom-right to top-left). P40 uses FP32 (11.76 TFLOPS); its FP16 rate is 0.183 TFLOPS (1:64).", fontsize=7.3, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "fp16_vs_price.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 3. Value leaders, three panels ----------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 7.2))
    panels = [
        ("bw_per_gbp", "VRAM bandwidth per £ (GB/s per £)", "{:.2f}"),
        ("compute_per_gbp", "Peak dense compute per £ (TFLOPS per £)", "{:.3f}"),
        ("gb_per_100gbp", "VRAM per £100 (GB per £100)", "{:.2f}"),
    ]
    for ax, (col, title, fmt) in zip(axes, panels):
        top = main.nlargest(12, col).sort_values(col)
        colors = top["vendor"].map(COLORS)
        bars = ax.barh(top["short"], top[col], color=colors, alpha=0.88, edgecolor="white")
        for bar, (_, r) in zip(bars, top.iterrows()):
            ax.text(bar.get_width() * 1.015, bar.get_y() + bar.get_height() / 2,
                    fmt.format(r[col]), va="center", ha="left", fontsize=7.5, color="#222222")
        ax.set_title(title, fontsize=10.5)
        ax.set_xlim(0, top[col].max() * 1.24)
        ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlabel("")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=COLORS["NVIDIA"], label="NVIDIA"),
        plt.Rectangle((0, 0), 1, 1, color=COLORS["AMD"], label="AMD"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.985))
    fig.suptitle("Top 12 used GPUs by value metric (eBay UK delivered to London, 15 Dec 2026)", fontsize=14, fontweight="bold", y=1.02)
    fig.text(0.5, 0.005, "Main table: 48 GPUs with ≥3 qualifying used Buy-It-Now offers. V100 SXM2 prices are bare modules; add adapter/cooling. High ratios are better.", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 0.95])
    fig.savefig(CHARTS / "value_leaders.png", bbox_inches="tight")
    plt.close(fig)

    # ---------- 4. Balanced value ranking ----------
    top = main.nlargest(20, "balanced").sort_values("balanced")
    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    colors = top["vendor"].map(COLORS)
    bars = ax.barh(top["short"], top["balanced"], color=colors, alpha=0.88, edgecolor="white")
    for bar, (_, r) in zip(bars, top.iterrows()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2,
                f"{r['balanced']:.1f}  (${r['price']:,.0f})".replace("$", "£"),
                va="center", fontsize=8, color="#222222")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Balanced value score (geometric mean of bandwidth-per-£ index and peak-dense-compute-per-£ index; best = 100)")
    ax.set_title("Best balanced price/performance for LLM inference\n(used eBay GPUs delivered to London, 15 Dec 2026)")
    ax.grid(axis="x", ls=":", lw=0.5, alpha=0.4)
    fig.text(0.01, 0.01, "Score balances decode-relevant bandwidth/£ and compute-relevant peak dense compute/£ (best of FP16/BF16/TF32/FP32). It does not price in software support, cooling or adapters.", fontsize=7.5, color="#555555")
    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(CHARTS / "balanced_ranking.png", bbox_inches="tight")
    plt.close(fig)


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


def make_report(d: pd.DataFrame, main: pd.DataFrame) -> None:
    by = {r["sku"]: r for _, r in d.iterrows()}
    low = d[~d["main"]].copy()
    agg_all = pd.read_csv(PROC / "price_summary_by_sku.csv")
    cmp_row = agg_all[agg_all["sku"] == "cmp_100hx_210_16gb"].iloc[0]

    def p(sku, col="price"):
        return by[sku][col]

    def f(sku, col, nd=2):
        return f"{by[sku][col]:,.{nd}f}"

    summary = json.loads((PROC / "sample_summary.json").read_text())
    n_main = int(main.shape[0])
    n_offers = int(summary["unique_offers"])
    total_clean = int(summary["clean_listings"])
    matched_cards = int(summary["matched_cards_reviewed"])
    duplicates_removed = int(summary["duplicate_offers_removed"])

    # Key card table
    key_skus = [
        "mi50_16gb", "mi50_32gb", "v100_16gb_sxm2", "v100_16gb_pcie", "v100_32gb_sxm2",
        "v100_32gb_pcie", "v100s_32gb", "mi100_32gb", "mi210_64gb",
    ]
    key_rows = []
    verdicts = {
        "mi50_16gb": "Cheapest high-bandwidth 16GB card; best plug-and-play GB/s per £. ROCm/Linux, no matrix cores/BF16.",
        "mi50_32gb": "Best capacity + bandwidth per £ at 32GB; ~3.1x the 16GB price for double VRAM. Same compute as 16GB.",
        "v100_16gb_sxm2": "Top score on every value metric, but bare SXM2 module: needs adapter/cooler or server board.",
        "v100_16gb_pcie": "Best plug-and-play CUDA compute per £; 900 GB/s, 112 TFLOPS, 16GB. Needs fan/shroud; no BF16.",
        "v100_32gb_sxm2": "Cheapest 32GB V100; adapter cost applies. Better compute/£ than MI50 32GB, less bandwidth/£.",
        "v100_32gb_pcie": "Convenient 32GB CUDA, but V100S 32GB costs ~17% more for +26% bandwidth and +16% FP16. No BF16.",
        "v100s_32gb": "Best V100 and best plug-and-play 32GB CUDA value here; passive cooling; no BF16.",
        "mi100_32gb": "32GB HBM2 + 1.2 TB/s + 184.6 TFLOPS, but n=3 and median is not a value leader. A cheaper listing changes the case.",
        "mi210_64gb": "Cheapest route to 64GB; 1.6 TB/s and 181 TFLOPS. n=4, one £799 outlier, passive, ROCm only. High risk/reward.",
    }
    for sku in key_skus:
        r = by[sku]
        key_rows.append([
            r["name"], str(r["vram_gb"]), f"{r['bandwidth_gbs']:.0f}", f"{r['compute_dense_tflops']:.1f} ({r['compute_format']})",
            money(r["median_item_gbp"]), money(r["median_delivered_gbp"]),
            f"{int(r['n'])} ({int(r['n_uk'])})", f"{r['bw_per_gbp']:.2f}", f"{r['compute_per_gbp']:.3f}",
            f"{r['gb_per_100gbp']:.2f}", verdicts[sku],
        ])
    key_table = md_table(
        ["GPU", "VRAM GB", "BW GB/s", "Peak dense TFLOPS (format)", "Item median", "Delivered median", "n (UK n)", "GB/s per £", "TFLOPS per £", "GB per £100", "Read"],
        key_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # Top 20 balanced table
    top_rows = []
    for _, r in main.head(20).iterrows():
        top_rows.append([
            f"{int(r['rank_balanced'])}. {r['short']}", r["vendor"], str(r["vram_gb"]), f"{r['bandwidth_gbs']:.0f}",
            f"{r['compute_dense_tflops']:.1f} ({r['compute_format']})", f"{r['tdp_w']:.0f}", money(r["price"]), str(int(r["n"])),
            f"{r['bw_per_gbp']:.2f}", f"{r['compute_per_gbp']:.3f}", f"{r['gb_per_100gbp']:.2f}",
            f"{r['balanced']:.1f}",
        ])
    top20_table = md_table(
        ["Rank / GPU", "Vendor", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "TDP W", "Delivered £", "n", "GB/s per £", "TFLOPS per £", "GB per £100", "Balanced"],
        top_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    # Full table
    full_rows = []
    for _, r in main.iterrows():
        full_rows.append([
            r["short"], r["vendor"], str(r["vram_gb"]), f"{r['bandwidth_gbs']:.0f}", f"{r['compute_dense_tflops']:.2f} ({r['compute_format']})",
            f"{r['tdp_w']:.0f}", money(r["price"]), str(int(r["n"])), f"{r['bw_per_gbp']:.2f}",
            f"{r['compute_per_gbp']:.3f}", f"{r['gb_per_100gbp']:.2f}", f"{r['balanced']:.1f}",
        ])
    full_table = md_table(
        ["GPU", "Vendor", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "TDP W", "Delivered £", "n", "GB/s per £", "TFLOPS per £", "GB per £100", "Balanced"],
        full_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    # Low sample table
    low_rows = []
    low_notes = {
        "l40s_48gb": "n=2 standalone cards (rest are full servers); passive 350W; CUDA/FP8; not ranked.",
        "rtx_6000_ada_48gb": "n=1; active 48GB workstation card; strong specs but no market depth.",
        "rtx_4090_48gb_modded": "Third-party 48GB modification, not factory spec; n=1; no warranty, BIOS/resale risk; excluded from ranking.",
    }
    for _, r in low.iterrows():
        low_rows.append([
            r["name"], str(r["vram_gb"]), f"{r['bandwidth_gbs']:.0f}", f"{r['compute_dense_tflops']:.1f} ({r['compute_format']})",
            money(r["median_delivered_gbp"]), str(int(r["n"])), low_notes.get(r["sku"], ""),
        ])
    low_rows.append([
        "CMP 100HX-210 16GB", "16", "—", "—", f"£{cmp_row['median_delivered_gbp']:,.0f}", "1",
        "V100-class mining card (not a Tesla V100); n=1; BIOS/driver/display-output caveats; not ranked.",
    ])
    low_table = md_table(
        ["GPU", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "Delivered £", "n", "Note"],
        low_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # Scenario picks
    picks_rows = [
        ["Cheapest 16GB with ~1 TB/s (plug-and-play)", "Radeon VII 16GB", money(p("radeon_vii_16gb")), f"{f('radeon_vii_16gb','bw_per_gbp')} GB/s per £, 27.7 TFLOPS. No CUDA, no matrix cores; ROCm/Vulkan.", "High bandwidth per £ but old architecture."],
        ["Cheapest 16GB with ~1 TB/s (Linux/ROCm, cheapest)", "MI50 16GB", money(p("mi50_16gb")), f"{f('mi50_16gb','bw_per_gbp')} GB/s per £, 26.5 TFLOPS. Needs cooling; gfx906 ROCm caveats.", "Best GB/s per £ among plug-and-play cards."],
        ["Best budget CUDA all-rounder (16GB)", "Tesla V100 PCIe 16GB", money(p("v100_16gb_pcie")), f"900 GB/s, 112 TFLOPS, 16GB. Passive: add fan/shroud. No BF16.", "Best peak dense-compute/£ among plug-and-play cards after V100 SXM2."],
        ["Best 16GB CUDA compute per £ if you can adapt SXM2", "Tesla V100 SXM2 16GB", money(p("v100_16gb_sxm2")) + " + adapter/cooler", "125 TFLOPS, 900 GB/s, 16GB. Bare module; budget adapter/cooling and check SXM2-to-PCIe support.", "Top value score, with integration risk."],
        ["Cheapest 24GB (quantized GGUF only)", "Tesla P40 24GB", money(p("p40_24gb")), "24GB for ~£250 and 346 GB/s; best dense compute is FP32 11.76 TFLOPS (its FP16 rate is 0.183 TFLOPS, 1/64). No tensor cores; use quantized kernels.", "Capacity per £ leader; FP32-only compute and old architecture."],
        ["Best 24GB CUDA / balanced", "RTX 3090 24GB", money(p("rtx_3090_24gb")), "936 GB/s, 142 TFLOPS, 24GB, CUDA/BF16, 350W. Expensive in this snapshot; 51 UK-located offers.", "Default 24GB CUDA pick if budget allows."],
        ["Cheapest 24GB with ~1 TB/s", "Radeon RX 7900 XTX 24GB", money(p("rx_7900_xtx_24gb")), "960 GB/s, 122.8 TFLOPS dense FP16 Matrix (61.4 vector), 24GB. Slightly cheaper than RTX 3090; no CUDA.", "Pick if you do not need CUDA."],
        ["Best 32GB capacity + bandwidth per £", "MI50 32GB", money(p("mi50_32gb")), f"{f('mi50_32gb','gb_per_100gbp')} GB per £100; 1 TB/s; only 26.5 TFLOPS peak dense compute (FP16 vector). Passive, ROCm.", "32GB on a budget, weak compute."],
        ["Best 32GB CUDA compute per £ (bare module)", "V100 SXM2 32GB", money(p("v100_32gb_sxm2")) + " + adapter/cooler", "125 TFLOPS, 900 GB/s, 32GB. Bare module; no BF16.", "Better compute/£ than MI50 32GB; adapter required."],
        ["Best plug-and-play 32GB CUDA", "V100S PCIe 32GB", money(p("v100s_32gb")), "1134 GB/s, 130 TFLOPS, 32GB, 250W. Costs ~17% more than V100 PCIe 32GB for better bandwidth and compute.", "Dominates V100 PCIe 32GB on value."],
        ["Best modern 16GB compute per £ (CUDA alternative)", "RTX 4060 Ti 16GB / RTX 4080 SUPER 16GB", money(p("rtx_4060_ti_16gb")) + " / " + money(p("rtx_4080_super_16gb")), "4060 Ti: 165W, 288 GB/s, 88 TFLOPS. 4080 SUPER: 320W, 736 GB/s, 209 TFLOPS. Both 16GB CUDA.", "4060 Ti = low-power budget; 4080 SUPER = faster but 16GB."],
        ["Best modern AMD compute per £", "RX 9070 XT 16GB (or RX 9070)", money(p("rx_9070_xt_16gb")) + " / " + money(p("rx_9070_16gb")), "195 / 145 TFLOPS dense FP16 matrix, 640 GB/s, 16GB. ROCm support newer; no CUDA.", "Strong compute/£; 16GB cap."],
        ["Best low-power 16GB", "Tesla T4 16GB / RTX 2000 Ada 16GB", money(p("t4_16gb")) + " / " + money(p("rtx_2000_ada_16gb")), "Both 70W, 16GB. T4: 320 GB/s, 65 TFLOPS, single-slot LP, passive. RTX 2000 Ada: 224 GB/s, 48 TFLOPS, CUDA/ECC.", "Buy only for power/space, not £/performance."],
        ["Cheapest 48GB", "Quadro RTX 8000 48GB", money(p("quadro_rtx_8000_48gb")), "48GB ECC, 672 GB/s, 130.5 TFLOPS, 260W. Old Turing, no BF16.", "Capacity per £ at 48GB."],
        ["Best actively cooled 48GB CUDA", "RTX A6000 48GB", money(p("rtx_a6000_48gb")), "768 GB/s, 154.8 TFLOPS dense, 48GB ECC, 300W, CUDA/BF16.", "RTX 5090 is faster for similar money but only 32GB."],
        ["Cheapest 64GB+", "MI210 64GB", money(p("mi210_64gb")), "64GB HBM2e, 1.6 TB/s, 181 TFLOPS dense. ROCm only, passive, n=4 with a £799 outlier.", "Best £/GB above 48GB; high risk."],
        ["Fastest / flagship", "RTX 5090 32GB", money(p("rtx_5090_32gb")), "1792 GB/s, 419 TFLOPS dense, 32GB, 575W, CUDA/FP8/FP4.", "Not a value pick; pay for speed."],
    ]
    picks_table = md_table(
        ["Need", "Pick", "Delivered median", "Why / caveat", "Verdict"],
        picks_rows,
        ["---", "---", "---:", "---", "---"],
    )

    # Practical model-fit rule of thumb
    fit_table = md_table(
        ["VRAM", "Rough 4-bit GGUF model range", "Typical cards here"],
        [
            ["16GB", "~7-10B parameters", "MI50 16, V100 16, P100, Radeon VII, RX 6800/6900/9070, RTX 4060 Ti/5060 Ti/4070 Ti SUPER/4080/4080 SUPER/5070 Ti/5080, T4, RTX 2000 Ada, A4000"],
            ["20-24GB", "~10-16B parameters", "P40, RTX 3090/3090 Ti, RX 7900 XT/XTX, Titan RTX, Quadro RTX 6000, RTX A4500/A5000, L4, A30"],
            ["32GB", "~16-22B parameters", "MI50 32, MI100, V100 32 (PCIe/SXM2), V100S, RTX 5090"],
            ["40-48GB", "~24-32B parameters", "A100 40, A40, RTX A6000, Quadro RTX 8000, RTX 6000 Ada, L40S, modded 4090 48GB"],
            ["64-80GB", "~36-60B parameters", "MI210 64, A100 80"],
        ],
        ["---", "---", "---"],
    )

    # Actual price range and UK-only note for key cards
    uk_notes = []
    for sku in ["rtx_3090_24gb", "rx_9070_xt_16gb", "rx_7900_xtx_24gb", "rtx_5090_32gb", "rtx_4090_24gb", "v100_32gb_pcie"]:
        r = by[sku]
        if r["n_uk"] >= 3:
            uk_notes.append(f"- **{r['short']}**: all-seller delivered median {money(r['price'])}; UK-located item median {money(r['median_uk_item_gbp'])} (n={int(r['n_uk'])} UK offers, {int(r['n'])} total).")
    uk_notes_text = "\n".join(uk_notes)

    report = f"""# Used GPU price/performance for LLM inference — eBay UK delivered to London

**Snapshot:** {SNAPSHOT} (UK) · **Currency:** GBP · **Location context:** delivery to London postcode SW1A 1AA  
**Scope:** AMD and NVIDIA GPUs, 16GB VRAM or more, Pascal or newer, used market, eBay UK Buy-It-Now listings.

![Bandwidth vs price](charts/bandwidth_vs_price.png)

## 1. Executive summary

- **{n_main} GPU variants** had at least 3 qualifying used Buy-It-Now offers delivered to London; they are ranked here. Another 3 cards with full specs (plus one V100-class mining card) had only 1–2 qualifying offers and are shown separately. The cleaned sample is **{total_clean} listings / {n_offers} unique offers** after removing parts, accessories, laptops/full systems, multi-GPU lots, new/unused stock and duplicate offers.
- **Compute metric — best dense format:** each GPU is scored on the highest dense compute among **FP16, BF16, TF32 and FP32** (no 2:4 sparsity). FP16 is the highest format for every card in this snapshot except the Tesla P40, where FP32 (11.76 TFLOPS) replaces its very weak FP16 rate (0.183 TFLOPS).
- **The value outlier is the Tesla V100 16GB SXM2 at £155 delivered.** It scores 100/100 on the balanced value index: {f('v100_16gb_sxm2','bw_per_gbp')} GB/s per £, {f('v100_16gb_sxm2','compute_per_gbp')} TFLOPS per £ and {f('v100_16gb_sxm2','gb_per_100gbp')} GB per £100. **Caveat:** that is a bare SXM2 module; you need an SXM2-to-PCIe adapter/cooler or an SXM2 baseboard, which adds cost and integration risk.
- **Best plug-and-play value:** **Tesla V100 PCIe 16GB at £319** (balanced score {f('v100_16gb_pcie','balanced',1)}, {f('v100_16gb_pcie','bw_per_gbp')} GB/s per £, 0.351 TFLOPS per £, 900 GB/s, 112 TFLOPS dense FP16, 16GB, CUDA). It is passive, so budget a fan/shroud; it has no BF16.
- **The MI50 16GB is the bandwidth-per-pound bargain at £210**: {f('mi50_16gb','bw_per_gbp')} GB/s per £ (1 TB/s HBM2) for 16GB, second only to the bare V100 SXM2 on bandwidth/£. It is *not* a compute card: 26.5 TFLOPS FP16 vector, no matrix cores, no BF16, no CUDA, old gfx906 ROCm/Linux support, passive cooling. The **Radeon VII 16GB at £279** is the plug-and-play AMD equivalent for ~£70 more.
- **The MI50 32GB costs £651 delivered**, about 3.1x the 16GB card for the same 1 TB/s bandwidth and same 26.5 TFLOPS, but it is the **best 32GB capacity + bandwidth per £**: {f('mi50_32gb','gb_per_100gbp')} GB per £100 and {f('mi50_32gb','bw_per_gbp')} GB/s per £. If you need 32GB for a larger quantized model, this is the value route; if you need prompt-processing compute, the V100 SXM2 32GB at £694 (+ adapter) or V100S PCIe 32GB at £1,085 is better.
- **MI100 32GB at £1,613 delivered is not a value leader in this snapshot.** Its 1.2 TB/s bandwidth and 184.6 TFLOPS dense FP16 are real, but with only 3 listings (range £1,105–£2,131 delivered), the median puts it mid-table (balanced {f('mi100_32gb','balanced',1)}). At the cheapest observed listing (£1,105) it would look materially better; there is no depth of supply at that price.
- **V100 family price ladder:** SXM2 16GB (£155, bare) < PCIe 16GB (£319) < SXM2 32GB (£694, bare) < PCIe 32GB (£929) < V100S PCIe 32GB (£1,085). On balanced value the order is SXM2 16GB > PCIe 16GB > SXM2 32GB > V100S PCIe 32GB > PCIe 32GB. The V100S is the best *plug-and-play 32GB V100*: it costs ~17% more than the V100 PCIe 32GB but adds ~26% bandwidth (1,134 vs 900 GB/s) and ~16% peak dense compute (130 vs 112 TFLOPS).
- **Modern AMD cards are the compute-per-£ leaders among current plug-and-play GPUs.** RX 9070 XT 16GB (£902) delivers {f('rx_9070_xt_16gb','compute_per_gbp')} TFLOPS per £ (195 TFLOPS dense FP16 matrix) and 0.71 GB/s per £; RX 9070 16GB (£742) delivers {f('rx_9070_16gb','compute_per_gbp')} TFLOPS per £. Both have only 16GB, 640 GB/s and no CUDA; check ROCm support for your model/backend.
- **24GB CUDA is expensive in this snapshot.** RTX 3090 24GB median is **£1,338** (n=63; 51 UK-located), while RX 7900 XTX 24GB is **£1,287** (slightly cheaper, similar 960 GB/s, no CUDA). RTX 4090 24GB is **£3,261** — about 2.4x the 3090 for +8% bandwidth and +133% peak dense compute, so it is a compute/feature upgrade, not a value upgrade. RTX 3090 Ti at £1,609 is poor value (+20% price for +8% bandwidth over 3090).
- **At the top end, you pay for speed and features, not £/performance.** RTX 5090 32GB (£6,013) has 1,792 GB/s and 419 TFLOPS peak dense compute (FP16) but only {f('rtx_5090_32gb','bw_per_gbp')} GB/s per £ and {f('rtx_5090_32gb','compute_per_gbp')} TFLOPS per £. A100 40GB PCIe (£6,140) and A100 80GB PCIe (£18,662) are poor used-market value for a London buyer: the 5090 beats the 40GB on bandwidth and compute for similar money, while the 80GB charges ~3x the 40GB for 2x VRAM.
- **Capacity on the cheap:** Tesla P40 24GB at £250 is {f('p40_24gb','gb_per_100gbp')} GB per £100. Its FP16 rate is only 0.183 TFLOPS (1:64 rate), but the best-format rule uses its **FP32 11.76 TFLOPS**, giving {f('p40_24gb','compute_per_gbp')} TFLOPS per £ and a balanced score of {f('p40_24gb','balanced',1)} (#{int(by['p40_24gb']['rank_balanced'])}). Bandwidth is 346 GB/s and there are no tensor cores, so it remains a quantized-GGUF/llama.cpp capacity play rather than a modern compute card.
- **Snapshot warning:** these are *asking* prices for active Buy-It-Now listings, not verified sold prices. Several prices are far above historical norms/launch MSRPs (e.g., RTX 4090/5090). Treat this as a point-in-time market picture; re-check current listings before buying.

## 2. Important cards: MI50, V100, MI100 (and relatives)

{key_table}

**MI50 16GB vs 32GB.** Both use the same Vega 20 die, 3,840 stream processors, 1 TB/s HBM2 and 26.5 TFLOPS FP16; only VRAM differs. The 32GB card commands a large premium (~3.1x) because 32GB HBM2 cards are scarce. For a model that fits in 16GB, the 16GB card is dramatically better value. For a 20–30B Q4 model that needs >16GB, the 32GB card is still the cheapest 32GB/1 TB/s option here, but its compute ceiling is low.

**Confirmed: MI50's 26.5 TFLOPS is dense, not sparse.** AMD's MI50 datasheet and CDNA whitepaper list 26.5 TFLOPS "native half-precision (FP16)" from 60 CUs × 64 stream processors × 4 FP16 FLOPs/clock × 1.725 GHz. That is **dense packed FP16 vector math** at 2× the 13.3 TFLOPS FP32 rate. MI50 has no matrix cores and no sparse-FP16 hardware. The "2:1" often quoted for Vega/MI50 is the FP16:FP32 throughput ratio, not 2:4 sparsity. See `FP16_AUDIT.md` for the full per-card audit.

**V100 variants.** The SXM2 modules are cheap because they are not plug-and-play. The PCIe cards cost roughly 2x the equivalent-capacity SXM2 module. V100 PCIe 32GB at £929 is awkwardly priced: for ~£156 more, V100S PCIe 32GB gives 1,134 GB/s and 130 TFLOPS with the same 250W TDP. All V100s lack BF16 and are passive; PCIe versions usually need a fan shroud in a tower/workstation.

**MI100.** It is the first CDNA card with matrix cores: 32GB HBM2, 1.2 TB/s, 184.6 TFLOPS dense FP16, 300W, passive, ROCm only. It is architecturally much better than MI50/Vega for prompt processing and batched serving. But at the observed £1,613 median (n=3), it is beaten on bandwidth/£ by MI50 16/32, Radeon VII, V100 16/32, and P100, and beaten on compute/£ by V100 16, RX 9070 XT/9070 and RX 9060 XT. If you find one near £1,100 and can cool it, re-evaluate; at £1,600+ it is a niche ROCm/32GB choice, not a value pick.

## 3. Balanced value ranking (top 20)

{top20_table}

**How the balanced score works:** each GPU gets a bandwidth-per-£ index and a peak-dense-compute-per-£ index, each scaled so the best card = 100. The balanced score is the geometric mean of those two indices. It rewards cards that are good at both decode (bandwidth) and prompt/batched compute (highest of FP16/BF16/TF32/FP32) per pound. It deliberately says nothing about software support, cooling, adapters, ECC, BF16/FP8, noise or power cost. See the raw value-metric leaders in the next chart.

![Value leaders](charts/value_leaders.png)

![Balanced ranking](charts/balanced_ranking.png)

## 4. Practical picks by scenario

{picks_table}

## 5. What the metrics mean for LLM inference

### VRAM capacity
VRAM must hold model weights **plus KV cache plus runtime overhead**. Rough 4-bit GGUF rule of thumb (context length and architecture matter a lot):

{fit_table}

### VRAM bandwidth (GB/s)
Single-stream token generation is mostly memory-bound: every generated token reads the active model weights (and growing KV cache). A useful ceiling is:

`tokens/s (ceiling) ≈ memory bandwidth (GB/s) ÷ active model size in memory (GB)`

For example, an 8B model at ~5GB in Q4 has a theoretical ceiling of ~180 tok/s at 900 GB/s, ~205 tok/s at 1,024 GB/s, ~64 tok/s at 320 GB/s, and ~69 tok/s at 346 GB/s. Real backends typically land well below the ceiling (roughly 40–75% depending on model, quantization kernels, CPU, batch size and backend). This is why the MI50/Radeon VII/V100/P100/P40 bandwidth numbers matter more than their peak TFLOPS for single-user chat, and why an RTX 4060 Ti 16GB (288 GB/s) can feel slow despite 88 TFLOPS.

### Peak dense compute: best of FP16 / BF16 / TF32 / FP32 (TFLOPS)
Peak dense compute is the best simple proxy for **prompt processing (prefill), batched serving and compute-heavy workloads**, not single-stream decode. For each GPU we compare the highest **dense** figure across **FP16, BF16, TF32 and FP32** and use that maximum (ties keep FP16). Dense means no 2:4 sparsity. Where NVIDIA distinguishes accumulate precision, we use the FP16-accumulate dense rate; where a vendor publishes dense and sparse numbers, we use dense. Tensor/matrix-core dense figures are used for NVIDIA Turing/Volta/Ampere/Ada/Blackwell and AMD CDNA/RDNA 3/RDNA 4; AMD Vega and RDNA 2 use vector FP16 rates, as do Pascal P100/P40 (no tensor cores). FP16 is the highest dense format for every card here except the **Tesla P40**, whose FP16 rate is only 0.183 TFLOPS (1/64 of FP32) while its FP32 rate is **11.76 TFLOPS** — so the comparison uses **FP32 11.76 TFLOPS** for the P40. That means:
- **P40 uses FP32, not FP16:** its headline FP16 rate is 0.183 TFLOPS (1/64), but its FP32 rate is 11.76 TFLOPS. The ratio table uses 11.76 TFLOPS (FP32); use quantized kernels that avoid FP16 math if you buy it.
- **Turing/Volta tensor cores** give high FP16 but no BF16 or FP16 sparsity; **Ampere and newer NVIDIA** add BF16 and 2:4 sparsity (Ada/Blackwell add FP8/FP4).
- **AMD MI50 / Radeon VII / Radeon Pro VII** use packed FP16 vector math at 2× FP32 (26.5 / 27.7 / 26.2 TFLOPS), with no matrix cores and **no FP16 sparsity**. **RDNA 2 (RX 6800/6800 XT/6900 XT/6950 XT)** is also packed vector FP16 at 2× FP32 (32.3 / 41.5 / 46.1 / 47.3 TFLOPS). **RDNA 3 (RX 7800 XT / 7900 XT / 7900 XTX)** adds FP16 Matrix (WMMA): 74.6 / 103 / 123 TFLOPS dense, double the FP16 vector rate (37.3 / 51.6 / 61.4). **RDNA 4 (RX 9060 XT / 9070 / 9070 XT)** doubles that ratio again with FP16 Matrix dense 103 / 145 / 195 TFLOPS (published sparse rates 205 / 289 / 389).
- Vendor peak TFLOPS is not a guarantee of real tokens/s; software maturity (CUDA vs ROCm, flash-attention, quantized kernels) can matter more than a 2x paper difference.

![Peak dense compute vs price](charts/fp16_vs_price.png)

### Software and integration caveats
- **CUDA** is the safest path for vLLM, llama.cpp, ExLlama, TensorRT-LLM and most quantized kernels. AMD cards need ROCm/Linux or Vulkan; support for old gfx906 (MI50, Radeon VII) is legacy/community in current ROCm, so verify before buying.
- **Passive server cards** (MI50, MI100, MI210, P40, P100, V100 PCIe, T4, A30, A40, A100, L4, L40S) need server airflow or a fan shroud; do not run them bare in a desktop case.
- **SXM2 modules** (V100 16/32GB) need an SXM2-to-PCIe adapter board and cooling, or an SXM2 server baseboard. Adapter bundles/boards showed up in the same eBay searches at roughly £100–£300; the median in the table is for the bare module only.
- **Power and connectors:** RTX 5090 is 575W (12V-2x6), RTX 4090 and 3090 Ti are 450W, RTX 3090 is 350W. A 24GB 3090 at £1,338 may still be the right CUDA pick, but budget for PSU and case airflow.
- **Import VAT/customs and collection:** the median delivered price uses the eBay UK item price + postage shown on the search card. It does **not** add import VAT/duty/handling for international sellers, and postage not shown was treated as £0. UK-located stock is a large share for consumer cards (e.g., RTX 3090, RX 9070 XT, RTX 4090, RTX 5090) but almost absent for older datacenter cards. Where at least 3 UK-located offers existed, here is the UK-only comparison:

{uk_notes_text}

For the older datacenter cards (MI50, V100, MI100, P40, P100, MI210, A100, A40, A30), almost all qualifying offers ship from outside the UK, so the all-seller delivered median is the only robust number. Check the listing's import-fee treatment before buying.

## 6. Full comparison table (48 GPUs with ≥3 qualifying offers)

Sorted by balanced value score. “Delivered £” = median of item + visible postage to London; “n” = unique qualifying offers.

{full_table}

## 7. Low-sample cards (not ranked)

{low_table}

The targeted searches did **not** produce enough qualifying standalone used Buy-It-Now listings to price: NVIDIA H100 PCIe 80GB (only full servers or SXM5 modules; SXM5 modules were £34k+ and need an HGX baseboard), H100 NVL 94GB (only a full server), H200 141GB (none), NVIDIA L40 48GB (only full servers), RTX 5000 Ada 32GB (only a full workstation), RTX A5500 24GB (only laptops), RTX 4000 Ada 20GB (one listing at ~£1,119 was seen in a related search but not enough for a robust median), AMD MI60 32GB, Radeon Pro W6800 32GB, W7800 32GB, W7900 48GB, and NVIDIA A10 24GB (only a server module). They are out of scope for a used London price comparison at this snapshot.

## 8. Methodology and data quality

**Data collection.** Active used Buy-It-Now listings on eBay UK were reviewed on {SNAPSHOT} with delivery context set to London (SW1A 1AA), across 65 targeted GPU searches. Prices are in GBP. This public repository contains only **aggregate price statistics** (medians, ranges, sample counts and derived ratios); listing-level records, seller identifiers, item URLs and raw page captures are not included.

**Cleaning.** From {matched_cards} title-matched cards, we removed: parts/faulty/“read description” listings, accessories (heatsinks, waterblocks, adapters, boxes, packaging, cables), multi-GPU lots, laptops/full desktops/servers, non-used condition (refurbished/new/parts), unopened/unused stock, and cross-model contamination (e.g., CMP 100HX in V100 searches, MI50 labelled “Radeon VII”, RTX 5090 D, modded 4090 48GB from the factory 4090 row). We then collapsed identical offers from the same seller/title/price/postage ({duplicates_removed} duplicates), leaving {n_offers} unique offers. Per-SKU counts in the tables are unique qualifying offers, with n≥3 required for the main ranking.

**Price definition.** `median_delivered_gbp` = median of (item price + postage shown on the eBay UK search card). If postage was not shown, it was treated as £0; the number of offers with known postage is in `gpu_comparison.csv` (`n_shipping_known`). Collection-only listings were treated as £0 postage and are counted in `n_collection`. “or Best Offer” listings are included and counted in `n_best_offer`; accepted offers may be below the asking price. All prices are **asking prices**, not confirmed sold prices. `median_item_gbp` excludes postage and is shown in the key-cards table and CSV.

**Compute specs.** VRAM, bandwidth and the FP16/BF16/TF32/FP32 dense peaks are manufacturer/whitepaper figures, with the selected peak format, value and basis recorded per row in `config/gpu_specs.json` and `data/processed/gpu_comparison.csv`; `FP16_AUDIT.md` gives the per-card audit and sources. **Selection rule:** use the highest dense value among FP16, BF16, TF32 and FP32 (no 2:4 sparsity; ties keep FP16). For every card except the Tesla P40 the selected value is FP16; for the P40 it is **FP32 11.76 TFLOPS** (its FP16 rate is 0.183 TFLOPS, 1/64 of FP32). Where vendors headline sparse FP16 (Ampere/Ada/Blackwell Tensor Core and RDNA 4 Matrix Core), we use the **dense** number (sparse ÷ 2). For NVIDIA A4000/A4500/A5000/A6000, the NVIDIA datasheet/linecard “Tensor performance” is the sparse figure; dense values are half those numbers (A4000 76.7, A4500 94.6, A5000 111.1, A6000 154.8). For Blackwell GeForce cards, the FP16 Tensor figure used is the FP16-accumulate dense rate (RTX 5090 419.2, 5080 225.1, 5070 Ti 175.8, 5060 Ti 94.8); the FP32-accumulate/BF16 dense rates are half. For AMD, RDNA 4 FP16 Matrix dense is from AMD product pages (RX 9060 XT 103, RX 9070 145, RX 9070 XT 195; sparse 205/289/389). RDNA 3 FP16 Matrix dense is from AMD product pages (RX 7800 XT 74.6, RX 7900 XT 103, RX 7900 XTX 123); vector FP16 is half those. RDNA 2 and Vega use vector FP16 rates.

**Known limitations.**
- Asking-price median, not sold-price median; small n for MI100 (3), MI210 (4), V100 SXM2 32GB (3), Radeon Pro VII (3), RX 6950 XT (4), RX 9070 (4), RTX A5000 (4), L4 (3), RTX 2000 Ada (3), A100 80GB (3). Low-n medians are noisy.
- International sellers: import VAT/duty/handling not included; postage shown on eBay search cards may vary at checkout. UK-only medians are shown where n≥3; many datacenter cards have n_UK=0–1.
- Search coverage is targeted by SKU, not an exhaustive census of every eBay listing. Related/tail results were filtered by title and manual rules; some variants (e.g., passive vs active cooler versions, OEM SKUs, 16GB vs 32GB V100, modded cards) are treated as one SKU unless stated. Low-sample or edge cards not in the 65 queries may be missing.
- “Peak dense compute” is the best paper peak among FP16/BF16/TF32/FP32, not measured tokens/s. The P40’s selected value is FP32 (11.76 TFLOPS); its FP16 rate is only 0.183 TFLOPS. Real LLM throughput depends on model, quantization, KV cache length, batch size, backend, driver/ROCm support, cooling and power limits.
- Availability and asking prices change daily; treat the numbers as a dated snapshot. To refresh the analysis, update `data/processed/price_summary_by_sku.csv` from a fresh aggregate market snapshot and run `src/build_analysis.py`.

## 9. Files and reproducibility

- `README.md` — project overview and quick-start.
- `REPORT.md` — this report.
- `gpu_comparison.ipynb` — executed Plotly notebook: each performance metric vs cost, derived value metrics vs cost, and a combined 3D value plot.
- `gpu_comparison_interactive.html` — self-contained offline HTML of the eight interactive charts.
- `FP16_AUDIT.md` — per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources, including the P40 FP32 selection and the MI50 confirmation.
- `charts/` — `bandwidth_vs_price.png`, `fp16_vs_price.png` (peak dense compute vs price), `value_leaders.png`, `balanced_ranking.png`.
- `data/processed/gpu_comparison.xlsx` — formatted workbook (Main comparison, Low sample, Sample summary).
- `data/processed/gpu_comparison.csv` — all 51 spec’d SKUs with metrics and notes.
- `data/processed/gpu_comparison_main.csv` — the 48 ranked SKUs.
- `data/processed/gpu_comparison_low_sample.csv` — 3 low-sample SKUs.
- `data/processed/price_summary_by_sku.csv` — aggregate price stats per SKU.
- `data/processed/sample_summary.json` — aggregate snapshot counts (no listing-level records).
- `config/gpu_specs.json` — specs, FP16/BF16/TF32/FP32 dense values, bases, notes and sources.
- `src/build_analysis.py` — rebuilds the comparison table, workbook, charts and report from the aggregate data.

Reproduce the analysis (from this directory):

```bash
python3 src/build_analysis.py
jupyter nbconvert --to notebook --execute --inplace gpu_comparison.ipynb  # refresh interactive charts + HTML
```
"""
    REPORT.write_text(report)


def main() -> None:
    d, main = load_and_compute()
    save_tables(d, main)
    make_charts(d, main)
    make_report(d, main)
    print(f"Wrote {PROC / 'gpu_comparison.csv'}, {PROC / 'gpu_comparison.xlsx'}, charts and {REPORT}")
    print(f"Main ranked GPUs: {len(main)}; low-sample: {int((~d['main']).sum())}")
    print("\nTop 15 balanced:")
    cols = ["short", "vendor", "vram_gb", "bandwidth_gbs", "compute_dense_tflops", "compute_format", "price", "n", "bw_per_gbp", "compute_per_gbp", "balanced"]
    print(main[cols].head(15).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))


if __name__ == "__main__":
    main()
