#!/usr/bin/env python3
"""Generate REPORT.md for the China Xianyu used-GPU snapshot from aggregate tables."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def md_table(headers: list[str], rows: list[list[str]], align: list[str] | None = None) -> str:
    align = align or ["---"] * len(headers)
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(align) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(x).replace("|", "/") for x in row) + " |")
    return "\n".join(out)


def make_report(d: pd.DataFrame, main: pd.DataFrame, root: Path, snapshot: str, quote_window: str) -> None:
    proc = root / "data" / "processed"
    by = d.set_index("sku")
    summary = json.loads((proc / "sample_summary.json").read_text())
    n_main = int(main.shape[0])
    refs = d[~d["main"]]
    sum_n = int(main["n"].sum())

    def fy(sku: str, col: str = "price_cny") -> str:
        return f"¥{by.loc[sku, col]:,.0f}"

    def fg(sku: str) -> str:
        return f"£{by.loc[sku, 'price_gbp']:,.0f}"

    def val(sku: str, col: str, spec: str = ",.2f") -> str:
        return format(by.loc[sku, col], spec)

    def pct(a: float, b: float) -> str:
        return f"{(a / b - 1) * 100:+.0f}%"

    max_bw = float(main["bw_per_1000cny"].max())
    max_compute = float(main["compute_per_1000cny"].max())

    def hyp_bal(r: pd.Series) -> float:
        return float(np.sqrt(r["bw_per_1000cny"] / max_bw * r["compute_per_1000cny"] / max_compute) * 100)

    # ---------------- modded / reference cards table ----------------
    mod_order = [
        "rtx_2080_ti_22gb_mod", "rtx_4080_super_32gb_mod", "rtx_4090d_48gb_mod",
        "cmp_170hx_40gb_mod", "cmp_170hx_64gb_mod", "rtx_3090_48gb_mod", "rtx_4090_48gb_mod",
    ]
    mod_read = {
        "rtx_2080_ti_22gb_mod": "Best mod value and best 20GB+ card on the balanced score; Turing has no BF16, no factory warranty.",
        "rtx_4080_super_32gb_mod": "Best modern 32GB mod: 32GB, 736 GB/s, 209 TFLOPS dense, CUDA/FP8; mod risk.",
        "rtx_4090d_48gb_mod": "Fast 48GB CUDA at ¥27.5k, but a capacity/premium tool rather than a value leader; n=3.",
        "cmp_170hx_40gb_mod": "40GB HBM2e at 1.56 TB/s and 202 TFLOPS; Linux unlock required, PCIe 2.0 x4, ex-mining.",
        "cmp_170hx_64gb_mod": "Cheapest 64GB card in the snapshot, but same unlock/PCIe x4 caveats; n=3.",
        "rtx_3090_48gb_mod": "Press/community reference ~¥18k; cheap 48GB/936 GB/s, but not tracked and high mod risk.",
        "rtx_4090_48gb_mod": "Supplier-aggregator reference ~¥25k; fast 48GB, not tracked; tracked 4090D 48GB is ~¥27.5k.",
    }
    mod_rows = []
    for sku in mod_order:
        r = by.loc[sku]
        is_main = bool(r["main"])
        bal = f"{r['balanced']:.1f} (#{int(r['rank_balanced'])})" if is_main else f"— (hyp. {hyp_bal(r):.1f})"
        oos = "mod" if is_main else "ref"
        mod_rows.append([
            r["short"], str(int(r["vram_gb"])), f"{r['bandwidth_gbs']:,.0f}", f"{r['compute_dense_tflops']:,.1f} ({r['compute_format']})",
            fy(sku), fg(sku), (f"{int(r['n'])}" if is_main else "ref"), f"¥{r['price_per_gb_cny']:,.0f}",
            f"{r['bw_per_1000cny']:,.1f}", f"{r['compute_per_1000cny']:,.2f}", f"{r['gb_per_1000cny']:,.2f}",
            bal, mod_read[sku],
        ])
    mod_table = md_table(
        ["GPU", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "Price CNY", "≈GBP", "n", "¥ per GB",
         "GB/s per ¥1,000", "TFLOPS per ¥1,000", "GB per ¥1,000", "Balanced (rank)", "Read"],
        mod_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---", "---"],
    )

    # ---------------- top 20 balanced ----------------
    top_rows = []
    for _, r in main.head(20).iterrows():
        top_rows.append([
            f"{int(r['rank_balanced'])}. {r['short']}", r["vendor"],
            f"{int(r['vram_gb'])}" + (" mod" if r["modded"] else ""),
            f"{r['bandwidth_gbs']:,.0f}", f"{r['compute_dense_tflops']:,.1f} ({r['compute_format']})", f"{r['tdp_w']:,.0f}",
            fy(r["sku"]), fg(r["sku"]), f"{int(r['n'])}", f"{r['bw_per_1000cny']:,.1f}",
            f"{r['compute_per_1000cny']:,.2f}", f"{r['gb_per_1000cny']:,.2f}", f"{r['balanced']:.1f}",
        ])
    top20_table = md_table(
        ["Rank / GPU", "Vendor", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "TDP W", "Price CNY", "≈GBP", "n",
         "GB/s per ¥1,000", "TFLOPS per ¥1,000", "GB per ¥1,000", "Balanced"],
        top_rows,
        ["---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    # ---------------- full ranked table ----------------
    full_rows = []
    for _, r in main.sort_values("rank_balanced").iterrows():
        full_rows.append([
            str(int(r["rank_balanced"])), r["short"], r["vendor"], r["architecture"] + (" (mod)" if r["modded"] else ""),
            f"{int(r['vram_gb'])}", f"{r['bandwidth_gbs']:,.0f}", f"{r['compute_dense_tflops']:,.1f} ({r['compute_format']})",
            f"{r['tdp_w']:,.0f}", fy(r["sku"]), fg(r["sku"]), f"{int(r['n'])}", str(int(r["quote_age_days"])),
            f"{r['bw_per_1000cny']:,.1f}", f"{r['compute_per_1000cny']:,.2f}", f"{r['gb_per_1000cny']:,.2f}",
            f"¥{r['price_per_gb_cny']:,.0f}", f"{r['balanced']:.1f}",
        ])
    full_table = md_table(
        ["#", "GPU", "Vendor", "Architecture", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "TDP W", "Price CNY",
         "≈GBP", "n", "Quote age d", "GB/s per ¥1,000", "TFLOPS per ¥1,000", "GB per ¥1,000", "¥ per GB", "Balanced"],
        full_rows,
        ["---:", "---", "---", "---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:"],
    )

    # ---------------- reference-only cards ----------------
    ref_rows = []
    for _, r in refs.sort_values("price_cny").iterrows():
        ref_rows.append([
            r["short"], str(int(r["vram_gb"])), f"{r['bandwidth_gbs']:,.0f}", f"{r['compute_dense_tflops']:,.1f} ({r['compute_format']})",
            fy(r["sku"]), fg(r["sku"]), str(int(r["quote_age_days"])),
            f"¥{r['price_per_gb_cny']:,.0f}", f"{r['bw_per_1000cny']:,.1f}", f"{r['compute_per_1000cny']:,.2f}",
            f"{r['gb_per_1000cny']:,.2f}", f"{hyp_bal(r):.1f}", r["source_note"],
        ])
    ref_table = md_table(
        ["GPU", "VRAM GB", "BW GB/s", "Peak dense TF (fmt)", "Ref price CNY", "≈GBP", "Age d", "¥ per GB",
         "GB/s per ¥1,000", "TFLOPS per ¥1,000", "GB per ¥1,000", "Hyp. balanced", "Source / caveat"],
        ref_rows,
        ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---:", "---"],
    )

    # ---------------- excluded products ----------------
    ex_path = proc / "excluded_models.csv"
    ex = pd.read_csv(ex_path) if ex_path.exists() else pd.DataFrame(columns=["name", "reason"])
    ex_rows = [[r["name"], r["reason"]] for _, r in ex.iterrows()]
    excluded_table = md_table(["Product", "Reason excluded"], ex_rows, ["---", "---"])

    # ---------------- picks by scenario ----------------
    picks_rows = [
        ["Best overall balanced value", "Tesla V100 16GB (SXM2/PCIe mix)",
         fy("v100_16gb_xianyu"),
         f"Score {val('v100_16gb_xianyu','balanced','.1f')}; 900 GB/s, 112 TFLOPS dense, 16GB. Listings mix SXM2 modules and PCIe cards; SXM2 needs an adapter/cooler. No BF16.",
         "Top score, but confirm form factor and cooling before buying."],
        ["Cheapest 16GB with strong compute", "Tesla T10 16GB",
         fy("tesla_t10_16gb"),
         f"Score {val('tesla_t10_16gb','balanced','.1f')}; 403 GB/s, 80 TFLOPS dense, 150W single-slot. Passive, no display outputs, no public NVIDIA datasheet; Windows needs a patched driver.",
         "China-market oddity; excellent ¥/TFLOPS if you can cool and drive it."],
        ["Best 16GB plug-and-play AMD", "Radeon RX 7800 XT 16GB",
         fy("rx_7800_xt_16gb"),
         f"Score {val('rx_7800_xt_16gb','balanced','.1f')}; 624 GB/s, 74.6 TFLOPS dense FP16 Matrix, 263W active. ROCm/Vulkan, no CUDA.",
         "Best value among actively cooled 16GB consumer cards."],
        ["Best 16GB CUDA all-rounder", "GeForce RTX 4070 Ti SUPER 16GB",
         fy("rtx_4070_ti_super_16gb"),
         f"Score {val('rtx_4070_ti_super_16gb','balanced','.1f')}; 672 GB/s, 176.4 TFLOPS dense, 285W, CUDA/FP8. RTX 4080 16GB costs {pct(by.loc['rtx_4080_16gb','price_cny'], by.loc['rtx_4070_ti_super_16gb','price_cny'])} more for +11% bandwidth and +10% peak dense compute.",
         "Best balanced CUDA 16GB card here; 24GB cards cost more."],
        ["Best 20GB+ value (modded)", "GeForce RTX 2080 Ti 22GB (mod)",
         fy("rtx_2080_ti_22gb_mod"),
         f"Score {val('rtx_2080_ti_22gb_mod','balanced','.1f')}; 22GB, 616 GB/s, 107.6 TFLOPS dense, 250W. Turing no BF16/FP8, no factory warranty; verify 22GB and memory stability.",
         "Cheapest 20GB+ card by a wide margin; accept mod risk."],
        ["Best 20GB AMD value", "Radeon RX 7900 XT 20GB",
         fy("rx_7900_xt_20gb"),
         f"Score {val('rx_7900_xt_20gb','balanced','.1f')}; 800 GB/s, 103.2 TFLOPS dense Matrix, 20GB, 315W. No CUDA.",
         "20GB at a 16GB-card price; strong bandwidth per yuan."],
        ["Best 24GB CUDA mainstream", "GeForce RTX 3090 24GB",
         fy("rtx_3090_24gb"),
         f"Score {val('rtx_3090_24gb','balanced','.1f')}; 936 GB/s, 142 TFLOPS dense, 350W, CUDA/BF16. RX 7900 XTX 24GB is cheaper at {fy('rx_7900_xtx_24gb')} (score {val('rx_7900_xtx_24gb','balanced','.1f')}) but has no CUDA.",
         "Default 24GB CUDA pick if you do not need 4090 compute."],
        ["Best 24GB non-CUDA value", "Radeon RX 7900 XTX 24GB",
         fy("rx_7900_xtx_24gb"),
         f"Score {val('rx_7900_xtx_24gb','balanced','.1f')}; 960 GB/s, 122.8 TFLOPS dense Matrix, 24GB, 355W. ROCm/Vulkan only.",
         "Cheaper than RTX 3090 and higher on bandwidth/compute per yuan."],
        ["Best 24GB CUDA compute", "GeForce RTX 4090 24GB / RTX 5090 D V2 24GB",
         f"{fy('rtx_4090_24gb')} / {fy('rtx_5090_d_v2_24gb')}",
         f"4090: 1008 GB/s, 330.3 TFLOPS dense, 450W. 5090 D V2: 1344 GB/s, 296.9 TFLOPS dense, 575W. Both are ~2.7-2.9x the RTX 3090 price.",
         "Pay for compute/features, not for ¥/performance."],
        ["Best 32GB value overall", "Tesla V100 32GB (SXM2/PCIe mix)",
         fy("v100_32gb_xianyu"),
         f"Score {val('v100_32gb_xianyu','balanced','.1f')}; 32GB, 900 GB/s, 112 TFLOPS dense. Same mixed SXM2/PCIe caveat; no BF16.",
         "Cheapest high-bandwidth 32GB card in the snapshot."],
        ["Best 32GB with Matrix cores (AMD)", "Radeon Instinct MI100 32GB",
         fy("mi100_32gb"),
         f"Score {val('mi100_32gb','balanced','.1f')}; 32GB HBM2, 1.2 TB/s, 184.6 TFLOPS dense FP16 Matrix, 300W passive, ROCm/Linux only. n=3.",
         "Good 32GB compute/bandwidth, but software and stock are niche."],
        ["Best 32GB capacity/bandwidth bargain (AMD)", "Radeon Instinct MI50 32GB",
         fy("mi50_32gb"),
         f"Score {val('mi50_32gb','balanced','.1f')}; 32GB HBM2, 1 TB/s, but only 26.5 TFLOPS peak dense compute (packed-vector FP16), no matrix cores/BF16. Passive; legacy gfx906 ROCm.",
         "Buy for capacity and bandwidth, not prompt-processing speed."],
        ["Best modern 32GB CUDA (modded)", "GeForce RTX 4080 SUPER 32GB (mod)",
         fy("rtx_4080_super_32gb_mod"),
         f"Score {val('rtx_4080_super_32gb_mod','balanced','.1f')}; 32GB, 736 GB/s, 208.9 TFLOPS dense, 320W, CUDA/BF16/FP8. Mod risk, no factory warranty.",
         "Best 32GB CUDA compute per yuan if the mod is sound."],
        ["Best 48GB value overall", "Radeon PRO W7900 48GB",
         fy("radeon_pro_w7900_48gb"),
         f"Score {val('radeon_pro_w7900_48gb','balanced','.1f')}; 48GB ECC, 864 GB/s, 123 TFLOPS dense Matrix, 295W active. No CUDA/FP8; ROCm/Vulkan. n=8.",
         "Cheapest 48GB card here, at about ¥306/GB; no CUDA."],
        ["Best 48GB CUDA value (modded)", "GeForce RTX 4090D 48GB (mod)",
         fy("rtx_4090d_48gb_mod"),
         f"Score {val('rtx_4090d_48gb_mod','balanced','.1f')}; 48GB, 1008 GB/s, 294.3 TFLOPS dense, CUDA/FP8, 425W. n=3; no factory warranty; verify card.",
         "48GB CUDA at a lower price than RTX A6000; high mod risk."],
        ["Best actively cooled 48GB CUDA (standard)", "GeForce RTX A6000 48GB / RTX PRO 5000 Blackwell 48GB",
         f"{fy('rtx_a6000_48gb')} / {fy('rtx_pro_5000_blackwell_48gb')}",
         f"A6000: 768 GB/s, 154.8 TFLOPS dense, 300W. PRO 5000 48GB: 1344 GB/s, 258 TFLOPS dense, 300W. L40S is {fy('l40s_48gb')} but passive.",
         "A6000 is the cheaper 48GB CUDA card; PRO 5000 is faster."],
        ["Best 64GB value", "Radeon Instinct MI210 64GB",
         fy("mi210_64gb"),
         f"Score {val('mi210_64gb','balanced','.1f')}; 64GB HBM2e, 1.6 TB/s, 181 TFLOPS dense FP16/BF16, 300W passive, ROCm/Linux only. n=3, quote 13 days old, widest range ¥18,499-36,800.",
         "Cheapest 64GB, but verify price and ROCm support."],
        ["Cheapest 64GB CUDA (modded)", "CMP 170HX 64GB (mod)",
         fy("cmp_170hx_64gb_mod"),
         f"Score {val('cmp_170hx_64gb_mod','balanced','.1f')}; 64GB HBM2e, 1.49 TB/s, 202 TFLOPS dense, 250W passive. Linux unlock required; PCIe 2.0 x4; ex-mining; n=3.",
         "Capacity play only; high integration risk."],
        ["Best 72-96GB CUDA capacity", "RTX PRO 5000 Blackwell 72GB / RTX PRO 6000D 84GB / RTX PRO 6000 96GB",
         f"{fy('rtx_pro_5000_blackwell_72gb')} / {fy('rtx_pro_6000d_84gb')} / {fy('rtx_pro_6000_blackwell_96gb')}",
         "72GB: 1344 GB/s, 258 TFLOPS dense, 300W. 84GB: 1398 GB/s, 385.2 TFLOPS, 600W. 96GB: 1792 GB/s, 500 TFLOPS, 600W. All active, CUDA/BF16/FP8.",
         "Big-capacity CUDA without mod/unlock risk, at halo prices."],
        ["Cheapest 24GB (FP32 compute / quantized capacity)", "Tesla P40 24GB",
         fy("p40_24gb"),
         f"Score {val('p40_24gb','balanced','.1f')} (#{int(by.loc['p40_24gb','rank_balanced'])}); {val('p40_24gb','gb_per_1000cny','.1f')} GB per ¥1,000 and ¥{val('p40_24gb','price_per_gb_cny','.0f')}/GB. Best dense compute is FP32 11.76 TFLOPS (its FP16 rate is 0.183 TFLOPS, 1/64); 346 GB/s, no tensor cores, passive.",
         "Strong capacity/FP32 value; avoid if your workload needs tensor cores, BF16 or fast FP16."],
        ["Fastest consumer / halo", "GeForce RTX 5090 32GB / RTX PRO 6000 Blackwell 96GB",
         f"{fy('rtx_5090_32gb')} / {fy('rtx_pro_6000_blackwell_96gb')}",
         "5090: 32GB, 1792 GB/s, 419.2 TFLOPS dense, 575W. PRO 6000: 96GB, 1792 GB/s, 500 TFLOPS dense, 600W.",
         "Pay for speed and capacity, not ¥/performance."],
    ]
    picks_table = md_table(
        ["Need", "Pick", "Price CNY", "Why / caveat", "Verdict"],
        picks_rows,
        ["---", "---", "---:", "---", "---"],
    )

    # ---------------- model fit rule of thumb ----------------
    fit_table = md_table(
        ["VRAM", "Rough 4-bit GGUF model range (context and KV cache dependent)", "Typical cards in this snapshot"],
        [
            ["16GB", "~8-14B at Q4/Q5; a 27B Q4 model (often ~16-18GB of weights alone) does not fit comfortably.",
             "V100 16, T10 16, RX 7800 XT, RX 7900 XT? no (20GB), RX 9070 XT, RX 9060 XT, RX 6950 XT, RTX 4060 Ti/4070 Ti SUPER/4080/5060 Ti/5070 Ti/5080"],
            ["20-24GB", "20-27B at Q4 (27B Q4 fits with short context on 24GB); 32B Q4 is tight on 24GB; 22GB fits 27B Q4 with limited context.",
             "P40, RTX 2080 Ti 22GB mod, RX 7900 XT 20, RX 7900 XTX 24, RTX 3090/4090/5090 D V2 24, RTX PRO 4000 24"],
            ["32GB", "27-32B Q4 with room for context; some 35B MoE at 3-4 bit; 70B requires lower quant/offload.",
             "V100 32, MI50 32, MI100 32, RTX 4080 SUPER 32GB mod, Radeon PRO W7800 32, Radeon AI PRO R9700 32, RTX PRO 4500 32, RTX 5090/5090 D 32"],
            ["40-48GB", "70B Q4 (~40-43GB of weights) only on 48GB with short context; 30-35B Q4 comfortable. 40GB needs lower quant/offload for 70B.",
             "CMP 170HX 40, A100 40, Radeon PRO W7900 48, RTX 4090D 48GB mod, RTX A6000 48, L40S 48, RTX PRO 5000 48, RTX 6000 Ada 48 (plus reference 3090 48GB and 4090 48GB mods)"],
            ["64-96GB", "70B Q4 with longer context; 100B-class at 4-bit/MoE; 96GB handles larger caches and batches.",
             "MI210 64, CMP 170HX 64GB mod, RTX PRO 5000 72, RTX PRO 6000D 84, RTX PRO 6000 96"],
        ],
        ["---", "---", "---"],
    )

    # ---------------- report body ----------------
    report = f"""# Used GPU price/performance for LLM inference — Xianyu China (mainland)

**Snapshot:** {snapshot} · **Market:** Xianyu (Goofish) mainland China, active listing asking prices · **Currency:** CNY (≈GBP shown for orientation only)  
**Scope:** NVIDIA and AMD add-in GPUs, 16GB VRAM or more, Pascal or newer, second-hand marketplace listings (including modded/high-VRAM variants)

![Bandwidth vs price](charts/bandwidth_vs_price.png)

## 1. Executive summary

- **Sample.** {n_main} NVIDIA/AMD cards with at least 3 valid Xianyu listings are ranked; {len(refs)} reference-only modded cards (RTX 3090 48GB, RTX 4090 48GB) are shown as hollow diamonds and excluded from the ranking. The tracked cards have **{sum_n:,} listing observations**. The median asking price is **¥{main['price_cny'].median():,.0f}** (range ¥{main['price_cny'].min():,.0f}–¥{main['price_cny'].max():,.0f}; about £{main['price_gbp'].median():,.0f}). These are **asking prices, not sold prices**.
- **Compute metric — best dense format:** each GPU is scored on the highest **dense** compute among **FP16, BF16, TF32 and FP32** (no 2:4 sparsity). FP16 is the highest format for every card in this snapshot except the **Tesla P40**, where FP32 (11.76 TFLOPS) replaces its very weak FP16 rate (0.183 TFLOPS).
- **Top balanced value: Tesla V100 16GB (SXM2/PCIe mix) at {fy('v100_16gb_xianyu')} ({fg('v100_16gb_xianyu')} equivalent), n={int(by.loc['v100_16gb_xianyu','n'])}.** It scores {val('v100_16gb_xianyu','balanced','.1f')}/100 on the balanced index, with {val('v100_16gb_xianyu','bw_per_1000cny','.1f')} GB/s per ¥1,000, {val('v100_16gb_xianyu','compute_per_1000cny','.1f')} TFLOPS per ¥1,000 and {val('v100_16gb_xianyu','gb_per_1000cny','.2f')} GB per ¥1,000. **Caveat:** the tracker aggregates a mixed pool: SXM2 modules are bare and need an adapter/cooler or SXM2 baseboard, while PCIe cards are plug-and-play passive cards; Volta has no BF16.
- **Tesla T10 16GB at {fy('tesla_t10_16gb')} is the surprise runner-up (score {val('tesla_t10_16gb','balanced','.1f')}).** It delivers {val('tesla_t10_16gb','bw_per_1000cny','.1f')} GB/s per ¥1,000 and {val('tesla_t10_16gb','compute_per_1000cny','.1f')} TFLOPS per ¥1,000 from 403 GB/s and 80 TFLOPS dense FP16, at 150W. It is a passive single-slot ex-cloud card with no display outputs, no public NVIDIA datasheet and a patched Windows driver requirement; verify 16GB and add cooling.
- **The modded RTX 2080 Ti 22GB is the best 20GB+ value in the snapshot: {fy('rtx_2080_ti_22gb_mod')}, score {val('rtx_2080_ti_22gb_mod','balanced','.1f')}, rank #{int(by.loc['rtx_2080_ti_22gb_mod','rank_balanced'])}.** It gives 22GB, 616 GB/s and 107.6 TFLOPS dense FP16 for about **¥{val('rtx_2080_ti_22gb_mod','price_per_gb_cny','.0f')}/GB** — roughly 2.8x cheaper per GB than RTX 3090 24GB (¥{val('rtx_3090_24gb','price_per_gb_cny','.0f')}/GB). There is no factory warranty; Turing lacks BF16/FP8; check 22GB and memory stability.
- **AMD cards dominate the actively cooled 16-24GB value ranks.** RX 7800 XT 16GB at {fy('rx_7800_xt_16gb')} (rank #{int(by.loc['rx_7800_xt_16gb','rank_balanced'])}, score {val('rx_7800_xt_16gb','balanced','.1f')}), RX 7900 XT 20GB at {fy('rx_7900_xt_20gb')} (rank #{int(by.loc['rx_7900_xt_20gb','rank_balanced'])}, score {val('rx_7900_xt_20gb','balanced','.1f')}) and RX 9070 XT 16GB at {fy('rx_9070_xt_16gb')} (rank #{int(by.loc['rx_9070_xt_16gb','rank_balanced'])}, score {val('rx_9070_xt_16gb','balanced','.1f')}) all combine 624-800 GB/s with 74.6-195 TFLOPS dense FP16 Matrix. They have no CUDA; check ROCm support for your model/backend.
- **Among 24GB CUDA cards, the RTX 3090 is still the mainstream pick at {fy('rtx_3090_24gb')} (rank #{int(by.loc['rtx_3090_24gb','rank_balanced'])}, score {val('rtx_3090_24gb','balanced','.1f')}).** RX 7900 XTX 24GB is cheaper at {fy('rx_7900_xtx_24gb')} (rank #{int(by.loc['rx_7900_xtx_24gb','rank_balanced'])}, score {val('rx_7900_xtx_24gb','balanced','.1f')}) and better on bandwidth/compute per yuan, but has no CUDA. RTX 4090 24GB costs {fy('rtx_4090_24gb')} (rank #{int(by.loc['rtx_4090_24gb','rank_balanced'])}) — about {by.loc['rtx_4090_24gb','price_cny'] / by.loc['rtx_3090_24gb','price_cny']:.1f}x the 3090 for {pct(by.loc['rtx_4090_24gb','bandwidth_gbs'], by.loc['rtx_3090_24gb','bandwidth_gbs'])} bandwidth and {pct(by.loc['rtx_4090_24gb','compute_dense_tflops'], by.loc['rtx_3090_24gb','compute_dense_tflops'])} peak dense compute. RTX 5090 D V2 24GB at {fy('rtx_5090_d_v2_24gb')} offers 1344 GB/s and 296.9 TFLOPS dense instead, at 575W.
- **32GB has a clear value ladder:** V100 32GB at {fy('v100_32gb_xianyu')} (rank #{int(by.loc['v100_32gb_xianyu','rank_balanced'])}, score {val('v100_32gb_xianyu','balanced','.1f')}; mixed SXM2/PCIe, 900 GB/s, no BF16) < MI50 32GB at {fy('mi50_32gb')} (rank #{int(by.loc['mi50_32gb','rank_balanced'])}, score {val('mi50_32gb','balanced','.1f')}; cheap capacity/bandwidth, only 26.5 TFLOPS vector FP16) < MI100 32GB at {fy('mi100_32gb')} (rank #{int(by.loc['mi100_32gb','rank_balanced'])}, score {val('mi100_32gb','balanced','.1f')}; 1.2 TB/s, 184.6 TFLOPS dense Matrix, ROCm only) < RTX 4080 SUPER 32GB mod at {fy('rtx_4080_super_32gb_mod')} (rank #{int(by.loc['rtx_4080_super_32gb_mod','rank_balanced'])}, score {val('rtx_4080_super_32gb_mod','balanced','.1f')}; modern CUDA 32GB, mod risk) < RTX PRO 4500 Blackwell 32GB at {fy('rtx_pro_4500_blackwell_32gb')} (rank #{int(by.loc['rtx_pro_4500_blackwell_32gb','rank_balanced'])}). RTX 5090 32GB ({fy('rtx_5090_32gb')}) and RTX PRO 6000 96GB ({fy('rtx_pro_6000_blackwell_96gb')}) are halo products, not value picks.
- **48GB is dominated on value by the Radeon PRO W7900 48GB at {fy('radeon_pro_w7900_48gb')} (rank #{int(by.loc['radeon_pro_w7900_48gb','rank_balanced'])}, score {val('radeon_pro_w7900_48gb','balanced','.1f')})** — about **¥{val('radeon_pro_w7900_48gb','price_per_gb_cny','.0f')}/GB** with 864 GB/s and 123 TFLOPS dense Matrix, but no CUDA/FP8 and ROCm/Vulkan only. For CUDA 48GB, the tracked RTX 4090D 48GB mod at {fy('rtx_4090d_48gb_mod')} (rank #{int(by.loc['rtx_4090d_48gb_mod','rank_balanced'])}) is cheaper than RTX A6000 48GB ({fy('rtx_a6000_48gb')}, rank #{int(by.loc['rtx_a6000_48gb','rank_balanced'])}), L40S ({fy('l40s_48gb')}) and RTX 6000 Ada ({fy('rtx_6000_ada_48gb')}); the reference-only RTX 3090 48GB (~{fy('rtx_3090_48gb_mod')}) and RTX 4090 48GB (~{fy('rtx_4090_48gb_mod')}) would be cheaper still, but are not tracked Xianyu medians.
- **64GB+ is a niche of its own.** MI210 64GB at {fy('mi210_64gb')} (rank #{int(by.loc['mi210_64gb','rank_balanced'])}, score {val('mi210_64gb','balanced','.1f')}) is the value route to 64GB (1.6 TB/s, 181 TFLOPS dense, ROCm, passive, n=3, quote 13 days old). CMP 170HX 64GB mod at {fy('cmp_170hx_64gb_mod')} (rank #{int(by.loc['cmp_170hx_64gb_mod','rank_balanced'])}) is the cheapest CUDA 64GB, but needs a Linux unlock and uses a PCIe 2.0 x4 link. A100 80GB at {fy('a100_80gb_pcie')} (rank #{int(by.loc['a100_80gb_pcie','rank_balanced'])}) and RTX PRO 6000 96GB at {fy('rtx_pro_6000_blackwell_96gb')} (rank #{int(by.loc['rtx_pro_6000_blackwell_96gb','rank_balanced'])}) are for capacity/brand-critical builds, not ¥/performance.
- **Tesla P40 24GB at {fy('p40_24gb')} is the cheapest capacity and a strong FP32-value card.** It is ¥{val('p40_24gb','price_per_gb_cny','.0f')}/GB and {val('p40_24gb','gb_per_1000cny','.1f')} GB per ¥1,000. Its FP16 rate is only 0.183 TFLOPS (1:64 rate), but the best-format rule uses its **FP32 11.76 TFLOPS**, giving {val('p40_24gb','compute_per_1000cny','.2f')} TFLOPS per ¥1,000 and a balanced score of {val('p40_24gb','balanced','.1f')} (#{int(by.loc['p40_24gb','rank_balanced'])}). Bandwidth is 346 GB/s and there are no tensor cores, so this is an FP32/quantized-capacity play rather than a modern FP16/BF16 tensor card.
- **Snapshot warning.** These are **asking-price medians** from Xianyu listings, not completed sales; VRAMGlass requires at least 3 valid listings per product, counts one offer per seller and updates every 6 hours, but it does not disclose per-listing condition. Some medians rest on n=3 or 4. Two quotes are older than 10 days (RTX 5070 Ti, MI210). Modded/reference prices carry extra risk and are flagged throughout.

## 2. Modded and high-VRAM variants

The brief specifically called out the **modded RTX 2080 Ti 22GB**, **RTX 3090 48GB** and similar variants. The table below separates cards that are in the VRAMGlass Xianyu median snapshot (ranked when n≥3) from reference-only mods that are not tracked (ranked cells are blank; a hypothetical balanced score is shown for orientation only).

{mod_table}

**What the mod market looks like.**

- **RTX 2080 Ti 22GB (tracked, n=7):** the clear value leader among mods. At {fy('rtx_2080_ti_22gb_mod')} it costs about ¥{val('rtx_2080_ti_22gb_mod','price_per_gb_cny','.0f')}/GB, versus ¥{val('rtx_3090_24gb','price_per_gb_cny','.0f')}/GB for a standard RTX 3090 24GB. The trade-off is Turing: no BF16/FP8, no factory warranty, and a third-party memory mod that must be stress-tested. If you only need ~22GB for a 20-27B quantized model, it is the cheapest route in this snapshot.
- **RTX 4080 SUPER 32GB (tracked, n=7):** at {fy('rtx_4080_super_32gb_mod')} it is the best modern-CUDA 32GB value: 736 GB/s and 208.9 TFLOPS dense FP16 with CUDA/BF16/FP8. It costs {pct(by.loc['rtx_4080_super_32gb_mod','price_cny'], by.loc['rtx_4080_16gb','price_cny'])} more than a standard RTX 4080 16GB ({fy('rtx_4080_16gb')}) for double the memory and the same compute tier, but the mod is out of warranty.
- **RTX 4090D 48GB (tracked, n=3):** at {fy('rtx_4090d_48gb_mod')} it is the cheapest *tracked* 48GB CUDA card, roughly {abs((by.loc['rtx_4090d_48gb_mod','price_cny'] / by.loc['rtx_a6000_48gb','price_cny'] - 1) * 100):.0f}% cheaper than RTX A6000 48GB ({fy('rtx_a6000_48gb')}). It is still a ¥27.5k third-party rework with a special BIOS; the balanced score ({val('rtx_4090d_48gb_mod','balanced','.1f')}) is mid-table because you are paying for capacity, not value.
- **RTX 3090 48GB and RTX 4090 48GB (reference only):** Chinese press/community posts put the new 3090 48GB turbo card around ¥18,000 in early December 2026 (reported range roughly ¥17,800–20,500), and a supplier aggregator lists the 4090 48GB second-hand from about ¥25,080. If those prices are real, the 3090 48GB would be the cheapest 48GB card here on price per GB and bandwidth per yuan, and the 4090 48GB would be a fast 48GB CUDA card. They are **not** in the tracked Xianyu median snapshot and have no verified sample depth, so they are not ranked; treat them as leads for negotiation, not benchmarks.
- **CMP 170HX 40GB and 64GB (tracked, n=5 and n=3):** ex-mining GA100 cards unlocked to 40GB/64GB HBM2e. They offer 1.49-1.56 TB/s and 202 TFLOPS dense at ¥19,000-28,800, but require a Linux driver patch (Windows sees 10GB/8GB), have no display outputs, no ECC, a PCIe 2.0 x4 link and ex-mining history. The 64GB card is the cheapest 64GB CUDA option, but it is a project card, not a plug-and-play one.
- **Not included:** RTX 3080 20GB mod price evidence conflicts widely (roughly ¥1,500-4,800 across sources, and no current tracked median), so it is left out rather than averaged into a misleading number. RTX 3070 16GB mods are rare and mostly sold as a modification service. H100 PCIe 80GB and RTX PRO 5500 Blackwell had no current Xianyu quote in the tracker; RTX 4090 48GB is represented only as a reference card.

**Mod buying checklist.** Ask for GPU-Z and `nvidia-smi` screenshots, a full memory test (e.g., `memtest_vulkan`/`cuda_memtest`), a sustained load log with memory junction temperatures, and the original PCB/BIOS details. Prefer a seller who offers a written store warranty; budget for a waterblock or high-static-pressure fan if the card is a blower conversion. A cheap mod that fails is more expensive than a standard card.

## 3. Balanced value ranking (top 20)

{top20_table}

**How the balanced score works:** each ranked card gets a bandwidth-per-¥1,000 index and a peak-dense-compute-per-¥1,000 index, each scaled so the best card = 100. The balanced score is the geometric mean of the two indices. It rewards cards that are good at both decode (bandwidth) and prompt/batched compute (highest of FP16/BF16/TF32/FP32) per yuan. It deliberately says nothing about software support, cooling, adapters, modding risk, warranty, BF16/FP8 or power cost. The P40 is scored on its FP32 11.76 TFLOPS (not its 0.183 TFLOPS FP16 rate), so its balanced score reflects its FP32 capability; its FP16 score would be much lower.

![Value leaders](charts/value_leaders.png)

![Balanced ranking](charts/balanced_ranking.png)

## 4. Practical picks by scenario

{picks_table}

## 5. What the metrics mean for LLM inference

### VRAM capacity
VRAM must hold model weights **plus KV cache plus runtime overhead**. Rough 4-bit GGUF rules of thumb (context length, KV cache precision and architecture matter a lot):

{fit_table}

### VRAM bandwidth (GB/s)
Single-stream token generation is mostly memory-bound: every generated token reads the active model weights (and growing KV cache). A useful ceiling is:

`tokens/s (ceiling) ≈ memory bandwidth (GB/s) ÷ active model size in memory (GB)`

For example, an 8B model at ~5GB in Q4 has a ceiling of roughly 180 tok/s at 900 GB/s (V100 16GB), 205 tok/s at 1,024 GB/s (MI50 32GB), 125 tok/s at 624 GB/s (RX 7800 XT), 123 tok/s at 616 GB/s (RTX 2080 Ti 22GB mod), 81 tok/s at 403 GB/s (Tesla T10) and 69 tok/s at 346 GB/s (P40). Real backends usually land at roughly 40–75% of this ceiling depending on model, quantization kernels, CPU, batch size and backend. This is why bandwidth and capacity matter more than a big peak TFLOPS number for single-user chat.

### Peak dense compute: best of FP16 / BF16 / TF32 / FP32 (TFLOPS)
Peak dense compute is the best simple proxy for **prompt processing (prefill), batched serving and compute-heavy workloads**, not single-stream decode. For each GPU we compare the highest **dense** figure across **FP16, BF16, TF32 and FP32** and use that maximum (ties keep FP16); dense means no 2:4 sparsity. Where NVIDIA distinguishes accumulate precision, we use the FP16-accumulate dense rate (Blackwell GeForce and RTX PRO cards). Where AMD publishes a sparse FP16 Matrix rate, we use the dense one (e.g., R9700 191 dense / 383 sparse; RDNA 4 RX 9070 XT 195 dense / 389 sparse; RDNA 3 W7800 90.4 dense; W7900 123 dense). MI50 and RX 6950 XT use packed vector FP16 (2:1), with no matrix cores and no sparsity. **MI100 is 184.6 TFLOPS dense FP16** (its 92.3 figure is the BF16 rate, not FP16); **CMP 170HX is 202 TFLOPS dense** at stock clocks (measured unlocked cards land around 160-193 TFLOPS); **V100 is 112 TFLOPS PCIe / 125 TFLOPS SXM2**; **RTX 5090 D is 296.9 TFLOPS dense** versus 419.2 for the RTX 5090; **RTX 2080 Ti is 107.6 TFLOPS dense** (Turing has no sparse FP16). FP16 is the highest format for every card in this snapshot except the **Tesla P40**, whose FP16 rate is only 0.183 TFLOPS (1/64 of FP32) while its **FP32 rate is 11.76 TFLOPS** — so the P40 is scored on FP32. Full per-card audit: [`FP16_AUDIT.md`](FP16_AUDIT.md).

- **P40 uses FP32, not FP16:** its headline FP16 rate is 0.183 TFLOPS (1/64), but its FP32 rate is 11.76 TFLOPS. The ratio table uses 11.76 TFLOPS (FP32); use quantized kernels that avoid FP16 math if you buy it.
- **Turing/Volta** tensor cores give high FP16 but no BF16/FP8 and no FP16 sparsity; **Ampere and newer NVIDIA** add BF16 and 2:4 sparsity; Ada/Blackwell add FP8/FP4.
- **Vendor peak TFLOPS is not a guarantee of real tokens/s**; CUDA versus ROCm support, flash-attention/kv-cache kernels, quantization and cooling can matter more than a 2x paper difference.

![Peak dense compute vs price](charts/fp16_vs_price.png)

### Software and integration caveats
- **CUDA** is the safest path for vLLM, llama.cpp, ExLlama, TensorRT-LLM and most quantized kernels. AMD cards need ROCm/Linux or Vulkan; support for old gfx906 (MI50) is legacy/community in current ROCm, so verify before buying. RX 9070 XT / R9700 (RDNA 4) need a current ROCm stack.
- **Passive server cards** (MI50, MI100, MI210, P40, V100, T10, L40S, A100, CMP 170HX) need server airflow or a fan shroud; do not run them bare in a desktop case.
- **V100 listings are mixed.** VRAMGlass aggregates V100 16GB and 32GB as one product each; SXM2 modules are bare and need an SXM2-to-PCIe adapter/cooler or an SXM2 baseboard, while PCIe cards are plug-and-play passive cards. Confirm the form factor in the listing before comparing with the median.
- **CMP 170HX** needs a Linux driver patch to expose 40GB/64GB and a separate compute unlock; Windows sees only 10GB/8GB, there are no display outputs, and the PCIe 2.0 x4 link hurts model loading and multi-GPU. Ex-mining cards have no manufacturer warranty.
- **Modded cards** (2080 Ti 22GB, 4080 SUPER 32GB, 4090D 48GB, 3090 48GB, 4090 48GB) are third-party reworks: no manufacturer warranty, uncertain PCB/BIOS history, and a non-trivial failure rate. Verify capacity under GPU-Z and run memory tests on arrival.
- **Power and connectors:** RTX 5090 / 5090 D are 575W (12V-2x6), RTX 4090 is 450W, RTX 3090 is 350W, PRO 6000 is 600W. Budget for a quality PSU and case airflow.
- **Shipping, duties and platform fees:** Xianyu prices are typically domestic China prices; the median excludes shipping, platform fees, import duties and any cross-border forwarding. GBP figures in this report are converted at 1 CNY = £0.1162 for orientation only (15–16 Dec 2026 mid-rate; 1 CNY ≈ US$0.1492).

## 6. Full comparison table ({n_main} cards with ≥3 valid Xianyu listings)

Sorted by balanced value score. “Price CNY” = VRAMGlass Xianyu active-listing median; “n” = valid listing count; “Quote age d” = days between the quote date and the 16 Dec 2026 capture. “≈GBP” is converted for orientation only.

{full_table}

## 7. Reference-only cards and excluded products

### 7.1 Reference-only modded cards (not ranked)

{ref_table}

These two cards are shown as hollow diamonds in the base-metric charts and the combined 3D plot, but are excluded from the 2D value-ratio charts and the balanced ranking. Their prices come from press/community reports or supplier aggregators, not from a VRAMGlass Xianyu median; the quote date and source note are in the table and in `data/processed/gpu_comparison_low_sample.csv`.

### 7.2 Products reviewed but excluded from the comparison (21)

{excluded_table}

The 21 excluded products plus 43 included tracked products account for all 64 VRAMGlass Xianyu GPU pages captured on 16 Dec 2026 (the RTX 4090 48GB page has no current quote and is included only as a reference card above).

## 8. Methodology and data quality

**Data source.** Prices are from VRAMGlass (vramglass.com), which tracks Xianyu mainland-China active listings separately from its eBay US and Amazon Japan markets. Its published method: take the median of active asking prices for each product, count one offer per seller, require at least 3 valid listings before publishing, filter accessories, complete systems, mislabelled models and outliers, and refresh every 6 hours. This analysis captured 64 product pages on {snapshot}; the quote dates range from {summary['quote_date_min']} to {summary['quote_date_max']}. 41 of the 43 ranked quotes are dated 13–16 Dec 2026 (median age 0 days); the two oldest are RTX 5070 Ti (16 days) and MI210 (13 days). The resulting aggregate has **{sum_n:,} listing observations** across the 43 ranked cards. This public analysis contains only aggregate medians, ranges, sample counts and derived ratios: no seller identifiers, listing-level records, item URLs or raw page captures.

**Price definition.** `price_cny` is the VRAMGlass Xianyu active-listing median. It is an **asking price**, not a confirmed sold price, and excludes shipping, platform fees, import duties and forwarding costs. Xianyu is a consumer-to-consumer marketplace: the median may mix used, pulled, new/sealed and ex-mining stock; VRAMGlass does not expose per-listing condition. Prices in GBP/USD are converted at 1 CNY = £0.1162 / US$0.1492 (15–16 Dec 2026 reference rates) for orientation only and are not used in the ranking.

**Inclusion rules.** NVIDIA or AMD add-in GPU; 16GB VRAM or more; Pascal or newer; product has a current VRAMGlass Xianyu median with n≥3 for the ranked table. Modded variants are included when the tracker lists them as a separate product and they meet the same rules; they are flagged `modded` and hatched in the charts. Low-volume reference mods with no tracked median are shown separately as hollow diamonds and not ranked. Intel Arc, Apple Mac, AMD Ryzen AI Max APU and NVIDIA DGX Spark products are outside the “AMD/NVIDIA add-in GPU” scope; sub-16GB cards are outside the VRAM threshold; H100 PCIe and RTX PRO 5500 Blackwell had no current tracker quote, and RTX 4090 48GB had no current tracker median (it appears only as a reference card).

**Peak dense compute (best of FP16/BF16/TF32/FP32).** Dense means no 2:4 sparsity. Each card is scored on the highest dense value among FP16, BF16, TF32 and FP32 (ties keep FP16); the selected format, value and basis are in `data/processed/gpu_comparison.csv`. FP16 wins for every card in this snapshot except the **Tesla P40**, where **FP32 11.76 TFLOPS** is selected instead of its 0.183 TFLOPS FP16 rate (1/64 of FP32). Where NVIDIA publishes dense and sparse pairs (Ampere/Ada/Blackwell Tensor Core, RTX PRO Blackwell), the dense figure is used; for Blackwell GeForce/RTX PRO cards the FP16-accumulate dense rate is used (RTX 5090 419.2, RTX 5080 225.1, RTX 5070 Ti 175.8, RTX 5060 Ti 94.8; RTX PRO 6000 500, PRO 5000 258, PRO 4500 210.9, PRO 4000 161.3, PRO 6000D 385.2; RTX 5090 D and D V2 296.9). For A4000/A4500/A5000/A6000, NVIDIA's headline “Tensor performance” figures are sparse and the dense values are 76.7/94.6/111.1/154.8; those cards are not in this China snapshot except A6000. For AMD, RDNA 4 (R9700 191, RX 9070 XT 195, RX 9060 XT 103) and RDNA 3 (RX 7800 XT 74.6, RX 7900 XT 103.2, RX 7900 XTX 122.8, W7800 90.4, W7900 123) are **FP16 Matrix dense** with sparse rates roughly double; RDNA 2 and Vega are packed vector FP16 (2:1); MI100 is 184.6 dense FP16 (not the 92.3 BF16 rate) and MI210 is 181 dense. CMP 170HX's 202 TFLOPS is the GA100 dense tensor ceiling (measured unlocked cards land lower); Tesla T10's 80 TFLOPS is the Turing dense tensor rate; V100 is 112 TFLOPS PCIe / 125 TFLOPS SXM2; RTX 2080 Ti is 107.6 TFLOPS dense; P40's selected value is FP32 11.76 TFLOPS (FP16 0.183, 1:64). Full details and sources: [`FP16_AUDIT.md`](FP16_AUDIT.md).

**Balanced score.** Each ranked card gets a bandwidth-per-¥1,000 index and a peak-dense-compute-per-¥1,000 index, each scaled so the best card = 100; the balanced score is their geometric mean. It is a heuristic for decode + compute value per yuan, not a measured tokens/s benchmark. Real LLM throughput depends on model, quantization, context length, batch size, backend/ROCm support, driver and cooling.

**Limitations.**
- Asking prices, not sold prices; seller willingness to negotiate, bundle discounts and actual transaction prices may differ.
- Xianyu listing counts and medians are thin for several cards: MI100 (n=3), MI210 (n=3), RTX 4090D 48GB (n=3), CMP 170HX 64GB (n=3), MI50 (n=4), L40S (n=4), RTX 5090 D V2 (n=4), RTX PRO 6000 (n=4). Price ranges are wide for some (MI210 ¥18,499–36,800; CMP 170HX 64GB ¥27,500–28,888; A100 80GB ¥78,600–157,000).
- Two quotes are stale relative to the snapshot: RTX 5070 Ti (30 Nov) and MI210 (3 Dec). The others are dated 13–16 Dec 2026.
- VRAMGlass's filtering and “valid listing” definition are proprietary; the analysis cannot audit individual listings. Third-party listing classifications, bundles, mining history and condition may differ from a hands-on inspection.
- V100 16GB and 32GB are aggregated across SXM2/PCIe form factors; the mixed medians understate or overstate the cost of a specific form factor depending on the listing mix. CMP 170HX prices include cards that require a manual unlock; the cost of a compatible Linux host and time is not included.
- Modded cards have no manufacturer warranty, and their long-term reliability is not captured by the asking price. Reference-only prices (RTX 3090 48GB, RTX 4090 48GB) come from press/community or supplier aggregators and are not verified Xianyu medians; treat them as order-of-magnitude leads.
- Coverage is limited to products tracked by VRAMGlass at this snapshot. H100 PCIe, RTX PRO 5500 Blackwell, A40, A30, L4, T4, A4000/A4500, V100S, Radeon VII, RX 6800/6800 XT/6900 XT, Radeon Pro VII and RX 9070 (non-XT) do not have a current quote in this source; they may be available on Xianyu through other searches.
- “Peak dense compute” is the best paper peak among FP16/BF16/TF32/FP32, not measured tokens/s. The P40’s selected value is FP32 (11.76 TFLOPS); its FP16 rate is only 0.183 TFLOPS. Real performance depends on the model, quantization, context, batch, backend/driver and cooling.

**Reproduce / refresh.** Replace `data/processed/price_summary_by_sku.csv` with a fresh aggregate snapshot (one row per SKU with median, range, n and date), update `config/gpu_specs_china.json` if new SKUs are added, then run `python3 src/build_analysis.py` and re-execute the notebook. The notebook is the interactive companion and includes the combined 3D value plot; this report is the written analysis.

## 9. Files in this project

| File | What it is |
|---|---|
| `gpu_comparison.ipynb` | Interactive notebook with all eight Plotly charts and concise hover |
| `gpu_comparison_interactive.html` | Self-contained offline HTML of all eight charts (Plotly.js inlined) |
| `REPORT.md` | This written analysis, tables, methodology and caveats |
| `FP16_AUDIT.md` | Per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources, including the P40 FP32 selection |
| `data/processed/gpu_comparison.xlsx` / `.csv` | Formatted workbook and comparison table (aggregate only) |
| `data/processed/price_summary_by_sku.csv` | Aggregate Xianyu medians, ranges, n and quote dates |
| `data/processed/sample_summary.json` | Aggregate counts, FX, snapshot metadata (no listing-level records) |
| `charts/` | Static PNG versions of the main charts for this report |
| `src/build_analysis.py` | Rebuilds the comparison table, workbook, charts and report from the aggregate data |
"""
    (root / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"wrote {root / 'REPORT.md'} ({len(report):,} chars)")
