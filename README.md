# Used GPU price/performance for LLM inference — market snapshots

This repository contains two dated used-GPU market analyses built on the same methodology and interactive Plotly notebook style, plus a separate inference-performance study for old GPUs running quantized LLMs with pipeline parallelism.

| Study | Snapshot | Where |
|---|---|---|
| **Old-GPU LLM inference predictor** | 2026 sources | [`inference/`](inference/) — [report](inference/REPORT.md) · [sources](inference/SOURCES.md) · [README](inference/README.md) | Both are public, aggregate-only analyses: they contain **no seller identifiers, listing-level records, item URLs or raw page captures**.

| Market | Snapshot | Where |
|---|---|---|
| **eBay UK → London** | 15 December 2026 | Repository root — [notebook](gpu_comparison.ipynb) · [offline HTML](gpu_comparison_interactive.html) · [REPORT.md](REPORT.md) · [FP16_AUDIT.md](FP16_AUDIT.md) |
| **Xianyu China (mainland)** | 16 December 2026 | [`china/`](china/) — [notebook](china/gpu_comparison.ipynb) · [offline HTML](china/gpu_comparison_interactive.html) · [REPORT.md](china/REPORT.md) · [FP16_AUDIT.md](china/FP16_AUDIT.md) · [china/README.md](china/README.md) |

## Xianyu China snapshot — 16 December 2026

The China analysis builds on the same spec/dense-compute audit approach and lives under [`china/`](china/). It covers 43 ranked NVIDIA/AMD add-in cards (≥16GB VRAM, Pascal or newer, n≥3 valid Xianyu listings) plus 2 reference-only modded cards, with **515 listing observations** and asking-price medians in CNY.

- **Top balanced value:** Tesla V100 16GB (SXM2/PCIe mix) at ¥1,575 (score 100); Tesla T10 16GB at ¥1,599 (#2); modded RTX 2080 Ti 22GB at ¥3,000 (#3, best 20GB+ value).
- **AMD 16–24GB value:** RX 7800 XT 16GB ¥3,288 (#4), RX 7900 XT 20GB ¥4,388 (#5), RX 9070 XT 16GB ¥5,864 (#6), RX 7900 XTX 24GB ¥6,499 (#9).
- **24GB/32GB/48GB/64GB:** RTX 3090 24GB ¥9,200 (#18); V100 32GB ¥5,700 (#7); modded RTX 4080 SUPER 32GB ¥13,100 (#20); Radeon PRO W7900 48GB ¥14,681 (#29); modded RTX 4090D 48GB ¥27,500 (#31); MI210 64GB ¥18,500 (#23).
- **Tracked high-VRAM mods:** RTX 2080 Ti 22GB, RTX 4080 SUPER 32GB, RTX 4090D 48GB, CMP 170HX 40GB/64GB. **Reference-only mods** (not ranked): RTX 3090 48GB ~¥18,000 and RTX 4090 48GB ~¥25,080.
- **Read more:** [china/README.md](china/README.md) · [china/REPORT.md](china/REPORT.md) · [china/FP16_AUDIT.md](china/FP16_AUDIT.md).

## eBay UK snapshot — 15 December 2026

Scope: AMD and NVIDIA GPUs with **≥16GB VRAM**, Pascal or newer, used Buy-It-Now listings on eBay UK delivered to London (SW1A 1AA), priced in GBP.

### Start here

- **[gpu_comparison.ipynb](gpu_comparison.ipynb)** — interactive Plotly notebook: each performance metric vs cost, derived value metrics vs cost, a combined 3D value plot (VRAM/£100 × GB/s per £ × TFLOPS per £), and a 2D predicted single-user LLM prefill plot (VRAM per unit of price × predicted prefill tok/s from the old-GPU inference study). Hover for details, zoom, toggle legend entries and rotate the 3D chart.
- **[gpu_comparison_interactive.html](gpu_comparison_interactive.html)** — self-contained offline HTML of all nine interactive charts (Plotly.js inlined), including the 3D value plot and the predicted-prefill 2D chart.
- **[REPORT.md](REPORT.md)** — full written analysis: key findings, MI50/V100/MI100 deep dive, practical picks, full 48-GPU table, methodology and caveats.
- **[FP16_AUDIT.md](FP16_AUDIT.md)** — per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources. Confirms MI50's 26.5 TFLOPS is **dense packed vector FP16**, and that the Tesla P40 is scored on **FP32 11.76 TFLOPS** rather than its 0.183 TFLOPS FP16 rate.
- **[data/processed/gpu_comparison.xlsx](data/processed/gpu_comparison.xlsx)** — formatted workbook (Main comparison, Low sample, Sample summary).
- **[data/processed/gpu_comparison.csv](data/processed/gpu_comparison.csv)** — one row per GPU with specs, prices and value metrics.

## Headline numbers

| GPU | VRAM | Bandwidth | Peak dense compute | Delivered median | n | GB/s per £ | TFLOPS per £ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 SXM2 16GB (bare module) | 16GB | 900 GB/s | 125 TFLOPS | £155 | 9 | 5.81 | 0.806 |
| Tesla V100 PCIe 16GB | 16GB | 900 GB/s | 112 TFLOPS | £319 | 17 | 2.82 | 0.351 |
| Radeon Instinct MI50 16GB | 16GB | 1024 GB/s | 26.5 TFLOPS | £210 | 6 | 4.87 | 0.126 |
| Radeon Instinct MI50 32GB | 32GB | 1024 GB/s | 26.5 TFLOPS | £651 | 6 | 1.57 | 0.041 |
| Radeon Instinct MI100 32GB | 32GB | 1200 GB/s | 184.6 TFLOPS | £1,613 | 3 | 0.74 | 0.114 |

Key takeaways:

- **V100 16GB SXM2** is the value outlier, but it is a bare SXM2 module and needs an adapter/cooler or server board.
- **V100 PCIe 16GB** is the best plug-and-play CUDA value; **MI50 16GB / Radeon VII 16GB** are the bandwidth-per-£ picks (ROCm/Vulkan, no tensor cores).
- **MI50 32GB** is the best 32GB capacity + bandwidth per £, but weak on peak dense compute (26.5 TFLOPS FP16 vector); **MI100 32GB** is not a value leader at the observed £1,613 median (only 3 listings).
- **RTX 3090 24GB** (~£1.3k) is the default 24GB CUDA card; **RX 7900 XTX 24GB** is slightly cheaper without CUDA; **RTX 4090** (~£3.3k) and **RTX 5090** (~£6.0k) are speed/feature buys, not value buys.
- **Dense compute audit (best of FP16/BF16/TF32/FP32):** each GPU uses the highest dense compute among FP16, BF16, TF32 and FP32 (no 2:4 sparsity). FP16 is highest for every UK card except the **Tesla P40**, which is scored on **FP32 11.76 TFLOPS** rather than its 0.183 TFLOPS FP16 rate (1/64). MI50's 26.5 TFLOPS is **dense** (60 CU × 64 SP × 4 FLOPs/clk × 1.725 GHz); the "2:1" is FP16:FP32, not sparsity. RDNA 3's 74.6 / 103.2 / 122.8 TFLOPS are dense FP16 Matrix values (vector FP16 is half). RX 6950 XT is 47.31 TFLOPS. See [FP16_AUDIT.md](FP16_AUDIT.md).

**Price notes:** delivered median = median of item price + visible postage to London. Prices are active **asking** prices, not confirmed sold prices, and exclude import VAT/duty/handling. A card needs at least 3 qualifying offers for the ranking; low-sample cards (n < 3) are shown separately and marked as hollow diamonds in the charts.

## Reproduce

Requires Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python3 src/build_analysis.py                                           # rebuild tables, workbook, charts, REPORT.md
jupyter nbconvert --to notebook --execute --inplace gpu_comparison.ipynb  # refresh notebook outputs + interactive HTML
```

`src/build_analysis.py` works entirely from the aggregate data in `data/processed/price_summary_by_sku.csv`, `data/processed/sample_summary.json` and `config/gpu_specs.json`. To update the market snapshot, replace `price_summary_by_sku.csv` (and the counts in `sample_summary.json`) with a fresh aggregate snapshot and re-run the commands above.

## Files

| Path | What it is |
|---|---|
| `gpu_comparison.ipynb` | Executed interactive Plotly notebook (9 charts including the 3D value plot and the predicted-prefill 2D chart) |
| `gpu_comparison_interactive.html` | Offline self-contained HTML of the 8 interactive charts |
| `REPORT.md` | Main report |
| `FP16_AUDIT.md` | Per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources |
| `charts/` | PNG charts referenced by the report |
| `data/processed/gpu_comparison.xlsx` | Excel workbook (Main comparison, Low sample, Sample summary) |
| `data/processed/gpu_comparison.csv` | All 51 spec'd GPUs with metrics and notes |
| `data/processed/gpu_comparison_main.csv` | 48 ranked GPUs (n ≥ 3) |
| `data/processed/gpu_comparison_low_sample.csv` | 3 low-sample GPUs |
| `data/processed/price_summary_by_sku.csv` | Aggregate price stats per GPU |
| `data/processed/sample_summary.json` | Aggregate snapshot counts |
| `config/gpu_specs.json` | Specs, FP16/BF16/TF32/FP32 dense values, bases, notes and sources |
| `src/build_analysis.py` | Builds tables, workbook, charts and report from aggregate data |
| `requirements.txt` | Python dependencies |

## Method summary

- **Price:** median active used eBay UK Buy-It-Now asking price delivered to London (item + visible postage), in GBP. Item-only median, sample counts and value ratios are included in the data table.
- **Snapshots:** 48 GPUs with n ≥ 3 qualifying offers are ranked; 3 low-sample cards are shown separately. The aggregate sample covers 634 unique qualifying offers from 642 cleaned listings after reviewing 773 title-matched cards across 65 targeted GPU searches.
- **Peak dense compute:** highest dense value among FP16, BF16, TF32 and FP32 (no 2:4 sparsity; ties keep FP16). FP16 wins on every card except the Tesla P40, which uses FP32 (11.76 TFLOPS). See [FP16_AUDIT.md](FP16_AUDIT.md) for the per-card basis and sources.
- **Value metrics:** GB/s per £ (decode proxy), peak dense compute TFLOPS per £ (best of FP16/BF16/TF32/FP32; prompt/batched compute proxy), GB per £100 (capacity per price), and a balanced score = geometric mean of the bandwidth-per-£ and peak-dense-compute-per-£ indices (best card = 100).
- **Caveats:** asking prices rather than sold prices; import VAT/duty excluded; vendor peak TFLOPS is not measured tokens/s; software support (CUDA vs ROCm/Vulkan), cooling and SXM2 adapters matter and are not priced into the scores.
