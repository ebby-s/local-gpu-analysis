# Used GPU price/performance for LLM inference — Xianyu China (mainland)

Part of the [local-gpu-analysis](../README.md) repository; the eBay UK analysis lives at the repository root.

Snapshot: **16 December 2026**. Scope: AMD and NVIDIA add-in GPUs with **≥16GB VRAM**, Pascal or newer, Xianyu (Goofish) mainland-China active listings (used/resale marketplace), priced in **CNY**. Modded/high-VRAM variants are included when the tracker lists them: **RTX 2080 Ti 22GB**, **RTX 4080 SUPER 32GB**, **RTX 4090D 48GB**, **CMP 170HX 40GB/64GB**, plus reference-only notes on the **RTX 3090 48GB** and **RTX 4090 48GB**.

This repository is the public, aggregate-only analysis. It contains **no seller identifiers, listing-level records, item URLs, raw page captures or scraper/circumvention code**.

## Start here

- **[gpu_comparison.ipynb](gpu_comparison.ipynb)** — interactive Plotly notebook: VRAM capacity, bandwidth and peak dense compute (best of FP16/BF16/TF32/FP32) vs asking price; derived value metrics vs price; a combined 3D value plot (VRAM per ¥1,000 × GB/s per ¥1,000 × TFLOPS per ¥1,000), and a 2D predicted single-user LLM prefill plot (VRAM per ¥1,000 × predicted prefill tok/s from the old-GPU inference study). Hover for details, zoom, toggle legend entries and rotate the 3D chart.
- **[gpu_comparison_interactive.html](gpu_comparison_interactive.html)** — self-contained offline HTML of all nine interactive charts (Plotly.js inlined), including the 3D value plot and the predicted-prefill 2D chart.
- **[REPORT.md](REPORT.md)** — full written analysis: key findings, modded/high-VRAM card section, practical picks, full 43-card table, reference-only mods, excluded products, methodology and caveats.
- **[FP16_AUDIT.md](FP16_AUDIT.md)** — per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources. Confirms MI50 32GB is 26.5 TFLOPS dense packed-vector FP16; MI100 is 184.6 TFLOPS dense FP16 (92.3 is BF16); CMP 170HX is 202 TFLOPS dense (measured unlocked cards lower); RTX 5090 D is 296.9 TFLOPS dense; **Tesla P40 uses FP32 11.76 TFLOPS**, not its 0.183 TFLOPS FP16 rate.
- **[data/processed/gpu_comparison.xlsx](data/processed/gpu_comparison.xlsx)** — formatted workbook (Main comparison, Reference mods, Sample summary, Excluded products).
- **[data/processed/gpu_comparison.csv](data/processed/gpu_comparison.csv)** — one row per card with specs, Xianyu price medians, quote dates and value metrics.

## Headline numbers (Xianyu active-listing asking medians)

| GPU | VRAM | Bandwidth | Peak dense compute | Price CNY | ≈GBP | n | GB/s per ¥1,000 | TFLOPS per ¥1,000 | GB per ¥1,000 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tesla V100 16GB (SXM2/PCIe mix) | 16GB | 900 GB/s | 112 TFLOPS | ¥1,575 | £183 | 8 | 571.4 | 71.11 | 10.16 |
| Tesla T10 16GB | 16GB | 403 GB/s | 80 TFLOPS | ¥1,599 | £186 | 9 | 252.0 | 50.03 | 10.01 |
| RTX 2080 Ti 22GB (mod) | 22GB | 616 GB/s | 107.6 TFLOPS | ¥3,000 | £349 | 7 | 205.3 | 35.87 | 7.33 |
| RX 7800 XT 16GB | 16GB | 624 GB/s | 74.6 TFLOPS | ¥3,288 | £382 | 27 | 189.8 | 22.69 | 4.87 |
| RX 7900 XT 20GB | 20GB | 800 GB/s | 103.2 TFLOPS | ¥4,388 | £510 | 31 | 182.3 | 23.52 | 4.56 |
| RX 9070 XT 16GB | 16GB | 640 GB/s | 195 TFLOPS | ¥5,864 | £681 | 26 | 109.1 | 33.25 | 2.73 |
| Tesla V100 32GB (SXM2/PCIe mix) | 32GB | 900 GB/s | 112 TFLOPS | ¥5,700 | £662 | 7 | 157.9 | 19.65 | 5.61 |
| RTX 3090 24GB | 24GB | 936 GB/s | 142 TFLOPS | ¥9,200 | £1,069 | 15 | 101.7 | 15.43 | 2.61 |
| RTX 4090D 48GB (mod) | 48GB | 1,008 GB/s | 294.3 TFLOPS | ¥27,500 | £3,196 | 3 | 36.7 | 10.70 | 1.75 |
| MI210 64GB | 64GB | 1,600 GB/s | 181 TFLOPS | ¥18,500 | £2,150 | 3 | 86.5 | 9.78 | 3.46 |
| Tesla P40 24GB | 24GB | 346 GB/s | 11.76 TFLOPS (FP32) | ¥1,300 | £151 | 5 | 266.2 | 9.05 | 18.46 |

Key takeaways:

- **Tesla V100 16GB** is the balanced-value leader (score 100), but the tracker mixes SXM2 modules and PCIe cards. SXM2 needs an adapter/cooler or baseboard; no BF16. **Tesla T10 16GB** is the surprise runner-up (score 55.7): 403 GB/s, 80 TFLOPS dense, 150W, passive single-slot, no display outputs and a patched-driver requirement.
- **Modded RTX 2080 Ti 22GB** is the best 20GB+ value at ¥3,000 (score 42.6, #3): 22GB for ~¥136/GB, versus ¥383/GB for RTX 3090 24GB. No factory warranty; Turing has no BF16/FP8; verify memory.
- **AMD RDNA cards dominate the actively cooled 16-24GB value ranks:** RX 7800 XT 16GB (#4), RX 7900 XT 20GB (#5), RX 9070 XT 16GB (#6). No CUDA; check ROCm.
- **RTX 3090 24GB** (¥9,200, #19) is the default 24GB CUDA card; **RX 7900 XTX 24GB** is cheaper at ¥6,499 (#9) with no CUDA. **RTX 4090 24GB** (¥24,950, #28) is ~2.7x the 3090 price for +8% bandwidth and +133% peak dense compute.
- **48GB value:** Radeon PRO W7900 48GB at ¥14,681 (#30) is the cheapest 48GB card; tracked **RTX 4090D 48GB mod** at ¥27,500 (#32) is the cheapest tracked 48GB CUDA card. Reference-only reports put **RTX 3090 48GB** around ¥18,000 and **RTX 4090 48GB** around ¥25,080, but they are not verified Xianyu medians and are not ranked.
- **64GB+:** MI210 64GB at ¥18,500 (#24) is the value route; CMP 170HX 64GB at ¥28,800 (#33) is the cheapest CUDA 64GB but needs a Linux unlock and has a PCIe 2.0 x4 link. A100 80GB (¥106,900) and RTX PRO 6000 96GB (¥119,525) are halo capacity buys.
- **P40 24GB** is the cheapest capacity (¥54/GB, 18.46 GB per ¥1,000) and scores **#13** on the balanced index once its **FP32 11.76 TFLOPS** is counted (its FP16 rate is only 0.183 TFLOPS, 1/64). It has no tensor cores and only 346 GB/s; it is an FP32/quantized-capacity card, not a modern FP16/BF16 tensor card.
- **Dense compute audit (best of FP16/BF16/TF32/FP32):** each GPU uses the highest dense compute among FP16, BF16, TF32 and FP32 (no 2:4 sparsity). FP16 is highest for every China card except the **Tesla P40**, which is scored on **FP32 11.76 TFLOPS** rather than its 0.183 TFLOPS FP16 rate (1/64). MI50 32GB = 26.5 TFLOPS dense packed vector FP16 (2:1 FP16:FP32, not sparsity); MI100 = 184.6 dense (92.3 is BF16); CMP 170HX = 202 dense ceiling (measured unlocked ~160-193); RTX 5090 = 419.2 FP16-accumulate dense, RTX 5090 D / D V2 = 296.9 dense. See [FP16_AUDIT.md](FP16_AUDIT.md).

**Price notes:** prices are VRAMGlass Xianyu **active-listing medians** (asking prices), not confirmed sold prices; shipping, platform fees, import duties and forwarding costs are not included. A tracked card needs at least 3 valid listings for ranking. Xianyu is a consumer marketplace; per-listing condition is not disclosed by the tracker. Quote dates are 30 Nov–16 Dec 2026; 41 of 43 ranked quotes are dated 13–16 Dec 2026. Two reference-only mods are shown as hollow diamonds and excluded from the rankings.

## Reproduce

Requires Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python3 src/build_analysis.py                                           # rebuild tables, workbook, charts, REPORT.md
jupyter nbconvert --to notebook --execute --inplace gpu_comparison.ipynb  # refresh notebook outputs + interactive HTML
```

`src/build_analysis.py` works entirely from the aggregate data in `data/processed/price_summary_by_sku.csv`, `data/processed/sample_summary.json`, `config/gpu_specs_china.json`, `config/fx_rates.json` and `src/china_report.py`. To update the snapshot, replace `price_summary_by_sku.csv` with fresh aggregate Xianyu medians/ranges/n/dates, update `sample_summary.json` counts, and re-run the commands above.

## Files

| Path | What it is |
|---|---|
| `gpu_comparison.ipynb` | Executed interactive Plotly notebook (9 charts including the 3D value plot and the predicted-prefill 2D chart) |
| `gpu_comparison_interactive.html` | Offline self-contained HTML of the 9 interactive charts |
| `REPORT.md` | Main report |
| `FP16_AUDIT.md` | Per-card peak dense compute audit (FP16/BF16/TF32/FP32) and sources |
| `charts/` | PNG charts referenced by the report |
| `data/processed/gpu_comparison.xlsx` | Excel workbook (Main comparison, Reference mods, Sample summary, Excluded products) |
| `data/processed/gpu_comparison.csv` | All 45 cards with specs, price metadata and metrics |
| `data/processed/gpu_comparison_main.csv` | 43 ranked cards (n ≥ 3) |
| `data/processed/gpu_comparison_low_sample.csv` | 2 reference-only modded cards |
| `data/processed/price_summary_by_sku.csv` | Aggregate Xianyu medians, ranges, n and quote dates per SKU |
| `data/processed/sample_summary.json` | Aggregate snapshot counts and metadata |
| `data/processed/excluded_models.csv` | Products reviewed but excluded, with reason |
| `config/gpu_specs_china.json` | Specs, FP16/BF16/TF32/FP32 dense values, bases, notes and sources |
| `config/fx_rates.json` | Snapshot CNY→GBP/USD reference rates |
| `config/source_sku_map.json` | Source product slug → SKU mapping / exclusion reasons |
| `src/build_analysis.py` | Builds tables, workbook, charts and report from aggregate data |
| `src/china_report.py` | Written-report builder imported by `build_analysis.py` |
| `requirements.txt` | Python dependencies |

## Method summary

- **Price:** VRAMGlass Xianyu active-listing median per product (CNY). VRAMGlass says it counts one offer per seller, requires ≥3 valid listings, filters accessories/whole systems/mislabelled models/outliers, updates every 6 hours, and tracks Xianyu separately from eBay US and Amazon Japan. Asking prices, not sold prices.
- **Snapshot:** 43 NVIDIA/AMD add-in cards with ≥16GB VRAM and n≥3 are ranked, covering **515 listing observations**; 2 reference-only mods are shown separately. 21 of 64 reviewed VRAMGlass product pages were excluded (Intel Arc, Apple Mac, AMD APU, DGX Spark, sub-16GB cards, and cards with no current quote).
- **Peak dense compute:** highest dense value among FP16, BF16, TF32 and FP32 (no 2:4 sparsity; ties keep FP16). FP16 wins on every card except the Tesla P40, which uses FP32 (11.76 TFLOPS); NVIDIA Tensor Core dense (FP16-accumulate on Blackwell GeForce/RTX PRO), AMD FP16 Matrix dense for RDNA 3/4, packed vector FP16 for RDNA 2/Vega, V100 PCIe/SXM2 mix. Full per-card basis and sources: [FP16_AUDIT.md](FP16_AUDIT.md).
- **Value metrics:** GB/s per ¥1,000 (decode proxy), peak dense compute TFLOPS per ¥1,000 (best of FP16/BF16/TF32/FP32; prompt/batched compute proxy), GB VRAM per ¥1,000 (capacity per price), and a balanced score = geometric mean of the bandwidth-per-¥1,000 and peak-dense-compute-per-¥1,000 indices (best card = 100).
- **Caveats:** asking prices with no sold-price confirmation; thin n for several cards; two older quotes; V100 SXM2/PCIe mixing; CMP 170HX Linux unlock; mod cards have no manufacturer warranty; reference-only mods are press/supplier estimates, not tracked medians; import/shipping/platform fees excluded; vendor peak TFLOPS is not measured tokens/s.
