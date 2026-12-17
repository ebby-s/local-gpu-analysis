# Used GPU value for gaming in London — consumer cards (eBay UK delivered prices)

**Price snapshot:** 15–17 December 2026 · **Market:** eBay UK used Buy-It-Now listings delivered to London (SW1A 1AA) · **Currency:** GBP  
**Benchmarks:** Tom's Hardware GPU Benchmarks Hierarchy 2026 (updated 18 November 2026; accessed 17 December 2026), plus the 2022–2024 hierarchy pages for older cards.

**Scope:** consumer desktop gaming cards only, faster than a GTX 1070 per Tom's Hardware hierarchy (70 SKUs: 66 ranked + 4 low-sample). Server/workstation cards (Tesla, Quadro, RTX A-series, RTX 2000/6000 Ada, Radeon Pro/Instinct MI-series, A30/A40/A100, L4/L40S, CMP) and cards at or below GTX 1070 are excluded.

This sub-project uses the parent repository's aggregate London price snapshot and extends it with additional cheaper consumer cards scraped from eBay UK in the same way. It analyses **five gaming situations**:

| Scenario | What it measures |
|---|---|
| **1080p** | 1080p Ultra raster gaming |
| **1440p** | 1440p Ultra raster gaming |
| **4K** | 4K Ultra raster gaming (high resolution) |
| **RT 1440p** | 1440p Ultra ray tracing |
| **Competitive 1080p** | CPU-limited high-FPS competitive proxy (Tom's 1080p Medium hierarchy; modeled for 2026-only cards) |

All performance numbers are relative indices with **GeForce RTX 5090 = 100**; value is **index points per £100 delivered** (`index / median_delivered_gbp * 100`).

## Start here

- **[REPORT.md](REPORT.md)** — full written analysis: executive summary, key-cards-across-generations table, scenario rankings, balanced value scores, practical picks, low-sample/legacy caveats, consumer scope and exclusions, methodology and full 66-card table.
- **[gpu_gaming_analysis.ipynb](gpu_gaming_analysis.ipynb)** — interactive Plotly notebook: performance vs cost for all five scenarios, combined gaming score vs price plot, key tables and a combined 3D value plot. Hover for details, zoom, toggle legend entries and rotate the 3D chart.
- **[gpu_gaming_analysis_interactive.html](gpu_gaming_analysis_interactive.html)** — self-contained offline HTML of all notebook charts (Plotly.js inlined).
- **[SOURCES.md](SOURCES.md)** — source URLs, extraction notes and benchmark/bridge/proxy methodology.
- **[data/processed/gpu_gaming_comparison.xlsx](data/processed/gpu_gaming_comparison.xlsx)** — formatted workbook (Ranked, Low sample, Summary).
- **[data/processed/gpu_gaming_comparison.csv](data/processed/gpu_gaming_comparison.csv)** — all 70 consumer SKUs with prices, benchmark indices, value metrics, ranks and notes.

## Headline findings

- **Cheap older consumer cards dominate the value end.** At 1440p raster the value leaders are **RX Vega 56 8GB (£126, 12.9 pts/£100)**, **Titan Xp 12GB (£220, 10.5)**, **GTX 1080 8GB (£172, 10.0)**, **RTX 2080 8GB (£278, 10.0)**, **RTX 2080 SUPER 8GB (£297, 9.9)** and **RTX 3080 10/12GB (£526, 9.3)**. The best balanced raster+competitive value is **RX Vega 56 8GB at £126**.
- **Under £250**, the strongest 1440p raster values are **RX Vega 56 (£126)**, **Titan Xp (£220)** and **GTX 1080 (£172)**. Under £400, **RTX 2080 (£278)** and **RTX 2080 SUPER (£297)** join the leaders.
- **Ray tracing changes the ranking.** At 1440p RT, used **RTX 2080 8GB (£278, 7.7 pts/£100)** and **RTX 2080 SUPER (£297, 7.7)** lead, followed by **RTX 4070 Ti (£827, 6.6)**, **RTX 3080 (£526, 6.5)**, **RTX 2080 Ti (£427, 6.5)** and **RTX 3070 (£402, 6.5)**. The best AMD RT value is **RX 9070 16GB (£742, 6.4)**. Pascal GTX 10-series, GTX 1660 Super/Ti, Vega, RDNA 1 and Radeon VII have no hardware RT.
- **4K raster value:** **RX Vega 56 (£126)**, **Titan Xp (£220)**, **RTX 3080 (£526)**, **RTX 2080 SUPER (£297)**, **RTX 2080 (£278)** and **GTX 1080 (£172)**. For 4K with RT, the modern RT ranking matters more.
- **Competitive high-FPS 1080p:** the CPU-limited index compresses GPU differences, so cheap cards like **RX Vega 56**, **Titan Xp**, **GTX 1080**, **RX 5700** and **RTX 2080** are strong value and close to flagship index. Prioritise a fast CPU and high-refresh monitor; a flagship GPU is poor value for this scenario alone.
- **Important cross-generation cards are included and visible:** **RTX 2080 Ti 11GB** (42 offers, £427; 1440p index 34.4, RT value 6.53 pts/£100), **Titan Xp 12GB** (£220), **Titan X Pascal 12GB**, **GTX 1080 Ti**, **RTX 2080/2080 SUPER**, **RTX 3070/3080/4070 Ti**, and AMD **RX Vega 56/64, RX 5700 XT, RX 6600 XT, RX 6700 XT, RX 6750 XT, RX 6800 XT, RX 6900 XT, RX 7800 XT, RX 7900 XTX, RX 9070/9070 XT** are all in the data and key-cards table in REPORT.md §2.
- **Flagships are poor value:** RTX 5090 (£6,013), RTX 4090 (£3,261), RTX 3090 Ti (£1,609), RTX 5080 (£1,905) and Titan RTX (£1,005) sit at the bottom of the balanced value ranking.

## Data and methodology summary

- **Price:** median active used eBay UK Buy-It-Now asking price delivered to London (item + visible postage), GBP. Asking prices, not sold prices; import VAT/duty excluded. Retained consumer cards (≥16GB models) come from the 15 Dec 2026 parent snapshot; additional consumer cards were scraped on 17 Dec 2026 using the same eBay UK search and cleaning rules. Aggregate consumer snapshot: 1,463 cleaned listings / 1,451 unique offers across 70 SKUs. Only aggregate price statistics are published — no seller IDs, listing-level rows, URLs or raw page captures.
- **Benchmarks:** parsed aggregate GPU-level rows from Tom's Hardware GPU Benchmarks Hierarchy 2026 (page 1 raster and RT tables, RTX 5090 = 100%) and the 2022–2024 hierarchy (page 2 raster, RT and 1080p Medium tables, RTX 4090 = 100%). Curated tables and source metadata are in `data/curated/`.
- **Legacy bridging and imputation:** legacy-only consumer cards (GTX 10/16-series, RTX 20-series, Vega, RX 5000, RX 6800, RX 7900 GRE, Titan RTX, Radeon VII) are mapped to the 2026 scale with quadratic fits on overlapping cards. Missing legacy cells (some 4K raster and RT 1440p rows) are imputed from the lower-resolution legacy row before bridging. Fit errors are in `data/processed/benchmark_fit_summary.json`; rows are flagged in the CSV.
- **Competitive proxy:** Tom's 1080p Medium hierarchy is used as a CPU-limited high-FPS proxy. Legacy cards use their measured 1080p Medium percentages; 2026-only cards are modeled from 1080p Ultra through the fitted Medium-vs-Ultra relationship. It is an estimate of relative competitive GPU headroom, not per-game esports FPS or 1% lows.
- **Proxy estimates:** Titan Xp 12GB and Titan X Pascal 12GB use the bridged GTX 1080 Ti row scaled ×1.057 / ×0.97 (Titan Xp legacy score 61.1% vs GTX 1080 Ti 57.8%); the low-sample modded RTX 4090 48GB uses the RTX 4090 benchmark. All other cards use direct Tom's Hardware benchmark rows (2026 or legacy bridged).
- **Ranking rule:** cards with ≥3 qualifying used offers are ranked; cards with n<3 are shown as low-sample (hollow markers) and excluded from rankings. Low-sample cards here: RX 7900 GRE 16GB (n=1), RX 9070 GRE 12GB (n=1), Titan X Pascal 12GB (n=2) and modded RTX 4090 48GB (n=1).
- **Combined gaming score (section 5 plot):** geometric mean of the available scenario performance indices (1080p, 1440p, 4K, RT 1440p, competitive 1080p; no-RT cards use raster/competitive only), on the RTX 5090 = 100 scale. It is a performance score, not divided by price.
- **Completeness:** all consumer NVIDIA GeForce / AMD Radeon rows in Tom's 2026 and 2022–2024 hierarchy faster than GTX 1070 are represented. RX 6700 10GB (non-XT) had no qualifying London used listings in this snapshot, so it could not be priced; RX 6700 XT is included.

## Reproduce

Requires Python 3 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python3 src/build_analysis.py
jupyter nbconvert --to notebook --execute --inplace gpu_gaming_analysis.ipynb  # refresh notebook outputs + interactive HTML
```

`src/build_analysis.py` works entirely from the aggregate files in `data/processed/`, `data/curated/` and `config/`. To refresh the market snapshot, replace `data/processed/price_summary_by_sku.csv` (and `sample_summary.json`) with fresh aggregate London price stats and re-run the commands above.

## Files

| Path | What it is |
|---|---|
| `gpu_gaming_analysis.ipynb` | Executed interactive Plotly notebook |
| `gpu_gaming_analysis_interactive.html` | Self-contained offline HTML of all charts |
| `REPORT.md` | Main written report |
| `SOURCES.md` | Benchmark/source/extraction notes |
| `charts/` | Static PNG charts used in the report |
| `data/processed/gpu_gaming_comparison.xlsx` | Formatted workbook (Ranked, Low sample, Summary) |
| `data/processed/gpu_gaming_comparison.csv` | All 70 consumer SKUs with metrics and notes |
| `data/processed/gpu_gaming_comparison_main.csv` | 66 ranked consumer cards (n ≥ 3) |
| `data/processed/gpu_gaming_comparison_low_sample.csv` | 4 low-sample consumer cards |
| `data/processed/benchmark_fit_summary.json` | Bridge/model coefficients and errors |
| `data/processed/price_summary_by_sku.csv` | Aggregate consumer price stats per SKU |
| `data/processed/sample_summary.json` | Aggregate snapshot counts |
| `data/curated/toms_hardware_*.csv` | Parsed Tom's Hardware benchmark tables |
| `data/curated/sources.json` | Source URLs, dates and extraction notes |
| `config/gpu_specs.json` | Consumer GPU specs metadata |
| `config/gaming_benchmarks.json` | Per-SKU benchmark mapping, evidence labels and caveats |
| `src/build_analysis.py` | Rebuilds tables, workbook, charts and report from aggregate data |
| `requirements.txt` | Python dependencies |

## Caveats

Asking prices rather than sold prices; low sample for several cards; volatile 2026 market. Some consumer launches (RTX 5050/5060, RX 9060 XT 8GB, RX 7600/7600 XT) have small used-market samples. Tom's hierarchy is an aggregate review-suite average, not per-game FPS; ray-tracing and competitive results vary strongly by game, settings, drivers, upscaling/frame generation and CPU. GPU-only comparison excludes PSU, case fit, noise, power cost and CPU cost. Legacy bridging, missing-cell imputation and the competitive proxy are approximations. Treat the snapshot as a dated picture and re-check live listings before buying.
