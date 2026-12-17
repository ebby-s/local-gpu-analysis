# Used GPU value for gaming in London — consumer cards (eBay UK delivered prices)

**Price snapshot:** 15–17 December 2026 · **Market:** eBay UK used Buy-It-Now listings delivered to London (SW1A 1AA) · **Currency:** GBP  
**Gaming benchmarks:** Tom's Hardware GPU Benchmarks Hierarchy 2026 (updated 18 November 2026; accessed 17 December 2026) plus the 2022–2024 hierarchy pages for older cards  
**Scope:** **consumer desktop gaming cards only**, faster than a GTX 1070 per Tom's Hardware hierarchy. 66 ranked consumer GPUs with ≥3 qualifying used offers, plus 4 low-sample cards. Server/workstation cards (Tesla, Quadro, RTX A-series, RTX 2000/6000 Ada, Radeon Pro/Instinct MI-series, A30/A40/A100, L4/L40S, CMP) are removed. Aggregate consumer price snapshot: 1463 cleaned listings / 1451 unique offers.

![1440p raster performance vs price](charts/raster_1440p_vs_price.png)

## 1. Executive summary

- **The best gaming value in this consumer snapshot is in used mid-range and older consumer cards, not flagships.** At **1440p raster**, the value leaders are RX Vega 56 8GB (12.9 pts/£100, £126); Titan Xp 12GB (10.5 pts/£100, £220); GTX 1080 8GB (10.0 pts/£100, £172); RTX 2080 8GB (10.0 pts/£100, £278); RTX 2080 SUPER 8GB (9.9 pts/£100, £297); RTX 3080 10/12GB (9.3 pts/£100, £526). The best balanced raster+competitive value is **RX Vega 56 8GB at £126** (balanced score 100.0).
- **Cheaper consumer cards now dominate the budget end.** Under £250, the strongest 1440p raster value cards are RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172); under £400, RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172). These are real consumer desktop cards with active cooling and display outputs — no server-card caveats (but older cards lack hardware ray tracing and may be power-hungry).
- **Ray tracing changes the ranking.** At **1440p RT**, the leaders are RTX 2080 8GB (7.7 pts/£100, £278); RTX 2080 SUPER 8GB (7.7 pts/£100, £297); RTX 4070 Ti 12GB (6.6 pts/£100, £827); RTX 3080 10/12GB (6.5 pts/£100, £526); RTX 2080 Ti 11GB (6.5 pts/£100, £427); RTX 3070 8GB (6.5 pts/£100, £402). The best Nvidia RT value is **RTX 2080 8GB at £278** (7.70 RT pts/£100); the best AMD RT value is **RX 9070 16GB at £742** (6.36 RT pts/£100). Pascal (GTX 10-series), GTX 16-series, Vega and RDNA 1 (RX 5000) cards do not have hardware RT and are excluded from RT rankings.
- **At 4K raster**, the leaders are RX Vega 56 8GB (9.2 pts/£100, £126); Titan Xp 12GB (7.6 pts/£100, £220); RTX 3080 10/12GB (7.5 pts/£100, £526); RTX 2080 SUPER 8GB (7.2 pts/£100, £297); RTX 2080 8GB (7.1 pts/£100, £278); GTX 1080 8GB (7.1 pts/£100, £172). High-resolution buyers should compare these against the RT ranking: newer RDNA 4/Ada/Blackwell cards hold value better once ray tracing is switched on.
- **For competitive/high-FPS 1080p**, the index is deliberately CPU-limited (Tom's 1080p Medium hierarchy). The leaders are RX Vega 56 8GB (33.1 pts/£100, £126); Titan Xp 12GB (26.4 pts/£100, £220); GTX 1080 8GB (25.9 pts/£100, £172); RX 5700 8GB (24.9 pts/£100, £221); RTX 2080 8GB (24.4 pts/£100, £278); RTX 2080 SUPER 8GB (23.6 pts/£100, £297). Differences between mid-range and flagship GPUs shrink sharply in this scenario — do not buy a flagship GPU for 1080p competitive play alone; a fast CPU, high-refresh monitor and stable 1% lows matter more.
- **Important cross-generation cards are included and visible:** e.g. **RTX 2080 Ti 11GB** at £427 (1440p index 34.4, RT value 6.53 pts/£100, balanced 57.9) and **Titan Xp 12GB** at £220 are included alongside GTX 1080 Ti, RTX 20/30/40/50-series and AMD RX Vega/5000/6000/7000/9000 cards. See the key-cards table in §2.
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

| GPU | Vendor | Delivered £ | n | VRAM GB | 1080p | 1440p | 4K | RT 1440p | Comp. | Combined | Balanced | Balanced RT | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| GTX 1080 Ti 11GB | NVIDIA | £311 | 68 | 11 | 27.7 | 21.8 | 15.9 | — | 54.8 | 26.9 | 52.5 | — | Measured (2022–24, bridged) |
| GTX 1080 8GB | NVIDIA | £172 | 40 | 8 | 24.2 | 17.3 | 12.2 | — | 44.6 | 21.9 | 76.9 | — | Measured (2022–24, bridged) |
| Titan Xp 12GB | NVIDIA | £220 | 8 | 12 | 29.3 | 23.1 | 16.8 | — | 57.9 | 28.5 | 78.6 | — | Proxy estimate |
| Titan X Pascal 12GB | NVIDIA | £415 | 2 | 12 | 26.9 | 21.2 | 15.4 | — | 53.1 | 26.1 | 38.2 | — | Proxy estimate |
| RTX 2080 8GB | NVIDIA | £278 | 25 | 8 | 33.7 | 27.9 | 19.9 | 21.4 | 67.9 | 30.7 | 73.0 | 100.0 | Measured (2022–24, bridged) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 8 | 35.2 | 29.3 | 21.4 | 22.8 | 70.2 | 32.3 | 71.9 | 99.1 | Measured (2022–24, bridged) |
| RTX 2080 Ti 11GB | NVIDIA | £427 | 42 | 11 | 40.3 | 34.4 | 26.5 | 27.9 | 75.1 | 37.8 | 57.9 | 82.7 | Measured (2022–24, bridged) |
| RTX 3080 10/12GB | NVIDIA | £526 | 65 | 10 | 54.8 | 49.0 | 39.6 | 34.4 | 83.2 | 49.7 | 62.9 | 88.9 | Measured (2026) |
| RTX 3070 8GB | NVIDIA | £402 | 59 | 8 | 42.8 | 34.8 | 23.6 | 26.0 | 76.9 | 37.1 | 61.1 | 85.1 | Measured (2026) |
| RTX 4070 Ti 12GB | NVIDIA | £827 | 21 | 12 | 66.3 | 58.6 | 48.6 | 54.8 | 93.1 | 62.6 | 47.4 | 78.0 | Measured (2026) |
| RTX 5090 32GB | NVIDIA | £6,013 | 41 | 32 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 10.1 | 18.9 | Measured (2026) |
| RX Vega 56 8GB | AMD | £126 | 16 | 8 | 23.7 | 16.3 | 11.7 | — | 41.8 | 20.8 | 100.0 | — | Measured (2022–24, bridged) |
| RX Vega 64 8GB | AMD | £208 | 22 | 8 | 25.0 | 18.1 | 11.3 | — | 46.9 | 22.1 | 64.5 | — | Measured (2022–24, bridged) |
| RX 5700 XT 8GB | AMD | £265 | 35 | 8 | 30.1 | 23.1 | 15.7 | — | 62.0 | 28.7 | 65.7 | — | Measured (2022–24, bridged) |
| RX 6600 XT 8GB | AMD | £298 | 15 | 8 | 30.8 | 24.3 | 15.6 | 9.0 | 66.3 | 23.4 | 60.3 | 56.5 | Measured (2026) |
| RX 6700 XT 12GB | AMD | £400 | 27 | 12 | 38.9 | 32.5 | 25.3 | 17.9 | 78.6 | 33.9 | 60.3 | 68.7 | Measured (2026) |
| RX 6750 XT 12GB | AMD | £411 | 17 | 12 | 40.8 | 34.4 | 26.7 | 18.9 | 80.3 | 35.6 | 61.5 | 70.7 | Measured (2026) |
| RX 6800 XT 16GB | AMD | £568 | 14 | 16 | 54.9 | 47.6 | 38.1 | 29.4 | 86.1 | 47.9 | 57.7 | 75.0 | Measured (2026) |
| RX 6900 XT 16GB | AMD | £603 | 18 | 16 | 57.4 | 50.2 | 40.5 | 31.8 | 87.1 | 50.3 | 56.8 | 75.5 | Measured (2026) |
| RX 7800 XT 16GB | AMD | £684 | 12 | 16 | 58.1 | 50.7 | 40.7 | 33.3 | 89.0 | 51.3 | 50.6 | 68.4 | Measured (2026) |
| RX 7900 XTX 24GB | AMD | £1,271 | 13 | 24 | 79.3 | 73.1 | 63.7 | 50.1 | 94.5 | 70.6 | 36.7 | 54.2 | Measured (2026) |
| RX 9070 16GB | AMD | £742 | 4 | 16 | 69.1 | 62.1 | 52.1 | 47.2 | 92.7 | 62.8 | 55.1 | 83.1 | Measured (2026) |
| RX 9070 XT 16GB | AMD | £902 | 14 | 16 | 76.9 | 69.7 | 59.4 | 55.1 | 95.2 | 69.9 | 49.9 | 78.3 | Measured (2026) |

## 3. Raster gaming value

### 1080p Ultra

![1080p raster vs price](charts/raster_1080p_vs_price.png)

| GPU | Vendor | Delivered £ | n | Index | Points per £100 | £ per index point | Evidence | Practical |
|---|---|---:|---:|---:|---:|---:|---|---|
| RX Vega 56 8GB | AMD | £126 | 16 | 23.7 | 18.78 | £5.33 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| GTX 1080 8GB | NVIDIA | £172 | 40 | 24.2 | 14.05 | £7.12 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| Titan Xp 12GB | NVIDIA | £220 | 8 | 29.3 | 13.36 | £7.49 | Proxy estimate | Desktop-ready (active cooling, display outputs) |
| RX 5700 8GB | AMD | £221 | 8 | 27.2 | 12.27 | £8.15 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 8GB | NVIDIA | £278 | 25 | 33.7 | 12.09 | £8.27 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX Vega 64 8GB | AMD | £208 | 22 | 25.0 | 12.04 | £8.30 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 7600 XT 16GB | AMD | £421 | 6 | 50.1 | 11.91 | £8.40 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 35.2 | 11.85 | £8.44 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| GTX 1070 Ti 8GB | NVIDIA | £202 | 28 | 23.8 | 11.75 | £8.51 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 5700 XT 8GB | AMD | £265 | 35 | 30.1 | 11.36 | £8.80 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 7600 8GB | AMD | £309 | 5 | 34.3 | 11.10 | £9.01 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| GTX 1660 Ti 6GB | NVIDIA | £214 | 36 | 23.0 | 10.74 | £9.31 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |

### 1440p Ultra

![1440p raster vs price](charts/raster_1440p_vs_price.png)

| GPU | Vendor | Delivered £ | n | Index | Points per £100 | £ per index point | Evidence | Practical |
|---|---|---:|---:|---:|---:|---:|---|---|
| RX Vega 56 8GB | AMD | £126 | 16 | 16.3 | 12.89 | £7.76 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| Titan Xp 12GB | NVIDIA | £220 | 8 | 23.1 | 10.52 | £9.51 | Proxy estimate | Desktop-ready (active cooling, display outputs) |
| GTX 1080 8GB | NVIDIA | £172 | 40 | 17.3 | 10.02 | £9.98 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 8GB | NVIDIA | £278 | 25 | 27.9 | 10.01 | £9.99 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 29.3 | 9.87 | £10.14 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 3080 10/12GB | NVIDIA | £526 | 65 | 49.0 | 9.32 | £10.73 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 5700 8GB | AMD | £221 | 8 | 20.2 | 9.14 | £10.94 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 7600 8GB | AMD | £309 | 5 | 27.2 | 8.80 | £11.36 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX Vega 64 8GB | AMD | £208 | 22 | 18.1 | 8.72 | £11.46 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 5700 XT 8GB | AMD | £265 | 35 | 23.1 | 8.72 | £11.47 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 3060 Ti 8GB | NVIDIA | £352 | 67 | 30.5 | 8.67 | £11.54 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 3070 8GB | NVIDIA | £402 | 59 | 34.8 | 8.65 | £11.56 | Measured (2026) | Desktop-ready (active cooling, display outputs) |

### 4K Ultra

![4K raster vs price](charts/raster_4k_vs_price.png)

| GPU | Vendor | Delivered £ | n | Index | Points per £100 | £ per index point | Evidence | Practical |
|---|---|---:|---:|---:|---:|---:|---|---|
| RX Vega 56 8GB | AMD | £126 | 16 | 11.7 | 9.24 | £10.83 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| Titan Xp 12GB | NVIDIA | £220 | 8 | 16.8 | 7.65 | £13.07 | Proxy estimate | Desktop-ready (active cooling, display outputs) |
| RTX 3080 10/12GB | NVIDIA | £526 | 65 | 39.6 | 7.53 | £13.27 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 21.4 | 7.18 | £13.93 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 8GB | NVIDIA | £278 | 25 | 19.9 | 7.14 | £14.01 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| GTX 1080 8GB | NVIDIA | £172 | 40 | 12.2 | 7.11 | £14.07 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RX 9070 16GB | AMD | £742 | 4 | 52.1 | 7.02 | £14.25 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 7700 XT 12GB | AMD | £505 | 5 | 34.3 | 6.79 | £14.72 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 6900 XT 16GB | AMD | £603 | 18 | 40.5 | 6.72 | £14.88 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 6800 XT 16GB | AMD | £568 | 14 | 38.1 | 6.70 | £14.92 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 6950 XT 16GB | AMD | £655 | 4 | 43.6 | 6.66 | £15.02 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 9070 XT 16GB | AMD | £902 | 14 | 59.4 | 6.59 | £15.18 | Measured (2026) | Desktop-ready (active cooling, display outputs) |

**Raster takeaways.** The cheapest value cards in this snapshot are older consumer cards: RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172). Among newer architectures, RTX 3080 10/12GB (£526) / RX 7600 8GB (£309) / RTX 3060 Ti 8GB (£352) lead 1440p raster value. The RX 6800 XT/6900 XT/6950 XT and RX 9070/9070 XT remain strong per-pound raster options, while RTX 4060 Ti 16GB is a solid Nvidia raster pick. Flagships (RTX 4090/5090, RTX 5080) sit far right with much lower value scores.

## 4. Ray tracing value (1440p Ultra)

![1440p ray tracing vs price](charts/rt_1440p_vs_price.png)

| GPU | Vendor | Delivered £ | n | Index | Points per £100 | £ per index point | Evidence | Practical |
|---|---|---:|---:|---:|---:|---:|---|---|
| RTX 2080 8GB | NVIDIA | £278 | 25 | 21.4 | 7.70 | £12.99 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 22.8 | 7.67 | £13.03 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 4070 Ti 12GB | NVIDIA | £827 | 21 | 54.8 | 6.63 | £15.09 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 3080 10/12GB | NVIDIA | £526 | 65 | 34.4 | 6.54 | £15.28 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 2080 Ti 11GB | NVIDIA | £427 | 42 | 27.9 | 6.53 | £15.31 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |
| RTX 3070 8GB | NVIDIA | £402 | 59 | 26.0 | 6.46 | £15.48 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 9070 16GB | AMD | £742 | 4 | 47.2 | 6.36 | £15.73 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 3060 Ti 8GB | NVIDIA | £352 | 67 | 22.2 | 6.31 | £15.85 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 3080 Ti 12GB | NVIDIA | £729 | 40 | 45.8 | 6.28 | £15.91 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 5070 12GB | NVIDIA | £823 | 14 | 51.1 | 6.21 | £16.12 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RX 9070 XT 16GB | AMD | £902 | 14 | 55.1 | 6.11 | £16.37 | Measured (2026) | Desktop-ready (active cooling, display outputs) |
| RTX 2060 6/12GB | NVIDIA | £233 | 45 | 13.9 | 5.94 | £16.83 | Measured (2022–24, bridged) | Desktop-ready (active cooling, display outputs) |

**Ray-tracing takeaways.** The RT value leaders are RTX 2080 8GB (£278) / RTX 2080 SUPER 8GB (£297) / RTX 4070 Ti 12GB (£827) / RTX 3080 10/12GB (£526). **RTX 2080 8GB** at £278 tops the RT value ranking; **RX 9070 16GB** at £742 is the best AMD RT value (6.36 RT pts/£100). Older RDNA 2 cards (RX 6800/6800 XT/6900 XT/6950 XT) remain usable for RT but fall behind RDNA 4 and newer Nvidia cards per pound; Turing RTX 20-series cards are cheap but much slower in RT than modern cards. RT performance depends heavily on the game, upscaling/denoiser and frame-generation settings.

## 5. Combined gaming score vs delivered price

![Combined gaming score vs price](charts/combined_score_vs_price.png)

**How the combined score works:** this is a **performance score, not divided by price**. Each GPU gets relative performance indices from the previous sections — **1080p Ultra raster, 1440p Ultra raster, 4K Ultra raster, 1440p Ultra ray tracing and competitive 1080p** (RTX 5090 = 100). The combined gaming score is the geometric mean of those available indices; cards without hardware ray tracing use the four raster/competitive scenarios. The RTX 5090 is therefore 100 by construction. The plot shows this combined score against delivered cost in the same style as the previous performance plots (log cost axis, VRAM-scaled bubbles, vendor colors, measured circles, proxy diamonds and hollow low-sample markers). Dotted lines are constant combined score per £100 for reference.

**Reading the plot:** cards near the upper-left give the most combined performance per pound; cards further right cost more for their performance; no-RT cards are scored on raster/competitive performance only. Section 6 reports the balanced **value** rankings (per-£ indices), which also include the competitive 1080p proxy.

## 6. Balanced value rankings

**Balanced (raster + competitive)** combines the normalised per-£ value indices for 1080p, 1440p, 4K and competitive 1080p (geometric mean; best card = 100). **Balanced RT** combines 1440p raster and 1440p RT value among RT-capable cards.

![Balanced rankings](charts/balanced_ranking.png)

| Rank / GPU | Vendor | Delivered £ | n | 1080p | 1440p | 4K | RT 1440p | Competitive | Balanced | Balanced RT | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. RX Vega 56 8GB | AMD | £126 | 16 | 23.7 | 16.3 | 11.7 | — | 41.8 | 100.0 | — | Measured (2022–24, bridged) |
| 2. Titan Xp 12GB | NVIDIA | £220 | 8 | 29.3 | 23.1 | 16.8 | — | 57.9 | 78.6 | — | Proxy estimate |
| 3. GTX 1080 8GB | NVIDIA | £172 | 40 | 24.2 | 17.3 | 12.2 | — | 44.6 | 76.9 | — | Measured (2022–24, bridged) |
| 4. RTX 2080 8GB | NVIDIA | £278 | 25 | 33.7 | 27.9 | 19.9 | 21.4 | 67.9 | 73.0 | 100.0 | Measured (2022–24, bridged) |
| 5. RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 35.2 | 29.3 | 21.4 | 22.8 | 70.2 | 71.9 | 99.1 | Measured (2022–24, bridged) |
| 6. RX 5700 8GB | AMD | £221 | 8 | 27.2 | 20.2 | 14.2 | — | 55.0 | 70.0 | — | Measured (2022–24, bridged) |
| 7. RX 5700 XT 8GB | AMD | £265 | 35 | 30.1 | 23.1 | 15.7 | — | 62.0 | 65.7 | — | Measured (2022–24, bridged) |
| 8. RX Vega 64 8GB | AMD | £208 | 22 | 25.0 | 18.1 | 11.3 | — | 46.9 | 64.5 | — | Measured (2022–24, bridged) |
| 9. GTX 1070 Ti 8GB | NVIDIA | £202 | 28 | 23.8 | 16.7 | 11.9 | — | 42.6 | 63.4 | — | Measured (2022–24, bridged) |
| 10. RX 7600 8GB | AMD | £309 | 5 | 34.3 | 27.2 | 16.6 | 9.3 | 70.3 | 63.4 | 58.6 | Measured (2026) |
| 11. RTX 3080 10/12GB | NVIDIA | £526 | 65 | 54.8 | 49.0 | 39.6 | 34.4 | 83.2 | 62.9 | 88.9 | Measured (2026) |
| 12. Radeon VII 16GB | AMD | £279 | 10 | 28.7 | 23.1 | 17.4 | — | 56.6 | 61.8 | — | Measured (2022–24, bridged) |
| 13. RX 6750 XT 12GB | AMD | £411 | 17 | 40.8 | 34.4 | 26.7 | 18.9 | 80.3 | 61.5 | 70.7 | Measured (2026) |
| 14. RTX 3070 8GB | NVIDIA | £402 | 59 | 42.8 | 34.8 | 23.6 | 26.0 | 76.9 | 61.1 | 85.1 | Measured (2026) |
| 15. RX 7700 XT 12GB | AMD | £505 | 5 | 50.5 | 43.4 | 34.3 | 25.1 | 85.3 | 60.4 | 74.4 | Measured (2026) |
| 16. RX 6600 XT 8GB | AMD | £298 | 15 | 30.8 | 24.3 | 15.6 | 9.0 | 66.3 | 60.3 | 56.5 | Measured (2026) |
| 17. RX 6700 XT 12GB | AMD | £400 | 27 | 38.9 | 32.5 | 25.3 | 17.9 | 78.6 | 60.3 | 68.7 | Measured (2026) |
| 18. RTX 3060 Ti 8GB | NVIDIA | £352 | 67 | 36.4 | 30.5 | 17.5 | 22.2 | 72.9 | 59.4 | 84.2 | Measured (2026) |
| 19. RTX 2060 6/12GB | NVIDIA | £233 | 45 | 24.8 | 17.5 | 12.4 | 13.9 | 50.0 | 59.2 | 76.1 | Measured (2022–24, bridged) |
| 20. RX 9060 XT 8GB | AMD | £456 | 5 | 45.7 | 37.3 | 26.8 | 20.1 | 79.7 | 58.1 | 68.4 | Measured (2026) |

### Ray-tracing-capable balanced value

| GPU | Vendor | Delivered £ | 1440p index | RT 1440p index | 1440p pts/£100 | RT pts/£100 | Balanced RT | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---|
| RTX 2080 8GB | NVIDIA | £278 | 27.9 | 21.4 | 10.01 | 7.70 | 100.0 | Measured (2022–24, bridged) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 29.3 | 22.8 | 9.87 | 7.67 | 99.1 | Measured (2022–24, bridged) |
| RTX 3080 10/12GB | NVIDIA | £526 | 49.0 | 34.4 | 9.32 | 6.54 | 88.9 | Measured (2026) |
| RTX 3070 8GB | NVIDIA | £402 | 34.8 | 26.0 | 8.65 | 6.46 | 85.1 | Measured (2026) |
| RTX 3060 Ti 8GB | NVIDIA | £352 | 30.5 | 22.2 | 8.67 | 6.31 | 84.2 | Measured (2026) |
| RX 9070 16GB | AMD | £742 | 62.1 | 47.2 | 8.37 | 6.36 | 83.1 | Measured (2026) |
| RTX 2080 Ti 11GB | NVIDIA | £427 | 34.4 | 27.9 | 8.07 | 6.53 | 82.7 | Measured (2022–24, bridged) |
| RTX 4060 8GB | NVIDIA | £356 | 28.4 | 21.1 | 7.98 | 5.93 | 78.3 | Measured (2026) |
| RX 9070 XT 16GB | AMD | £902 | 69.7 | 55.1 | 7.73 | 6.11 | 78.3 | Measured (2026) |
| RTX 4070 Ti 12GB | NVIDIA | £827 | 58.6 | 54.8 | 7.08 | 6.63 | 78.0 | Measured (2026) |
| RTX 3080 Ti 12GB | NVIDIA | £729 | 53.3 | 45.8 | 7.31 | 6.28 | 77.2 | Measured (2026) |
| RTX 2070 SUPER 8GB | NVIDIA | £331 | 25.6 | 19.3 | 7.74 | 5.84 | 76.5 | Measured (2022–24, bridged) |

## 7. Practical picks by scenario

| Need / scenario | Pick(s) with delivered median | Why / caveat |
|---|---|---|
| Best budget value under £250 (1440p raster) | RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172) | Cheap older consumer cards now beat the entry-level options on £/frame; check power, age and no-RT caveats for Pascal/GTX 16/RDNA 1 cards. |
| Best value under £400 (1440p raster) | RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172) | Mid-range used cards: strong 1080p/1440p raster value without flagship pricing. Balance against RT capability if you play RT titles. |
| Best overall 1440p raster value | RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172) | Highest index points per £100 at 1440p Ultra. Check board condition, cooler and PSU; older high-TDP cards can be cheap per frame but hot/power-hungry. |
| Best 4K raster value | RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / RTX 3080 10/12GB (£526) | High-resolution value leaders. For 4K with ray tracing, prioritise the RT ranking below instead. |
| Best ray-tracing value (1440p RT) | RTX 2080 8GB (£278) / RTX 2080 SUPER 8GB (£297) / RTX 4070 Ti 12GB (£827) | RT-capable cards only. RDNA 4 and newer GeForce cards have much stronger RT than older RDNA 2/Turing cards; Pascal/GTX 16/RDNA 1/Vega have no hardware RT. |
| Best Nvidia value (CUDA / RT / DLSS) | Titan Xp 12GB (£220) / GTX 1080 8GB (£172) (raster) · RTX 2080 8GB (£278) / RTX 2080 SUPER 8GB (£297) (RT) | Nvidia options if you need CUDA, DLSS or stronger RT; usually less £/raster than AMD at the same price in this snapshot. |
| Best competitive/high-FPS 1080p value | RX Vega 56 8GB (£126) / Titan Xp 12GB (£220) / GTX 1080 8GB (£172) / RX 5700 8GB (£221) | At 1080p Medium the GPU differences compress because the CPU becomes the limit. Spend the savings on a fast CPU and high-refresh monitor; this is a modeled CPU-limited proxy. |
| Avoid for pure gaming value | RTX 5090 32GB (£6,013) / RTX 4090 24GB (£3,261) / RTX 3090 Ti 24GB (£1,609) / RTX 5080 16GB (£1,905) / Titan RTX 24GB (£1,005) | Lowest balanced value scores in this snapshot (flagship pricing or old/expensive cards). Pay only if you need the absolute fastest card or a specific feature. |

**Budget notes.** The cheapest ranked consumer cards in this snapshot are RX Vega 56 8GB (£126) / GTX 1080 8GB (£172) / GTX 1070 Ti 8GB (£202) / RX Vega 64 8GB (£208) / GTX 1660 Ti 6GB (£214). At the other end, the most expensive ranked cards are RTX 5090 32GB (£6,013) / RTX 4090 24GB (£3,261) / RTX 5080 16GB (£1,905) / RTX 3090 Ti 24GB (£1,609); these carry a steep flagship premium and low value scores. For 1080p/1440p raster, the £150–£400 used market now offers strong value; for RT, spend at the modern RDNA 4 / RTX 40/50 tier rather than old Pascal/RDNA 1 cards.

## 8. Low-sample cards, legacy bridging and imputation

| GPU | Delivered £ | n | Benchmark / proxy | 1080p | 1440p | 4K | RT 1440p | Competitive | Status | Evidence | Why / caveat |
|---|---:|---:|---|---:|---:|---:|---:|---:|---|---|---|
| Titan Xp 12GB | £220 | 8 | GeForce GTX 1080 Ti | 29.3 | 23.1 | 16.8 | — | 57.9 | ranked | Proxy estimate | Titan Xp is GP102 (3840 cores, 12GB GDDR5X), about 6% faster than GTX 1080 Ti in Tom's legacy score; proxy estimate from the bridged GTX 1080 Ti row. No hardware ray tracing. |
| RX 7900 GRE 16GB | £790 | 1 | Radeon RX 7900 GRE | 66.8 | 58.1 | 45.9 | 35.2 | 91.5 | low_sample | Measured (2022–24, bridged) | Low-sample 16GB RDNA 3 model; n=1 in this snapshot. Legacy RT/raster rows bridged to 2026 scale. |
| RX 9070 GRE 12GB | £750 | 1 | Radeon RX 9070 GRE | 59.2 | 51.8 | 41.8 | 37.0 | 88.3 | low_sample | Measured (2026) | Low-sample 12GB RDNA 4 model; n=1 in this snapshot. |
| Titan X Pascal 12GB | £415 | 2 | GeForce GTX 1080 Ti | 26.9 | 21.2 | 15.4 | — | 53.1 | low_sample | Proxy estimate | Titan X Pascal is GP102 (3584 cores, 12GB GDDR5X), close to GTX 1080 Ti with slightly lower clocks; low-sample (n=2) proxy estimate. No hardware ray tracing. |
| RTX 4090 48GB (modded) | £4,795 | 1 | GeForce RTX 4090 | 90.1 | 85.7 | 80.4 | 87.0 | 97.3 | low_sample | Proxy estimate | Low sample (n=1); third-party 48GB modification of RTX 4090; active blower, display outputs. Gaming estimate uses RTX 4090; no warranty and BIOS/resale risk. |

**Legacy-row bridging.** Many consumer cards in this snapshot (GTX 1070 Ti/1080/1080 Ti, GTX 1660 Super/Ti, RTX 20-series, Vega 56/64, RX 5600/5700/5700 XT, RX 6800, RX 7900 GRE, Titan RTX, Radeon VII) appear in Tom's 2022–2024 tables but not the 2026 tables. Their percentages were mapped to the 2026 scale using quadratic fits on cards present in both suites. Some legacy rows omit 4K raster or RT 1440p; those cells were imputed from the lower-resolution legacy row before bridging. Fit errors are small but not zero; treat those rows as approximate. The fit summary is in `data/processed/benchmark_fit_summary.json`.

| Bridge / model | Resolution | Overlap n | MAE (index pts) | Max abs error |
|---|---|---:|---:|---:|
| Legacy raster → 2026 | 1080p | 31 | 2.19 | 12.01 |
| Legacy raster → 2026 | 1440p | 31 | 1.46 | 4.53 |
| Legacy raster → 2026 | 4K | 26 | 1.26 | 6.17 |
| Legacy RT → 2026 | 1080p | 31 | 2.41 | 7.29 |
| Legacy RT → 2026 | 1440p | 27 | 2.57 | 6.68 |
| Legacy RT → 2026 | 4K | 20 | 3.44 | 10.46 |
| Missing legacy cell imputation | Legacy 4K raster from 1440p | 42 | 1.82 | 4.87 |
| Missing legacy cell imputation | Legacy RT 1440p from 1080p | 44 | 0.80 | 4.20 |
| Competitive 1080p model | Medium vs Ultra | 82 | 1.67 | 5.83 |

**Competitive model.** Tom's 2026 hierarchy does not publish a 1080p Medium row, so the competitive index uses the 2022–2024 1080p Medium hierarchy as a CPU-limited proxy. Legacy cards use their actual 1080p Medium percentages normalised to the predicted RTX 5090 Medium point; 2026-only cards are mapped from 1080p Ultra to legacy-equivalent Ultra and then through the fitted Medium-vs-Ultra relationship. This is an **estimate of relative competitive behaviour**, not a per-game FPS benchmark.

## 9. Consumer scope and exclusions

- **Removed server/workstation cards:** Tesla V100 (16/32GB, SXM2/PCIe), V100S, P40, P100, T4; Quadro RTX 6000/8000; RTX A4000/A4500/A5000/A6000; RTX 2000 Ada / RTX 6000 Ada; Radeon Pro VII; AMD Instinct MI50 16/32GB, MI100, MI210; NVIDIA A30, A40, A100 40/80GB, L4, L40S; CMP 100HX-210. These are not consumer gaming cards and are excluded from the price table, rankings and charts.
- **Included consumer cards:** all NVIDIA GeForce / AMD Radeon desktop consumer cards in this eBay UK snapshot that are faster than a GTX 1070 per Tom's hierarchy — from GTX 1070 Ti, GTX 1660 Super/Ti, GTX 1080/1080 Ti and Vega 56/64, through RTX 20/30/40/50-series and RX 5000/6000/7000/9000-series, up to RTX 5090 and RX 7900 XTX/9070 XT. GTX 1660 Super/Ti and RTX 3050 are included as marginal cases just above the GTX 1070 baseline.
- **Excluded slower cards:** GTX 1070 and below (e.g., GTX 1060/1650/1660 non-Super, RX 580/590, GTX 980 Ti) are outside the "faster than GTX 1070" brief and are not included.
- **Completeness check:** all consumer NVIDIA GeForce / AMD Radeon rows in Tom's 2026 and 2022–2024 hierarchy faster than GTX 1070 are represented, including Titan Xp, Titan X Pascal, GTX 1080 Ti, RTX 2080 Ti, RTX 20/30/40/50-series and AMD RX Vega/5000/6000/7000/9000 cards. **RX 6700 10GB (non-XT)** returned no qualifying used London listings in this snapshot, so it could not be priced; RX 6700 XT is included. GTX 1660 Super/Ti and RTX 3050 are included as marginal cases just above GTX 1070.
- **Low sample:** cards with n < 3 qualifying offers are shown as hollow markers and excluded from rankings. The low-sample cards here are RX 7900 GRE 16GB (n=1), RX 9070 GRE 12GB (n=1), Titan X Pascal 12GB (n=2) and the modded RTX 4090 48GB (n=1, proxy estimate from RTX 4090).

## 10. Full ranked table (66 consumer cards with ≥3 qualifying offers)

Sorted by balanced value. Index base: RTX 5090 = 100. “Comp.” = competitive 1080p proxy. `pts/£100` = index points per £100 delivered.

| GPU | Vendor | Delivered £ | n | VRAM GB | 1080p | 1440p | 4K | RT 1440p | Comp. | 1440p pts/£100 | RT pts/£100 | Comp. pts/£100 | Balanced | Balanced RT | Evidence |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RX Vega 56 8GB | AMD | £126 | 16 | 8 | 23.7 | 16.3 | 11.7 | — | 41.8 | 12.89 | — | 33.15 | 100.0 | — | Measured (2022–24, bridged) |
| Titan Xp 12GB | NVIDIA | £220 | 8 | 12 | 29.3 | 23.1 | 16.8 | — | 57.9 | 10.52 | — | 26.37 | 78.6 | — | Proxy estimate |
| GTX 1080 8GB | NVIDIA | £172 | 40 | 8 | 24.2 | 17.3 | 12.2 | — | 44.6 | 10.02 | — | 25.92 | 76.9 | — | Measured (2022–24, bridged) |
| RTX 2080 8GB | NVIDIA | £278 | 25 | 8 | 33.7 | 27.9 | 19.9 | 21.4 | 67.9 | 10.01 | 7.70 | 24.38 | 73.0 | 100.0 | Measured (2022–24, bridged) |
| RTX 2080 SUPER 8GB | NVIDIA | £297 | 18 | 8 | 35.2 | 29.3 | 21.4 | 22.8 | 70.2 | 9.87 | 7.67 | 23.61 | 71.9 | 99.1 | Measured (2022–24, bridged) |
| RX 5700 8GB | AMD | £221 | 8 | 8 | 27.2 | 20.2 | 14.2 | — | 55.0 | 9.14 | — | 24.85 | 70.0 | — | Measured (2022–24, bridged) |
| RX 5700 XT 8GB | AMD | £265 | 35 | 8 | 30.1 | 23.1 | 15.7 | — | 62.0 | 8.72 | — | 23.44 | 65.7 | — | Measured (2022–24, bridged) |
| RX Vega 64 8GB | AMD | £208 | 22 | 8 | 25.0 | 18.1 | 11.3 | — | 46.9 | 8.72 | — | 22.54 | 64.5 | — | Measured (2022–24, bridged) |
| GTX 1070 Ti 8GB | NVIDIA | £202 | 28 | 8 | 23.8 | 16.7 | 11.9 | — | 42.6 | 8.23 | — | 21.04 | 63.4 | — | Measured (2022–24, bridged) |
| RX 7600 8GB | AMD | £309 | 5 | 8 | 34.3 | 27.2 | 16.6 | 9.3 | 70.3 | 8.80 | 3.01 | 22.75 | 63.4 | 58.6 | Measured (2026) |
| RTX 3080 10/12GB | NVIDIA | £526 | 65 | 10 | 54.8 | 49.0 | 39.6 | 34.4 | 83.2 | 9.32 | 6.54 | 15.84 | 62.9 | 88.9 | Measured (2026) |
| Radeon VII 16GB | AMD | £279 | 10 | 16 | 28.7 | 23.1 | 17.4 | — | 56.6 | 8.28 | — | 20.30 | 61.8 | — | Measured (2022–24, bridged) |
| RX 6750 XT 12GB | AMD | £411 | 17 | 12 | 40.8 | 34.4 | 26.7 | 18.9 | 80.3 | 8.38 | 4.60 | 19.56 | 61.5 | 70.7 | Measured (2026) |
| RTX 3070 8GB | NVIDIA | £402 | 59 | 8 | 42.8 | 34.8 | 23.6 | 26.0 | 76.9 | 8.65 | 6.46 | 19.12 | 61.1 | 85.1 | Measured (2026) |
| RX 7700 XT 12GB | AMD | £505 | 5 | 12 | 50.5 | 43.4 | 34.3 | 25.1 | 85.3 | 8.59 | 4.97 | 16.89 | 60.4 | 74.4 | Measured (2026) |
| RX 6600 XT 8GB | AMD | £298 | 15 | 8 | 30.8 | 24.3 | 15.6 | 9.0 | 66.3 | 8.16 | 3.02 | 22.26 | 60.3 | 56.5 | Measured (2026) |
| RX 6700 XT 12GB | AMD | £400 | 27 | 12 | 38.9 | 32.5 | 25.3 | 17.9 | 78.6 | 8.12 | 4.47 | 19.64 | 60.3 | 68.7 | Measured (2026) |
| RTX 3060 Ti 8GB | NVIDIA | £352 | 67 | 8 | 36.4 | 30.5 | 17.5 | 22.2 | 72.9 | 8.67 | 6.31 | 20.72 | 59.4 | 84.2 | Measured (2026) |
| RTX 2060 6/12GB | NVIDIA | £233 | 45 | 6 | 24.8 | 17.5 | 12.4 | 13.9 | 50.0 | 7.53 | 5.94 | 21.44 | 59.2 | 76.1 | Measured (2022–24, bridged) |
| RX 9060 XT 8GB | AMD | £456 | 5 | 8 | 45.7 | 37.3 | 26.8 | 20.1 | 79.7 | 8.18 | 4.41 | 17.47 | 58.1 | 68.4 | Measured (2026) |
| RX 7600 XT 16GB | AMD | £421 | 6 | 16 | 50.1 | 30.0 | 23.1 | 18.0 | 75.2 | 7.13 | 4.28 | 17.87 | 57.9 | 62.9 | Measured (2026) |
| RTX 2080 Ti 11GB | NVIDIA | £427 | 42 | 11 | 40.3 | 34.4 | 26.5 | 27.9 | 75.1 | 8.07 | 6.53 | 17.59 | 57.9 | 82.7 | Measured (2022–24, bridged) |
| RX 6800 XT 16GB | AMD | £568 | 14 | 16 | 54.9 | 47.6 | 38.1 | 29.4 | 86.1 | 8.38 | 5.17 | 15.14 | 57.7 | 75.0 | Measured (2026) |
| RTX 2070 SUPER 8GB | NVIDIA | £331 | 35 | 8 | 31.6 | 25.6 | 18.1 | 19.3 | 64.4 | 7.74 | 5.84 | 19.46 | 57.1 | 76.5 | Measured (2022–24, bridged) |
| RX 6800 16GB | AMD | £521 | 7 | 16 | 51.2 | 42.1 | 31.9 | 22.2 | 83.8 | 8.08 | 4.26 | 16.09 | 57.0 | 66.8 | Measured (2022–24, bridged) |
| RTX 2070 8GB | NVIDIA | £297 | 24 | 8 | 28.8 | 22.6 | 15.8 | 16.9 | 59.1 | 7.60 | 5.69 | 19.91 | 57.0 | 74.9 | Measured (2022–24, bridged) |
| RX 6900 XT 16GB | AMD | £603 | 18 | 16 | 57.4 | 50.2 | 40.5 | 31.8 | 87.1 | 8.33 | 5.28 | 14.46 | 56.8 | 75.5 | Measured (2026) |
| GTX 1660 Ti 6GB | NVIDIA | £214 | 36 | 6 | 23.0 | 14.9 | 10.9 | — | 42.1 | 6.94 | — | 19.69 | 56.3 | — | Measured (2022–24, bridged) |
| RX 5600 XT 6GB | AMD | £253 | 5 | 6 | 25.3 | 18.3 | 12.9 | — | 49.7 | 7.23 | — | 19.61 | 55.9 | — | Measured (2022–24, bridged) |
| RTX 4060 8GB | NVIDIA | £356 | 25 | 8 | 35.1 | 28.4 | 15.7 | 21.1 | 70.7 | 7.98 | 5.93 | 19.86 | 55.2 | 78.3 | Measured (2026) |
| RX 6950 XT 16GB | AMD | £655 | 4 | 16 | 60.5 | 53.5 | 43.6 | 32.6 | 89.2 | 8.17 | 4.98 | 13.62 | 55.1 | 72.6 | Measured (2026) |
| RX 9070 16GB | AMD | £742 | 4 | 16 | 69.1 | 62.1 | 52.1 | 47.2 | 92.7 | 8.37 | 6.36 | 12.48 | 55.1 | 83.1 | Measured (2026) |
| GTX 1660 SUPER 6GB | NVIDIA | £223 | 58 | 6 | 23.0 | 14.9 | 10.9 | — | 42.5 | 6.68 | — | 19.10 | 54.3 | — | Measured (2022–24, bridged) |
| RTX 3060 12GB | NVIDIA | £347 | 37 | 12 | 30.2 | 25.0 | 20.0 | 20.6 | 61.4 | 7.21 | 5.94 | 17.69 | 54.2 | 74.5 | Measured (2026) |
| RTX 5060 8GB | NVIDIA | £446 | 9 | 8 | 43.4 | 35.8 | 19.6 | 24.4 | 77.7 | 8.02 | 5.47 | 17.42 | 53.3 | 75.4 | Measured (2026) |
| GTX 1080 Ti 11GB | NVIDIA | £311 | 68 | 11 | 27.7 | 21.8 | 15.9 | — | 54.8 | 7.02 | — | 17.60 | 52.5 | — | Measured (2022–24, bridged) |
| RTX 2060 SUPER 8GB | NVIDIA | £311 | 27 | 8 | 27.5 | 21.0 | 14.7 | 15.8 | 55.6 | 6.76 | 5.09 | 17.91 | 51.1 | 66.8 | Measured (2022–24, bridged) |
| RX 6600 8GB | AMD | £275 | 17 | 8 | 25.5 | 14.9 | 13.1 | 7.6 | 57.7 | 5.42 | 2.76 | 20.97 | 51.0 | 44.1 | Measured (2026) |
| RTX 3070 Ti 8GB | NVIDIA | £516 | 24 | 8 | 46.4 | 40.0 | 23.5 | 27.5 | 79.4 | 7.75 | 5.33 | 15.37 | 50.6 | 73.2 | Measured (2026) |
| RX 7800 XT 16GB | AMD | £684 | 12 | 16 | 58.1 | 50.7 | 40.7 | 33.3 | 89.0 | 7.41 | 4.87 | 13.00 | 50.6 | 68.4 | Measured (2026) |
| RX 9070 XT 16GB | AMD | £902 | 14 | 16 | 76.9 | 69.7 | 59.4 | 55.1 | 95.2 | 7.73 | 6.11 | 10.56 | 49.9 | 78.3 | Measured (2026) |
| RTX 4060 Ti 8GB | NVIDIA | £487 | 21 | 8 | 43.2 | 35.2 | 21.5 | 25.5 | 77.5 | 7.23 | 5.24 | 15.93 | 49.7 | 70.1 | Measured (2026) |
| RTX 3080 Ti 12GB | NVIDIA | £729 | 40 | 12 | 58.7 | 53.3 | 46.0 | 45.8 | 85.4 | 7.31 | 6.28 | 11.72 | 49.2 | 77.2 | Measured (2026) |
| RTX 3050 8GB | NVIDIA | £260 | 16 | 8 | 21.9 | 17.8 | 11.4 | 12.5 | 44.2 | 6.86 | 4.82 | 17.01 | 49.1 | 65.4 | Measured (2026) |
| RX 7900 XT 20GB | AMD | £870 | 5 | 20 | 71.3 | 64.6 | 54.0 | 43.1 | 93.2 | 7.43 | 4.96 | 10.71 | 48.3 | 69.1 | Measured (2026) |
| RTX 5060 Ti 8GB | NVIDIA | £570 | 6 | 8 | 49.3 | 41.0 | 25.4 | 26.3 | 82.4 | 7.19 | 4.61 | 14.46 | 48.2 | 65.6 | Measured (2026) |
| RTX 4070 SUPER 12GB | NVIDIA | £770 | 15 | 12 | 62.2 | 54.5 | 44.4 | 43.2 | 92.0 | 7.08 | 5.61 | 11.95 | 48.0 | 71.8 | Measured (2026) |
| RTX 4070 Ti 12GB | NVIDIA | £827 | 21 | 12 | 66.3 | 58.6 | 48.6 | 54.8 | 93.1 | 7.08 | 6.63 | 11.25 | 47.4 | 78.0 | Measured (2026) |
| RTX 5070 12GB | NVIDIA | £823 | 14 | 12 | 65.1 | 57.6 | 49.0 | 51.1 | 91.1 | 6.99 | 6.21 | 11.06 | 47.1 | 75.0 | Measured (2026) |
| RX 9060 XT 16GB | AMD | £626 | 10 | 16 | 48.2 | 40.2 | 31.7 | 30.8 | 81.6 | 6.43 | 4.92 | 13.04 | 45.8 | 64.0 | Measured (2026) |
| RTX 4070 12GB | NVIDIA | £726 | 13 | 12 | 54.7 | 46.5 | 37.2 | 38.3 | 88.2 | 6.41 | 5.28 | 12.15 | 44.9 | 66.2 | Measured (2026) |
| RTX 4060 Ti 16GB | NVIDIA | £599 | 7 | 16 | 43.8 | 36.2 | 28.2 | 32.5 | 80.3 | 6.05 | 5.43 | 13.42 | 44.1 | 65.2 | Measured (2026) |
| RTX 5060 Ti 16GB | NVIDIA | £765 | 9 | 16 | 51.6 | 43.9 | 36.3 | 38.6 | 83.9 | 5.74 | 5.05 | 10.97 | 40.6 | 61.3 | Measured (2026) |
| RX 6650 XT 8GB | AMD | £486 | 5 | 8 | 31.5 | 22.7 | 17.1 | 9.1 | 68.1 | 4.67 | 1.87 | 14.01 | 37.7 | 33.7 | Measured (2026) |
| RTX 5050 8GB | NVIDIA | £506 | 11 | 8 | 34.0 | 27.1 | 15.4 | 18.5 | 67.3 | 5.36 | 3.66 | 13.31 | 37.5 | 50.4 | Measured (2026) |
| RX 7900 XTX 24GB | AMD | £1,271 | 13 | 24 | 79.3 | 73.1 | 63.7 | 50.1 | 94.5 | 5.75 | 3.94 | 7.44 | 36.7 | 54.2 | Measured (2026) |
| RTX 4080 16GB | NVIDIA | £1,269 | 17 | 16 | 77.2 | 70.3 | 60.9 | 67.8 | 95.4 | 5.54 | 5.34 | 7.52 | 35.8 | 62.0 | Measured (2026) |
| RTX 4070 Ti SUPER 16GB | NVIDIA | £1,166 | 10 | 16 | 69.3 | 62.1 | 52.8 | 59.5 | 94.1 | 5.33 | 5.10 | 8.07 | 35.4 | 59.4 | Measured (2026) |
| RTX 4080 SUPER 16GB | NVIDIA | £1,352 | 15 | 16 | 78.0 | 70.9 | 62.6 | 68.9 | 95.8 | 5.25 | 5.10 | 7.09 | 34.0 | 58.9 | Measured (2026) |
| RTX 5070 Ti 16GB | NVIDIA | £1,393 | 16 | 16 | 76.2 | 69.8 | 61.9 | 65.7 | 95.0 | 5.01 | 4.72 | 6.82 | 32.5 | 55.4 | Measured (2026) |
| RTX 3090 24GB | NVIDIA | £1,338 | 63 | 24 | 60.3 | 54.7 | 47.9 | 47.0 | 86.5 | 4.09 | 3.51 | 6.46 | 27.5 | 43.2 | Measured (2026) |
| Titan RTX 24GB | NVIDIA | £1,005 | 10 | 24 | 42.0 | 36.5 | 29.8 | 29.8 | 77.8 | 3.63 | 2.97 | 7.74 | 26.2 | 37.4 | Measured (2022–24, bridged) |
| RTX 5080 16GB | NVIDIA | £1,905 | 22 | 16 | 81.9 | 76.7 | 69.8 | 73.4 | 96.6 | 4.03 | 3.85 | 5.07 | 25.7 | 44.8 | Measured (2026) |
| RTX 3090 Ti 24GB | NVIDIA | £1,609 | 8 | 24 | 64.7 | 59.7 | 53.5 | 51.8 | 88.0 | 3.71 | 3.22 | 5.47 | 24.6 | 39.3 | Measured (2026) |
| RTX 4090 24GB | NVIDIA | £3,261 | 32 | 24 | 90.1 | 85.7 | 80.4 | 87.0 | 97.3 | 2.63 | 2.67 | 2.98 | 16.4 | 30.1 | Measured (2026) |
| RTX 5090 32GB | NVIDIA | £6,013 | 41 | 32 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 1.66 | 1.66 | 1.66 | 10.1 | 18.9 | Measured (2026) |

## 11. Methodology, sources and caveats

**Price snapshot.** Consumer desktop GPU listings on eBay UK used Buy-It-Now, delivery context London (SW1A 1AA), GBP, snapshot 15–17 December 2026. Retained consumer cards (≥16GB models) come from the 15 Dec 2026 parent snapshot; additional consumer cards were scraped on 17 Dec 2026 using the same eBay UK search, inclusion/exclusion rules, pre-owned filter, parts/faulty/box-only exclusion and duplicate-offer collapse. `median_delivered_gbp` = median of item price + visible postage to London; asking prices, not sold prices; import VAT/duty/handling excluded; low-sample cards (n < 3) are not ranked. Public files contain only aggregate price statistics and aggregate benchmark rows — no seller identifiers, listing-level records, item URLs or raw HTML captures.

**Benchmark source.** Tom's Hardware GPU Benchmarks Hierarchy 2026 (page 1, updated 18 November 2026; accessed 17 December 2026) for the 2026 raster and ray-tracing tables; Tom's Hardware 2022–2024 hierarchy (page 2) for older cards and the 1080p Medium competitive proxy. The exact parsed tables are in `data/curated/` with source URLs and access metadata; only aggregate GPU-level rows are stored. Tom's reporting uses a GeForce RTX 5090 = 100% scale for the 2026 tables and RTX 4090 = 100% for the legacy tables.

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
- `data/processed/gpu_gaming_comparison.csv` / `.xlsx` — all 70 consumer SKUs with prices, benchmark indices, value metrics, ranks and notes.
- `data/processed/gpu_gaming_comparison_main.csv` — 66 ranked consumer cards (n ≥ 3).
- `data/processed/gpu_gaming_comparison_low_sample.csv` — 4 low-sample consumer cards.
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
