# Sources and methodology notes

## 1. Used-GPU price snapshot (London, consumer cards)

- **Snapshot window:** 15–17 December 2026.
- **Market:** eBay UK used Buy-It-Now listings, delivery set to London (SW1A 1AA), GBP, pre-owned condition.
- **Scope:** consumer desktop gaming cards only, faster than a GTX 1070 per Tom's Hardware hierarchy. Server/workstation cards are excluded.
- **Retained cards:** consumer cards (≥16GB models) from the parent repository snapshot (`../data/processed/price_summary_by_sku.csv`, 15 Dec 2026).
- **Additional consumer cards:** scraped on 17 Dec 2026 from eBay UK search results through the same Google Translate transport, London delivery postcode, pre-owned + Buy-It-Now filters, price/postage parsing, parts/box-only/multi-GPU/full-system exclusions, duplicate-offer collapse and aggregate median construction used in the parent project.
- **Aggregate snapshot:** 70 consumer SKUs, 1,463 cleaned listings, 1,451 unique offers, 173 excluded listings (parts, box-only/accessories, full systems/laptops, not-used condition, multi-GPU lots) and 12 duplicate offers removed. Only aggregate price statistics and aggregate benchmark rows are published here — no seller identifiers, listing-level records, item URLs or raw page captures.
- **Price definition:** `median_delivered_gbp` = median of item price + visible postage to London across unique qualifying offers; asking prices, not sold prices; import VAT/duty/handling excluded. Cards need n ≥ 3 qualifying offers to be ranked; n < 3 cards are shown as low-sample and excluded from rankings.

## 2. Gaming benchmarks (Tom's Hardware)

Two public pages of Tom's Hardware GPU Benchmarks Hierarchy were used:

1. **Tom's Hardware GPU Benchmarks Hierarchy 2026** — page 1, last updated 18 November 2026, accessed 17 December 2026:
   - URL: https://www.tomshardware.com/uk/reviews/gpu-hierarchy,4388.html
   - Tables used:
     - Raster gaming rankings: `Graphics Card`, `MSRP`, `1080p Ultra`, `1440p Ultra`, `4K Ultra` (48 GPUs; percentages relative to GeForce RTX 5090 = 100%; FPS in parentheses).
     - Ray-tracing rankings: `Graphics Card`, `MSRP`, `1080p Ultra`, `1440p Ultra`, `4K Ultra` (48 GPUs; RTX 5090 = 100%).
   - Stored as `data/curated/toms_hardware_2026_raster.csv` and `toms_hardware_2026_rt.csv`.

2. **Tom's Hardware GPU Benchmarks Hierarchy 2022–2024** — page 2, last updated 18 November 2026, accessed 17 December 2026:
   - URL: https://www.tomshardware.com/uk/reviews/gpu-hierarchy,4388-2.html
   - Tables used:
     - Raster gaming rankings: `Graphics Card`, `1080p Ultra`, `1080p Medium`, `1440p Ultra`, `4K Ultra` (86 GPUs; percentages relative to GeForce RTX 4090 = 100%; includes 1080p Medium and FPS).
     - Ray-tracing rankings: `Graphics Card`, `1080p Medium`, `1080p Ultra`, `1440p Ultra`, `4K Ultra` (52 GPUs; RTX 4090 = 100%).
   - Stored as `data/curated/toms_hardware_2022_2024_raster.csv` and `data/curated/toms_hardware_2022_2024_rt.csv`.

**Extraction.** The aggregate tables were parsed from the article HTML on 17 December 2026. Missing cells on the source page (`Row X - Cell Y` placeholders) were kept blank. Only GPU-level aggregate benchmark rows are stored; see `data/curated/sources.json` for source metadata.

## 3. Index and value construction

- **Index base:** GeForce RTX 5090 = 100 for every scenario (raster 1080p/1440p/4K, RT 1440p, competitive 1080p). Values are relative performance, not FPS in any specific game.
- **Direct 2026 rows:** cards in the 2026 tables use Tom's percentages directly.
- **Legacy rows:** consumer cards that appear only in the 2022–2024 tables (GTX 1070 Ti/1080/1080 Ti, GTX 1660 Super/Ti, RTX 20-series, Vega 56/64, RX 5600/5700/5700 XT, RX 6800, RX 7900 GRE, Titan RTX, Radeon VII) have legacy percentages (RTX 4090 = 100) bridged to the 2026 scale (RTX 5090 = 100) with quadratic fits on GPUs present in both tables:
  - Raster overlap: 31 cards for 1080p/1440p, 26 for 4K.
  - RT overlap: 31 cards for 1080p, 27 for 1440p, 20 for 4K.
- **Missing legacy cell imputation:** several older 6–8GB cards have no 4K raster row in the legacy table, and RTX 2060 has no RT 1440p row. Missing legacy 4K raster is fitted from legacy 1440p (42-card overlap), and missing legacy RT 1440p is fitted from legacy RT 1080p (44-card overlap), then bridged. Affected rows are flagged in the CSV (`raster_4k_imputed`, `rt_1440p_imputed`).
- **Coefficients and errors:** stored in `data/processed/benchmark_fit_summary.json`.
- **Combined gaming score (section 5 plot):** geometric mean of the available scenario performance indices — 1080p, 1440p, 4K, RT 1440p and competitive 1080p (RTX 5090 = 100); cards without hardware RT use the four raster/competitive indices. It is a performance score and is not divided by price.
- **Value metric:** `index points per £100 = relative index / median_delivered_gbp * 100`.
- **Balanced (raster + competitive):** geometric mean of the normalised per-£ value indices for 1080p, 1440p, 4K and competitive 1080p (each scenario scaled so the best ranked card = 100; best balanced = 100).
- **Balanced RT:** geometric mean of the normalised 1440p raster value and 1440p RT value among RT-capable ranked cards (each scaled to the best RT-capable card = 100).

## 4. Competitive 1080p proxy model

Tom's 2026 hierarchy does not include a 1080p Medium row, and competitive/esports play at 1080p low/medium is strongly CPU-limited. To represent that situation without inventing per-game FPS:

1. Tom's 2022–2024 1080p Medium percentages (relative to RTX 4090 = 100) are used as the CPU-limited proxy.
2. A quadratic relationship is fitted between legacy 1080p Medium and legacy 1080p Ultra across the 86-card legacy raster table (where both exist).
3. The inverse of the legacy→2026 1080p Ultra bridge maps a 2026 card's 1080p Ultra index back to legacy-equivalent Ultra; the fitted Medium-vs-Ultra relationship then predicts its legacy-equivalent Medium percentage.
4. The predicted RTX 5090 legacy-equivalent Medium point (from RTX 5090's 1080p Ultra index = 100) normalises all competitive values to RTX 5090 = 100.
5. Cards with a direct legacy 1080p Medium row use the measured legacy Medium percentage; 2026-only cards use the model.

This is an estimate of relative GPU headroom in a CPU-limited competitive scenario. It does not measure 1% lows, specific esports titles, CPU model, driver overhead or frame generation.

## 5. Proxy estimates and low-sample cards

- **Titan Xp 12GB** uses the bridged GTX 1080 Ti row scaled ×1.057: Tom's legacy page score is 61.1% for Titan Xp vs 57.8% for GTX 1080 Ti.
- **Titan X Pascal 12GB** uses the bridged GTX 1080 Ti row scaled ×0.97 (same 3584 cores, slightly lower clocks).
- The low-sample **RTX 4090 48GB (modded)** uses the RTX 4090 24GB benchmark row (n=1).
- All other cards use direct Tom's Hardware benchmark rows (2026 or legacy bridged).
- Low-sample cards (n < 3) in this snapshot: RX 7900 GRE 16GB (n=1), RX 9070 GRE 12GB (n=1), Titan X Pascal 12GB (n=2) and modded RTX 4090 48GB (n=1). They are shown as hollow markers and excluded from rankings.

## 6. Consumer scope and exclusions

**Excluded server/workstation classes:** Tesla V100 16/32GB (SXM2/PCIe), V100S 32GB, P40 24GB, P100 16GB, T4 16GB; Quadro RTX 6000/8000; RTX A4000/A4500/A5000/A6000; RTX 2000 Ada / RTX 6000 Ada; Radeon Pro VII; AMD Instinct MI50 16/32GB, MI100 32GB, MI210 64GB; NVIDIA A30 24GB, A40 48GB, A100 40/80GB PCIe, L4 24GB, L40S 48GB; CMP 100HX-210. These are not consumer gaming cards and are excluded from the price table, rankings and charts.

**Included consumer cards:** NVIDIA GeForce / AMD Radeon desktop consumer cards in this eBay UK snapshot that are faster than a GTX 1070 per Tom's hierarchy — GTX 1070 Ti, GTX 1660 Super/Ti, GTX 1080/1080 Ti, Titan Xp/Titan X Pascal, RTX 2060/2060 SUPER/2070/2070 SUPER/2080/2080 SUPER/2080 Ti, RTX 3050/3060 12GB/3060 Ti/3070/3070 Ti/3080/3080 Ti/3090/3090 Ti, RTX 4060/4060 Ti 8GB/16GB/4070/4070 SUPER/4070 Ti/4070 Ti SUPER/4080/4080 SUPER/4090, RTX 5050/5060/5060 Ti 8GB/16GB/5070/5070 Ti/5080/5090, Titan RTX, Radeon VII, RX Vega 56/64, RX 5600 XT/5700/5700 XT, RX 6600/6600 XT/6650 XT/6700 XT/6750 XT/6800/6800 XT/6900 XT/6950 XT, RX 7600/7600 XT/7700 XT/7800 XT/7900 GRE/7900 XT/7900 XTX, RX 9060 XT 8GB/16GB, RX 9070/9070 GRE/9070 XT.

**Excluded slower consumer cards:** GTX 1070 and below (GTX 1060/1650/1660 non-Super, RX 580/590, GTX 980 Ti, etc.) are outside the “faster than GTX 1070” brief. GTX 1660 Super/Ti and RTX 3050 are included as marginal cases just above the GTX 1070 baseline according to Tom's hierarchy.

**Completeness audit:** all consumer NVIDIA GeForce / AMD Radeon rows in Tom's 2026 and 2022–2024 hierarchy faster than GTX 1070 are represented (including RTX 2080 Ti and Titan Xp/Titan X Pascal via proxy). RX 6700 10GB (non-XT) had no qualifying used London listings in this snapshot, so it could not be priced; RX 6700 XT is included. Duplicate naming rows (e.g. “GeForce RTX 3080 12GB”, “GeForce RTX 4060 Ti”) are pooled with their corresponding 10GB/8GB SKUs where titles do not reliably distinguish VRAM.

## 7. Caveats

- Asking prices, not confirmed sold prices; import VAT/duty excluded; snapshot window 15–17 December 2026.
- Tom's hierarchy is an aggregate review-suite average. Individual game performance, ray tracing, upscaling (DLSS/FSR), frame generation and CPU pairing can change results.
- Several new or low-volume consumer cards have small used-market samples (e.g., RX 5600 XT n=5, RX 7600 n=5, RX 7700 XT n=5, RX 7600 XT n=6, RX 9060 XT 8GB n=5, RTX 5060 Ti 8GB n=7); low-n medians are noisy.
- Legacy bridges, missing-cell imputation and competitive scores are approximations. Older cards may also have driver-support differences in newer games.
- GPU-only analysis: excludes PSU, case fit, noise, power cost, warranty and the CPU cost that matters for competitive high-FPS play.
- Low-sample cards (n<3) are shown as hollow markers and excluded from rankings.
