# Used GPU price/performance for LLM inference — Xianyu China (mainland)

**Snapshot:** 16 December 2026 · **Market:** Xianyu (Goofish) mainland China, active listing asking prices · **Currency:** CNY (≈GBP shown for orientation only)  
**Scope:** NVIDIA and AMD add-in GPUs, 16GB VRAM or more, Pascal or newer, second-hand marketplace listings (including modded/high-VRAM variants)

![Bandwidth vs price](charts/bandwidth_vs_price.png)

## 1. Executive summary

- **Sample.** 43 NVIDIA/AMD cards with at least 3 valid Xianyu listings are ranked; 2 reference-only modded cards (RTX 3090 48GB, RTX 4090 48GB) are shown as hollow diamonds and excluded from the ranking. The tracked cards have **515 listing observations**. The median asking price is **¥13,700** (range ¥1,300–¥119,525; about £1,592). These are **asking prices, not sold prices**.
- **Compute metric — best dense format:** each GPU is scored on the highest **dense** compute among **FP16, BF16, TF32 and FP32** (no 2:4 sparsity). FP16 is the highest format for every card in this snapshot except the **Tesla P40**, where FP32 (11.76 TFLOPS) replaces its very weak FP16 rate (0.183 TFLOPS).
- **Top balanced value: Tesla V100 16GB (SXM2/PCIe mix) at ¥1,575 (£183 equivalent), n=8.** It scores 100.0/100 on the balanced index, with 571.4 GB/s per ¥1,000, 71.1 TFLOPS per ¥1,000 and 10.16 GB per ¥1,000. **Caveat:** the tracker aggregates a mixed pool: SXM2 modules are bare and need an adapter/cooler or SXM2 baseboard, while PCIe cards are plug-and-play passive cards; Volta has no BF16.
- **Tesla T10 16GB at ¥1,599 is the surprise runner-up (score 55.7).** It delivers 252.0 GB/s per ¥1,000 and 50.0 TFLOPS per ¥1,000 from 403 GB/s and 80 TFLOPS dense FP16, at 150W. It is a passive single-slot ex-cloud card with no display outputs, no public NVIDIA datasheet and a patched Windows driver requirement; verify 16GB and add cooling.
- **The modded RTX 2080 Ti 22GB is the best 20GB+ value in the snapshot: ¥3,000, score 42.6, rank #3.** It gives 22GB, 616 GB/s and 107.6 TFLOPS dense FP16 for about **¥136/GB** — roughly 2.8x cheaper per GB than RTX 3090 24GB (¥383/GB). There is no factory warranty; Turing lacks BF16/FP8; check 22GB and memory stability.
- **AMD cards dominate the actively cooled 16-24GB value ranks.** RX 7800 XT 16GB at ¥3,288 (rank #4, score 32.6), RX 7900 XT 20GB at ¥4,388 (rank #5, score 32.5) and RX 9070 XT 16GB at ¥5,864 (rank #6, score 29.9) all combine 624-800 GB/s with 74.6-195 TFLOPS dense FP16 Matrix. They have no CUDA; check ROCm support for your model/backend.
- **Among 24GB CUDA cards, the RTX 3090 is still the mainstream pick at ¥9,200 (rank #19, score 19.7).** RX 7900 XTX 24GB is cheaper at ¥6,499 (rank #9, score 26.2) and better on bandwidth/compute per yuan, but has no CUDA. RTX 4090 24GB costs ¥24,950 (rank #28) — about 2.7x the 3090 for +8% bandwidth and +133% peak dense compute. RTX 5090 D V2 24GB at ¥26,944 offers 1344 GB/s and 296.9 TFLOPS dense instead, at 575W.
- **32GB has a clear value ladder:** V100 32GB at ¥5,700 (rank #7, score 27.6; mixed SXM2/PCIe, 900 GB/s, no BF16) < MI50 32GB at ¥3,690 (rank #15, score 22.1; cheap capacity/bandwidth, only 26.5 TFLOPS vector FP16) < MI100 32GB at ¥10,500 (rank #14, score 22.2; 1.2 TB/s, 184.6 TFLOPS dense Matrix, ROCm only) < RTX 4080 SUPER 32GB mod at ¥13,100 (rank #21, score 14.8; modern CUDA 32GB, mod risk) < RTX PRO 4500 Blackwell 32GB at ¥24,000 (rank #34). RTX 5090 32GB (¥52,300) and RTX PRO 6000 96GB (¥119,525) are halo products, not value picks.
- **48GB is dominated on value by the Radeon PRO W7900 48GB at ¥14,681 (rank #30, score 11.0)** — about **¥306/GB** with 864 GB/s and 123 TFLOPS dense Matrix, but no CUDA/FP8 and ROCm/Vulkan only. For CUDA 48GB, the tracked RTX 4090D 48GB mod at ¥27,500 (rank #32) is cheaper than RTX A6000 48GB (¥33,000, rank #39), L40S (¥38,400) and RTX 6000 Ada (¥61,480); the reference-only RTX 3090 48GB (~¥18,000) and RTX 4090 48GB (~¥25,080) would be cheaper still, but are not tracked Xianyu medians.
- **64GB+ is a niche of its own.** MI210 64GB at ¥18,500 (rank #24, score 14.4) is the value route to 64GB (1.6 TB/s, 181 TFLOPS dense, ROCm, passive, n=3, quote 13 days old). CMP 170HX 64GB mod at ¥28,800 (rank #33) is the cheapest CUDA 64GB, but needs a Linux unlock and uses a PCIe 2.0 x4 link. A100 80GB at ¥106,900 (rank #43) and RTX PRO 6000 96GB at ¥119,525 (rank #42) are for capacity/brand-critical builds, not ¥/performance.
- **Tesla P40 24GB at ¥1,300 is the cheapest capacity and a strong FP32-value card.** It is ¥54/GB and 18.5 GB per ¥1,000. Its FP16 rate is only 0.183 TFLOPS (1:64 rate), but the best-format rule uses its **FP32 11.76 TFLOPS**, giving 9.05 TFLOPS per ¥1,000 and a balanced score of 24.3 (#13). Bandwidth is 346 GB/s and there are no tensor cores, so this is an FP32/quantized-capacity play rather than a modern FP16/BF16 tensor card.
- **Snapshot warning.** These are **asking-price medians** from Xianyu listings, not completed sales; VRAMGlass requires at least 3 valid listings per product, counts one offer per seller and updates every 6 hours, but it does not disclose per-listing condition. Some medians rest on n=3 or 4. Two quotes are older than 10 days (RTX 5070 Ti, MI210). Modded/reference prices carry extra risk and are flagged throughout.

## 2. Modded and high-VRAM variants

The brief specifically called out the **modded RTX 2080 Ti 22GB**, **RTX 3090 48GB** and similar variants. The table below separates cards that are in the VRAMGlass Xianyu median snapshot (ranked when n≥3) from reference-only mods that are not tracked (ranked cells are blank; a hypothetical balanced score is shown for orientation only).

| GPU | VRAM GB | BW GB/s | Peak dense TF (fmt) | Price CNY | ≈GBP | n | ¥ per GB | GB/s per ¥1,000 | TFLOPS per ¥1,000 | GB per ¥1,000 | Balanced (rank) | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| RTX 2080 Ti 22GB (mod) | 22 | 616 | 107.6 (FP16) | ¥3,000 | £349 | 7 | ¥136 | 205.3 | 35.87 | 7.33 | 42.6 (#3) | Best mod value and best 20GB+ card on the balanced score; Turing has no BF16, no factory warranty. |
| RTX 4080 SUPER 32GB (mod) | 32 | 736 | 208.9 (FP16) | ¥13,100 | £1,522 | 7 | ¥409 | 56.2 | 15.95 | 2.44 | 14.8 (#21) | Best modern 32GB mod: 32GB, 736 GB/s, 209 TFLOPS dense, CUDA/FP8; mod risk. |
| RTX 4090D 48GB (mod) | 48 | 1,008 | 294.3 (FP16) | ¥27,500 | £3,196 | 3 | ¥573 | 36.7 | 10.70 | 1.75 | 9.8 (#32) | Fast 48GB CUDA at ¥27.5k, but a capacity/premium tool rather than a value leader; n=3. |
| CMP 170HX 40GB (mod) | 40 | 1,560 | 202.0 (FP16) | ¥19,000 | £2,208 | 5 | ¥475 | 82.1 | 10.63 | 2.11 | 14.7 (#22) | 40GB HBM2e at 1.56 TB/s and 202 TFLOPS; Linux unlock required, PCIe 2.0 x4, ex-mining. |
| CMP 170HX 64GB (mod) | 64 | 1,493 | 202.0 (FP16) | ¥28,800 | £3,347 | 3 | ¥450 | 51.8 | 7.01 | 2.22 | 9.5 (#33) | Cheapest 64GB card in the snapshot, but same unlock/PCIe x4 caveats; n=3. |
| RTX 3090 48GB (mod, ref) | 48 | 936 | 142.0 (FP16) | ¥18,000 | £2,092 | ref | ¥375 | 52.0 | 7.89 | 2.67 | — (hyp. 10.0) | Press/community reference ~¥18k; cheap 48GB/936 GB/s, but not tracked and high mod risk. |
| RTX 4090 48GB (mod, ref) | 48 | 1,008 | 330.3 (FP16) | ¥25,080 | £2,914 | ref | ¥522 | 40.2 | 13.17 | 1.91 | — (hyp. 11.4) | Supplier-aggregator reference ~¥25k; fast 48GB, not tracked; tracked 4090D 48GB is ~¥27.5k. |

**What the mod market looks like.**

- **RTX 2080 Ti 22GB (tracked, n=7):** the clear value leader among mods. At ¥3,000 it costs about ¥136/GB, versus ¥383/GB for a standard RTX 3090 24GB. The trade-off is Turing: no BF16/FP8, no factory warranty, and a third-party memory mod that must be stress-tested. If you only need ~22GB for a 20-27B quantized model, it is the cheapest route in this snapshot.
- **RTX 4080 SUPER 32GB (tracked, n=7):** at ¥13,100 it is the best modern-CUDA 32GB value: 736 GB/s and 208.9 TFLOPS dense FP16 with CUDA/BF16/FP8. It costs +72% more than a standard RTX 4080 16GB (¥7,600) for double the memory and the same compute tier, but the mod is out of warranty.
- **RTX 4090D 48GB (tracked, n=3):** at ¥27,500 it is the cheapest *tracked* 48GB CUDA card, roughly 17% cheaper than RTX A6000 48GB (¥33,000). It is still a ¥27.5k third-party rework with a special BIOS; the balanced score (9.8) is mid-table because you are paying for capacity, not value.
- **RTX 3090 48GB and RTX 4090 48GB (reference only):** Chinese press/community posts put the new 3090 48GB turbo card around ¥18,000 in early December 2026 (reported range roughly ¥17,800–20,500), and a supplier aggregator lists the 4090 48GB second-hand from about ¥25,080. If those prices are real, the 3090 48GB would be the cheapest 48GB card here on price per GB and bandwidth per yuan, and the 4090 48GB would be a fast 48GB CUDA card. They are **not** in the tracked Xianyu median snapshot and have no verified sample depth, so they are not ranked; treat them as leads for negotiation, not benchmarks.
- **CMP 170HX 40GB and 64GB (tracked, n=5 and n=3):** ex-mining GA100 cards unlocked to 40GB/64GB HBM2e. They offer 1.49-1.56 TB/s and 202 TFLOPS dense at ¥19,000-28,800, but require a Linux driver patch (Windows sees 10GB/8GB), have no display outputs, no ECC, a PCIe 2.0 x4 link and ex-mining history. The 64GB card is the cheapest 64GB CUDA option, but it is a project card, not a plug-and-play one.
- **Not included:** RTX 3080 20GB mod price evidence conflicts widely (roughly ¥1,500-4,800 across sources, and no current tracked median), so it is left out rather than averaged into a misleading number. RTX 3070 16GB mods are rare and mostly sold as a modification service. H100 PCIe 80GB and RTX PRO 5500 Blackwell had no current Xianyu quote in the tracker; RTX 4090 48GB is represented only as a reference card.

**Mod buying checklist.** Ask for GPU-Z and `nvidia-smi` screenshots, a full memory test (e.g., `memtest_vulkan`/`cuda_memtest`), a sustained load log with memory junction temperatures, and the original PCB/BIOS details. Prefer a seller who offers a written store warranty; budget for a waterblock or high-static-pressure fan if the card is a blower conversion. A cheap mod that fails is more expensive than a standard card.

## 3. Balanced value ranking (top 20)

| Rank / GPU | Vendor | VRAM GB | BW GB/s | Peak dense TF (fmt) | TDP W | Price CNY | ≈GBP | n | GB/s per ¥1,000 | TFLOPS per ¥1,000 | GB per ¥1,000 | Balanced |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Tesla V100 16GB (SXM2/PCIe mix) | NVIDIA | 16 | 900 | 112.0 (FP16) | 250 | ¥1,575 | £183 | 8 | 571.4 | 71.11 | 10.16 | 100.0 |
| 2. Tesla T10 16GB | NVIDIA | 16 | 403 | 80.0 (FP16) | 150 | ¥1,599 | £186 | 9 | 252.0 | 50.03 | 10.01 | 55.7 |
| 3. RTX 2080 Ti 22GB (mod) | NVIDIA | 22 mod | 616 | 107.6 (FP16) | 250 | ¥3,000 | £349 | 7 | 205.3 | 35.87 | 7.33 | 42.6 |
| 4. RX 7800 XT 16GB | AMD | 16 | 624 | 74.6 (FP16) | 263 | ¥3,288 | £382 | 27 | 189.8 | 22.69 | 4.87 | 32.6 |
| 5. RX 7900 XT 20GB | AMD | 20 | 800 | 103.2 (FP16) | 315 | ¥4,388 | £510 | 31 | 182.3 | 23.52 | 4.56 | 32.5 |
| 6. RX 9070 XT 16GB | AMD | 16 | 640 | 195.0 (FP16) | 304 | ¥5,864 | £681 | 26 | 109.1 | 33.25 | 2.73 | 29.9 |
| 7. Tesla V100 32GB (SXM2/PCIe mix) | NVIDIA | 32 | 900 | 112.0 (FP16) | 250 | ¥5,700 | £662 | 7 | 157.9 | 19.65 | 5.61 | 27.6 |
| 8. RTX 4070 Ti SUPER 16GB | NVIDIA | 16 | 672 | 176.4 (FP16) | 285 | ¥6,460 | £751 | 20 | 104.0 | 27.31 | 2.48 | 26.4 |
| 9. RX 7900 XTX 24GB | AMD | 24 | 960 | 122.8 (FP16) | 355 | ¥6,499 | £755 | 26 | 147.7 | 18.90 | 3.69 | 26.2 |
| 10. RX 6950 XT 16GB | AMD | 16 | 576 | 47.3 (FP16) | 335 | ¥3,186 | £370 | 23 | 180.8 | 14.85 | 5.02 | 25.7 |
| 11. RX 9060 XT 16GB | AMD | 16 | 320 | 103.0 (FP16) | 160 | ¥3,530 | £410 | 21 | 90.7 | 29.18 | 4.53 | 25.5 |
| 12. RTX 4080 16GB | NVIDIA | 16 | 717 | 194.9 (FP16) | 320 | ¥7,600 | £883 | 11 | 94.3 | 25.64 | 2.11 | 24.4 |
| 13. Tesla P40 24GB | NVIDIA | 24 | 346 | 11.8 (FP32) | 250 | ¥1,300 | £151 | 5 | 266.2 | 9.05 | 18.46 | 24.3 |
| 14. MI100 32GB | AMD | 32 | 1,200 | 184.6 (FP16) | 300 | ¥10,500 | £1,220 | 3 | 114.3 | 17.58 | 3.05 | 22.2 |
| 15. MI50 32GB | AMD | 32 | 1,024 | 26.5 (FP16) | 300 | ¥3,690 | £429 | 4 | 277.5 | 7.18 | 8.67 | 22.1 |
| 16. RTX 5060 Ti 16GB | NVIDIA | 16 | 448 | 94.8 (FP16) | 180 | ¥4,900 | £569 | 19 | 91.4 | 19.35 | 3.27 | 20.9 |
| 17. RTX 5070 Ti 16GB | NVIDIA | 16 | 896 | 175.8 (FP16) | 300 | ¥9,860 | £1,146 | 17 | 90.9 | 17.83 | 1.62 | 20.0 |
| 18. RTX 4060 Ti 16GB | NVIDIA | 16 | 288 | 88.1 (FP16) | 165 | ¥3,988 | £463 | 23 | 72.2 | 22.09 | 4.01 | 19.8 |
| 19. RTX 3090 24GB | NVIDIA | 24 | 936 | 142.0 (FP16) | 350 | ¥9,200 | £1,069 | 15 | 101.7 | 15.43 | 2.61 | 19.7 |
| 20. RTX 5080 16GB | NVIDIA | 16 | 960 | 225.1 (FP16) | 360 | ¥13,799 | £1,603 | 11 | 69.6 | 16.31 | 1.16 | 16.7 |

**How the balanced score works:** each ranked card gets a bandwidth-per-¥1,000 index and a peak-dense-compute-per-¥1,000 index, each scaled so the best card = 100. The balanced score is the geometric mean of the two indices. It rewards cards that are good at both decode (bandwidth) and prompt/batched compute (highest of FP16/BF16/TF32/FP32) per yuan. It deliberately says nothing about software support, cooling, adapters, modding risk, warranty, BF16/FP8 or power cost. The P40 is scored on its FP32 11.76 TFLOPS (not its 0.183 TFLOPS FP16 rate), so its balanced score reflects its FP32 capability; its FP16 score would be much lower.

![Value leaders](charts/value_leaders.png)

![Balanced ranking](charts/balanced_ranking.png)

## 4. Practical picks by scenario

| Need | Pick | Price CNY | Why / caveat | Verdict |
|---|---|---:|---|---|
| Best overall balanced value | Tesla V100 16GB (SXM2/PCIe mix) | ¥1,575 | Score 100.0; 900 GB/s, 112 TFLOPS dense, 16GB. Listings mix SXM2 modules and PCIe cards; SXM2 needs an adapter/cooler. No BF16. | Top score, but confirm form factor and cooling before buying. |
| Cheapest 16GB with strong compute | Tesla T10 16GB | ¥1,599 | Score 55.7; 403 GB/s, 80 TFLOPS dense, 150W single-slot. Passive, no display outputs, no public NVIDIA datasheet; Windows needs a patched driver. | China-market oddity; excellent ¥/TFLOPS if you can cool and drive it. |
| Best 16GB plug-and-play AMD | Radeon RX 7800 XT 16GB | ¥3,288 | Score 32.6; 624 GB/s, 74.6 TFLOPS dense FP16 Matrix, 263W active. ROCm/Vulkan, no CUDA. | Best value among actively cooled 16GB consumer cards. |
| Best 16GB CUDA all-rounder | GeForce RTX 4070 Ti SUPER 16GB | ¥6,460 | Score 26.4; 672 GB/s, 176.4 TFLOPS dense, 285W, CUDA/FP8. RTX 4080 16GB costs +18% more for +11% bandwidth and +10% peak dense compute. | Best balanced CUDA 16GB card here; 24GB cards cost more. |
| Best 20GB+ value (modded) | GeForce RTX 2080 Ti 22GB (mod) | ¥3,000 | Score 42.6; 22GB, 616 GB/s, 107.6 TFLOPS dense, 250W. Turing no BF16/FP8, no factory warranty; verify 22GB and memory stability. | Cheapest 20GB+ card by a wide margin; accept mod risk. |
| Best 20GB AMD value | Radeon RX 7900 XT 20GB | ¥4,388 | Score 32.5; 800 GB/s, 103.2 TFLOPS dense Matrix, 20GB, 315W. No CUDA. | 20GB at a 16GB-card price; strong bandwidth per yuan. |
| Best 24GB CUDA mainstream | GeForce RTX 3090 24GB | ¥9,200 | Score 19.7; 936 GB/s, 142 TFLOPS dense, 350W, CUDA/BF16. RX 7900 XTX 24GB is cheaper at ¥6,499 (score 26.2) but has no CUDA. | Default 24GB CUDA pick if you do not need 4090 compute. |
| Best 24GB non-CUDA value | Radeon RX 7900 XTX 24GB | ¥6,499 | Score 26.2; 960 GB/s, 122.8 TFLOPS dense Matrix, 24GB, 355W. ROCm/Vulkan only. | Cheaper than RTX 3090 and higher on bandwidth/compute per yuan. |
| Best 24GB CUDA compute | GeForce RTX 4090 24GB / RTX 5090 D V2 24GB | ¥24,950 / ¥26,944 | 4090: 1008 GB/s, 330.3 TFLOPS dense, 450W. 5090 D V2: 1344 GB/s, 296.9 TFLOPS dense, 575W. Both are ~2.7-2.9x the RTX 3090 price. | Pay for compute/features, not for ¥/performance. |
| Best 32GB value overall | Tesla V100 32GB (SXM2/PCIe mix) | ¥5,700 | Score 27.6; 32GB, 900 GB/s, 112 TFLOPS dense. Same mixed SXM2/PCIe caveat; no BF16. | Cheapest high-bandwidth 32GB card in the snapshot. |
| Best 32GB with Matrix cores (AMD) | Radeon Instinct MI100 32GB | ¥10,500 | Score 22.2; 32GB HBM2, 1.2 TB/s, 184.6 TFLOPS dense FP16 Matrix, 300W passive, ROCm/Linux only. n=3. | Good 32GB compute/bandwidth, but software and stock are niche. |
| Best 32GB capacity/bandwidth bargain (AMD) | Radeon Instinct MI50 32GB | ¥3,690 | Score 22.1; 32GB HBM2, 1 TB/s, but only 26.5 TFLOPS peak dense compute (packed-vector FP16), no matrix cores/BF16. Passive; legacy gfx906 ROCm. | Buy for capacity and bandwidth, not prompt-processing speed. |
| Best modern 32GB CUDA (modded) | GeForce RTX 4080 SUPER 32GB (mod) | ¥13,100 | Score 14.8; 32GB, 736 GB/s, 208.9 TFLOPS dense, 320W, CUDA/BF16/FP8. Mod risk, no factory warranty. | Best 32GB CUDA compute per yuan if the mod is sound. |
| Best 48GB value overall | Radeon PRO W7900 48GB | ¥14,681 | Score 11.0; 48GB ECC, 864 GB/s, 123 TFLOPS dense Matrix, 295W active. No CUDA/FP8; ROCm/Vulkan. n=8. | Cheapest 48GB card here, at about ¥306/GB; no CUDA. |
| Best 48GB CUDA value (modded) | GeForce RTX 4090D 48GB (mod) | ¥27,500 | Score 9.8; 48GB, 1008 GB/s, 294.3 TFLOPS dense, CUDA/FP8, 425W. n=3; no factory warranty; verify card. | 48GB CUDA at a lower price than RTX A6000; high mod risk. |
| Best actively cooled 48GB CUDA (standard) | GeForce RTX A6000 48GB / RTX PRO 5000 Blackwell 48GB | ¥33,000 / ¥42,850 | A6000: 768 GB/s, 154.8 TFLOPS dense, 300W. PRO 5000 48GB: 1344 GB/s, 258 TFLOPS dense, 300W. L40S is ¥38,400 but passive. | A6000 is the cheaper 48GB CUDA card; PRO 5000 is faster. |
| Best 64GB value | Radeon Instinct MI210 64GB | ¥18,500 | Score 14.4; 64GB HBM2e, 1.6 TB/s, 181 TFLOPS dense FP16/BF16, 300W passive, ROCm/Linux only. n=3, quote 13 days old, widest range ¥18,499-36,800. | Cheapest 64GB, but verify price and ROCm support. |
| Cheapest 64GB CUDA (modded) | CMP 170HX 64GB (mod) | ¥28,800 | Score 9.5; 64GB HBM2e, 1.49 TB/s, 202 TFLOPS dense, 250W passive. Linux unlock required; PCIe 2.0 x4; ex-mining; n=3. | Capacity play only; high integration risk. |
| Best 72-96GB CUDA capacity | RTX PRO 5000 Blackwell 72GB / RTX PRO 6000D 84GB / RTX PRO 6000 96GB | ¥68,380 / ¥69,500 / ¥119,525 | 72GB: 1344 GB/s, 258 TFLOPS dense, 300W. 84GB: 1398 GB/s, 385.2 TFLOPS, 600W. 96GB: 1792 GB/s, 500 TFLOPS, 600W. All active, CUDA/BF16/FP8. | Big-capacity CUDA without mod/unlock risk, at halo prices. |
| Cheapest 24GB (FP32 compute / quantized capacity) | Tesla P40 24GB | ¥1,300 | Score 24.3 (#13); 18.5 GB per ¥1,000 and ¥54/GB. Best dense compute is FP32 11.76 TFLOPS (its FP16 rate is 0.183 TFLOPS, 1/64); 346 GB/s, no tensor cores, passive. | Strong capacity/FP32 value; avoid if your workload needs tensor cores, BF16 or fast FP16. |
| Fastest consumer / halo | GeForce RTX 5090 32GB / RTX PRO 6000 Blackwell 96GB | ¥52,300 / ¥119,525 | 5090: 32GB, 1792 GB/s, 419.2 TFLOPS dense, 575W. PRO 6000: 96GB, 1792 GB/s, 500 TFLOPS dense, 600W. | Pay for speed and capacity, not ¥/performance. |

## 5. What the metrics mean for LLM inference

### VRAM capacity
VRAM must hold model weights **plus KV cache plus runtime overhead**. Rough 4-bit GGUF rules of thumb (context length, KV cache precision and architecture matter a lot):

| VRAM | Rough 4-bit GGUF model range (context and KV cache dependent) | Typical cards in this snapshot |
|---|---|---|
| 16GB | ~8-14B at Q4/Q5; a 27B Q4 model (often ~16-18GB of weights alone) does not fit comfortably. | V100 16, T10 16, RX 7800 XT, RX 7900 XT? no (20GB), RX 9070 XT, RX 9060 XT, RX 6950 XT, RTX 4060 Ti/4070 Ti SUPER/4080/5060 Ti/5070 Ti/5080 |
| 20-24GB | 20-27B at Q4 (27B Q4 fits with short context on 24GB); 32B Q4 is tight on 24GB; 22GB fits 27B Q4 with limited context. | P40, RTX 2080 Ti 22GB mod, RX 7900 XT 20, RX 7900 XTX 24, RTX 3090/4090/5090 D V2 24, RTX PRO 4000 24 |
| 32GB | 27-32B Q4 with room for context; some 35B MoE at 3-4 bit; 70B requires lower quant/offload. | V100 32, MI50 32, MI100 32, RTX 4080 SUPER 32GB mod, Radeon PRO W7800 32, Radeon AI PRO R9700 32, RTX PRO 4500 32, RTX 5090/5090 D 32 |
| 40-48GB | 70B Q4 (~40-43GB of weights) only on 48GB with short context; 30-35B Q4 comfortable. 40GB needs lower quant/offload for 70B. | CMP 170HX 40, A100 40, Radeon PRO W7900 48, RTX 4090D 48GB mod, RTX A6000 48, L40S 48, RTX PRO 5000 48, RTX 6000 Ada 48 (plus reference 3090 48GB and 4090 48GB mods) |
| 64-96GB | 70B Q4 with longer context; 100B-class at 4-bit/MoE; 96GB handles larger caches and batches. | MI210 64, CMP 170HX 64GB mod, RTX PRO 5000 72, RTX PRO 6000D 84, RTX PRO 6000 96 |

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

## 6. Full comparison table (43 cards with ≥3 valid Xianyu listings)

Sorted by balanced value score. “Price CNY” = VRAMGlass Xianyu active-listing median; “n” = valid listing count; “Quote age d” = days between the quote date and the 16 Dec 2026 capture. “≈GBP” is converted for orientation only.

| # | GPU | Vendor | Architecture | VRAM GB | BW GB/s | Peak dense TF (fmt) | TDP W | Price CNY | ≈GBP | n | Quote age d | GB/s per ¥1,000 | TFLOPS per ¥1,000 | GB per ¥1,000 | ¥ per GB | Balanced |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Tesla V100 16GB (SXM2/PCIe mix) | NVIDIA | Volta (GV100) | 16 | 900 | 112.0 (FP16) | 250 | ¥1,575 | £183 | 8 | 0 | 571.4 | 71.11 | 10.16 | ¥98 | 100.0 |
| 2 | Tesla T10 16GB | NVIDIA | Turing (TU102) | 16 | 403 | 80.0 (FP16) | 150 | ¥1,599 | £186 | 9 | 0 | 252.0 | 50.03 | 10.01 | ¥100 | 55.7 |
| 3 | RTX 2080 Ti 22GB (mod) | NVIDIA | Turing (TU102) (mod) | 22 | 616 | 107.6 (FP16) | 250 | ¥3,000 | £349 | 7 | 0 | 205.3 | 35.87 | 7.33 | ¥136 | 42.6 |
| 4 | RX 7800 XT 16GB | AMD | RDNA 3 | 16 | 624 | 74.6 (FP16) | 263 | ¥3,288 | £382 | 27 | 0 | 189.8 | 22.69 | 4.87 | ¥206 | 32.6 |
| 5 | RX 7900 XT 20GB | AMD | RDNA 3 | 20 | 800 | 103.2 (FP16) | 315 | ¥4,388 | £510 | 31 | 0 | 182.3 | 23.52 | 4.56 | ¥219 | 32.5 |
| 6 | RX 9070 XT 16GB | AMD | RDNA 4 | 16 | 640 | 195.0 (FP16) | 304 | ¥5,864 | £681 | 26 | 0 | 109.1 | 33.25 | 2.73 | ¥366 | 29.9 |
| 7 | Tesla V100 32GB (SXM2/PCIe mix) | NVIDIA | Volta (GV100) | 32 | 900 | 112.0 (FP16) | 250 | ¥5,700 | £662 | 7 | 0 | 157.9 | 19.65 | 5.61 | ¥178 | 27.6 |
| 8 | RTX 4070 Ti SUPER 16GB | NVIDIA | Ada Lovelace | 16 | 672 | 176.4 (FP16) | 285 | ¥6,460 | £751 | 20 | 0 | 104.0 | 27.31 | 2.48 | ¥404 | 26.4 |
| 9 | RX 7900 XTX 24GB | AMD | RDNA 3 | 24 | 960 | 122.8 (FP16) | 355 | ¥6,499 | £755 | 26 | 0 | 147.7 | 18.90 | 3.69 | ¥271 | 26.2 |
| 10 | RX 6950 XT 16GB | AMD | RDNA 2 | 16 | 576 | 47.3 (FP16) | 335 | ¥3,186 | £370 | 23 | 0 | 180.8 | 14.85 | 5.02 | ¥199 | 25.7 |
| 11 | RX 9060 XT 16GB | AMD | RDNA 4 | 16 | 320 | 103.0 (FP16) | 160 | ¥3,530 | £410 | 21 | 0 | 90.7 | 29.18 | 4.53 | ¥221 | 25.5 |
| 12 | RTX 4080 16GB | NVIDIA | Ada Lovelace | 16 | 717 | 194.9 (FP16) | 320 | ¥7,600 | £883 | 11 | 0 | 94.3 | 25.64 | 2.11 | ¥475 | 24.4 |
| 13 | Tesla P40 24GB | NVIDIA | Pascal | 24 | 346 | 11.8 (FP32) | 250 | ¥1,300 | £151 | 5 | 0 | 266.2 | 9.05 | 18.46 | ¥54 | 24.3 |
| 14 | MI100 32GB | AMD | CDNA 1 | 32 | 1,200 | 184.6 (FP16) | 300 | ¥10,500 | £1,220 | 3 | 0 | 114.3 | 17.58 | 3.05 | ¥328 | 22.2 |
| 15 | MI50 32GB | AMD | Vega 20 (GCN 5.1) | 32 | 1,024 | 26.5 (FP16) | 300 | ¥3,690 | £429 | 4 | 3 | 277.5 | 7.18 | 8.67 | ¥115 | 22.1 |
| 16 | RTX 5060 Ti 16GB | NVIDIA | Blackwell | 16 | 448 | 94.8 (FP16) | 180 | ¥4,900 | £569 | 19 | 0 | 91.4 | 19.35 | 3.27 | ¥306 | 20.9 |
| 17 | RTX 5070 Ti 16GB | NVIDIA | Blackwell | 16 | 896 | 175.8 (FP16) | 300 | ¥9,860 | £1,146 | 17 | 16 | 90.9 | 17.83 | 1.62 | ¥616 | 20.0 |
| 18 | RTX 4060 Ti 16GB | NVIDIA | Ada Lovelace | 16 | 288 | 88.1 (FP16) | 165 | ¥3,988 | £463 | 23 | 0 | 72.2 | 22.09 | 4.01 | ¥249 | 19.8 |
| 19 | RTX 3090 24GB | NVIDIA | Ampere | 24 | 936 | 142.0 (FP16) | 350 | ¥9,200 | £1,069 | 15 | 0 | 101.7 | 15.43 | 2.61 | ¥383 | 19.7 |
| 20 | RTX 5080 16GB | NVIDIA | Blackwell | 16 | 960 | 225.1 (FP16) | 360 | ¥13,799 | £1,603 | 11 | 1 | 69.6 | 16.31 | 1.16 | ¥862 | 16.7 |
| 21 | RTX 4080 SUPER 32GB (mod) | NVIDIA | Ada Lovelace (AD103) (mod) | 32 | 736 | 208.9 (FP16) | 320 | ¥13,100 | £1,522 | 7 | 0 | 56.2 | 15.95 | 2.44 | ¥409 | 14.8 |
| 22 | CMP 170HX 40GB (mod) | NVIDIA | Ampere (GA100) (mod) | 40 | 1,560 | 202.0 (FP16) | 250 | ¥19,000 | £2,208 | 5 | 0 | 82.1 | 10.63 | 2.11 | ¥475 | 14.7 |
| 23 | A100 40GB PCIe | NVIDIA | Ampere | 40 | 1,555 | 312.0 (FP16) | 250 | ¥23,700 | £2,754 | 6 | 0 | 65.6 | 13.16 | 1.69 | ¥592 | 14.6 |
| 24 | MI210 64GB | AMD | CDNA 2 | 64 | 1,600 | 181.0 (FP16) | 300 | ¥18,500 | £2,150 | 3 | 13 | 86.5 | 9.78 | 3.46 | ¥289 | 14.4 |
| 25 | Radeon PRO W7800 32GB | AMD | RDNA 3 | 32 | 576 | 90.4 (FP16) | 260 | ¥9,434 | £1,096 | 5 | 0 | 61.1 | 9.58 | 3.39 | ¥295 | 12.0 |
| 26 | RTX PRO 4000 Blackwell 24GB | NVIDIA | Blackwell (GB203) | 24 | 672 | 161.3 (FP16) | 145 | ¥13,700 | £1,592 | 14 | 0 | 49.1 | 11.77 | 1.75 | ¥571 | 11.9 |
| 27 | RTX 5090 D V2 24GB | NVIDIA | Blackwell (GB202) | 24 | 1,344 | 296.9 (FP16) | 575 | ¥26,944 | £3,131 | 4 | 1 | 49.9 | 11.02 | 0.89 | ¥1,123 | 11.6 |
| 28 | RTX 4090 24GB | NVIDIA | Ada Lovelace | 24 | 1,008 | 330.3 (FP16) | 450 | ¥24,950 | £2,899 | 8 | 0 | 40.4 | 13.24 | 0.96 | ¥1,040 | 11.5 |
| 29 | Radeon AI PRO R9700 32GB | AMD | RDNA 4 | 32 | 640 | 191.0 (FP16) | 300 | ¥15,500 | £1,801 | 10 | 0 | 41.3 | 12.32 | 2.06 | ¥484 | 11.2 |
| 30 | Radeon PRO W7900 48GB | AMD | RDNA 3 | 48 | 864 | 123.0 (FP16) | 295 | ¥14,681 | £1,706 | 8 | 0 | 58.9 | 8.38 | 3.27 | ¥306 | 11.0 |
| 31 | RTX 5090 D 32GB | NVIDIA | Blackwell (GB202) | 32 | 1,792 | 296.9 (FP16) | 575 | ¥33,999 | £3,951 | 5 | 2 | 52.7 | 8.73 | 0.94 | ¥1,062 | 10.6 |
| 32 | RTX 4090D 48GB (mod) | NVIDIA | Ada Lovelace (AD102) (mod) | 48 | 1,008 | 294.3 (FP16) | 425 | ¥27,500 | £3,196 | 3 | 0 | 36.7 | 10.70 | 1.75 | ¥573 | 9.8 |
| 33 | CMP 170HX 64GB (mod) | NVIDIA | Ampere (GA100) (mod) | 64 | 1,493 | 202.0 (FP16) | 250 | ¥28,800 | £3,347 | 3 | 0 | 51.8 | 7.01 | 2.22 | ¥450 | 9.5 |
| 34 | RTX PRO 4500 Blackwell 32GB | NVIDIA | Blackwell (GB203) | 32 | 896 | 210.9 (FP16) | 200 | ¥24,000 | £2,789 | 17 | 0 | 37.3 | 8.79 | 1.33 | ¥750 | 9.0 |
| 35 | RTX 5090 32GB | NVIDIA | Blackwell | 32 | 1,792 | 419.2 (FP16) | 575 | ¥52,300 | £6,077 | 7 | 0 | 34.3 | 8.02 | 0.61 | ¥1,634 | 8.2 |
| 36 | L40S 48GB | NVIDIA | Ada Lovelace | 48 | 864 | 362.1 (FP16) | 350 | ¥38,400 | £4,462 | 4 | 0 | 22.5 | 9.43 | 1.25 | ¥800 | 7.2 |
| 37 | RTX PRO 5000 Blackwell 48GB | NVIDIA | Blackwell (GB202) | 48 | 1,344 | 258.0 (FP16) | 300 | ¥42,850 | £4,979 | 20 | 0 | 31.4 | 6.02 | 1.12 | ¥893 | 6.8 |
| 38 | RTX PRO 6000D 84GB | NVIDIA | Blackwell (GB202) | 84 | 1,398 | 385.2 (FP16) | 600 | ¥69,500 | £8,076 | 24 | 0 | 20.1 | 5.54 | 1.21 | ¥827 | 5.2 |
| 39 | RTX A6000 48GB | NVIDIA | Ampere | 48 | 768 | 154.8 (FP16) | 300 | ¥33,000 | £3,835 | 6 | 0 | 23.3 | 4.69 | 1.45 | ¥688 | 5.2 |
| 40 | RTX 6000 Ada 48GB | NVIDIA | Ada Lovelace | 48 | 960 | 364.2 (FP16) | 300 | ¥61,480 | £7,144 | 6 | 0 | 15.6 | 5.92 | 0.78 | ¥1,281 | 4.8 |
| 41 | RTX PRO 5000 Blackwell 72GB | NVIDIA | Blackwell (GB202) | 72 | 1,344 | 258.0 (FP16) | 300 | ¥68,380 | £7,946 | 22 | 0 | 19.7 | 3.77 | 1.05 | ¥950 | 4.3 |
| 42 | RTX PRO 6000 Blackwell 96GB | NVIDIA | Blackwell (GB202) | 96 | 1,792 | 500.0 (FP16) | 600 | ¥119,525 | £13,889 | 4 | 3 | 15.0 | 4.18 | 0.80 | ¥1,245 | 3.9 |
| 43 | A100 80GB PCIe | NVIDIA | Ampere | 80 | 1,935 | 312.0 (FP16) | 300 | ¥106,900 | £12,422 | 11 | 0 | 18.1 | 2.92 | 0.75 | ¥1,336 | 3.6 |

## 7. Reference-only cards and excluded products

### 7.1 Reference-only modded cards (not ranked)

| GPU | VRAM GB | BW GB/s | Peak dense TF (fmt) | Ref price CNY | ≈GBP | Age d | ¥ per GB | GB/s per ¥1,000 | TFLOPS per ¥1,000 | GB per ¥1,000 | Hyp. balanced | Source / caveat |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| RTX 3090 48GB (mod, ref) | 48 | 936 | 142.0 (FP16) | ¥18,000 | £2,092 | 2 | ¥375 | 52.0 | 7.89 | 2.67 | 10.0 | lcz.me (2 Dec 2026) reports ~¥17,800-18,000; SMZDM (3 Dec 2026) reports ~¥18,000-20,000 on Xianyu; AGI Hunt citing Taobao (14 Dec 2026) lists the turbo version at ~¥20,488. Not a VRAMGlass median. |
| RTX 4090 48GB (mod, ref) | 48 | 1,008 | 330.3 (FP16) | ¥25,080 | £2,914 | 6 | ¥522 | 40.2 | 13.17 | 1.91 | 11.4 | Latest second-hand quote ¥25,080 (new ¥30,700); four source snapshots collected by gpuVRAM span ¥25,000-33,800. Not a Xianyu listing median; no n>=3 sample. |

These two cards are shown as hollow diamonds in the base-metric charts and the combined 3D plot, but are excluded from the 2D value-ratio charts and the balanced ranking. Their prices come from press/community reports or supplier aggregators, not from a VRAMGlass Xianyu median; the quote date and source note are in the table and in `data/processed/gpu_comparison_low_sample.csv`.

### 7.2 Products reviewed but excluded from the comparison (21)

| Product | Reason excluded |
|---|---|
| Arc Pro B60 | Intel GPU - outside AMD/NVIDIA scope |
| Arc Pro B65 | Intel GPU - outside AMD/NVIDIA scope |
| Arc Pro B70 | Intel GPU - outside AMD/NVIDIA scope |
| DGX Spark 128GB | Desktop system with unified memory - not an add-in GPU |
| H100 PCIe | No current Xianyu quote in VRAMGlass (page shows no quote) |
| Mac Studio M3 Ultra 512GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| Mac Studio M4 Max 128GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| Mac Studio M5 Max 128GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| Mac Studio M5 Ultra 96GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| MacBook Pro M4 Max 128GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| MacBook Pro M5 Max 128GB | Apple Silicon system - not an AMD/NVIDIA add-in GPU |
| GeForce RTX 3060 12GB | 12GB VRAM - below the 16GB scope threshold |
| GeForce RTX 3080 10GB | 10GB VRAM - below the 16GB scope threshold |
| GeForce RTX 4060 | 8GB VRAM - below the 16GB scope threshold |
| GeForce RTX 4070 | 12GB VRAM - below the 16GB scope threshold |
| GeForce RTX 4090 48GB (modded) | No current Xianyu quote in VRAMGlass; added as a reference-only card from gpuVRAM.cloud |
| GeForce RTX 5060 | 8GB VRAM - below the 16GB scope threshold |
| GeForce RTX 5060 Ti 8GB | 8GB VRAM - below the 16GB scope threshold |
| GeForce RTX 5070 | 12GB VRAM - below the 16GB scope threshold |
| RTX PRO 5500 Blackwell | No current Xianyu quote in VRAMGlass (page shows no quote) |
| Ryzen AI Max+ 395 128GB | AMD APU with unified memory - not a discrete GPU |

The 21 excluded products plus 43 included tracked products account for all 64 VRAMGlass Xianyu GPU pages captured on 16 Dec 2026 (the RTX 4090 48GB page has no current quote and is included only as a reference card above).

## 8. Methodology and data quality

**Data source.** Prices are from VRAMGlass (vramglass.com), which tracks Xianyu mainland-China active listings separately from its eBay US and Amazon Japan markets. Its published method: take the median of active asking prices for each product, count one offer per seller, require at least 3 valid listings before publishing, filter accessories, complete systems, mislabelled models and outliers, and refresh every 6 hours. This analysis captured 64 product pages on 16 December 2026; the quote dates range from 2026-11-30 to 2026-12-16. 41 of the 43 ranked quotes are dated 13–16 Dec 2026 (median age 0 days); the two oldest are RTX 5070 Ti (16 days) and MI210 (13 days). The resulting aggregate has **515 listing observations** across the 43 ranked cards. This public analysis contains only aggregate medians, ranges, sample counts and derived ratios: no seller identifiers, listing-level records, item URLs or raw page captures.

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
