# Used GPU price/performance for LLM inference — eBay UK delivered to London

**Snapshot:** 15 December 2026 (UK) · **Currency:** GBP · **Location context:** delivery to London postcode SW1A 1AA  
**Scope:** AMD and NVIDIA GPUs, 16GB VRAM or more, Pascal or newer, used market, eBay UK Buy-It-Now listings.

![Bandwidth vs price](charts/bandwidth_vs_price.png)

## 1. Executive summary

- **48 GPU variants** had at least 3 qualifying used Buy-It-Now offers delivered to London; they are ranked here. Another 3 cards with full specs (plus one V100-class mining card) had only 1–2 qualifying offers and are shown separately. The cleaned sample is **642 listings / 634 unique offers** after removing parts, accessories, laptops/full systems, multi-GPU lots, new/unused stock and duplicate offers.
- **Compute metric — best dense format:** each GPU is scored on the highest dense compute among **FP16, BF16, TF32 and FP32** (no 2:4 sparsity). FP16 is the highest format for every card in this snapshot except the Tesla P40, where FP32 (11.76 TFLOPS) replaces its very weak FP16 rate (0.183 TFLOPS).
- **The value outlier is the Tesla V100 16GB SXM2 at £155 delivered.** It scores 100/100 on the balanced value index: 5.81 GB/s per £, 0.81 TFLOPS per £ and 10.32 GB per £100. **Caveat:** that is a bare SXM2 module; you need an SXM2-to-PCIe adapter/cooler or an SXM2 baseboard, which adds cost and integration risk.
- **Best plug-and-play value:** **Tesla V100 PCIe 16GB at £319** (balanced score 46.0, 2.82 GB/s per £, 0.351 TFLOPS per £, 900 GB/s, 112 TFLOPS dense FP16, 16GB, CUDA). It is passive, so budget a fan/shroud; it has no BF16.
- **The MI50 16GB is the bandwidth-per-pound bargain at £210**: 4.87 GB/s per £ (1 TB/s HBM2) for 16GB, second only to the bare V100 SXM2 on bandwidth/£. It is *not* a compute card: 26.5 TFLOPS FP16 vector, no matrix cores, no BF16, no CUDA, old gfx906 ROCm/Linux support, passive cooling. The **Radeon VII 16GB at £279** is the plug-and-play AMD equivalent for ~£70 more.
- **The MI50 32GB costs £651 delivered**, about 3.1x the 16GB card for the same 1 TB/s bandwidth and same 26.5 TFLOPS, but it is the **best 32GB capacity + bandwidth per £**: 4.91 GB per £100 and 1.57 GB/s per £. If you need 32GB for a larger quantized model, this is the value route; if you need prompt-processing compute, the V100 SXM2 32GB at £694 (+ adapter) or V100S PCIe 32GB at £1,085 is better.
- **MI100 32GB at £1,613 delivered is not a value leader in this snapshot.** Its 1.2 TB/s bandwidth and 184.6 TFLOPS dense FP16 are real, but with only 3 listings (range £1,105–£2,131 delivered), the median puts it mid-table (balanced 13.5). At the cheapest observed listing (£1,105) it would look materially better; there is no depth of supply at that price.
- **V100 family price ladder:** SXM2 16GB (£155, bare) < PCIe 16GB (£319) < SXM2 32GB (£694, bare) < PCIe 32GB (£929) < V100S PCIe 32GB (£1,085). On balanced value the order is SXM2 16GB > PCIe 16GB > SXM2 32GB > V100S PCIe 32GB > PCIe 32GB. The V100S is the best *plug-and-play 32GB V100*: it costs ~17% more than the V100 PCIe 32GB but adds ~26% bandwidth (1,134 vs 900 GB/s) and ~16% peak dense compute (130 vs 112 TFLOPS).
- **Modern AMD cards are the compute-per-£ leaders among current plug-and-play GPUs.** RX 9070 XT 16GB (£902) delivers 0.22 TFLOPS per £ (195 TFLOPS dense FP16 matrix) and 0.71 GB/s per £; RX 9070 16GB (£742) delivers 0.20 TFLOPS per £. Both have only 16GB, 640 GB/s and no CUDA; check ROCm support for your model/backend.
- **24GB CUDA is expensive in this snapshot.** RTX 3090 24GB median is **£1,338** (n=63; 51 UK-located), while RX 7900 XTX 24GB is **£1,287** (slightly cheaper, similar 960 GB/s, no CUDA). RTX 4090 24GB is **£3,261** — about 2.4x the 3090 for +8% bandwidth and +133% peak dense compute, so it is a compute/feature upgrade, not a value upgrade. RTX 3090 Ti at £1,609 is poor value (+20% price for +8% bandwidth over 3090).
- **At the top end, you pay for speed and features, not £/performance.** RTX 5090 32GB (£6,013) has 1,792 GB/s and 419 TFLOPS peak dense compute (FP16) but only 0.30 GB/s per £ and 0.07 TFLOPS per £. A100 40GB PCIe (£6,140) and A100 80GB PCIe (£18,662) are poor used-market value for a London buyer: the 5090 beats the 40GB on bandwidth and compute for similar money, while the 80GB charges ~3x the 40GB for 2x VRAM.
- **Capacity on the cheap:** Tesla P40 24GB at £250 is 9.58 GB per £100. Its FP16 rate is only 0.183 TFLOPS (1:64 rate), but the best-format rule uses its **FP32 11.76 TFLOPS**, giving 0.05 TFLOPS per £ and a balanced score of 11.8 (#27). Bandwidth is 346 GB/s and there are no tensor cores, so it remains a quantized-GGUF/llama.cpp capacity play rather than a modern compute card.
- **Snapshot warning:** these are *asking* prices for active Buy-It-Now listings, not verified sold prices. Several prices are far above historical norms/launch MSRPs (e.g., RTX 4090/5090). Treat this as a point-in-time market picture; re-check current listings before buying.

## 2. Important cards: MI50, V100, MI100 (and relatives)

| GPU | VRAM GB | BW GB/s | Peak dense TFLOPS (format) | Item median | Delivered median | n (UK n) | GB/s per £ | TFLOPS per £ | GB per £100 | Read |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Radeon Instinct MI50 16GB | 16 | 1024 | 26.5 (FP16) | £207 | £210 | 6 (0) | 4.87 | 0.126 | 7.61 | Cheapest high-bandwidth 16GB card; best plug-and-play GB/s per £. ROCm/Linux, no matrix cores/BF16. |
| Radeon Instinct MI50 32GB | 32 | 1024 | 26.5 (FP16) | £639 | £651 | 6 (1) | 1.57 | 0.041 | 4.91 | Best capacity + bandwidth per £ at 32GB; ~3.1x the 16GB price for double VRAM. Same compute as 16GB. |
| Tesla V100 SXM2 16GB | 16 | 900 | 125.0 (FP16) | £155 | £155 | 9 (0) | 5.81 | 0.806 | 10.32 | Top score on every value metric, but bare SXM2 module: needs adapter/cooler or server board. |
| Tesla V100 PCIe 16GB | 16 | 900 | 112.0 (FP16) | £319 | £319 | 17 (1) | 2.82 | 0.351 | 5.02 | Best plug-and-play CUDA compute per £; 900 GB/s, 112 TFLOPS, 16GB. Needs fan/shroud; no BF16. |
| Tesla V100 SXM2 32GB | 32 | 900 | 125.0 (FP16) | £687 | £694 | 3 (0) | 1.30 | 0.180 | 4.61 | Cheapest 32GB V100; adapter cost applies. Better compute/£ than MI50 32GB, less bandwidth/£. |
| Tesla V100 PCIe 32GB | 32 | 900 | 112.0 (FP16) | £911 | £929 | 25 (1) | 0.97 | 0.121 | 3.44 | Convenient 32GB CUDA, but V100S 32GB costs ~17% more for +26% bandwidth and +16% FP16. No BF16. |
| Tesla V100S PCIe 32GB | 32 | 1134 | 130.0 (FP16) | £1,085 | £1,085 | 7 (0) | 1.04 | 0.120 | 2.95 | Best V100 and best plug-and-play 32GB CUDA value here; passive cooling; no BF16. |
| Radeon Instinct MI100 32GB | 32 | 1200 | 184.6 (FP16) | £1,430 | £1,613 | 3 (0) | 0.74 | 0.114 | 1.98 | 32GB HBM2 + 1.2 TB/s + 184.6 TFLOPS, but n=3 and median is not a value leader. A cheaper listing changes the case. |
| Radeon Instinct MI210 64GB | 64 | 1600 | 181.0 (FP16) | £3,878 | £3,986 | 4 (0) | 0.40 | 0.045 | 1.61 | Cheapest route to 64GB; 1.6 TB/s and 181 TFLOPS. n=4, one £799 outlier, passive, ROCm only. High risk/reward. |

**MI50 16GB vs 32GB.** Both use the same Vega 20 die, 3,840 stream processors, 1 TB/s HBM2 and 26.5 TFLOPS FP16; only VRAM differs. The 32GB card commands a large premium (~3.1x) because 32GB HBM2 cards are scarce. For a model that fits in 16GB, the 16GB card is dramatically better value. For a 20–30B Q4 model that needs >16GB, the 32GB card is still the cheapest 32GB/1 TB/s option here, but its compute ceiling is low.

**Confirmed: MI50's 26.5 TFLOPS is dense, not sparse.** AMD's MI50 datasheet and CDNA whitepaper list 26.5 TFLOPS "native half-precision (FP16)" from 60 CUs × 64 stream processors × 4 FP16 FLOPs/clock × 1.725 GHz. That is **dense packed FP16 vector math** at 2× the 13.3 TFLOPS FP32 rate. MI50 has no matrix cores and no sparse-FP16 hardware. The "2:1" often quoted for Vega/MI50 is the FP16:FP32 throughput ratio, not 2:4 sparsity. See `FP16_AUDIT.md` for the full per-card audit.

**V100 variants.** The SXM2 modules are cheap because they are not plug-and-play. The PCIe cards cost roughly 2x the equivalent-capacity SXM2 module. V100 PCIe 32GB at £929 is awkwardly priced: for ~£156 more, V100S PCIe 32GB gives 1,134 GB/s and 130 TFLOPS with the same 250W TDP. All V100s lack BF16 and are passive; PCIe versions usually need a fan shroud in a tower/workstation.

**MI100.** It is the first CDNA card with matrix cores: 32GB HBM2, 1.2 TB/s, 184.6 TFLOPS dense FP16, 300W, passive, ROCm only. It is architecturally much better than MI50/Vega for prompt processing and batched serving. But at the observed £1,613 median (n=3), it is beaten on bandwidth/£ by MI50 16/32, Radeon VII, V100 16/32, and P100, and beaten on compute/£ by V100 16, RX 9070 XT/9070 and RX 9060 XT. If you find one near £1,100 and can cool it, re-evaluate; at £1,600+ it is a niche ROCm/32GB choice, not a value pick.

## 3. Balanced value ranking (top 20)

| Rank / GPU | Vendor | VRAM GB | BW GB/s | Peak dense TF (fmt) | TDP W | Delivered £ | n | GB/s per £ | TFLOPS per £ | GB per £100 | Balanced |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. V100 SXM2 16GB | NVIDIA | 16 | 900 | 125.0 (FP16) | 300 | £155 | 9 | 5.81 | 0.806 | 10.32 | 100.0 |
| 2. V100 PCIe 16GB | NVIDIA | 16 | 900 | 112.0 (FP16) | 250 | £319 | 17 | 2.82 | 0.351 | 5.02 | 46.0 |
| 3. MI50 16GB | AMD | 16 | 1024 | 26.5 (FP16) | 300 | £210 | 6 | 4.87 | 0.126 | 7.61 | 36.2 |
| 4. Radeon VII 16GB | AMD | 16 | 1024 | 27.7 (FP16) | 300 | £279 | 10 | 3.67 | 0.099 | 5.74 | 27.9 |
| 5. P100 PCIe 16GB | NVIDIA | 16 | 732 | 18.7 (FP16) | 250 | £221 | 23 | 3.31 | 0.085 | 7.24 | 24.5 |
| 6. V100 SXM2 32GB | NVIDIA | 32 | 900 | 125.0 (FP16) | 300 | £694 | 3 | 1.30 | 0.180 | 4.61 | 22.4 |
| 7. RX 9070 16GB | AMD | 16 | 640 | 145.0 (FP16) | 220 | £742 | 4 | 0.86 | 0.195 | 2.16 | 19.0 |
| 8. RX 9070 XT 16GB | AMD | 16 | 640 | 195.0 (FP16) | 304 | £902 | 14 | 0.71 | 0.216 | 1.77 | 18.1 |
| 9. V100S PCIe 32GB | NVIDIA | 32 | 1134 | 130.0 (FP16) | 250 | £1,085 | 7 | 1.04 | 0.120 | 2.95 | 16.3 |
| 10. V100 PCIe 32GB | NVIDIA | 32 | 900 | 112.0 (FP16) | 250 | £929 | 25 | 0.97 | 0.121 | 3.44 | 15.8 |
| 11. RX 7900 XT 20GB | AMD | 20 | 800 | 103.2 (FP16) | 315 | £870 | 5 | 0.92 | 0.119 | 2.30 | 15.3 |
| 12. RX 7800 XT 16GB | AMD | 16 | 624 | 74.6 (FP16) | 263 | £684 | 12 | 0.91 | 0.109 | 2.34 | 14.6 |
| 13. Radeon Pro VII 16GB | AMD | 16 | 1024 | 26.2 (FP16) | 250 | £549 | 3 | 1.87 | 0.048 | 2.91 | 13.8 |
| 14. RTX 4070 Ti SUPER 16GB | NVIDIA | 16 | 672 | 176.4 (FP16) | 285 | £1,166 | 10 | 0.58 | 0.151 | 1.37 | 13.6 |
| 15. Titan RTX 24GB | NVIDIA | 24 | 672 | 130.5 (FP16) | 280 | £1,005 | 10 | 0.67 | 0.130 | 2.39 | 13.6 |
| 16. RTX 4080 16GB | NVIDIA | 16 | 717 | 194.9 (FP16) | 320 | £1,269 | 17 | 0.56 | 0.154 | 1.26 | 13.6 |
| 17. MI100 32GB | AMD | 32 | 1200 | 184.6 (FP16) | 300 | £1,613 | 3 | 0.74 | 0.114 | 1.98 | 13.5 |
| 18. RX 9060 XT 16GB | AMD | 16 | 320 | 103.0 (FP16) | 160 | £626 | 10 | 0.51 | 0.165 | 2.56 | 13.4 |
| 19. RTX 4080 SUPER 16GB | NVIDIA | 16 | 736 | 208.9 (FP16) | 320 | £1,352 | 15 | 0.54 | 0.155 | 1.18 | 13.4 |
| 20. RTX 5070 Ti 16GB | NVIDIA | 16 | 896 | 175.8 (FP16) | 300 | £1,393 | 16 | 0.64 | 0.126 | 1.15 | 13.2 |

**How the balanced score works:** each GPU gets a bandwidth-per-£ index and a peak-dense-compute-per-£ index, each scaled so the best card = 100. The balanced score is the geometric mean of those two indices. It rewards cards that are good at both decode (bandwidth) and prompt/batched compute (highest of FP16/BF16/TF32/FP32) per pound. It deliberately says nothing about software support, cooling, adapters, ECC, BF16/FP8, noise or power cost. See the raw value-metric leaders in the next chart.

![Value leaders](charts/value_leaders.png)

![Balanced ranking](charts/balanced_ranking.png)

## 4. Practical picks by scenario

| Need | Pick | Delivered median | Why / caveat | Verdict |
|---|---|---:|---|---|
| Cheapest 16GB with ~1 TB/s (plug-and-play) | Radeon VII 16GB | £279 | 3.67 GB/s per £, 27.7 TFLOPS. No CUDA, no matrix cores; ROCm/Vulkan. | High bandwidth per £ but old architecture. |
| Cheapest 16GB with ~1 TB/s (Linux/ROCm, cheapest) | MI50 16GB | £210 | 4.87 GB/s per £, 26.5 TFLOPS. Needs cooling; gfx906 ROCm caveats. | Best GB/s per £ among plug-and-play cards. |
| Best budget CUDA all-rounder (16GB) | Tesla V100 PCIe 16GB | £319 | 900 GB/s, 112 TFLOPS, 16GB. Passive: add fan/shroud. No BF16. | Best peak dense-compute/£ among plug-and-play cards after V100 SXM2. |
| Best 16GB CUDA compute per £ if you can adapt SXM2 | Tesla V100 SXM2 16GB | £155 + adapter/cooler | 125 TFLOPS, 900 GB/s, 16GB. Bare module; budget adapter/cooling and check SXM2-to-PCIe support. | Top value score, with integration risk. |
| Cheapest 24GB (quantized GGUF only) | Tesla P40 24GB | £250 | 24GB for ~£250 and 346 GB/s; best dense compute is FP32 11.76 TFLOPS (its FP16 rate is 0.183 TFLOPS, 1/64). No tensor cores; use quantized kernels. | Capacity per £ leader; FP32-only compute and old architecture. |
| Best 24GB CUDA / balanced | RTX 3090 24GB | £1,338 | 936 GB/s, 142 TFLOPS, 24GB, CUDA/BF16, 350W. Expensive in this snapshot; 51 UK-located offers. | Default 24GB CUDA pick if budget allows. |
| Cheapest 24GB with ~1 TB/s | Radeon RX 7900 XTX 24GB | £1,287 | 960 GB/s, 122.8 TFLOPS dense FP16 Matrix (61.4 vector), 24GB. Slightly cheaper than RTX 3090; no CUDA. | Pick if you do not need CUDA. |
| Best 32GB capacity + bandwidth per £ | MI50 32GB | £651 | 4.91 GB per £100; 1 TB/s; only 26.5 TFLOPS peak dense compute (FP16 vector). Passive, ROCm. | 32GB on a budget, weak compute. |
| Best 32GB CUDA compute per £ (bare module) | V100 SXM2 32GB | £694 + adapter/cooler | 125 TFLOPS, 900 GB/s, 32GB. Bare module; no BF16. | Better compute/£ than MI50 32GB; adapter required. |
| Best plug-and-play 32GB CUDA | V100S PCIe 32GB | £1,085 | 1134 GB/s, 130 TFLOPS, 32GB, 250W. Costs ~17% more than V100 PCIe 32GB for better bandwidth and compute. | Dominates V100 PCIe 32GB on value. |
| Best modern 16GB compute per £ (CUDA alternative) | RTX 4060 Ti 16GB / RTX 4080 SUPER 16GB | £579 / £1,352 | 4060 Ti: 165W, 288 GB/s, 88 TFLOPS. 4080 SUPER: 320W, 736 GB/s, 209 TFLOPS. Both 16GB CUDA. | 4060 Ti = low-power budget; 4080 SUPER = faster but 16GB. |
| Best modern AMD compute per £ | RX 9070 XT 16GB (or RX 9070) | £902 / £742 | 195 / 145 TFLOPS dense FP16 matrix, 640 GB/s, 16GB. ROCm support newer; no CUDA. | Strong compute/£; 16GB cap. |
| Best low-power 16GB | Tesla T4 16GB / RTX 2000 Ada 16GB | £573 / £931 | Both 70W, 16GB. T4: 320 GB/s, 65 TFLOPS, single-slot LP, passive. RTX 2000 Ada: 224 GB/s, 48 TFLOPS, CUDA/ECC. | Buy only for power/space, not £/performance. |
| Cheapest 48GB | Quadro RTX 8000 48GB | £2,120 | 48GB ECC, 672 GB/s, 130.5 TFLOPS, 260W. Old Turing, no BF16. | Capacity per £ at 48GB. |
| Best actively cooled 48GB CUDA | RTX A6000 48GB | £4,971 | 768 GB/s, 154.8 TFLOPS dense, 48GB ECC, 300W, CUDA/BF16. | RTX 5090 is faster for similar money but only 32GB. |
| Cheapest 64GB+ | MI210 64GB | £3,986 | 64GB HBM2e, 1.6 TB/s, 181 TFLOPS dense. ROCm only, passive, n=4 with a £799 outlier. | Best £/GB above 48GB; high risk. |
| Fastest / flagship | RTX 5090 32GB | £6,013 | 1792 GB/s, 419 TFLOPS dense, 32GB, 575W, CUDA/FP8/FP4. | Not a value pick; pay for speed. |

## 5. What the metrics mean for LLM inference

### VRAM capacity
VRAM must hold model weights **plus KV cache plus runtime overhead**. Rough 4-bit GGUF rule of thumb (context length and architecture matter a lot):

| VRAM | Rough 4-bit GGUF model range | Typical cards here |
|---|---|---|
| 16GB | ~7-10B parameters | MI50 16, V100 16, P100, Radeon VII, RX 6800/6900/9070, RTX 4060 Ti/5060 Ti/4070 Ti SUPER/4080/4080 SUPER/5070 Ti/5080, T4, RTX 2000 Ada, A4000 |
| 20-24GB | ~10-16B parameters | P40, RTX 3090/3090 Ti, RX 7900 XT/XTX, Titan RTX, Quadro RTX 6000, RTX A4500/A5000, L4, A30 |
| 32GB | ~16-22B parameters | MI50 32, MI100, V100 32 (PCIe/SXM2), V100S, RTX 5090 |
| 40-48GB | ~24-32B parameters | A100 40, A40, RTX A6000, Quadro RTX 8000, RTX 6000 Ada, L40S, modded 4090 48GB |
| 64-80GB | ~36-60B parameters | MI210 64, A100 80 |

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

- **RTX 3090 24GB**: all-seller delivered median £1,338; UK-located item median £1,294 (n=51 UK offers, 63 total).
- **RX 9070 XT 16GB**: all-seller delivered median £902; UK-located item median £885 (n=11 UK offers, 14 total).
- **RX 7900 XTX 24GB**: all-seller delivered median £1,287; UK-located item median £1,154 (n=8 UK offers, 14 total).
- **RTX 5090 32GB**: all-seller delivered median £6,013; UK-located item median £6,154 (n=34 UK offers, 41 total).
- **RTX 4090 24GB**: all-seller delivered median £3,261; UK-located item median £2,886 (n=20 UK offers, 32 total).

For the older datacenter cards (MI50, V100, MI100, P40, P100, MI210, A100, A40, A30), almost all qualifying offers ship from outside the UK, so the all-seller delivered median is the only robust number. Check the listing's import-fee treatment before buying.

## 6. Full comparison table (48 GPUs with ≥3 qualifying offers)

Sorted by balanced value score. “Delivered £” = median of item + visible postage to London; “n” = unique qualifying offers.

| GPU | Vendor | VRAM GB | BW GB/s | Peak dense TF (fmt) | TDP W | Delivered £ | n | GB/s per £ | TFLOPS per £ | GB per £100 | Balanced |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V100 SXM2 16GB | NVIDIA | 16 | 900 | 125.00 (FP16) | 300 | £155 | 9 | 5.81 | 0.806 | 10.32 | 100.0 |
| V100 PCIe 16GB | NVIDIA | 16 | 900 | 112.00 (FP16) | 250 | £319 | 17 | 2.82 | 0.351 | 5.02 | 46.0 |
| MI50 16GB | AMD | 16 | 1024 | 26.50 (FP16) | 300 | £210 | 6 | 4.87 | 0.126 | 7.61 | 36.2 |
| Radeon VII 16GB | AMD | 16 | 1024 | 27.70 (FP16) | 300 | £279 | 10 | 3.67 | 0.099 | 5.74 | 27.9 |
| P100 PCIe 16GB | NVIDIA | 16 | 732 | 18.70 (FP16) | 250 | £221 | 23 | 3.31 | 0.085 | 7.24 | 24.5 |
| V100 SXM2 32GB | NVIDIA | 32 | 900 | 125.00 (FP16) | 300 | £694 | 3 | 1.30 | 0.180 | 4.61 | 22.4 |
| RX 9070 16GB | AMD | 16 | 640 | 145.00 (FP16) | 220 | £742 | 4 | 0.86 | 0.195 | 2.16 | 19.0 |
| RX 9070 XT 16GB | AMD | 16 | 640 | 195.00 (FP16) | 304 | £902 | 14 | 0.71 | 0.216 | 1.77 | 18.1 |
| V100S PCIe 32GB | NVIDIA | 32 | 1134 | 130.00 (FP16) | 250 | £1,085 | 7 | 1.04 | 0.120 | 2.95 | 16.3 |
| V100 PCIe 32GB | NVIDIA | 32 | 900 | 112.00 (FP16) | 250 | £929 | 25 | 0.97 | 0.121 | 3.44 | 15.8 |
| RX 7900 XT 20GB | AMD | 20 | 800 | 103.20 (FP16) | 315 | £870 | 5 | 0.92 | 0.119 | 2.30 | 15.3 |
| RX 7800 XT 16GB | AMD | 16 | 624 | 74.60 (FP16) | 263 | £684 | 12 | 0.91 | 0.109 | 2.34 | 14.6 |
| Radeon Pro VII 16GB | AMD | 16 | 1024 | 26.20 (FP16) | 250 | £549 | 3 | 1.87 | 0.048 | 2.91 | 13.8 |
| RTX 4070 Ti SUPER 16GB | NVIDIA | 16 | 672 | 176.40 (FP16) | 285 | £1,166 | 10 | 0.58 | 0.151 | 1.37 | 13.6 |
| Titan RTX 24GB | NVIDIA | 24 | 672 | 130.50 (FP16) | 280 | £1,005 | 10 | 0.67 | 0.130 | 2.39 | 13.6 |
| RTX 4080 16GB | NVIDIA | 16 | 717 | 194.90 (FP16) | 320 | £1,269 | 17 | 0.56 | 0.154 | 1.26 | 13.6 |
| MI100 32GB | AMD | 32 | 1200 | 184.60 (FP16) | 300 | £1,613 | 3 | 0.74 | 0.114 | 1.98 | 13.5 |
| RX 9060 XT 16GB | AMD | 16 | 320 | 103.00 (FP16) | 160 | £626 | 10 | 0.51 | 0.165 | 2.56 | 13.4 |
| RTX 4080 SUPER 16GB | NVIDIA | 16 | 736 | 208.90 (FP16) | 320 | £1,352 | 15 | 0.54 | 0.155 | 1.18 | 13.4 |
| RTX 5070 Ti 16GB | NVIDIA | 16 | 896 | 175.80 (FP16) | 300 | £1,393 | 16 | 0.64 | 0.126 | 1.15 | 13.2 |
| RTX 4060 Ti 16GB | NVIDIA | 16 | 288 | 88.10 (FP16) | 165 | £579 | 8 | 0.50 | 0.152 | 2.76 | 12.7 |
| RTX 3090 24GB | NVIDIA | 24 | 936 | 142.00 (FP16) | 350 | £1,338 | 63 | 0.70 | 0.106 | 1.79 | 12.6 |
| RTX 5060 Ti 16GB | NVIDIA | 16 | 448 | 94.80 (FP16) | 180 | £765 | 9 | 0.59 | 0.124 | 2.09 | 12.5 |
| RX 7900 XTX 24GB | AMD | 24 | 960 | 122.80 (FP16) | 355 | £1,287 | 14 | 0.75 | 0.095 | 1.87 | 12.3 |
| RX 6800 XT 16GB | AMD | 16 | 512 | 41.50 (FP16) | 300 | £568 | 14 | 0.90 | 0.073 | 2.82 | 11.9 |
| RX 6900 XT 16GB | AMD | 16 | 512 | 46.10 (FP16) | 300 | £603 | 18 | 0.85 | 0.076 | 2.65 | 11.8 |
| P40 24GB | NVIDIA | 24 | 346 | 11.76 (FP32) | 250 | £250 | 48 | 1.38 | 0.047 | 9.58 | 11.8 |
| MI50 32GB | AMD | 32 | 1024 | 26.50 (FP16) | 300 | £651 | 6 | 1.57 | 0.041 | 4.91 | 11.7 |
| Quadro RTX 6000 24GB | NVIDIA | 24 | 672 | 130.50 (FP16) | 260 | £1,175 | 18 | 0.57 | 0.111 | 2.04 | 11.6 |
| RX 6950 XT 16GB | AMD | 16 | 576 | 47.31 (FP16) | 335 | £655 | 4 | 0.88 | 0.072 | 2.44 | 11.6 |
| Tesla T4 16GB | NVIDIA | 16 | 320 | 65.00 (FP16) | 70 | £573 | 30 | 0.56 | 0.113 | 2.79 | 11.6 |
| RTX 3090 Ti 24GB | NVIDIA | 24 | 1008 | 160.00 (FP16) | 450 | £1,609 | 8 | 0.63 | 0.099 | 1.49 | 11.5 |
| RX 6800 16GB | AMD | 16 | 512 | 32.30 (FP16) | 250 | £521 | 7 | 0.98 | 0.062 | 3.07 | 11.4 |
| RTX 5080 16GB | NVIDIA | 16 | 960 | 225.10 (FP16) | 360 | £1,905 | 22 | 0.50 | 0.118 | 0.84 | 11.3 |
| RTX 4090 24GB | NVIDIA | 24 | 1008 | 330.30 (FP16) | 450 | £3,261 | 32 | 0.31 | 0.101 | 0.74 | 8.2 |
| NVIDIA A30 24GB | NVIDIA | 24 | 933 | 165.00 (FP16) | 165 | £2,409 | 5 | 0.39 | 0.068 | 1.00 | 7.5 |
| RTX A4500 20GB | NVIDIA | 20 | 640 | 94.60 (FP16) | 200 | £1,523 | 6 | 0.42 | 0.062 | 1.31 | 7.5 |
| RTX A4000 16GB | NVIDIA | 16 | 448 | 76.70 (FP16) | 140 | £1,182 | 9 | 0.38 | 0.065 | 1.35 | 7.2 |
| RTX 5090 32GB | NVIDIA | 32 | 1792 | 419.20 (FP16) | 575 | £6,013 | 41 | 0.30 | 0.070 | 0.53 | 6.7 |
| Quadro RTX 8000 48GB | NVIDIA | 48 | 672 | 130.50 (FP16) | 260 | £2,120 | 12 | 0.32 | 0.062 | 2.26 | 6.5 |
| MI210 64GB | AMD | 64 | 1600 | 181.00 (FP16) | 300 | £3,986 | 4 | 0.40 | 0.045 | 1.61 | 6.2 |
| RTX A5000 24GB | NVIDIA | 24 | 768 | 111.10 (FP16) | 230 | £2,185 | 4 | 0.35 | 0.051 | 1.10 | 6.2 |
| A100 40GB PCIe | NVIDIA | 40 | 1555 | 312.00 (FP16) | 250 | £6,140 | 5 | 0.25 | 0.051 | 0.65 | 5.2 |
| RTX 2000 Ada 16GB | NVIDIA | 16 | 224 | 48.00 (FP16) | 70 | £931 | 3 | 0.24 | 0.052 | 1.72 | 5.1 |
| NVIDIA L4 24GB | NVIDIA | 24 | 300 | 121.00 (FP16) | 72 | £2,700 | 3 | 0.11 | 0.045 | 0.89 | 3.3 |
| RTX A6000 48GB | NVIDIA | 48 | 768 | 154.80 (FP16) | 300 | £4,971 | 7 | 0.15 | 0.031 | 0.97 | 3.2 |
| NVIDIA A40 48GB | NVIDIA | 48 | 696 | 149.70 (FP16) | 300 | £4,667 | 7 | 0.15 | 0.032 | 1.03 | 3.2 |
| A100 80GB PCIe | NVIDIA | 80 | 1935 | 312.00 (FP16) | 300 | £18,662 | 3 | 0.10 | 0.017 | 0.43 | 1.9 |

## 7. Low-sample cards (not ranked)

| GPU | VRAM GB | BW GB/s | Peak dense TF (fmt) | Delivered £ | n | Note |
|---|---:|---:|---:|---:|---:|---|
| GeForce RTX 4090 48GB (modified) | 48 | 1008 | 330.3 (FP16) | £4,795 | 1 | Third-party 48GB modification, not factory spec; n=1; no warranty, BIOS/resale risk; excluded from ranking. |
| RTX 6000 Ada 48GB | 48 | 960 | 364.2 (FP16) | £6,111 | 1 | n=1; active 48GB workstation card; strong specs but no market depth. |
| NVIDIA L40S 48GB | 48 | 864 | 362.1 (FP16) | £9,205 | 2 | n=2 standalone cards (rest are full servers); passive 350W; CUDA/FP8; not ranked. |
| CMP 100HX-210 16GB | 16 | — | — | £254 | 1 | V100-class mining card (not a Tesla V100); n=1; BIOS/driver/display-output caveats; not ranked. |

The targeted searches did **not** produce enough qualifying standalone used Buy-It-Now listings to price: NVIDIA H100 PCIe 80GB (only full servers or SXM5 modules; SXM5 modules were £34k+ and need an HGX baseboard), H100 NVL 94GB (only a full server), H200 141GB (none), NVIDIA L40 48GB (only full servers), RTX 5000 Ada 32GB (only a full workstation), RTX A5500 24GB (only laptops), RTX 4000 Ada 20GB (one listing at ~£1,119 was seen in a related search but not enough for a robust median), AMD MI60 32GB, Radeon Pro W6800 32GB, W7800 32GB, W7900 48GB, and NVIDIA A10 24GB (only a server module). They are out of scope for a used London price comparison at this snapshot.

## 8. Methodology and data quality

**Data collection.** Active used Buy-It-Now listings on eBay UK were reviewed on 15 December 2026 with delivery context set to London (SW1A 1AA), across 65 targeted GPU searches. Prices are in GBP. This public repository contains only **aggregate price statistics** (medians, ranges, sample counts and derived ratios); listing-level records, seller identifiers, item URLs and raw page captures are not included.

**Cleaning.** From 773 title-matched cards, we removed: parts/faulty/“read description” listings, accessories (heatsinks, waterblocks, adapters, boxes, packaging, cables), multi-GPU lots, laptops/full desktops/servers, non-used condition (refurbished/new/parts), unopened/unused stock, and cross-model contamination (e.g., CMP 100HX in V100 searches, MI50 labelled “Radeon VII”, RTX 5090 D, modded 4090 48GB from the factory 4090 row). We then collapsed identical offers from the same seller/title/price/postage (8 duplicates), leaving 634 unique offers. Per-SKU counts in the tables are unique qualifying offers, with n≥3 required for the main ranking.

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
