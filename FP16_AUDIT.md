# Peak dense compute audit — eBay UK snapshot (51 spec'd cards)

**File name kept as `FP16_AUDIT.md` for continuity; the metric now covers FP16, BF16, TF32 and FP32.**

## Rule used for every card

For each GPU, the analysis uses the **highest dense compute among FP16, BF16, TF32 and FP32**. Dense means **no 2:4 structured sparsity**; where a vendor publishes dense and sparse pairs, the dense number is used. Ties keep FP16 (priority FP16 > BF16 > TF32 > FP32). Where NVIDIA distinguishes accumulate precision, the FP16-accumulate dense rate is used for the FP16 candidate; BF16/TF32/FP32 are compared at their own dense rates. Unsupported/unpublished formats are left blank (`—`).

**Result of the rule in this snapshot:** FP16 is the highest dense format for every card **except the Tesla P40**, where **FP32 11.76 TFLOPS** is selected instead of its 0.183 TFLOPS FP16 rate (1/64 of FP32). The selected value, format and basis are carried into every ratio, chart, notebook hover and balanced score.

The UK analysis includes 48 ranked cards and 3 low-sample cards. MI50's 26.5 TFLOPS is dense packed-vector FP16, not sparsity; the Tesla P40 is the one UK card whose selected peak changes under the best-format rule (FP32 11.76 TFLOPS vs FP16 0.183 TFLOPS).

## Per-card table (TFLOPS, dense)

| GPU | FP16 | BF16 | TF32 | FP32 | Selected peak | Format | Basis of selected peak | Verification source |
|---|---:|---:|---:|---:|---:|---|---|---|
| GeForce RTX 5090 32GB | 419.20 | 209.50 | 104.80 | 104.80 | 419.20 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX 6000 Ada 48GB | 364.20 | 364.20 | 182.10 | 91.10 | 364.20 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 6000 Ada whitepaper |
| NVIDIA L40S 48GB | 362.05 | 362.05 | 181.03 | 91.60 | 362.05 | FP16 | Tensor Core FP16 dense | NVIDIA L40S datasheet/product page (362.05 TFLOPS dense | 733 TFLOPS with sparsity) |
| GeForce RTX 4090 24GB | 330.30 | 165.15 | 82.58 | 82.60 | 330.30 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 4090 48GB (modified) | 330.30 | 165.15 | 82.58 | 82.60 | 330.30 | FP16 | Tensor Core FP16 dense | RTX 4090 specs + listing-stated 48GB modification |
| NVIDIA A100 40GB PCIe | 312.00 | 312.00 | 156.00 | 19.50 | 312.00 | FP16 | Tensor Core FP16 dense | NVIDIA A100 datasheet |
| NVIDIA A100 80GB PCIe | 312.00 | 312.00 | 156.00 | 19.50 | 312.00 | FP16 | Tensor Core FP16 dense | NVIDIA A100 datasheet |
| GeForce RTX 5080 16GB | 225.10 | 112.55 | 56.27 | 56.30 | 225.10 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| GeForce RTX 4080 SUPER 16GB | 208.90 | 104.45 | 52.23 | 52.20 | 208.90 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 4080 16GB | 194.90 | 97.45 | 48.73 | 48.70 | 194.90 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 4070 Ti SUPER 16GB | 176.40 | 88.20 | 44.10 | 44.10 | 176.40 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 5070 Ti 16GB | 175.80 | 87.90 | 43.95 | 43.90 | 175.80 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| NVIDIA A30 24GB | 165.00 | 165.00 | 82.50 | 10.30 | 165.00 | FP16 | Tensor Core FP16 dense | NVIDIA A30 datasheet |
| GeForce RTX 3090 Ti 24GB | 160.00 | 80.00 | 40.00 | 40.00 | 160.00 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 3090 Ti specifications |
| RTX A6000 48GB | 154.80 | 154.80 | 77.40 | 38.70 | 154.80 | FP16 | Tensor Core FP16 dense | NVIDIA RTX A6000 datasheet / Ampere GA102 whitepaper |
| NVIDIA A40 48GB | 149.70 | 149.70 | 74.85 | 37.40 | 149.70 | FP16 | Tensor Core FP16 dense | NVIDIA A40 datasheet / Ampere GA102 whitepaper |
| GeForce RTX 3090 24GB | 142.00 | 71.20 | 35.60 | 35.60 | 142.00 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 3090 specifications |
| Quadro RTX 6000 24GB | 130.50 | — | — | 16.30 | 130.50 | FP16 | Tensor Core FP16 dense | NVIDIA Quadro RTX 6000 datasheet |
| Quadro RTX 8000 48GB | 130.50 | — | — | 16.30 | 130.50 | FP16 | Tensor Core FP16 dense | NVIDIA Quadro RTX 8000 datasheet |
| Titan RTX 24GB | 130.50 | — | — | 16.30 | 130.50 | FP16 | Tensor Core FP16 dense | NVIDIA Titan RTX specifications |
| Tesla V100S PCIe 32GB | 130.00 | — | — | 16.40 | 130.00 | FP16 | Tensor Core FP16 dense | NVIDIA V100 datasheet (V100S column) |
| Tesla V100 SXM2 16GB | 125.00 | — | — | 15.70 | 125.00 | FP16 | Tensor Core FP16 dense | NVIDIA V100 datasheet |
| Tesla V100 SXM2 32GB | 125.00 | — | — | 15.70 | 125.00 | FP16 | Tensor Core FP16 dense | NVIDIA V100 datasheet |
| NVIDIA L4 24GB | 121.00 | 121.00 | 60.50 | 30.30 | 121.00 | FP16 | Tensor Core FP16 dense | NVIDIA L4 datasheet / product page (dense = half of sparse FP16 headline) |
| Tesla V100 PCIe 16GB | 112.00 | — | — | 15.70 | 112.00 | FP16 | Tensor Core FP16 dense | NVIDIA V100 datasheet |
| Tesla V100 PCIe 32GB | 112.00 | — | — | 15.70 | 112.00 | FP16 | Tensor Core FP16 dense | NVIDIA V100 datasheet |
| RTX A5000 24GB | 111.10 | 111.10 | 55.55 | 27.80 | 111.10 | FP16 | Tensor Core FP16 dense | NVIDIA RTX A5000 datasheet / linecard (dense = half of sparse headline (NVIDIA datasheet footnote)) |
| GeForce RTX 5060 Ti 16GB | 94.80 | 47.40 | 23.70 | 23.70 | 94.80 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell architecture (36 SM x 2572 MHz x 1024 = 94.8 TFLOPS FP16 dense); TechPowerUp lists 94.81 |
| RTX A4500 20GB | 94.60 | 94.60 | 47.30 | 23.70 | 94.60 | FP16 | Tensor Core FP16 dense | NVIDIA RTX A4500 linecard (dense = half of sparse headline (NVIDIA datasheet footnote)) |
| GeForce RTX 4060 Ti 16GB | 88.10 | 44.05 | 22.02 | 22.10 | 88.10 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs / RTX 4060 Ti datasheet |
| RTX A4000 16GB | 76.70 | 76.70 | 38.35 | 19.20 | 76.70 | FP16 | Tensor Core FP16 dense | NVIDIA RTX A4000 datasheet / Ampere linecard (dense = half of sparse headline (NVIDIA datasheet footnote)) |
| Tesla T4 16GB | 65.00 | — | — | 8.10 | 65.00 | FP16 | Tensor Core FP16 dense | NVIDIA T4 datasheet |
| RTX 2000 Ada 16GB | 48.00 | 48.00 | 24.00 | 12.00 | 48.00 | FP16 | Tensor Core FP16 dense (derived from 191.9 FP8 sparse) | NVIDIA RTX 2000 Ada datasheet (191.9 TFLOPS FP8 with sparsity) + Ada architecture: 22 SM x 2130 MHz x 1024 = 48.0 TFLOPS FP16 dense |
| Tesla P100 PCIe 16GB | 18.70 | — | — | 9.30 | 18.70 | FP16 | Vector FP16 (2:1, no Tensor Cores) | NVIDIA P100 PCIe datasheet |
| Tesla P40 24GB | 0.18 | — | — | 11.76 | 11.76 | FP32 | FP32 vector (CUDA/stream processors) | NVIDIA P40 datasheet / Pascal whitepaper |
| Radeon RX 9070 XT 16GB | 195.00 | 195.00 | — | 48.70 | 195.00 | FP16 | Matrix Core FP16 dense | AMD RX 9070 XT specifications |
| Radeon Instinct MI100 32GB | 184.60 | 92.30 | — | 23.10 | 184.60 | FP16 | Matrix Core FP16 dense | AMD Instinct MI100 datasheet / ROCm microarchitecture docs (184.6 TFLOPS FP16 dense) |
| Radeon Instinct MI210 64GB | 181.00 | 181.00 | — | 22.60 | 181.00 | FP16 | Matrix Core FP16 dense | AMD Instinct MI210 datasheet / brochure (181.0 TFLOPS FP16/BF16 dense) |
| Radeon RX 9070 16GB | 145.00 | 145.00 | — | 36.10 | 145.00 | FP16 | Matrix Core FP16 dense | AMD RX 9070 specifications |
| Radeon RX 7900 XTX 24GB | 122.80 | 122.80 | — | 61.40 | 122.80 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7900 XTX product page (FP16 Matrix 123 TFLOPS dense) |
| Radeon RX 7900 XT 20GB | 103.20 | 103.20 | — | 51.60 | 103.20 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7900 XT product page (FP16 Matrix 103 TFLOPS dense) |
| Radeon RX 9060 XT 16GB | 103.00 | 103.00 | — | 25.60 | 103.00 | FP16 | Matrix Core FP16 dense | AMD RX 9060 XT specifications |
| Radeon RX 7800 XT 16GB | 74.60 | 74.60 | — | 37.30 | 74.60 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7800 XT product page |
| Radeon RX 6950 XT 16GB | 47.31 | — | — | 23.65 | 47.31 | FP16 | Vector FP16 (packed math, 2:1) | AMD RX 6950 XT product page (47.31 TFLOPS FP16 vector) |
| Radeon RX 6900 XT 16GB | 46.10 | — | — | 23.00 | 46.10 | FP16 | Vector FP16 (packed math, 2:1) | AMD RX 6900 XT specifications |
| Radeon RX 6800 XT 16GB | 41.50 | — | — | 20.70 | 41.50 | FP16 | Vector FP16 (packed math, 2:1) | AMD RX 6800 XT specifications |
| Radeon RX 6800 16GB | 32.30 | — | — | 16.20 | 32.30 | FP16 | Vector FP16 (packed math, 2:1) | AMD RX 6800 specifications |
| Radeon VII 16GB | 27.70 | — | — | 13.80 | 27.70 | FP16 | Vector FP16 (packed math, 2:1) | AMD Radeon VII product page (27.7 TFLOPS FP16; older datasheet rounds 27.6) |
| Radeon Instinct MI50 16GB | 26.50 | — | — | 13.30 | 26.50 | FP16 | Vector FP16 (packed math, 2:1) | AMD MI50 datasheet; AMD CDNA whitepaper Table 1 (MI50 matrix FP16 256 FLOPS/clk/CU on vector units, 26.5 TFLOPS) |
| Radeon Instinct MI50 32GB | 26.50 | — | — | 13.30 | 26.50 | FP16 | Vector FP16 (packed math, 2:1) | AMD MI50 datasheet; AMD CDNA whitepaper Table 1 |
| Radeon Pro VII 16GB | 26.20 | — | — | 13.10 | 26.20 | FP16 | Vector FP16 (packed math, 2:1) | AMD Radeon Pro VII product page / datasheet (26.2 TFLOPS FP16; TPU computes 26.11) |

## Primary sources and cross-checks

**NVIDIA**
- P40 datasheet / whitepaper: FP32 11.76 TFLOPS; FP16 is the 1/64 vector rate (0.183 TFLOPS).
- V100 datasheet: 112 TFLOPS dense FP16 PCIe / 125 TFLOPS SXM2; FP32 15.7 TFLOPS (V100S 16.4); no BF16/TF32 tensor path.
- P100 PCIe datasheet: FP16 18.7 TFLOPS (2:1 vector), FP32 9.3 TFLOPS; no tensor cores.
- T4 datasheet + Turing whitepaper: 65 TFLOPS dense FP16 Tensor, FP32 8.1; no BF16/TF32 tensor sparsity (Turing predates structured sparsity).
- Turing RTX 2080 Ti / Quadro RTX / Titan RTX: dense FP16 Tensor 107.6 / 130.5 TFLOPS, FP32 13.4 / 16.3; no BF16/TF32 tensor path.
- A100 datasheet: FP16 312, BF16 312, TF32 156, FP32 19.5 TFLOPS (all dense; sparse FP16 is 624).
- Ampere workstation/datacenter A30/A40/A4000/A4500/A5000/A6000: dense FP16 165 / 149.7 / 76.7 / 94.6 / 111.1 / 154.8 TFLOPS; BF16 dense at the same rate; TF32 half; FP32 at 10.3 / 37.4 / 19.2 / 23.7 / 27.8 / 38.7 TFLOPS. Where NVIDIA datasheets quote “Tensor performance” with sparsity, the dense value is half.
- Ampere GeForce RTX 3090 / 3090 Ti: FP16 142.3 / 160 dense, BF16 71.2 / 80 and TF32 35.6 / 40 dense, FP32 35.6 / 40 (GA102 whitepaper).
- Ada Lovelace whitepaper: GeForce RTX 4060 Ti / 4070 Ti SUPER / 4080 / 4080 SUPER / 4090 dense FP16 88.1 / 176.4 / 194.9 / 208.9 / 330.3 TFLOPS; BF16 half, TF32 quarter, FP32 vector 22.1 / 44.1 / 48.7 / 52.2 / 82.6. Ada workstation/datacenter L4/L40S/RTX 6000 Ada: dense FP16 121 / 362.05 / 364.2 TFLOPS, BF16 121 / 362.05 / 364.2, TF32 60.5 / 181.025 / 182.1, FP32 30.3 / 91.6 / 91.1.
- RTX 2000 Ada datasheet/architecture: dense FP16 48, BF16 48, TF32 24, FP32 12 TFLOPS (derived from NVIDIA's sparse FP8 figure and Ada per-SM math).
- Blackwell GeForce whitepaper: RTX 5090 dense FP16 419.2 (FP16 accumulate), BF16 209.5, TF32 104.8, FP32 104.8; RTX 5080 225.1 / 112.55 / 56.275 / 56.3; RTX 5070 Ti 175.8 / 87.9 / 43.95 / 43.9; RTX 5060 Ti 94.8 / 47.4 / 23.7 / 23.7. BF16/TF32 dense are half/quarter of the FP16-accumulate row; FP16 remains the highest dense format.
- RTX 5090 D / D V2 (China): dense FP16 296.9, BF16 148.45, TF32 74.225, FP32 104.8 TFLOPS (reduced AI throughput vs RTX 5090; FP16 remains highest).
- RTX PRO Blackwell: RTX PRO 6000 96GB 500 dense FP16 / 500 BF16 / 250 TF32 / 125 FP32; PRO 6000D 84GB 385.2 / 385.2 / 192.6 / 96.3; PRO 5000 258 / 258 / 129 / 64.5; PRO 4500 210.9 / 210.9 / 105.45 / 52.7; PRO 4000 161.3 / 161.3 / 80.65 / 40.3 TFLOPS. FP16 wins/ties; sparse FP16 is 2x dense.
- L40S datasheet: dense FP16 362.05 TFLOPS (733 with sparsity); BF16 362.05, TF32 181.025, FP32 91.6.
- CMP 170HX (GA100, 70 SM): dense FP16/BF16 tensor ceiling 202.1 TFLOPS, TF32 101, FP32 12.63; theoretical 2:4 sparse FP16 would be 404 but we use dense; unlocked community measurements land around 160-193 TFLOPS FP16 tensor. Linux unlock required for full memory/compute.
- Tesla T10 (TU102, 3,584 shaders): dense FP16 Tensor 80 TFLOPS, FP32 10.0; no public NVIDIA datasheet (GPU-Z/TechPowerUp-consistent specs); no BF16/TF32 tensor path.

**AMD**
- MI50 datasheet and CDNA whitepaper: dense packed-vector FP16 **26.5 TFLOPS** (2:1 FP16:FP32), FP32 13.3; no matrix cores and no sparse FP16. The “2:1” is FP16:FP32, not 2:4 sparsity.
- Radeon VII / Radeon Pro VII: FP16 vector 27.7 / 26.2 TFLOPS, FP32 13.8 / 13.1; no matrix cores/sparse FP16.
- RX 6800 / 6800 XT / 6900 XT / 6950 XT (RDNA 2): vector FP16 32.3 / 41.5 / 46.1 / 47.31 TFLOPS, FP32 16.2 / 20.7 / 23.0 / 23.65; no matrix cores, no native BF16/TF32 matrix path.
- MI100 (CDNA 1): dense Matrix Core FP16 **184.6 TFLOPS**, BF16 92.3, FP32 23.1; the 92.3 figure is BF16, not FP16. No sparse FP16.
- MI210 (CDNA 2): dense Matrix Core FP16/BF16 181 TFLOPS, FP32 22.6.
- RDNA 3 RX 7800 XT / 7900 XT / 7900 XTX / Radeon PRO W7800 / W7900: dense FP16 Matrix 74.6 / 103.2 / 122.8 / 90.4 / 123 TFLOPS, BF16 Matrix at the same dense rate, FP32 vector 37.3 / 51.6 / 61.4 / 45.2 / 61.4, FP16 vector 37.3 / 51.6 / 61.4 / 45.2 / 61.4; no published sparse FP16 mode or TF32.
- RDNA 4 RX 9060 XT / RX 9070 / RX 9070 XT / Radeon AI PRO R9700: dense FP16 Matrix 103 / 145 / 195 / 191 TFLOPS (sparse 205 / 289 / 389 / 383), BF16 Matrix 103 / 145 / 195 / 191, FP32 vector 25.6 / 36.1 / 48.7 / 47.8, FP8 383 for R9700; FP16 wins/ties.

**Secondary / cross-checks**
TechPowerUp GPU database, HMC-Tech, Flopper.io, AMD product pages, NVIDIA whitepapers/datasheets, 170th Street CMP documentation and VRAMGlass product pages were used to cross-check VRAM, bandwidth, TDP, basis and dense-vs-sparse figures.

