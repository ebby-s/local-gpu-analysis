# Peak dense compute audit — Xianyu China snapshot (45 cards)

**File name kept as `FP16_AUDIT.md` for continuity; the metric now covers FP16, BF16, TF32 and FP32.**

## Rule used for every card

For each GPU, the analysis uses the **highest dense compute among FP16, BF16, TF32 and FP32**. Dense means **no 2:4 structured sparsity**; where a vendor publishes dense and sparse pairs, the dense number is used. Ties keep FP16 (priority FP16 > BF16 > TF32 > FP32). Where NVIDIA distinguishes accumulate precision, the FP16-accumulate dense rate is used for the FP16 candidate; BF16/TF32/FP32 are compared at their own dense rates. Unsupported/unpublished formats are left blank (`—`).

**Result of the rule in this snapshot:** FP16 is the highest dense format for every card **except the Tesla P40**, where **FP32 11.76 TFLOPS** is selected instead of its 0.183 TFLOPS FP16 rate (1/64 of FP32). The selected value, format and basis are carried into every ratio, chart, notebook hover and balanced score.

The China analysis includes 43 ranked cards and 2 reference-only modded cards. China-specific points: MI100 is 184.6 TFLOPS dense FP16 (92.3 is BF16); CMP 170HX is 202 TFLOPS dense at the GA100 arithmetic ceiling (measured unlocked cards ~160-193, theoretical sparse 404 not used); RTX 5090 D / D V2 are 296.9 TFLOPS dense FP16 versus 419.2 for the RTX 5090; RTX PRO Blackwell values are dense FP16-accumulate; R9700 is 191 TFLOPS dense FP16 Matrix (383 sparse); and the Tesla P40 is scored on FP32 11.76 TFLOPS rather than FP16 0.183 TFLOPS.

## Per-card table (TFLOPS, dense)

| GPU | FP16 | BF16 | TF32 | FP32 | Selected peak | Format | Basis of selected peak | Verification source |
|---|---:|---:|---:|---:|---:|---|---|---|
| RTX PRO 6000 Blackwell 96GB | 500.00 | 500.00 | 250.00 | 125.00 | 500.00 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 6000 Blackwell specifications via VRAMGlass |
| GeForce RTX 5090 32GB | 419.20 | 209.50 | 104.80 | 104.80 | 419.20 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 6000D 84GB | 385.20 | 385.20 | 192.60 | 96.30 | 385.20 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 6000D specifications via VRAMGlass |
| RTX 6000 Ada 48GB | 364.20 | 364.20 | 182.10 | 91.10 | 364.20 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 6000 Ada whitepaper |
| NVIDIA L40S 48GB | 362.05 | 362.05 | 181.03 | 91.60 | 362.05 | FP16 | Tensor Core FP16 dense | NVIDIA L40S datasheet/product page (362.05 TFLOPS dense | 733 TFLOPS with sparsity) |
| GeForce RTX 4090 24GB | 330.30 | 165.15 | 82.58 | 82.60 | 330.30 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 4090 48GB (modded, reference only) | 330.30 | 165.15 | 82.58 | 82.60 | 330.30 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 4090 specifications; modded 48GB via gpuVRAM.cloud / supplier aggregation |
| NVIDIA A100 40GB PCIe | 312.00 | 312.00 | 156.00 | 19.50 | 312.00 | FP16 | Tensor Core FP16 dense | NVIDIA A100 datasheet |
| NVIDIA A100 80GB PCIe | 312.00 | 312.00 | 156.00 | 19.50 | 312.00 | FP16 | Tensor Core FP16 dense | NVIDIA A100 datasheet |
| GeForce RTX 5090 D 32GB | 296.90 | 148.45 | 74.22 | 104.80 | 296.90 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX 5090 D specifications via VRAMGlass |
| GeForce RTX 5090 D V2 24GB | 296.90 | 148.45 | 74.22 | 104.80 | 296.90 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX 5090 D V2 specifications via VRAMGlass |
| GeForce RTX 4090D 48GB (modded) | 294.30 | 147.15 | 73.58 | 73.60 | 294.30 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 4090D specifications (14,592 CUDA cores); modded 48GB via VRAMGlass |
| RTX PRO 5000 Blackwell 48GB | 258.00 | 258.00 | 129.00 | 64.50 | 258.00 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 5000 Blackwell specifications via VRAMGlass |
| RTX PRO 5000 Blackwell 72GB | 258.00 | 258.00 | 129.00 | 64.50 | 258.00 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 5000 Blackwell 72GB specifications via VRAMGlass |
| GeForce RTX 5080 16GB | 225.10 | 112.55 | 56.27 | 56.30 | 225.10 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 4500 Blackwell 32GB | 210.90 | 210.90 | 105.45 | 52.70 | 210.90 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 4500 Blackwell specifications via VRAMGlass |
| GeForce RTX 4080 SUPER 32GB (modded) | 208.90 | 104.45 | 52.23 | 52.20 | 208.90 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 4080 SUPER base specifications; modded 32GB capacity via VRAMGlass |
| CMP 170HX 40GB (modded) | 202.00 | 202.00 | 101.00 | 12.63 | 202.00 | FP16 | Tensor Core FP16 dense | NVIDIA CMP 170HX specs via VRAMGlass; 170th Street / CMP unlock documentation |
| CMP 170HX 64GB (modded) | 202.00 | 202.00 | 101.00 | 12.63 | 202.00 | FP16 | Tensor Core FP16 dense | NVIDIA CMP 170HX specs via VRAMGlass; 170th Street / CMP unlock documentation |
| GeForce RTX 4080 16GB | 194.90 | 97.45 | 48.73 | 48.70 | 194.90 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 4070 Ti SUPER 16GB | 176.40 | 88.20 | 44.10 | 44.10 | 176.40 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs |
| GeForce RTX 5070 Ti 16GB | 175.80 | 87.90 | 43.95 | 43.90 | 175.80 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 4000 Blackwell 24GB | 161.30 | 161.30 | 80.65 | 40.30 | 161.30 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA RTX PRO 4000 Blackwell specifications via VRAMGlass |
| RTX A6000 48GB | 154.80 | 154.80 | 77.40 | 38.70 | 154.80 | FP16 | Tensor Core FP16 dense | NVIDIA RTX A6000 datasheet / Ampere GA102 whitepaper |
| GeForce RTX 3090 24GB | 142.00 | 71.20 | 35.60 | 35.60 | 142.00 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 3090 specifications |
| GeForce RTX 3090 48GB (modded, reference only) | 142.00 | 71.20 | 35.60 | 35.60 | 142.00 | FP16 | Tensor Core FP16 dense | NVIDIA RTX 3090 specifications; modded 48GB via press/community reports and gpuVRAM.cloud |
| Tesla V100 16GB (SXM2/PCIe mix) | 112.00 | — | — | 15.70 | 112.00 | FP16 | Tensor Core FP16 dense (PCIe rate) | NVIDIA V100 datasheet; VRAMGlass product page |
| Tesla V100 32GB (SXM2/PCIe mix) | 112.00 | — | — | 15.70 | 112.00 | FP16 | Tensor Core FP16 dense (PCIe rate) | NVIDIA V100 datasheet; VRAMGlass product page |
| GeForce RTX 2080 Ti 22GB (modded) | 107.60 | — | — | 13.40 | 107.60 | FP16 | Tensor Core FP16 dense (no sparsity) | NVIDIA RTX 2080 Ti base specifications; modded 22GB capacity via VRAMGlass / gpuVRAM |
| GeForce RTX 5060 Ti 16GB | 94.80 | 47.40 | 23.70 | 23.70 | 94.80 | FP16 | Tensor Core FP16 dense (FP16 accumulate) | NVIDIA Blackwell architecture (36 SM x 2572 MHz x 1024 = 94.8 TFLOPS FP16 dense); TechPowerUp lists 94.81 |
| GeForce RTX 4060 Ti 16GB | 88.10 | 44.05 | 22.02 | 22.10 | 88.10 | FP16 | Tensor Core FP16 dense | NVIDIA Ada specs / RTX 4060 Ti datasheet |
| Tesla T10 16GB | 80.00 | — | — | 10.00 | 80.00 | FP16 | Tensor Core FP16 dense (no sparsity) | TechPowerUp GPU database / GPU-Z readings; NVIDIA published no T10 datasheet |
| Tesla P40 24GB | 0.18 | — | — | 11.76 | 11.76 | FP32 | FP32 vector (CUDA/stream processors) | NVIDIA P40 datasheet / Pascal whitepaper |
| Radeon RX 9070 XT 16GB | 195.00 | 195.00 | — | 48.70 | 195.00 | FP16 | Matrix Core FP16 dense | AMD RX 9070 XT specifications |
| Radeon AI PRO R9700 32GB | 191.00 | 191.00 | — | 47.80 | 191.00 | FP16 | FP16 Matrix dense (383 sparse) | AMD Radeon AI PRO R9700 product page (191 TFLOPS FP16 dense, 383 sparse) |
| Radeon Instinct MI100 32GB | 184.60 | 92.30 | — | 23.10 | 184.60 | FP16 | Matrix Core FP16 dense | AMD Instinct MI100 datasheet / ROCm microarchitecture docs (184.6 TFLOPS FP16 dense) |
| Radeon Instinct MI210 64GB | 181.00 | 181.00 | — | 22.60 | 181.00 | FP16 | Matrix Core FP16 dense | AMD Instinct MI210 datasheet / brochure (181.0 TFLOPS FP16/BF16 dense) |
| Radeon PRO W7900 48GB | 123.00 | 123.00 | — | 61.40 | 123.00 | FP16 | FP16 Matrix (WMMA), dense | AMD Radeon PRO W7900 product page (123 TFLOPS FP16 matrix) |
| Radeon RX 7900 XTX 24GB | 122.80 | 122.80 | — | 61.40 | 122.80 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7900 XTX product page (FP16 Matrix 123 TFLOPS dense) |
| Radeon RX 7900 XT 20GB | 103.20 | 103.20 | — | 51.60 | 103.20 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7900 XT product page (FP16 Matrix 103 TFLOPS dense) |
| Radeon RX 9060 XT 16GB | 103.00 | 103.00 | — | 25.60 | 103.00 | FP16 | Matrix Core FP16 dense | AMD RX 9060 XT specifications |
| Radeon PRO W7800 32GB | 90.40 | 90.40 | — | 45.20 | 90.40 | FP16 | FP16 Matrix (WMMA), dense | AMD Radeon PRO W7800 product page (90.4 TFLOPS FP16 matrix) |
| Radeon RX 7800 XT 16GB | 74.60 | 74.60 | — | 37.30 | 74.60 | FP16 | FP16 Matrix (WMMA), dense | AMD RX 7800 XT product page |
| Radeon RX 6950 XT 16GB | 47.31 | — | — | 23.65 | 47.31 | FP16 | Vector FP16 (packed math, 2:1) | AMD RX 6950 XT product page (47.31 TFLOPS FP16 vector) |
| Radeon Instinct MI50 32GB | 26.50 | — | — | 13.30 | 26.50 | FP16 | Vector FP16 (packed math, 2:1) | AMD MI50 datasheet; AMD CDNA whitepaper Table 1 |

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

