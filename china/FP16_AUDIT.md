# FP16 dense compute audit — China Xianyu snapshot (45 cards)

**Snapshot:** 16 December 2026 · **Scope:** 43 ranked Xianyu cards + 2 reference-only modded cards

## 1. Rule used for every card

**Dense = no 2:4 structured sparsity.** Where a vendor publishes dense and sparse FP16 numbers, the dense number is used. Where NVIDIA publishes both FP16-accumulate and FP32-accumulate rates, the FP16-accumulate dense rate is used (and the FP32-accumulate/BF16 rate is noted). This mirrors the [eBay UK audit](https://github.com/ebby-s/local-gpu-analysis/blob/main/FP16_AUDIT.md); the China table below is self-contained and adds the China-market SKUs.

Key China-specific points:

- **MI100 is 184.6 TFLOPS dense FP16.** Some aggregators (including VRAMGlass's per-card `FP16 / BF16` column) print 92.3 TFLOPS; that is the BF16 Matrix Core rate. AMD's CDNA whitepaper and MI100 datasheet give FP16 Matrix = 184.6 TFLOPS and BF16 = 92.3 TFLOPS. This analysis uses 184.6.
- **CMP 170HX is 202 TFLOPS dense** at the GA100 arithmetic ceiling (70 SM × 2048 FP16 FLOPs/clk × 1.41 GHz = 202.1). This is the dense number, not sparsity; the theoretical 2:4 sparse rate would be 404 TFLOPS, which we do not use. Community measurements of unlocked cards land around 160-193 TFLOPS FP16 tensor, so 202 is an optimistic ceiling. The card was an ex-mining product and needs a Linux driver/compute unlock; the 202 figure does not reflect a stock locked card.
- **RTX 5090 D and 5090 D V2 are 296.9 TFLOPS dense FP16**, versus 419.2 on the RTX 5090; the D-series has reduced AI throughput for the China market. For the RTX 5090 we use the FP16-accumulate dense 419.2 (sparse 838.4; FP32-accumulate/BF16 dense 209.5).
- **RTX PRO Blackwell values are dense**: PRO 6000 96GB 500, PRO 6000D 84GB 385.2, PRO 5000 258, PRO 4500 210.9, PRO 4000 161.3 TFLOPS FP16-accumulate dense; sparse is 2x and the FP32-accumulate/BF16 dense rate is half.
- **Radeon AI PRO R9700 is 191 TFLOPS dense FP16 Matrix** (383 with structured sparsity), with 383 TFLOPS FP8 dense. **RX 9070 XT is 195 dense / 389 sparse; RX 9060 XT is 103 dense / 205 sparse.** RDNA 3 **W7800 90.4**, **W7900 123**, RX 7800 XT 74.6, RX 7900 XT 103.2 and RX 7900 XTX 122.8 are dense FP16 Matrix; AMD publishes no sparse FP16 figure for RDNA 3.
- **RTX 2080 Ti 22GB mod** keeps the base GPU's **107.6 TFLOPS dense** FP16 Tensor rate. Turing has no sparse FP16, no BF16 and no FP8. **RTX 4080 SUPER 32GB mod** is 208.9 dense (Ada), **RTX 4090D 48GB mod** is 294.3 dense (AD102, 14,592 cores), **RTX 3090 48GB ref** is 142 dense, **RTX 4090 48GB ref** is 330.3 dense.
- **Tesla T10 is 80 TFLOPS dense** (Turing TU102 cut-down; no sparse FP16). NVIDIA never published a T10 datasheet, so this comes from GPU-Z/TechPowerUp-consistent specs; the 403 GB/s, 16GB, 150W, 448 tensor cores and 3,584 shaders are consistent across independent databases.
- **V100 16GB and 32GB listings are mixed SXM2/PCIe.** The table uses the conservative 112 TFLOPS dense PCIe rate for both; SXM2 modules are 125 TFLOPS dense at 300W. Volta has no sparse FP16 and no BF16.
- **Tesla P40 is 0.183 TFLOPS** (1:64 FP16 vector rate), not a typo; P40 has no tensor cores.
- **MI50 32GB is 26.5 TFLOPS dense packed-vector FP16** (2:1 FP16:FP32), with no matrix cores and no sparse FP16. The "2:1" is FP16:FP32, not 2:4 sparsity.
- **MIG/partitioning caveat:** A100/A30-class cards can be partitioned; the full-card peak is shown here. Prices are whole-card medians.

## 2. NVIDIA cards in the China snapshot

| GPU | Used TFLOPS | Basis | Dense / sparse status | Verification source |
|---|---:|---|---|---|
| RTX PRO 6000 Blackwell 96GB | 500.00 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 500; sparse 1,000; FP32-accumulate/BF16 dense is 250. | NVIDIA RTX PRO 6000 Blackwell specifications via VRAMGlass |
| GeForce RTX 5090 32GB | 419.20 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 419.2; sparse 838.4; FP32-accumulate/BF16 dense is 209.5. | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 6000D 84GB | 385.20 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 385.2; sparse 770.5; FP32-accumulate/BF16 dense is 192.6. | NVIDIA RTX PRO 6000D specifications via VRAMGlass |
| RTX 6000 Ada 48GB | 364.20 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (728.4). | NVIDIA RTX 6000 Ada whitepaper |
| NVIDIA L40S 48GB | 362.05 | Tensor Core FP16 dense | Dense 362.05; NVIDIA headline 733 is with sparsity. | NVIDIA L40S datasheet/product page (362.05 TFLOPS dense | 733 TFLOPS with sparsity) |
| GeForce RTX 4090 24GB | 330.30 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (660.6). | NVIDIA Ada specs |
| GeForce RTX 4090 48GB (modded, reference only) | 330.30 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (660.6). Same GPU as RTX 4090. | NVIDIA RTX 4090 specifications; modded 48GB via gpuVRAM.cloud / supplier aggregation |
| NVIDIA A100 40GB PCIe | 312.00 | Tensor Core FP16 dense | Dense 312; sparse FP16 is 624. | NVIDIA A100 datasheet |
| NVIDIA A100 80GB PCIe | 312.00 | Tensor Core FP16 dense | Dense 312; sparse FP16 is 624. | NVIDIA A100 datasheet |
| GeForce RTX 5090 D 32GB | 296.90 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 296.9; China 5090 D has reduced AI throughput vs 5090 (419.2). | NVIDIA RTX 5090 D specifications via VRAMGlass |
| GeForce RTX 5090 D V2 24GB | 296.90 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 296.9; China 5090 D V2, 24GB. | NVIDIA RTX 5090 D V2 specifications via VRAMGlass |
| GeForce RTX 4090D 48GB (modded) | 294.30 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (588.5). AD102 with 14,592 cores. | NVIDIA RTX 4090D specifications (14,592 CUDA cores); modded 48GB via VRAMGlass |
| RTX PRO 5000 Blackwell 48GB | 258.00 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 258; sparse 516; FP32-accumulate/BF16 dense is 129. | NVIDIA RTX PRO 5000 Blackwell specifications via VRAMGlass |
| RTX PRO 5000 Blackwell 72GB | 258.00 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 258; sparse 516; FP32-accumulate/BF16 dense is 129. | NVIDIA RTX PRO 5000 Blackwell 72GB specifications via VRAMGlass |
| GeForce RTX 5080 16GB | 225.10 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 225.1; sparse 450.2; FP32-accumulate/BF16 dense is 112.6. | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 4500 Blackwell 32GB | 210.90 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 210.9; sparse 421.8; FP32-accumulate/BF16 dense is 105.4. | NVIDIA RTX PRO 4500 Blackwell specifications via VRAMGlass |
| GeForce RTX 4080 SUPER 32GB (modded) | 208.90 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (417.8). Same GPU as RTX 4080 SUPER. | NVIDIA RTX 4080 SUPER base specifications; modded 32GB capacity via VRAMGlass |
| CMP 170HX 40GB (modded) | 202.00 | Tensor Core FP16 dense | Dense tensor ceiling 202.1; theoretical 2:4 sparse rate 404 is not used here. Measured unlocked cards ~160-193. | NVIDIA CMP 170HX specs via VRAMGlass; 170th Street / CMP unlock documentation |
| CMP 170HX 64GB (modded) | 202.00 | Tensor Core FP16 dense | Dense tensor ceiling 202.1; theoretical 2:4 sparse rate 404 is not used here. Measured unlocked cards ~160-193. | NVIDIA CMP 170HX specs via VRAMGlass; 170th Street / CMP unlock documentation |
| GeForce RTX 4080 16GB | 194.90 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (389.8). | NVIDIA Ada specs |
| GeForce RTX 4070 Ti SUPER 16GB | 176.40 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (352.8). | NVIDIA Ada specs |
| GeForce RTX 5070 Ti 16GB | 175.80 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 175.8; sparse 351.5; FP32-accumulate/BF16 dense is 87.9. | NVIDIA Blackwell specs (VideoCardz/NVIDIA whitepaper table) |
| RTX PRO 4000 Blackwell 24GB | 161.30 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 161.3; sparse 322.5; FP32-accumulate/BF16 dense is 80.6. | NVIDIA RTX PRO 4000 Blackwell specifications via VRAMGlass |
| RTX A6000 48GB | 154.80 | Tensor Core FP16 dense | Dense 154.8; NVIDIA headline 309.7 is with sparsity; 2x dense from 77.4. | NVIDIA RTX A6000 datasheet / Ampere GA102 whitepaper |
| GeForce RTX 3090 24GB | 142.00 | Tensor Core FP16 dense | Dense; Ampere sparse FP16 is 2x (284.7). | NVIDIA RTX 3090 specifications |
| GeForce RTX 3090 48GB (modded, reference only) | 142.00 | Tensor Core FP16 dense | Dense; Ampere sparse FP16 is 2x (284.7). Same GPU as RTX 3090. | NVIDIA RTX 3090 specifications; modded 48GB via press/community reports and gpuVRAM.cloud |
| Tesla V100 16GB (SXM2/PCIe mix) | 112.00 | Tensor Core FP16 dense (PCIe rate) | Dense; Volta has no sparse FP16. 112 = V100 PCIe; SXM2 is 125. | NVIDIA V100 datasheet; VRAMGlass product page |
| Tesla V100 32GB (SXM2/PCIe mix) | 112.00 | Tensor Core FP16 dense (PCIe rate) | Dense; Volta has no sparse FP16. 112 = V100 PCIe; SXM2 is 125. | NVIDIA V100 datasheet; VRAMGlass product page |
| GeForce RTX 2080 Ti 22GB (modded) | 107.60 | Tensor Core FP16 dense (no sparsity) | Dense; Turing has no sparse FP16. Same GPU as RTX 2080 Ti. | NVIDIA RTX 2080 Ti base specifications; modded 22GB capacity via VRAMGlass / gpuVRAM |
| GeForce RTX 5060 Ti 16GB | 94.80 | Tensor Core FP16 dense (FP16 accumulate) | Dense FP16-accumulate 94.8; sparse 189.6; FP32-accumulate/BF16 dense is 47.4. | NVIDIA Blackwell architecture (36 SM x 2572 MHz x 1024 = 94.8 TFLOPS FP16 dense); TechPowerUp lists 94.81 |
| GeForce RTX 4060 Ti 16GB | 88.10 | Tensor Core FP16 dense | Dense; Ada sparse FP16 is 2x (176.2). | NVIDIA Ada specs / RTX 4060 Ti datasheet |
| Tesla T10 16GB | 80.00 | Tensor Core FP16 dense (no sparsity) | Dense; Turing has no sparse FP16. | TechPowerUp GPU database / GPU-Z readings; NVIDIA published no T10 datasheet |
| Tesla P40 24GB | 0.18 | Vector FP16 (1:64 rate) | Dense vector at the 1:64 FP16 rate; no tensor cores, no sparsity. | NVIDIA P40 datasheet / Pascal whitepaper |

## 3. AMD cards in the China snapshot

| GPU | Used TFLOPS | Basis | Dense / sparse status | Verification source |
|---|---:|---|---|---|
| Radeon RX 9070 XT 16GB | 195.00 | Matrix Core FP16 dense | Dense FP16 Matrix 195; sparse 389. | AMD RX 9070 XT specifications |
| Radeon AI PRO R9700 32GB | 191.00 | FP16 Matrix dense (383 sparse) | Dense FP16 Matrix 191; sparse 383; FP8 383 dense. | AMD Radeon AI PRO R9700 product page (191 TFLOPS FP16 dense, 383 sparse) |
| Radeon Instinct MI100 32GB | 184.60 | Matrix Core FP16 dense | Dense Matrix Core FP16 184.6; the 92.3 figure is BF16, not FP16. | AMD Instinct MI100 datasheet / ROCm microarchitecture docs (184.6 TFLOPS FP16 dense) |
| Radeon Instinct MI210 64GB | 181.00 | Matrix Core FP16 dense | Dense Matrix Core FP16 181; BF16 also 181. | AMD Instinct MI210 datasheet / brochure (181.0 TFLOPS FP16/BF16 dense) |
| Radeon PRO W7900 48GB | 123.00 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 123; RDNA 3 has no published sparse FP16 mode. | AMD Radeon PRO W7900 product page (123 TFLOPS FP16 matrix) |
| Radeon RX 7900 XTX 24GB | 122.80 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 122.8 (vector 61.4); RDNA 3 sparse FP16 not published. | AMD RX 7900 XTX product page (FP16 Matrix 123 TFLOPS dense) |
| Radeon RX 7900 XT 20GB | 103.20 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 103.2 (vector 51.6); RDNA 3 sparse FP16 not published. | AMD RX 7900 XT product page (FP16 Matrix 103 TFLOPS dense) |
| Radeon RX 9060 XT 16GB | 103.00 | Matrix Core FP16 dense | Dense FP16 Matrix 103; sparse 205. | AMD RX 9060 XT specifications |
| Radeon PRO W7800 32GB | 90.40 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 90.4; RDNA 3 has no published sparse FP16 mode. | AMD Radeon PRO W7800 product page (90.4 TFLOPS FP16 matrix) |
| Radeon RX 7800 XT 16GB | 74.60 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 74.6 (vector 37.3); RDNA 3 sparse FP16 not published. | AMD RX 7800 XT product page |
| Radeon RX 6950 XT 16GB | 47.31 | Vector FP16 (packed math, 2:1) | Dense packed FP16 vector 47.31 (2:1); no matrix cores, no sparse FP16. | AMD RX 6950 XT product page (47.31 TFLOPS FP16 vector) |
| Radeon Instinct MI50 32GB | 26.50 | Vector FP16 (packed math, 2:1) | Dense packed FP16 vector (2:1); no matrix cores, no sparse FP16. | AMD MI50 datasheet; AMD CDNA whitepaper Table 1 |

## 4. Changes / clarifications relative to the aggregator's raw spec column

1. **MI100:** corrected from the aggregator's 92.3 to **184.6 TFLOPS dense FP16**; 92.3 is BF16.
2. **RTX 3090:** the aggregator prints 142.3 and this snapshot uses the audited **142.0** dense; the difference (0.2%) is rounding and does not affect rankings.
3. **RTX 5090:** the aggregator prints 419.0 and this snapshot uses **419.2** (FP16-accumulate dense from the Blackwell whitepaper); again rounding.
4. **RTX 4090:** 330.3 dense; **RTX 4090D 48GB mod:** 294.3 dense; **RTX 4080 SUPER 32GB mod:** 208.9 dense; all are dense, not sparse.
5. **V100 16/32GB:** aggregator uses 112 TFLOPS and 250W (the V100 PCIe figures) for both products. This snapshot keeps 112 as the conservative figure because listings mix SXM2 and PCIe; SXM2 is 125 TFLOPS at 300W. A buyer paying SXM2 prices and adding an adapter gets more compute than the table shows.
6. **CMP 170HX:** 202 is a dense tensor ceiling, not a measured or stock result; the theoretical 2:4 sparse rate would be 404; community measurements after unlock are roughly 160-193 TFLOPS. Treated as 202 for comparability, with the caveat that the card needs a Linux unlock.
7. **RTX 2080 Ti 22GB mod, RTX 4080 SUPER 32GB mod, RTX 4090D 48GB mod, RTX 3090 48GB ref and RTX 4090 48GB ref:** memory modification changes capacity/board layout but not the GPU's FP16 dense peak; values use the base GPU's audited dense rate.
8. **P40, MI50, RX 6950 XT, RDNA 3/4** are unchanged in magnitude from the UK audit except that the China table uses the same dense values and adds W7800, W7900 and R9700.

## 5. Primary sources

**AMD**

- MI50 datasheet and AMD CDNA whitepaper (MI100 MI50 comparison table): https://www.amd.com/system/files/documents/radeon-instinct-mi50-datasheet.pdf and https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/white-papers/amd-cdna-white-paper.pdf
- MI100 product page / ROCm microarchitecture docs (FP16 184.6, BF16 92.3): https://www.amd.com/en/products/accelerators/instinct/mi100.html
- MI210 product page / brochure (181 TFLOPS FP16/BF16 dense): https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html
- Radeon AI PRO R9700 product page (191 TFLOPS FP16 dense, 383 sparse, 383 FP8 dense): https://www.amd.com/en/products/graphics/workstations/radeon-ai-pro/ai-9000-series/amd-radeon-ai-pro-r9700.html
- Radeon PRO W7800 / W7900 product pages (90.4 / 123 TFLOPS FP16 Matrix): https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7800.html and https://www.amd.com/en/products/graphics/workstations/radeon-pro/w7900.html
- RX 7800 XT / RX 7900 XT / RX 7900 XTX product pages (74.6 / 103 / 123 TFLOPS FP16 Matrix dense)
- RX 9060 XT / RX 9070 XT product pages (103 / 195 dense; 205 / 389 sparse)
- RX 6950 XT product page (47.31 TFLOPS FP16 vector)

**NVIDIA**

- RTX 5090 / 5090 D / 5090 D V2: NVIDIA Blackwell whitepaper and China 5090 D specifications (via VRAMGlass); 5090 dense FP16-accumulate 419.2, 5090 D / D V2 296.9
- RTX PRO 6000 Blackwell / PRO 6000D / PRO 5000 / PRO 4500 / PRO 4000: NVIDIA RTX PRO Blackwell specifications (via VRAMGlass): 500 / 385.2 / 258 / 210.9 / 161.3 TFLOPS dense FP16-accumulate; sparse 2x
- RTX 4090 / 4090D / 4080 SUPER / 4070 Ti SUPER / 4060 Ti / 5060 Ti / 5070 Ti / 5080: NVIDIA Ada and Blackwell whitepapers/specifications
- RTX 2080 Ti: NVIDIA Turing architecture whitepaper / RTX 2080 Ti specifications (107.6 TFLOPS dense FP16 Tensor, no sparse FP16)
- V100: NVIDIA Tesla V100 datasheet (112 TFLOPS PCIe, 125 TFLOPS SXM2 dense)
- P40: NVIDIA Tesla P40 datasheet (0.183 TFLOPS FP16 at 1:64 rate)
- A100 40GB / 80GB: NVIDIA A100 datasheet (312 TFLOPS dense FP16, 624 sparse)
- CMP 170HX: NVIDIA CMP 170HX specifications; 170th Street / CMP documentation (70 SM, 4,480 CUDA, 280 tensor cores, 202.1 TFLOPS arithmetic ceiling; measured unlocked 160-193 TFLOPS)
- Tesla T10: TechPowerUp GPU database and GPU-Z readings (3,584 shaders, 448 tensor cores, 403.2 GB/s, 80 TFLOPS dense); NVIDIA published no datasheet
- L40S: NVIDIA L40S datasheet (362.05 TFLOPS dense; 733 sparse)
- RTX A6000: NVIDIA RTX A6000 datasheet / Ampere GA102 whitepaper (154.8 TFLOPS dense; 309.7 sparse)
- RTX 6000 Ada: NVIDIA Ada Lovelace whitepaper (364.2 TFLOPS dense; 728.4 sparse)

**Secondary / cross-checks**

- TechPowerUp GPU database, HMC-Tech, Flopper.io, 170th Street CMP documentation, and VRAMGlass product pages were used to cross-check memory capacity, bandwidth, TDP and FP16 basis. The actual price and n for each card come from VRAMGlass's Xianyu median (16 Dec 2026 snapshot) or, for the two reference-only mods, the sources documented in `REPORT.md`.

