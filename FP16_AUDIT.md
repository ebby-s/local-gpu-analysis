# FP16 dense compute audit (MI50 and all other cards)

**Question:** Is the AMD Instinct MI50's 26.5 TFLOPS FP16 figure dense, or is it a sparsity figure?

**Answer: 26.5 TFLOPS is dense.** It is **packed FP16 vector math** on the 60 Vega 20 compute units, at **2× the 13.3 TFLOPS FP32 rate**. The MI50 has **no matrix cores** and **no sparse-FP16 hardware**. The "2:1" you may have seen is the FP16:FP32 throughput ratio, **not 2:4 structural sparsity**.

---

## 1. Why the MI50 number is dense

AMD's own documents:

- **MI50 datasheet:** "Delivering up to 26.5 TFLOPS of native half-precision (FP16) or up to 13.3 TFLOPS single-precision (FP32) peak floating point performance … 16GB or 32GB HBM2."
- **AMD CDNA architecture whitepaper, Table 1:** compares MI100 and MI50:

| Computation | MI100 CU (FLOPS/clk/CU) | MI50 CU (FLOPS/clk/CU) | MI100 peak | MI50 peak |
|---|---:|---:|---:|---:|
| Matrix FP16 | 1,024 | **256\*** | 184.6 TFLOPS | **26.5 TFLOPS** |
| Matrix BF16 | 512 | N/A | 92.3 TFLOPS | N/A |
| Matrix FP32 | 256 | 128 | 46.1 TFLOPS | 13.3 TFLOPS |
| Vector FP32 | 128 | 128 | 23.1 TFLOPS | 13.3 TFLOPS |
| Vector FP64 | 64 | 64 | 11.5 TFLOPS | 6.6 TFLOPS |

  Footnote: **"\* MI50 does not have specialized hardware and performs matrix operations on the vector execution units."**
- **AMD press release arithmetic:** for MI50/MI60, multiply engine clock × CUs × stream processors × **4 FLOPS/clock for FP16** (vs 2 FLOPS/clock for FP32):
  `60 CUs × 64 SP/CU × 4 FP16 FLOPs/clk × 1.725 GHz = 26.5 TFLOPS`.
  That is a dense packed-math calculation (two packed FP16 FMAs, i.e. 4 FLOPs per lane per clock), with no zero-skipping or 2:4 sparsity.

**Where "2:1" and "sparsity" get confused:**

- **2:1 FP16:FP32** on Vega/MI50 means FP16 runs at twice the FP32 rate through **Rapid Packed Math / packed FP16**. It is a *dense* throughput ratio.
- **2:4 sparsity** is a different feature: two non-zero values out of every four, introduced later (NVIDIA Ampere in 2020; AMD RDNA 4 / CDNA 3-era matrix hardware). Sparse marketing figures are 2× the dense figure. MI50 predates that and has no sparse FP16 mode.
- MI50's 53.6 TOPS INT8 is likewise packed vector math, not matrix-core or sparse throughput.

So the report's **26.5 TFLOPS for MI50 16GB and MI50 32GB is the correct dense FP16 peak** and is labelled "Vector FP16 (packed math, 2:1)".

---

## 2. Audit of every card in the comparison

Rule used throughout: **dense = no 2:4 sparsity**. Where a vendor publishes both dense and sparse FP16, the dense number is used. Where NVIDIA distinguishes FP16-accumulate vs FP32-accumulate, the **FP16-accumulate dense** rate is used (stated in the basis column). All 51 spec'd SKUs are listed below; numbers are TFLOPS.

### NVIDIA

| GPU | Value used | Basis | Vendor dense / sparse status | Verification source |
|---|---:|---|---|---|
| Tesla P40 24GB | 0.183 | Vector FP16 (1:64) | Dense vector rate; no tensor cores, no sparsity | NVIDIA P40 datasheet/whitepaper: FP32 11.76; FP16 = 1/64 |
| Tesla P100 PCIe 16GB | 18.7 | Vector FP16 (2:1) | Dense; no tensor cores, no sparsity | NVIDIA P100 PCIe datasheet |
| Tesla V100 SXM2 16GB | 125 | Tensor Core FP16 dense | Dense; Volta has no sparse FP16 | NVIDIA V100 datasheet |
| Tesla V100 PCIe 16GB | 112 | Tensor Core FP16 dense | Dense; Volta has no sparse FP16 | NVIDIA V100 datasheet |
| Tesla V100 SXM2 32GB | 125 | Tensor Core FP16 dense | Dense; Volta has no sparse FP16 | NVIDIA V100 datasheet |
| Tesla V100 PCIe 32GB | 112 | Tensor Core FP16 dense | Dense; Volta has no sparse FP16 | NVIDIA V100 datasheet |
| Tesla V100S PCIe 32GB | 130 | Tensor Core FP16 dense | Dense; Volta has no sparse FP16 | NVIDIA V100 datasheet |
| Tesla T4 16GB | 65 | Tensor Core FP16 dense | Dense; Turing predates structured sparsity | NVIDIA T4 datasheet + Turing whitepaper (65 FP16 Tensor with FP16 or FP32 accumulate) |
| Quadro RTX 6000 24GB | 130.5 | Tensor Core FP16 dense | Dense; Turing has no sparse FP16 | NVIDIA Turing whitepaper / Quadro RTX 6000 datasheet (130.5) |
| Quadro RTX 8000 48GB | 130.5 | Tensor Core FP16 dense | Dense; Turing has no sparse FP16 | NVIDIA Turing whitepaper / Quadro RTX 8000 datasheet (130.5) |
| Titan RTX 24GB | 130.5 | Tensor Core FP16 dense | Dense; Turing has no sparse FP16 | NVIDIA Turing whitepaper / GA102 whitepaper (130.5) |
| RTX A4000 16GB | 76.7 | Tensor Core FP16 dense | NVIDIA headline 153.4 is **with sparsity**; dense = 76.7 | NVIDIA linecard/datasheet footnote + HMC/TPU (76.68 dense, 153.4 sparse) |
| RTX A4500 20GB | 94.6 | Tensor Core FP16 dense | NVIDIA headline 189.2 is **with sparsity**; dense = 94.6 | NVIDIA A4500 datasheet footnote (189.2 sparse; dense = 94.6) |
| RTX A5000 24GB | 111.1 | Tensor Core FP16 dense | NVIDIA headline 222.2 is **with sparsity**; dense = 111.1 | NVIDIA A5000 datasheet footnote + HMC (111.1 dense, 222.2 sparse) |
| RTX A6000 48GB | 154.8 | Tensor Core FP16 dense | NVIDIA headline 309.7 is **with sparsity**; dense = 154.8 | NVIDIA GA102 whitepaper Table 3 + TPU (154.8 dense, 309.7 sparse) |
| RTX 2000 Ada 16GB | 48.0 | Tensor Core FP16 dense (FP16 acc) | Derived: NVIDIA publishes 191.9 FP8 **with sparsity** → FP8 dense 95.95 → FP16 dense 48.0 (sparse 96) | NVIDIA RTX 2000 Ada datasheet/product page (191.9 FP8 sparse); Ada per-SM math: 22 SM × 2.13 GHz × 1024 = 47.97; GetDeploying lists 48 dense / 96 sparse |
| RTX 6000 Ada 48GB | 364.2 | Tensor Core FP16 dense (FP16 acc) | Dense; NVIDIA lists 364.2 / 728.4 with sparsity | NVIDIA Ada Lovelace whitepaper Table 2 |
| NVIDIA L4 24GB | 121 | Tensor Core FP16 dense (FP16 acc) | Dense; NVIDIA headline 242.5 is with sparsity | NVIDIA L4 datasheet/product page (121 dense / 242 sparse) |
| NVIDIA L40S 48GB | 362.05 | Tensor Core FP16 dense (FP16 acc) | Dense; NVIDIA lists 362.05 dense / 733 with sparsity | NVIDIA L40S datasheet/product page |
| RTX 3090 24GB | 142 | Tensor Core FP16 dense | Dense 142; sparse 284 | NVIDIA GA102 whitepaper |
| RTX 3090 Ti 24GB | 160 | Tensor Core FP16 dense | Dense 160; sparse 320 | NVIDIA RTX 3090 Ti specifications |
| RTX 4060 Ti 16GB | 88.1 | Tensor Core FP16 dense | Dense 88.1; sparse 176.2 | NVIDIA Ada specs / TPU (88.1 dense) |
| RTX 4070 Ti SUPER 16GB | 176.4 | Tensor Core FP16 dense | Dense 176.4; sparse 352.8 | NVIDIA Ada specs / TPU |
| RTX 4080 16GB | 194.9 | Tensor Core FP16 dense | Dense 194.9; sparse 389.8 | NVIDIA Ada specs |
| RTX 4080 SUPER 16GB | 208.9 | Tensor Core FP16 dense | Dense 208.9; sparse 417.8 | NVIDIA Ada specs |
| RTX 4090 24GB | 330.3 | Tensor Core FP16 dense | Dense 330.3; sparse 660.6 | NVIDIA Ada whitepaper / specs |
| RTX 5060 Ti 16GB | 94.8 | Tensor Core FP16 dense (FP16 acc) | Dense 94.8; sparse 189.6 | Blackwell architecture / TPU (94.81 dense) |
| RTX 5070 Ti 16GB | 175.8 | Tensor Core FP16 dense (FP16 acc) | Dense 175.8; sparse 351.5 | NVIDIA Blackwell whitepaper (first number dense) |
| RTX 5080 16GB | 225.1 | Tensor Core FP16 dense (FP16 acc) | Dense 225.1; sparse 450.2 | NVIDIA Blackwell whitepaper (first number dense) |
| RTX 5090 32GB | 419.2 | Tensor Core FP16 dense (FP16 acc) | Dense 419.2 with FP16 accumulate; sparse 838.4; **FP32-accumulate dense is 209.5** | NVIDIA Blackwell whitepaper (419/838 FP16 acc; 209.5/419 FP32 acc) |
| NVIDIA A30 24GB | 165 | Tensor Core FP16 dense | Dense 165; sparse 330 | NVIDIA A30 datasheet |
| NVIDIA A40 48GB | 149.7 | Tensor Core FP16 dense | Dense 149.7; sparse 299.4 | NVIDIA GA102 whitepaper Table 3 / A40 datasheet |
| NVIDIA A100 40GB PCIe | 312 | Tensor Core FP16 dense | Dense 312; sparse 624 | NVIDIA A100 datasheet |
| NVIDIA A100 80GB PCIe | 312 | Tensor Core FP16 dense | Dense 312; sparse 624 | NVIDIA A100 datasheet |

### AMD

| GPU | Value used | Basis | Vendor dense / sparse status | Verification source |
|---|---:|---|---|---|
| Radeon Instinct MI50 16GB | **26.5** | Vector FP16 (packed math, 2:1) | **Dense** packed vector math; no matrix cores, no sparse FP16 | AMD MI50 datasheet; AMD CDNA whitepaper Table 1 (MI50 256 FLOPS/clk/CU on vector units, 26.5) |
| Radeon Instinct MI50 32GB | **26.5** | Vector FP16 (packed math, 2:1) | **Dense** packed vector math; no matrix cores, no sparse FP16 | Same as MI50 16GB |
| Radeon VII 16GB | 27.7 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD Radeon VII specifications (27.7) |
| Radeon Pro VII 16GB | 26.2 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD Radeon Pro VII product page (26.2; TPU computes 26.11) |
| Radeon Instinct MI100 32GB | 184.6 | Matrix Core FP16 dense | Dense matrix FP16; no sparse FP16 published | AMD MI100 datasheet / ROCm MI100 microarchitecture table (184.6) |
| Radeon Instinct MI210 64GB | 181.0 | Matrix Core FP16 dense | Dense matrix FP16/BF16; no sparse FP16 published | AMD MI210 datasheet/brochure (181.0) |
| Radeon RX 6800 16GB | 32.3 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD RX 6800 product page (32.33) |
| Radeon RX 6800 XT 16GB | 41.5 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD RX 6800 XT product page (41.47) |
| Radeon RX 6900 XT 16GB | 46.1 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD RX 6900 XT product page (46.08) |
| Radeon RX 6950 XT 16GB | 47.31 | Vector FP16 (packed math, 2:1) | Dense packed vector math; no matrix cores, no sparse FP16 | AMD RX 6950 XT product page (47.31) |
| Radeon RX 7800 XT 16GB | 74.6 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix 74.6 (vector FP16 37.3); no sparse FP16 figure on AMD page | AMD RX 7800 XT product page |
| Radeon RX 7900 XT 20GB | 103.2 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix ~103 (vector FP16 51.6); no sparse FP16 figure on AMD page | AMD RX 7900 XT product page (103) |
| Radeon RX 7900 XTX 24GB | 122.8 | FP16 Matrix (WMMA), dense | Dense FP16 Matrix ~123 (vector FP16 61.4); no sparse FP16 figure on AMD page | AMD RX 7900 XTX product page (123) |
| Radeon RX 9060 XT 16GB | 103 | FP16 Matrix, dense | Dense 103; sparse 205 | AMD RX 9060 XT product page |
| Radeon RX 9070 16GB | 145 | FP16 Matrix, dense | Dense 145; sparse 289 | AMD RX 9070 product page |
| Radeon RX 9070 XT 16GB | 195 | FP16 Matrix, dense | Dense 195; sparse 389 | AMD RX 9070 XT product page |

**Note on A4500:** NVIDIA's datasheet shows "Tensor performance 189.2 TFLOPS" with footnote "using the new sparsity feature", so the dense figure is 94.6. HMC's page rounds FP32 to 22.36 TFLOPS / 89.46 dense for a lower boost clock; NVIDIA's own 23.7 TFLOPS FP32 / 189.2 sparse implies 94.6 dense. The 94.6 figure is used consistently with NVIDIA's datasheet.

---

## 3. Changes / clarifications made after this audit

1. **MI50 16GB and 32GB:** value unchanged at **26.5 TFLOPS dense**; notes and basis now explicitly say *dense packed vector, no sparsity*.
2. **RX 6950 XT:** corrected from 47.4 to **47.31 TFLOPS** (AMD product page). Effect on price/performance is negligible.
3. **RX 7800 XT / RX 7900 XT / RX 7900 XTX:** numeric values unchanged (**74.6 / 103.2 / 122.8 TFLOPS**), but the basis was corrected. AMD's current product pages call these **FP16 Matrix** figures (74.6 / 103 / 123 dense); the FP16 vector rates are 37.3 / 51.6 / 61.4. Earlier wording saying these were "vector" and that RDNA 3 had no FP16 matrix rate was wrong.
4. **RTX 2000 Ada:** value unchanged at **48.0 TFLOPS dense**. NVIDIA's datasheet only gives a sparse FP8 figure (191.9 TFLOPS with sparsity); dividing by 2 gives dense FP8 95.95, and FP16 dense is half of that at 48.0 (FP16 sparse 96). The per-SM calculation (22 SM × 2.13 GHz × 1024 FLOPs/SM/clk = 47.97) agrees. A few third-party sites list 24 TFLOPS FP16 dense, but that conflicts with NVIDIA's FP8-sparse figure and Ada per-SM throughput.
5. **RTX 5060 Ti / 5070 Ti / 5080 / 5090:** confirmed dense numbers are **94.8 / 175.8 / 225.1 / 419.2** with FP16 accumulate. For these Blackwell parts the FP32-accumulate/BF16 dense rate is half (47.4 / 87.9 / 112.6 / 209.5). The report consistently uses FP16-accumulate dense where NVIDIA publishes both.
6. **A4000 / A4500 / A5000 / A6000:** confirmed dense values are **76.7 / 94.6 / 111.1 / 154.8**; NVIDIA's "Tensor performance" headlines (153.4 / 189.2 / 222.2 / 309.7) are sparse figures.
7. **L40S:** confirmed **362.05 TFLOPS dense** from NVIDIA's datasheet/product page (733 with sparsity). Some third-party sites compute 366.4 from 142 SMs at 2.52 GHz; NVIDIA's published dense figure is 362.05, which is what we use.
8. **T4:** confirmed 65 TFLOPS dense. (Memory bandwidth is 320 GB/s theoretical in the Turing whitepaper/TPU; NVIDIA's T4 datasheet PDF conservatively prints 300 GB/s. The comparison uses 320 GB/s.)
9. All other dense values (P40 0.183, P100 18.7, V100 112/125/130, Turing 65/130.5, A100 312, A30 165, A40 149.7, RTX 3090 142, 3090 Ti 160, RTX 4060 Ti 88.1, 4070 Ti SUPER 176.4, 4080 194.9, 4080 SUPER 208.9, 4090 330.3, MI100 184.6, MI210 181.0, Radeon VII 27.7, Pro VII 26.2, RDNA 2 32.3-47.3, RDNA 4 103/145/195) are confirmed dense.

---

## 4. Primary sources

**AMD**
- MI50 datasheet: https://www.amd.com/system/files/documents/radeon-instinct-mi50-datasheet.pdf
- AMD CDNA whitepaper (Table 1, MI50 vs MI100): https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/white-papers/amd-cdna-white-paper.pdf
- AMD CDNA 2 whitepaper: https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/white-papers/amd-cdna2-white-paper.pdf
- MI100 microarchitecture (ROCm docs): https://instinct.docs.amd.com/develop/gpu-arch/mi100.html
- MI210 brochure: https://www.amd.com/content/dam/amd/en/documents/instinct-business-docs/product-briefs/instinct-mi210-brochure.pdf
- MI100 product specs: https://www.amd.com/en/products/accelerators/instinct/mi100.html
- MI210 product specs: https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html
- RX 6800 / 6800 XT / 6900 XT / 6950 XT product pages: https://www.amd.com/en/products/graphics/desktops/radeon/6000-series/amd-radeon-rx-6800.html (and `-6800-xt`, `-6900-xt`, `-6950-xt`)
- RX 7800 XT / 7900 XT / 7900 XTX product pages: https://www.amd.com/en/products/graphics/desktops/radeon/7000-series/amd-radeon-rx-7800-xt.html (and `amd-radeon-rx-7900xt`, `amd-radeon-rx-7900xtx`)
- RX 9060 XT / 9070 / 9070 XT product pages: https://www.amd.com/en/products/graphics/desktops/radeon/9000-series/amd-radeon-rx-9070xt.html (and `amd-radeon-rx-9070`, `amd-radeon-rx-9060xt`)
- Radeon Pro VII: https://www.amd.com/en/support/downloads/drivers.html/graphics/radeon-pro/radeon-pro-vii-series/radeon-pro-vii.html

**NVIDIA**
- V100 datasheet: https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet.pdf
- P100 PCIe datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-p100/pdf/nvidia-tesla-p100-PCIe-datasheet.pdf
- P40 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-product-literature/Tesla-P40-Product-Brief.pdf
- T4 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/tesla-t4/t4-tensor-core-datasheet-951643.pdf
- Turing whitepaper: https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/technologies/turing-architecture/NVIDIA-Turing-Architecture-Whitepaper.pdf
- Quadro RTX 6000 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/quadro-rtx-6000-us-nvidia-704093-r4-web.pdf
- A100 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/nvidia-a100-datasheet-us-nvidia-1758950-r4-web.pdf
- A30 datasheet: https://www.nvidia.com/content/dam/en-zz/Solutions/data-center/products/a30-gpu/pdf/a30-datasheet.pdf
- Ampere GA102 whitepaper (RTX A6000/A40/3090/Titan RTX): https://www.nvidia.com/content/PDF/nvidia-ampere-ga-102-gpu-architecture-whitepaper-v2.pdf
- RTX A4000 / A4500 / A5000 / A6000 datasheets: NVIDIA professional datasheets (Tensor performance footnoted "with sparsity")
- Ada Lovelace professional whitepaper (RTX 6000 Ada, RTX 2000 Ada architecture): https://images.nvidia.com/aem-dam/en-zz/Solutions/technologies/NVIDIA-ADA-GPU-PROVIZ-Architecture-Whitepaper_1.1.pdf
- RTX 2000 Ada datasheet/product page: https://www.nvidia.com/en-us/products/workstations/rtx-2000
- L40S datasheet/product page: https://www.nvidia.com/en-us/data-center/l40s
- L4 datasheet: https://resources.nvidia.com/en-us-data-center-overview/l4-gpu-datasheet
- Blackwell GeForce whitepaper (RTX 5090/5080/5070 Ti/5060 Ti): https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf

**Cross-check databases used only where they expose the dense/sparse split:** TechPowerUp GPU database, HMC-Tech, GPU-compat tracker, Flopper.io, GetDeploying.
