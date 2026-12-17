# Single-user inference performance of old GPUs on quantized LLMs

**Scope:** one user, one sequence, prefill and decode; old/used GPUs; quantized 1–4 bit LLMs; pipeline parallelism only (one GPU per stage, no TP/EP). Batch is always 1. With one user, pipeline stages cannot overlap work: every token traverses all stages in series, so a pipeline buys **VRAM capacity, not speed**.

## TL;DR

- **571 single-user observations** (246 prefill, 325 decode, all batch=1) from 15 campaigns, 32 GPU models, 24 model descriptors, 4 engine families.
- The roofline plus a learned efficiency factor cuts grouped-GPU CV error from 80% to 35% MdAPE for prefill, and from 41% to 22% for decode.
- Single-user decode reaches a median **59%** of its same-GPU bandwidth/compute roofline; prefill reaches only **20%** of its arithmetic/memory roofline. Decode is close to a physical limit; prefill on old cards is dominated by kernel efficiency.
- For a model that does not fit one card, the best pipeline is the **minimum number of stages that fits**. Extra stages do not raise throughput and only add point-to-point latency. A 4×V100 pipeline behaves like one V100 with more VRAM, not like four V100s.
- PCIe 3.0 x4–x16 and two NUMA nodes are a small latency term because only a hidden-state activation crosses each boundary. With one user there is no microbatch overlap to hide it, so it is a percentile-level effect, not a throughput multiplier.
- Target 320B/748B models at 1–3 bit are extrapolations from data up to 40B. The DeepSeek prefill extrapolation was checked against a measured 12× V100 build (1.57k tok/s at 1K, 3.27k at 8K, 4.48k at 32K and above) and calibrated: the raw model's median efficiency there was 11% vs 74% measured.

## 1. Evidence and sources

| source | observations | gpus | models | engines |
|---|---|---|---|---|
| llamaperf community | 264 | 29 | 20 | 4 |
| llm-speed | 137 | 4 | 13 | 1 |
| NInfer V100 campaign | 39 | 1 | 3 | 2 |
| NInfer TITAN RTX / RTX 3090 campaign | 36 | 2 | 3 | 1 |
| akivajp local-llm-bench RTX 4090 | 18 | 1 | 2 | 2 |
| ComputingForGeeks used-GPU llama.cpp test | 18 | 4 | 3 | 1 |
| AgileSoftware used Tesla benchmark | 16 | 4 | 2 | 1 |
| DmNep V100 32GB llama.cpp | 14 | 1 | 2 | 1 |
| Zenn P40 / V100 llama.cpp test | 8 | 2 | 2 | 1 |
| sglang-v100 Qwen3.8-Flash-Next 4x V100 | 6 | 1 | 1 | 1 |
| BatchOne V100 inference bench | 6 | 1 | 1 | 1 |
| sixvolts MI50 32GB ROCm llama.cpp | 4 | 1 | 2 | 1 |
| Volta V100 DeepSeek-V4-Flash llama.cpp | 2 | 1 | 1 | 1 |
| strata-mi50 4x MI50 layer split | 2 | 1 | 1 | 1 |
| 1Cat-vLLM Qwen4-35B-A3B V100 TP1 | 1 | 1 | 1 | 1 |

Each processed row carries its source URL. Hand-curated rows are in `data/curated/old_gpu_observations.csv`; structured community rows are in `data/curated/llamaperf_plain.csv` (raw responses under `data/raw/llamaperf/`); the CC-BY llm-speed snapshot is in `data/raw/llmspeed/`. Multi-request/concurrency rows are dropped (batch is always 1).

- **NInfer campaign pages** and **akivajp's 4090 bench** give current engine behaviour on V100, TITAN RTX, RTX 3090/4090 and MI50, including depth sweeps, for llama.cpp-class and tuned engines.
- **DmNep, BatchOne, ComputingForGeeks, Zenn, AgileSoftware and sixvolts** add llama.cpp measurements on P40, P100, V100, A4000 and MI50. Several are one-run community studies; they are treated as lower-weight evidence.
- **llamaperf** is the largest single-user source: 264 plain (no speculation, no offload, one request) observations spanning 29 GPUs and 20 model descriptors, from its public MCP read server. Rows are down-weighted (0.4) because they are community reports with heterogeneous benchmarks; rows that look tensor-parallel (η>1.25 against the serial-work ideal) are excluded.
- **llm-speed 2026-11-06** contributes deduplicated RTX 3090/4090/A4000 single-user chat rows that fit in VRAM.
- Speculative-decoding and offloaded/partially-resident rows are excluded. Sources differ on KV precision, so KV format is an explicit row attribute and defaults to 0.5× BF16 when unspecified. See [`SOURCES.md`](SOURCES.md).

## 2. Model

The model is a **roofline with a learned efficiency factor**, fitted on single-user data only.

```
active weight bytes = active_params × effective_bits_per_weight / 8
decode bytes/token = active weight bytes + KV read at context + recurrent state
decode seconds/token = max(bytes / VRAM_BW, FLOPs_per_token / quant_compute)
single-user decode tok/s = 1 / seconds_per_token

prefill tokens/s = min( compute_ceiling, L × VRAM_BW / bytes_touched(L) )
bytes_touched(L) = min(total weight bytes, prefill_active_weight_bytes × L) + KV writes + activations
efficiency η = measured single-user rate / ceiling
```

Effective bpw includes quant metadata (Q4_K_M≈4.8, IQ2_XXS≈2.2, UD-IQ1_S≈2.5, Q8≈8.5, FP4≈4.25). The compute ceiling uses the quantized-kernel rate for the architecture: FP16 on Volta/P100, DP4A-equivalent on P40, INT8 tensor on Turing+, and the matrix/vector FP16 rate on AMD. Attention is layer-aware: growing-cache full-attention layers, sparse/window-capped read limits, and fixed recurrent-state linear-attention layers (GDN/KDA) are charged separately. DeepSeek-V4.1-Flash uses its published sparse CSA2/CED cache approximation; GLM-5.3-Flash uses 34 KDA layers + 11 sparse-MLA layers; Qwen3.8-Flash-Next uses 36 GDN + 12 QSA layers.

The statistical layer fits `log(η)` separately for prefill and decode using log bandwidth, log compute, ridge point, active/total weight bytes, MoE flag, KV bytes/token, context, prompt size, full-vs-linear attention fraction, recurrent state, attention FLOP share, effective bpw, engine and GPU-family indicators, with llamaperf rows weighted at 0.4 and llm-speed at 0.75. Validation holds out whole GPU SKUs. Ridge and gradient boosting are compared per target; the grouped-CV winner is used (both targets currently select gradient boosting).

## 3. Achieved vs theoretical limits

![Achieved vs roofline](charts/achieved_vs_ceiling.png)

| Target | Engine | n | η median | η p10–p90 | Median ceiling (tok/s) | Median measured (tok/s) | Memory-bound share |
|---|---|---|---|---|---|---|---|
| prefill | ggml | 163 | 17% | 4–43% | 9,115 | 1,127 | 20% |
| prefill | ninfer | 33 | 29% | 16–46% | 4,761 | 1,072 | 6% |
| prefill | other | 36 | 22% | 5–54% | 9,724 | 1,558 | 22% |
| prefill | strata | 14 | 28% | 3–67% | 11,219 | 1,703 | 14% |
| decode | ggml | 219 | 59% | 16–83% | 110 | 61 | 100% |
| decode | ninfer | 36 | 61% | 51–109% | 98 | 65 | 100% |
| decode | other | 55 | 53% | 18–115% | 113 | 70 | 100% |
| decode | strata | 15 | 47% | 17–120% | 172 | 105 | 100% |

Decode is memory-bandwidth-bound in almost every observation and sits near 60% of the roofline for llama.cpp-class engines; tuned engines vary widely. Prefill is far below the arithmetic roofline on llama.cpp-class stacks while tuned engines (NInfer, Strata, custom vLLM/SGLang forks, and the generic 'other' bucket) reach much higher efficiency. That engine spread is the single largest source of prefill uncertainty. A compute-only prefill estimate is a loose upper bound on old cards.

33 of 325 decode rows have η>1, mostly long-context or compressed-KV runs where the default KV assumption is too conservative; training clips η below 1. The roofline is a physical accounting tool, not a byte-exact model of every KV layout.

## 4. Model validation

![Model validation](charts/model_validation.png)

| Target | Model | MdAPE | Within factor 2 | Within ±50% (factor 1.5) | Bias (log ratio) |
|---|---|---|---|---|---|
| prefill | roofline only | 80.0% | 8.9% | 8.9% | -1.83 |
| prefill | ridge | 48.9% | 70.7% | 50.8% | +0.02 |
| prefill | gradient boosting | 34.7% | 77.2% | 66.3% | -0.06 |
| prefill | chosen: gbdt | 34.7% | 77.2% | 66.3% | -0.06 |
| decode | roofline only | 40.8% | 59.7% | 59.7% | -0.75 |
| decode | ridge | 32.6% | 86.8% | 70.8% | +0.06 |
| decode | gradient boosting | 21.6% | 85.8% | 76.6% | -0.01 |
| decode | chosen: gbdt | 21.6% | 85.8% | 76.6% | -0.01 |

- **Prefill** 80% prediction interval multiplier from out-of-fold residuals: ×0.48 to ×2.05.
- **Decode** 80% prediction interval multiplier from out-of-fold residuals: ×0.56 to ×1.75.
- Intervals are global; several engines and GPU/model pairs have only a handful of rows, community labels are noisy, and target models exceed the training size range, so their true uncertainty is wider than these global quantiles.

## 5. Single-user pipeline predictions

### Large-model extrapolation check: 12× V100 DeepSeek-V4.1-Flash

The efficiency model is trained on models up to 40B (plus community rows for larger models, mostly at lower efficiency). Its raw extrapolation to the 748B DeepSeek-V4.1-Flash prefill is biased low: median 11% of the serial-work roofline, versus a public, directly measured 12× V100-SXM2-32GB build (PP3×TP4, NVFP4 experts, tuned 1Cat-vLLM) reading 1K tokens at 1,567 tok/s, 8K at 3,267, 32K at 4,478, 64K at 4,697, 128K at 4,670 and 256K at 4,518 tok/s (53–77% of the same serial-work roofline). The target is therefore calibrated: at each prompt length the reference V100/ggml efficiency is pinned to the measured anchor curve, and other GPUs/engines inherit the model's relative efficiency. Note the anchor uses four-way tensor parallelism inside each pipeline stage; that helps it reach its measured prefill and is a reminder that the absolute calibrated number is an efficiency envelope for this target, not a proof that a pure-PP stack matches a tuned TP build.

| Prompt tokens | Measured tok/s | Ideal serial tok/s | Observed η | Raw model tok/s | Calibrated tok/s |
|---|---|---|---|---|---|
| 1,024 | 1,567 | 2,271 | 69% | 308 | 1,577 |
| 8,192 | 3,267 | 6,145 | 53% | 747 | 3,353 |
| 32,768 | 4,478 | 6,116 | 73% | 707 | 4,544 |
| 65,536 | 4,697 | 6,111 | 77% | 775 | 4,757 |
| 131,072 | 4,670 | 6,108 | 76% | 716 | 4,731 |
| 262,144 | 4,518 | 6,107 | 74% | 552 | 4,583 |

Calibration: at each prompt length the reference V100/ggml prefill efficiency is pinned to the measured anchor curve and other GPUs/engines inherit the model's relative efficiency, capped at 81%. Raw median η at the anchor was 11.4% versus a measured 74% (range 53–77%). The anchor uses a heavily tuned engine with a speculative drafter on decode (decode is excluded from calibration); its prefill is a cold read and applies to this 748B MoE. This is one target-specific correction, not a general licence to scale every model up.

### Target models at the best (minimum) stage count

**GLM-5.3-Flash, IQ2_XXS** — minimum stage count that fits at 8k context, 2k prompt, llama.cpp-class engine, PCIe 3 x8.

| GPU | min S | Prefill tok/s | TTFT s | Decode tok/s/user | Ideal decode tok/s/user | % of ideal decode | Stage GB need |
|---|---|---|---|---|---|---|---|
| P40 24GB | 5 | 272 | 7.53 | 8.7 | 68.6 | 13% | 18.4 |
| P100 PCIe 16GB | 7 | 211 | 9.71 | 16.1 | 144.8 | 11% | 14.5 |
| Radeon Instinct MI50 32GB | 3 | 300 | 6.83 | 26.2 | 203.0 | 13% | 30.2 |
| V100 SXM2 16GB | 7 | 707 | 2.90 | 16.8 | 177.8 | 9% | 14.5 |
| V100 SXM2 32GB | 3 | 709 | 2.89 | 16.8 | 178.5 | 9% | 30.2 |
| Titan RTX 24GB | 5 | 1,457 | 1.41 | 22.4 | 133.1 | 17% | 18.4 |
| RTX A4000 16GB | 7 | 1,011 | 2.03 | 15.2 | 88.8 | 17% | 14.5 |
| GeForce RTX 3090 24GB | 5 | 1,948 | 1.05 | 29.8 | 185.2 | 16% | 18.4 |
| GeForce RTX 4090 24GB | 5 | 3,343 | 0.61 | 44.4 | 199.4 | 22% | 18.4 |

**DeepSeek-V4.1-Flash, UD-IQ1_S** — minimum stage count that fits at 8k context, 2k prompt, llama.cpp-class engine, PCIe 3 x8.

| GPU | min S | Prefill tok/s | TTFT s | Decode tok/s/user | Ideal decode tok/s/user | % of ideal decode | Stage GB need |
|---|---|---|---|---|---|---|---|
| P40 24GB | 14 | 1,007 | 2.03 | 8.6 | 68.8 | 13% | 18.3 |
| P100 PCIe 16GB | 20 | 782 | 2.62 | 16.5 | 144.0 | 11% | 12.5 |
| Radeon Instinct MI50 32GB | 8 | 1,121 | 1.83 | 26.1 | 202.9 | 13% | 30.0 |
| V100 SXM2 16GB | 20 | 4,596 | 0.45 | 16.7 | 176.4 | 9% | 12.5 |
| V100 SXM2 32GB | 8 | 5,049 | 0.41 | 16.7 | 178.5 | 9% | 30.0 |
| Titan RTX 24GB | 14 | 4,308 | 0.48 | 23.2 | 132.9 | 17% | 18.3 |
| RTX A4000 16GB | 20 | 2,876 | 0.71 | 15.1 | 88.7 | 17% | 12.5 |
| GeForce RTX 3090 24GB | 14 | 5,793 | 0.35 | 29.7 | 184.5 | 16% | 18.3 |
| GeForce RTX 4090 24GB | 14 | 6,181 | 0.33 | 44.5 | 198.5 | 22% | 18.3 |

**Read `min S` as the capacity requirement, not a speed knob.** A stage needs weights for its layers + context KV + 0.8 GB workspace. For GLM-5.3-Flash IQ2 a 16 GB card needs 7 stages and a 24 GB card needs 5; V100 32 GB and MI50 32 GB need 3. For DeepSeek UD-IQ1 (233 GB file) 16 GB cards need 20 stages, 24 GB cards 14, and 32 GB V100/MI50 need 8. These counts include layer granularity: 40 layers split over 16 stages leaves 3-layer stages that no longer fit 16 GB. TTFT is the cold prefill time for a 2k prompt; decode is one token at 8k context.

![Target predictions](charts/target_predictions.png)

### Engine and interconnect sensitivity

GLM-5.3-Flash IQ2_XXS at each GPU's minimum stage count. Engine effects are learned from much smaller models in this corpus: NInfer/Strata rows are concentrated on V100/TITAN/3090/4090, and Strata has only one 4090 study. Treat these as directional what-ifs, not guarantees.

| GPU | min S | Engine | Prefill tok/s | Decode tok/s/user |
|---|---|---|---|---|
| Tesla V100 SXM2 32GB | 3 | ggml | 709 | 16.8 |
| Tesla V100 SXM2 32GB | 3 | ninfer | 1,164 | 30.3 |
| Tesla V100 SXM2 32GB | 3 | strata | 1,049 | 39.6 |
| GeForce RTX 3090 24GB | 5 | ggml | 1,948 | 29.8 |
| GeForce RTX 3090 24GB | 5 | ninfer | 3,059 | 57.7 |
| GeForce RTX 3090 24GB | 5 | strata | 2,760 | 75.4 |
| GeForce RTX 4090 24GB | 5 | ggml | 3,343 | 44.4 |
| GeForce RTX 4090 24GB | 5 | ninfer | 4,110 | 82.3 |
| GeForce RTX 4090 24GB | 5 | strata | 3,777 | 102.1 |

Interconnect is a small additive term: only `(S−1)` point-to-point hidden-state transfers occur, never an all-reduce or expert all-to-all. For decode, a single token's activation is tiny, so x4 versus x16 is nearly invisible; for a 2k-token prefill chunk, a x4 link is visible but secondary to HBM and compute. One cross-NUMA hop adds a fixed latency, so assigning contiguous stages to GPUs on the same NUMA node is worthwhile.

| Link | Prefill tok/s | Prefill TTFT s | Decode tok/s/user |
|---|---|---|---|
| PCIe 3 x4 | 708 | 2.893 | 16.8 |
| PCIe 3 x8 | 709 | 2.887 | 16.8 |
| PCIe 3 x16 | 710 | 2.885 | 16.8 |
| PCIe 3 x4 + 1 cross-NUMA | 708 | 2.893 | 16.8 |

### What more stages do to one user

![Pipeline scaling](charts/pipeline_scaling.png)

For a model that already fits (Qwen3.8-27B IQ3_S), adding stages makes both single-user decode and single-user prefill slightly **slower**: no overlap is possible with one user, while every extra boundary adds a transfer. The aggregate work is unchanged. Stages are therefore a capacity device: use the minimum that fits, place adjacent stages on the same NUMA node, and stop. A second concurrent user would be needed before pipeline overlap or microbatching could help throughput, and this study deliberately excludes that case.

## 6. Limitations

- **Target model extrapolation.** Training models top out at 40B; GLM-5.3-Flash is 320B and DeepSeek-V4.1-Flash is 748B. DeepSeek prefill is anchored to one tuned 12×V100 build (scalar efficiency correction); GLM and the GPU ranking at that scale remain unanchored. The anchor's decode uses DSpark and is not used.
- **1–2 bit data are thin.** IQ1/IQ2/Q2 measurements exist mostly on RTX 3090/4090 and V100; P40/P100/MI50 low-bit behaviour is inferred.
- **Model descriptors are approximate.** Gemma's local/global pattern, Qwen's hybrid layout, DeepSeek's CED/CSA2 and Qwen Flash-Next's QSA are simplified into effective full/linear/capped-cache terms.
- **Software moves fast, community labels are noisy.** The corpus is a late-2026 snapshot with one-run reports; quant strings, model variants, KV formats and engine names are normalized heuristically. The 264 llamaperf rows are down-weighted but still add noise.
- **One user, homogeneous GPUs.** No tensor/expert parallelism, no speculative decoding, no prefix caching, no multi-user batching, and no mixed-GPU stage assignment.

## 7. Reproduce

```bash
pip install -r inference/requirements.txt
python3 inference/src/build_gpu_specs.py
python3 inference/src/fetch_llamaperf.py   # uses cached raw JSON unless --refresh
python3 inference/src/ingest_llamaperf.py
python3 inference/src/build_dataset.py
python3 inference/src/fit_model.py
python3 inference/src/build_report.py
python3 inference/src/predict.py --model glm-5.3-flash --quant IQ2_XXS --gpu v100_32gb_sxm2 --stages 3 --prompt-tokens 2048 --context-tokens 8192
```

Files: `config/` (GPU and model metadata), `data/curated/` (old-GPU reports), `data/raw/` (llm-speed snapshot), `data/processed/` (single-user observations, out-of-fold predictions, metrics), `models/efficiency_models.joblib`, `src/` (physics, fitting, reporting, predictor).
