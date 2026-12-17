# Sources and evidence notes

This sub-study is a snapshot of publicly reported old-GPU measurements. Facts are re-used with attribution;
the original benchmark pages/repositories remain the authority for experimental conditions.

## Used for fitting

| Source | URL | Role / caveat |
|---|---|---|
| NInfer performance campaigns (V100, TITAN RTX/3090, reference, GGUF cards) | https://github.com/iamwavecut/ninfer-all/tree/master/docs/performance | Best source for modern engines on old cards; no-spec rows extracted; hardware-vendor/engine-author campaign, not independent. |
| akivajp local-llm-bench | https://github.com/akivajp/local-llm-bench | RTX 4090 single-GPU runs of llama.cpp and Strata (no-MTP rows only), median of two repeats. |
| DmNep llm-bench-v100 | https://github.com/DmNep/llm-bench-v100/blob/master/results/RESULTS-llamacpp.md | V100 32GB llama.cpp depth sweep, full-GPU rows only. |
| BatchOne v100-inference-bench | https://huggingface.co/datasets/BatchOne/v100-inference-bench | V100 32GB llama.cpp; no-spec, no-MTP rows; prefill and cached-prompt decode separated. |
| ComputingForGeeks used-GPU llama.cpp test | https://computingforgeeks.com/best-used-datacenter-gpu-local-ai/ | Rented V100/P100/P40/A4000, llama.cpp v0.7.0, full-VRAM models. |
| Zenn P40/V100 llama.cpp test | https://zenn.dev/phpmyadmin/articles/p40-24gb-llamacpp | Single-run P40/V100 comparison, Q4_K_M. |
| AgileSoftware used Tesla benchmark | https://store.agilesoftware.pl/en/blog/bielik-pllum-benchmarks-used-tesla | P40/P100/V100 llama-bench pp512/tg128. |
| sixvolts gfx906 llama.cpp fork | https://github.com/sixvolts/llamacpp-gfx906-furnace/blob/gfx906-perf/README.md | MI50 32GB ROCm llama.cpp, pp512/tg128, stock measurements. |
| llamaperf community catalog | https://llamaperf.com/agents · https://llamaperf.com/api/mcp/public | Public agent read server (MCP, no key). 264 plain single-request reports were extracted after excluding speculation/offload, unmapped models/quants and likely tensor-parallel rows. Down-weighted 0.4 in fitting; raw responses under `data/raw/llamaperf/`. |
| Reddit/LocalLLaMA-linked Volta builds (1Cat-vLLM, Volta 12X, Volta sPLIt) | https://github.com/ProprietaryLegal · https://github.com/1CatAI/1Cat-vLLM · https://github.com/ltarcher/sglang-v100-qwen3.8-flash-next | Multi-GPU V100 DeepSeek/GLM/Qwen reports; the 12× V100 prefill curve is the DeepSeek anchor and the 1Cat TP1 Qwen4 prefill is a tuned single-GPU row. TP/PP layouts noted in source; only single-user prefill/decode rows used. |
| strata-mi50 | https://github.com/VlDubr/strata-mi50 | 4× MI50 32GB layer-split Qwen3.8-Flash-Next cold prefill; MTP decode excluded. |
| llm-speed open dataset (2026-11-06) | https://llm-speed.com/data | CC BY 4.0, 803 rows; filtered to llama.cpp/Ollama, single-GPU models in the GPU table, chat workloads; medians per configuration. Contains both operator-measured and community rows. |
| Volta 12X AmPLIfy public measurements | https://github.com/ProprietaryLegal/Volta-12X-AmPLIfy-DeepSeek-V4.1-Flash-1017-NVFP4-12xV100-SXM2-PP3xTP4 | 12× V100-SXM2-32GB DeepSeek-V4.1-Flash (PP3×TP4, NVFP4 experts, tuned 1Cat-vLLM). Used **only** to calibrate/validate the large-model prefill extrapolation: cold prefill 1K=1,567, 8K=3,267, 32K=4,478, 64K=4,697, 128K=4,670, 256K=4,518 tok/s. Decode uses DSpark and is not used. |

## Reviewed, not used for fitting

| Source | URL | Why excluded |
|---|---|---|
| InferenceX (formerly InferenceMAX) | https://inferencex.semianalysis.com/ ; https://github.com/SemiAnalysisAI/InferenceX | Current datacenter GPUs with TP/EP/DP-attention and FP4/FP8, not pure pipeline parallelism on old cards; useful for a future independent check of the roofline physics. |
| MLPerf Inference v6.1 | https://mlcommons.org/benchmarks/inference-datacenter/ | Audited system-level throughput, few models and precisions, no 1–3 bit old-GPU coverage. |
| NInfer host/disk expert rows and Strata llama.cpp offload rows | various pages above | Model does not fit in VRAM, violating this study's assumption. |
| Speculative-decoding rows (MTP/DFlash2) | various pages above | Change tokens-per-step accounting; kept out of the base autoregressive model. |

## Model architecture references

- DeepSeek-V4.1-Flash: https://arxiv.org/html/2609.19969v1 and https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- GLM-5.3-Flash: https://huggingface.co/zai-org/GLM-5.3-Flash and https://gangliao.ai/books/glm-5-3/flash/
- Qwen3.8-Flash-Next: https://huggingface.co/Qwen/Qwen3.8-Flash-Next

Architecture descriptors are deliberately simplified to active/total weights, full/linear/sparse attention fractions,
KV bytes per token, KV read cap and recurrent state bytes. They are not exact kernel-level reproductions.
