# Single-user old-GPU inference predictor (pipeline parallel, 1–4 bit)

This is a separate study from the used-GPU price analysis in the repository root. It predicts **single-user**
prefill and decode throughput for quantized LLMs on old/used GPUs using **pipeline parallelism only** (one GPU
per stage, no TP/EP), with an explicit comparison against roofline limits. With one user, pipeline stages run
in series: the pipeline buys VRAM capacity, not speed. The best configuration is the minimum number of stages
that fits.

Start with [`REPORT.md`](REPORT.md). Source notes are in [`SOURCES.md`](SOURCES.md).

## What is here

| Path | Contents |
|---|---|
| `config/gpu_inference_specs.json` | 55 GPUs: the 51 from the market study plus four high-volume community cards, with a low-bit compute ceiling and architecture family |
| `config/model_specs.json` | 30 model descriptors: active/total parameters, layers, MoE flag, full vs linear attention, KV bytes/token, KV read cap, recurrent state |
| `data/curated/old_gpu_observations.csv` | 100 hand-curated old-GPU report rows with source URLs |
| `data/curated/llamaperf_plain.csv` | 264 extracted llamaperf plain single-request community observations |
| `data/raw/llamaperf/` | Raw llamaperf MCP responses per GPU and fetch/ingest scripts |
| `data/curated/pipeline_anchors.csv` | 12×V100 DeepSeek-V4.1-Flash prefill anchor used to calibrate the large-model extrapolation |
| `models/calibration.json` | Per-prompt reference efficiency curve and anchor diagnostics for the large-model prefill calibration |
| `data/raw/llmspeed/` | llm-speed 2026-11-06 snapshot (CC BY 4.0) and attribution |
| `data/processed/observations.csv` | 571 single-user (batch=1) prefill/decode observations across 32 GPUs and 24 model descriptors |
| `data/processed/oof_predictions.csv` | Grouped-by-GPU out-of-fold predictions |
| `data/processed/model_metrics.json` | Baseline vs model CV metrics, coefficients, interval quantiles |
| `src/physics.py` | Effective-bpw, byte/FLOP accounting, attention/KV/state model, pipeline simulator |
| `src/build_dataset.py` | Merges curated rows and llm-speed, filters to full-VRAM, no-spec measurements |
| `src/fit_model.py` | Fits efficiency-on-roofline models and evaluates them |
| `src/build_report.py` | Rebuilds charts and `REPORT.md` |
| `src/predict.py` | Command-line predictor |

## Quick start

```bash
pip install -r inference/requirements.txt
python3 inference/src/build_gpu_specs.py
python3 inference/src/fetch_llamaperf.py
python3 inference/src/ingest_llamaperf.py
python3 inference/src/build_dataset.py
python3 inference/src/fit_model.py
python3 inference/src/build_report.py
```

Predict something:

```bash
python3 inference/src/predict.py \
  --model glm-5.3-flash --quant IQ2_XXS --gpu v100_32gb_sxm2 \
  --engine ggml --stages 0 --prompt-tokens 2048 --context-tokens 8192 \
  --pcie-gen 3 --pcie-lanes 8
```

Models currently in `config/model_specs.json` include `glm-5.3-flash`, `deepseek-v4.1-flash`,
`qwen3.8-flash-next`, `qwen3.8-27b`, `qwen3.6-35b-a3b`, `gemma-4-26b-a4b`, `gemma-4-31b`, `qwen3-30b-a3b`,
`gpt-oss-20b`, `gpt-oss-120b` and smaller test models. Add a model descriptor to predict a new architecture.

## Method in one paragraph

The model first computes what the hardware could do with unlimited kernel efficiency: active weight bytes at an
effective bits-per-weight, KV/recurrent-state reads at context, and prefill-touched weights. Attention is layer-aware
(full, sparse/window-capped, linear state). A statistical model then predicts `log(efficiency)` relative to that ceiling,
using bandwidth, compute, ridge point, model shape, MoE, attention/KV ratios, quantization, engine and GPU family.
Pipeline parallelism composes per-stage rooflines and adds each stage's serial execution time plus point-to-point
activation transfers. With one user there is no microbatch overlap; `--stages 0` selects the minimum stage count that
fits weights + context KV + workspace. The tree model's raw extrapolation to 748B DeepSeek-V4.1-Flash prefill is far too low
(about 3% of roofline), so a directly measured 12×V100 anchor (53–77%) is used for one conservative scalar correction of
that target's reference prefill efficiency curve (per prompt length), while other GPUs/engines inherit the model's relative efficiency; the anchor table and raw-vs-calibrated comparison are in the report. Note the anchor used TP4 inside its pipeline stages, so the calibration is an efficiency envelope, not proof that pure PP matches a tuned TP build.

## Known limits

- Data cover 32 GPU models and 24 model descriptors (from 55 GPU specs and 30 descriptors), measured mostly in late 2026. It is not a controlled lab matrix. The largest source, llamaperf, is community-reported and down-weighted.
- Target models (320B/748B) are much larger than any training model; DeepSeek prefill is anchored to one tuned 12×V100 measurement, while GLM and the large-model GPU ranking remain unanchored extrapolations. Read the reported intervals.
- 1–2 bit measurements are sparse; 3–4 bit and 4-bit-ish formats are better covered.
- The predictor assumes one homogeneous GPU per stage. Mixed-GPU stage assignment is not implemented; balance would improve by assigning layers by measured stage cost.
- One user only: no multi-user batching, tensor/expert parallelism, speculative decoding, prefix caching or CPU/disk expert offload.
