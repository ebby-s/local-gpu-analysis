#!/usr/bin/env python3
"""Fit the efficiency-on-roofline model, evaluate with grouped CV, and save it."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import physics as ph
from efficiency import EfficiencyModel

INF = ph.INF
OBS = INF / "data" / "processed" / "observations.csv"
MODEL_PATH = INF / "models" / "efficiency_models.joblib"
OOF_PATH = INF / "data" / "processed" / "oof_predictions.csv"
METRICS_PATH = INF / "data" / "processed" / "model_metrics.json"


def log_eff(p):
    """Fit log(efficiency): engine/GPU effects are multiplicative."""
    return np.log(np.clip(p, 0.005, 0.995))


def exp_eff(x):
    return np.exp(np.clip(x, -12, 4.6))


def build_xy(df: pd.DataFrame, gpus, models):
    X, y, groups, weights, metas = [], [], [], [], []
    fnames = ph.feature_names()
    for _, r in df.iterrows():
        model = models[r["model_key"]]
        gpu = gpus[r["gpu_sku"]]
        prompt = float(r["prompt_tokens"] or 0)
        ctx = float(r["context_tokens"] or 0)
        batch = int(r["batch"])
        f, _ = ph.feature_dict(model, gpu, r["quant"], r["kv_quant"], r["engine"], prompt, ctx, batch, r["target"])
        X.append([f[k] for k in fnames])
        eta = float(np.clip(r["eta"], 0.005, 0.995))
        y.append(float(log_eff(eta)))
        groups.append(r["gpu_sku"])
        if r["source"] == "llm-speed":
            weights.append(0.75)
        elif r["source"] == "llamaperf community":
            weights.append(0.40)
        else:
            weights.append(1.0)
        metas.append(r)
    return np.array(X), np.array(y), np.array(groups), np.array(weights), fnames, metas


def eval_pred(actual, pred, label):
    ratio = actual / np.maximum(pred, 1e-9)
    logerr = np.abs(np.log(ratio))
    return {
        "label": label,
        "n": int(len(actual)),
        "mdape_pct": float(np.median(np.abs(ratio - 1.0)) * 100.0),
        "med_abs_log_error": float(np.median(logerr)),
        "factor2_pct": float(np.mean((ratio >= 0.5) & (ratio <= 2.0)) * 100.0),
        "within_50pct": float(np.mean((ratio >= 0.5) & (ratio <= 1.5)) * 100.0),
        "bias_log_ratio": float(np.mean(np.log(ratio))),
    }


def main() -> None:
    df = pd.read_csv(OBS)
    gpus = ph.load_gpus()
    models = ph.load_models()
    all_metrics = {}
    oof_frames = []
    final_models = {}
    for target in ("prefill", "decode"):
        d = df[df["target"] == target].reset_index(drop=True)
        X, y, groups, w, fnames, metas = build_xy(d, gpus, models)
        actual = d["actual_tps"].to_numpy()
        ceiling = d["ceiling_tps"].to_numpy()
        n_groups = len(set(groups))
        n_splits = min(5, n_groups)
        gkf = GroupKFold(n_splits=n_splits)

        candidates = {}
        # Ridge over a grid; choose alpha by grouped CV
        best_ridge = None
        for alpha in (0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
            oof = np.zeros(len(d))
            for tr, te in gkf.split(X, y, groups):
                est = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
                est.fit(X[tr], y[tr], ridge__sample_weight=w[tr])
                oof[te] = exp_eff(est.predict(X[te]))
            pred = ceiling * oof
            score = np.median(np.abs(np.log(actual / np.maximum(pred, 1e-9))))
            if best_ridge is None or score < best_ridge[0]:
                best_ridge = (score, alpha, oof)
        candidates["ridge"] = best_ridge

        # Gradient boosting challenger
        oof_gb = np.zeros(len(d))
        for tr, te in gkf.split(X, y, groups):
            est = HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.04, max_leaf_nodes=7, l2_regularization=1.0,
                min_samples_leaf=10, random_state=7,
            )
            est.fit(X[tr], y[tr], sample_weight=w[tr])
            oof_gb[te] = exp_eff(est.predict(X[te]))
        pred_gb = ceiling * oof_gb
        score_gb = np.median(np.abs(np.log(actual / np.maximum(pred_gb, 1e-9))))
        candidates["gbdt"] = (score_gb, None, oof_gb)

        # Use ridge unless the tree challenger is clearly better (>8% lower
        # median log error).  With sparse regimes, ridge extrapolates better.
        chosen = "gbdt" if score_gb < best_ridge[0] * 0.92 else "ridge"
        _, alpha, oof_eta = best_ridge if chosen == "ridge" else (None, None, oof_gb)
        oof_pred_tps = ceiling * oof_eta
        residual_log_ratio = np.log(actual / np.maximum(oof_pred_tps, 1e-9))

        # Refit on all data
        if chosen == "ridge":
            final_est = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            final_est.fit(X, y, ridge__sample_weight=w)
        else:
            final_est = HistGradientBoostingRegressor(
                max_iter=200, learning_rate=0.04, max_leaf_nodes=7, l2_regularization=1.0,
                min_samples_leaf=10, random_state=7,
            )
            final_est.fit(X, y, sample_weight=w)
        final_models[target] = EfficiencyModel(
            chosen, final_est, fnames,
            {"p10": float(np.quantile(residual_log_ratio, 0.10)),
             "p50": float(np.quantile(residual_log_ratio, 0.50)),
             "p90": float(np.quantile(residual_log_ratio, 0.90))},
        )

        results = {
            "roofline_baseline": eval_pred(actual, ceiling, "roofline ceiling"),
            "ridge": eval_pred(actual, ceiling * best_ridge[2], f"ridge alpha={best_ridge[1]}"),
            "gbdt": eval_pred(actual, ceiling * oof_gb, "hist gradient boosting"),
            "chosen": chosen,
            "chosen_cv": eval_pred(actual, oof_pred_tps, chosen),
        }
        # by source block and by engine
        for key in ("engine", "gpu_family"):
            results[f"by_{key}"] = {}
            for val in sorted(d[key].unique()):
                m = (d[key] == val).to_numpy()
                results[f"by_{key}"][str(val)] = eval_pred(actual[m], oof_pred_tps[m], str(val))
        all_metrics[target] = results

        # coefficients if ridge
        if chosen == "ridge":
            coefs = final_est.named_steps["ridge"].coef_
            order = np.argsort(np.abs(coefs))[::-1]
            all_metrics[target]["ridge_coefficients"] = {
                fnames[i]: float(coefs[i]) for i in order[:15]
            }

        oof_frame = d.copy()
        oof_frame["eta_oof"] = oof_eta
        oof_frame["pred_tps_oof"] = oof_pred_tps
        oof_frames.append(oof_frame)

        print(f"\n=== {target} ===")
        for k in ("roofline_baseline", "ridge", "gbdt"):
            r = results[k]
            print(f"{k:18s} MdAPE={r['mdape_pct']:6.1f}%  med|log err|={r['med_abs_log_error']:.3f}  within factor 2={r['factor2_pct']:.1f}%  bias={r['bias_log_ratio']:+.3f}")
        print("chosen:", chosen, "| residual log q10/q50/q90:", final_models[target].residual_q)

    joblib.dump(final_models, MODEL_PATH)
    pd.concat(oof_frames).to_csv(OOF_PATH, index=False)
    METRICS_PATH.write_text(json.dumps(all_metrics, indent=2) + "\n")

    # ---------------- large-model extrapolation calibration ----------------
    # The efficiency model is trained on <=40B models.  For a 748B MoE its
    # feature-space extrapolation is badly biased low (it predicts ~3% of the
    # V100 prefill roofline, while a directly measured 12xV100 build reaches
    # 53-77%).  Calibrate the *prefill efficiency* of that target with the
    # directly measured 12xV100 anchor, conservatively using the lowest anchor
    # ratio.  This is a scalar correction to eta, not a throughput override:
    # GPU/engine differences still come from the fitted model.
    anchors = pd.read_csv(INF / "data" / "curated" / "pipeline_anchors.csv")
    calib_rows = []
    for _, a in anchors.iterrows():
        model = models[a["model_key"]]
        gpu = gpus[a["gpu_sku"]]
        stages = int(a["n_gpus"])
        L = int(a["prompt_tokens"])
        ideal = ph.pipeline_predict(model, gpu, a["quant"], "auto", "ggml", stages, L, int(a["context_tokens"]), eta_models=None)
        obs_eta = float(a["prefill_tps"]) / ideal["prefill_tps"]
        f, _ = ph.feature_dict(model, gpu, a["quant"], "auto", "ggml", L, int(a["context_tokens"]), 1, "prefill")
        base_eta = final_models["prefill"].predict_one(f)
        calib_rows.append({
            "prompt_tokens": L, "ideal_prefill_tps": ideal["prefill_tps"], "observed_prefill_tps": float(a["prefill_tps"]),
            "observed_eta": obs_eta, "base_model_eta": base_eta, "ratio": obs_eta / base_eta,
        })
    cr = pd.DataFrame(calib_rows)
    # Conservative anchor: the lowest observed efficiency / model ratio.
    factor = float(cr["ratio"].min())
    calibration = {
        "prefill": {
            "deepseek-v4.1-flash": {
                "anchor_source": str(anchors["source"].iloc[0]),
                "anchor_url": str(anchors["source_url"].iloc[0]),
                "anchor_quant": "NVFP4",
                "applies_to_quant": "all quants of this model",
                "anchor_gpu": "v100_32gb_sxm2",
                "anchor_stages": 12,
                "factor": factor,
                "factor_rule": "min(observed_eta / base_model_eta) over anchor rows (conservative)",
                "base_model_eta_median": float(cr["base_model_eta"].median()),
                "observed_eta_median": float(cr["observed_eta"].median()),
                "observed_eta_min": float(cr["observed_eta"].min()),
                "observed_eta_max": float(cr["observed_eta"].max()),
                "eta_cap": float(min(0.9, cr["observed_eta"].max() * 1.05)),
                "rows": calib_rows,
                "note": "Corrects only the model's large-model prefill extrapolation. GPU/engine effects still come from the fitted efficiency model. Anchor uses tuned 1Cat-vLLM PP3xTP4 with NVFP4 experts and GGUF non-experts; decode there uses DSpark and is not used for calibration.",
            }
        }
    }
    CAL_PATH = INF / "models" / "calibration.json"
    CAL_PATH.write_text(json.dumps(calibration, indent=2) + "\n")
    print("\ncalibration:", {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items() if kk in ("factor", "base_model_eta_median", "observed_eta_median", "observed_eta_min", "observed_eta_max", "eta_cap")} for k, v in calibration["prefill"].items()})
    print(f"saved {MODEL_PATH}")
    print(f"saved {OOF_PATH}")
    print(f"saved {METRICS_PATH}")
    print(f"saved {CAL_PATH}")


if __name__ == "__main__":
    main()
