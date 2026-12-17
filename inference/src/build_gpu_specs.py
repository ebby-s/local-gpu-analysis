#!/usr/bin/env python3
"""Build the inference-study GPU table from the market study's GPU specs.

The market study records peak HBM bandwidth and FP16 dense TFLOPS.  For
quantized LLM inference we also need a representative low-bit compute ceiling.
That number is deliberately simple and documented rather than pretending to be
a per-kernel measurement.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "config" / "gpu_specs.json"
DST = ROOT / "inference" / "config" / "gpu_inference_specs.json"


def family(arch: str) -> str:
    a = arch.lower()
    if "volta" in a:
        return "Volta"
    if "pascal" in a:
        return "Pascal"
    if "turing" in a:
        return "Turing"
    if "ampere" in a:
        return "Ampere"
    if "ada" in a:
        return "Ada"
    if "blackwell" in a:
        return "Blackwell"
    if "cdna 1" in a:
        return "CDNA1"
    if "cdna 2" in a:
        return "CDNA2"
    if "rdna 4" in a:
        return "RDNA4"
    if "rdna 3" in a:
        return "RDNA3"
    if "rdna 2" in a:
        return "RDNA2"
    if "vega" in a:
        return "Vega"
    return arch


def quant_compute(gpu: dict, fam: str) -> float:
    """Representative dense compute ceiling for quantized (mostly W4A16) kernels.

    * Pascal P40: FP16 is 1/64 rate, so quantized ggml kernels use DP4A/int8.
      A conservative DP4A-equivalent ceiling is used (about 2x the baseline
      fp32 vector rate).
    * P100: no DP4A, quantized matmuls dequantize to FP16 vector math.
    * Volta: FP16 tensor cores (no INT8 tensor cores).
    * Turing and newer NVIDIA: INT8 tensor cores at 2x the dense FP16 rate.
    * AMD: FP16 matrix/vector rate from the market study; no extra multiplier
      is assumed for INT8.
    """
    vendor = gpu.get("vendor", "")
    fp16 = float(gpu["fp16_dense_tflops"])
    sku = gpu["sku"]
    if vendor == "NVIDIA":
        if fam == "Pascal":
            if sku.startswith("p40"):
                return 24.0
            return fp16
        if fam == "Volta":
            return fp16
        if fam in {"Turing", "Ampere", "Ada", "Blackwell"}:
            return fp16 * 2.0
        return fp16
    return fp16


EXTRA_GPUS = [
    {"sku": "rtx_3060_12gb", "name": "GeForce RTX 3060 12GB", "vendor": "NVIDIA", "architecture": "Ampere", "release_year": 2021,
     "vram_gb": 12, "memory_type": "GDDR6", "bandwidth_gbs": 360, "fp16_dense_tflops": 51.2, "tdp_w": 170, "form_factor": "PCIe", "llm_notes": "Popular 12GB Ampere card; many community reports."},
    {"sku": "rtx_3080_20gb", "name": "GeForce RTX 3080 20GB (modded)", "vendor": "NVIDIA", "architecture": "Ampere", "release_year": 2024,
     "vram_gb": 20, "memory_type": "GDDR6X", "bandwidth_gbs": 760, "fp16_dense_tflops": 119, "tdp_w": 320, "form_factor": "PCIe", "llm_notes": "Modded 20GB RTX 3080; specs approximate."},
    {"sku": "rtx_3080_ti_12gb", "name": "GeForce RTX 3080 Ti 12GB", "vendor": "NVIDIA", "architecture": "Ampere", "release_year": 2021,
     "vram_gb": 12, "memory_type": "GDDR6X", "bandwidth_gbs": 912, "fp16_dense_tflops": 174, "tdp_w": 350, "form_factor": "PCIe", "llm_notes": "12GB high-bandwidth Ampere card."},
    {"sku": "rtx_2080_ti_22gb", "name": "GeForce RTX 2080 Ti 22GB (modded)", "vendor": "NVIDIA", "architecture": "Turing", "release_year": 2024,
     "vram_gb": 22, "memory_type": "GDDR6", "bandwidth_gbs": 616, "fp16_dense_tflops": 107, "tdp_w": 250, "form_factor": "PCIe", "llm_notes": "Modded 22GB RTX 2080 Ti; specs approximate."},
]


def _china_specs() -> list[dict]:
    """Include China-market SKUs not present in the UK market config.

    The China study has its own audited GPU spec table (including modded and
    China-specific cards).  Read it when present so the inference predictor can
    score every card in that notebook without an external name mapping.
    """
    path = ROOT / "china" / "data" / "processed" / "gpu_comparison.csv"
    if not path.exists():
        return []
    import pandas as pd
    df = pd.read_csv(path)
    out = []
    for _, r in df.iterrows():
        if pd.isna(r.get("fp16_dense_tflops")) or pd.isna(r.get("bandwidth_gbs")) or pd.isna(r.get("vram_gb")):
            continue
        out.append({
            "sku": r["sku"], "name": r["name"], "vendor": r["vendor"], "architecture": r["architecture"],
            "release_year": int(r["release_year"]) if pd.notna(r.get("release_year")) else None,
            "vram_gb": float(r["vram_gb"]), "memory_type": r.get("memory_type", ""),
            "bandwidth_gbs": float(r["bandwidth_gbs"]), "fp16_dense_tflops": float(r["fp16_dense_tflops"]),
            "tdp_w": float(r.get("tdp_w")) if pd.notna(r.get("tdp_w")) else None,
            "form_factor": r.get("form_factor", ""), "llm_notes": "Spec from the China used-GPU study table.",
        })
    return out


def main() -> None:
    specs = json.loads(SRC.read_text())
    existing = {g["sku"] for g in specs}
    specs.extend(g for g in EXTRA_GPUS if g["sku"] not in existing)
    existing = {g["sku"] for g in specs}
    specs.extend(g for g in _china_specs() if g["sku"] not in existing)
    out = []
    for g in specs:
        fam = family(g.get("architecture", ""))
        out.append(
            {
                "sku": g["sku"],
                "name": g["name"],
                "vendor": g["vendor"],
                "architecture": g["architecture"],
                "gpu_family": fam,
                "release_year": g.get("release_year"),
                "vram_gb": g["vram_gb"],
                "memory_type": g.get("memory_type"),
                "bandwidth_gbs": g["bandwidth_gbs"],
                "fp16_dense_tflops": g["fp16_dense_tflops"],
                "quant_compute_tflops": round(quant_compute(g, fam), 2),
                "tdp_w": g.get("tdp_w"),
                "form_factor": g.get("form_factor"),
                "notes": g.get("llm_notes", ""),
            }
        )
    DST.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(out)} GPUs to {DST}")


if __name__ == "__main__":
    main()
