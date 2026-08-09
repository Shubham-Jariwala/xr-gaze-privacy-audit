"""
Gaze obfuscation defenses -- Gaussian, Laplacian+quantization,
+polynomial warping, +temporal jitter.

FIXES applied relative to the original notebooks:

1. Every function takes an explicit `rng: np.random.Generator` instead of
   calling the bare `np.random.*` global functions. This is what actually
   makes results reproducible -- pass `np.random.default_rng(seed)` from
   the caller and every run with the same seed produces the same noise.

2. Gaussian defense no longer has the "only blurs half the samples" bug.
   In the original proposal-3-v1.ipynb, the Gaussian audit loop applied
   noise inside the multi-slice (non-overlapping) loop but NOT inside the
   sliding-window (overlapping) loop, so roughly half the "defended"
   training data was actually raw, undefended data. Here, `apply_gaussian_blur`
   is applied uniformly to every window before feature extraction, same as
   the other three defenses always were.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def apply_gaussian_blur(df: pd.DataFrame, rng: np.random.Generator, sigma: float = config.GAUSSIAN_SIGMA) -> pd.DataFrame:
    out = df.copy()
    out["x"] = out["x"] + rng.normal(0, sigma, size=len(out))
    out["y"] = out["y"] + rng.normal(0, sigma, size=len(out))
    return out


def apply_laplacian_quantization(
    df: pd.DataFrame,
    rng: np.random.Generator,
    scale: float = config.LAPLACE_SCALE,
    quant_step: float = config.QUANTIZATION_STEP_DEG,
) -> pd.DataFrame:
    out = df.copy()
    out["x"] = out["x"] + rng.laplace(0, scale, size=len(out))
    out["y"] = out["y"] + rng.laplace(0, scale, size=len(out))
    inv_step = 1.0 / quant_step
    out["x"] = np.round(out["x"] * inv_step) / inv_step
    out["y"] = np.round(out["y"] * inv_step) / inv_step
    return out


def apply_polynomial_warp(df: pd.DataFrame, coeffs: tuple = config.POLY_COEFFS) -> pd.DataFrame:
    out = df.copy()
    a, b, c, d = coeffs
    for col in ("x", "y"):
        v = out[col]
        out[col] = a * v**3 + b * v**2 + c * v + d
    return out


def apply_temporal_jitter(df: pd.DataFrame, rng: np.random.Generator, intensity: int = config.TEMPORAL_JITTER_SAMPLES) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    shuffled_index = np.arange(n) + rng.integers(-intensity, intensity + 1, size=n)
    shuffled_index = np.clip(shuffled_index, 0, n - 1)
    return out.iloc[shuffled_index].reset_index(drop=True)


# --- Named tiers, matching the four tiers described in the paper -----------

def tier1_gaussian(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return apply_gaussian_blur(df, rng)


def tier2_laplacian_quant(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return apply_laplacian_quantization(df, rng)


def tier3_laplacian_poly(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    protected = apply_laplacian_quantization(df, rng)
    return apply_polynomial_warp(protected)


def tier4_full_stack(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    protected = apply_laplacian_quantization(df, rng)
    warped = apply_polynomial_warp(protected)
    return apply_temporal_jitter(warped, rng)


DEFENSE_TIERS = {
    "raw": None,
    "gaussian": tier1_gaussian,
    "laplacian_quant": tier2_laplacian_quant,
    "laplacian_poly": tier3_laplacian_poly,
    "four_layer": tier4_full_stack,
}
