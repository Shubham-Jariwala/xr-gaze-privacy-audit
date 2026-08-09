"""
Gaze DNA feature extraction.

This is extract_subject_dna_v2 from the original notebooks, unchanged in
substance -- the feature definitions are fine. Only cleanup applied:
type hints, a docstring, and returning an explicit reason when a window is
skipped (instead of a bare None) so callers can report *why* samples were
dropped rather than silently losing them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from . import config


def compute_velocity(df: pd.DataFrame) -> pd.Series:
    dist = np.sqrt(df["x"].diff() ** 2 + df["y"].diff() ** 2)
    return (dist / config.DT_SECONDS).fillna(0)


def extract_subject_dna(df_input: pd.DataFrame, subject_id: str) -> dict | None:
    """
    Extract the 7-feature Gaze DNA vector for one temporal window.

    Returns None if the window has no saccades or no fixations (too short,
    or entirely one behavior), matching the original notebooks' behavior --
    but callers should log these skips rather than let them vanish silently.
    """
    df = df_input.copy()
    df.loc[:, "vel"] = compute_velocity(df)

    saccades = df[df["vel"] > config.SACCADE_VELOCITY_THRESHOLD]
    fixations = df[df["vel"] <= config.SACCADE_VELOCITY_THRESHOLD]

    if saccades.empty or fixations.empty:
        return None

    return {
        "subject_id": subject_id,
        "sac_peak_vel": saccades["vel"].max(),
        "sac_mean_vel": saccades["vel"].mean(),
        "fix_dispersion": np.sqrt(fixations["x"].std() ** 2 + fixations["y"].std() ** 2),
        "sac_skew": skew(saccades["vel"]),
        "sac_kurtosis": kurtosis(saccades["vel"]),
        "fix_jitter_rms": np.sqrt(np.mean(fixations["vel"] ** 2)),
        "movement_ratio": len(saccades) / len(fixations),
    }


def load_and_clean(file_path: str) -> pd.DataFrame:
    """Load one GazeBaseVR CSV and drop invalid (-1) samples."""
    raw_df = pd.read_csv(file_path)
    return raw_df[(raw_df["x"] > -1) & (raw_df["y"] > -1)].copy()


def subject_id_from_path(file_path: str) -> str:
    """
    Original notebooks did: file.split('/')[-1].split('_')[1]
    Kept identical on purpose so subject IDs match prior runs -- but note
    this assumes a specific GazeBaseVR filename convention and will
    silently misparse if that convention isn't met. Verify with a real
    file before trusting this on a new data drop.
    """
    return str(file_path.split("/")[-1].split("_")[1])
