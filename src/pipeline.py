"""
Main experiment pipeline: the identification-threshold audit (Part I) and
the defense-evaluation audit (Part II), rebuilt from the two original
notebooks with the bugs from AUDIT_NOTES.md fixed.

Key differences from the original notebooks:

- A single np.random.Generator, seeded once from config.GLOBAL_SEED, is
  threaded through every defense call. Re-running this script with the
  same seed reproduces the same numbers -- the original notebooks could not
  make that claim.
- Every window's defense is applied to ALL samples in that window (sliding
  AND multi-slice), fixing the Gaussian-only "half raw, half defended" bug.
- The random-chance baseline is computed per window as 1/n_classes using
  the actual number of subjects retained after filtering, not a hardcoded
  3.33% assumed to hold at every window size.
- One attacker framing is used consistently: train and test on the SAME
  condition's distribution (raw, or a given defense tier). This matches the
  adaptive-attacker threat model described in the paper. The alternative
  "train on clean, test on defended" (legacy-enrollment) framing from the
  original notebook's cells 37/42 is kept as a separate, explicitly-labeled
  function (`legacy_enrollment_audit`) rather than silently mixed in.
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from . import config
from .features import extract_subject_dna, load_and_clean, subject_id_from_path


@dataclass
class WindowResult:
    window_seconds: int
    condition: str
    n_samples: int
    n_classes: int
    accuracy_pct: float
    random_baseline_pct: float
    skipped_reason: str | None = None


def discover_files() -> list[str]:
    pattern = os.path.join(config.DATA_DIR, config.FILE_GLOB_PATTERN)
    file_paths = sorted(glob.glob(pattern, recursive=True))
    if config.N_FILES is not None:
        file_paths = file_paths[: config.N_FILES]
    return file_paths


def _windows_for_file(clean_df: pd.DataFrame, rows_per_window: int, step_rows: int):
    """Yield every sliding-window chunk AND every non-overlapping multi-slice
    chunk for one file -- this is the same two-loop slicing strategy the
    original notebooks used, just factored out so the defense gets applied
    identically to both loops (see AUDIT_NOTES.md, bug #2)."""
    n = len(clean_df)
    if n <= rows_per_window:
        return
    for start in range(0, n - rows_per_window, step_rows):
        yield clean_df.iloc[start:start + rows_per_window]
    for start in range(0, n, rows_per_window):
        end = start + rows_per_window
        if end > n:
            break
        yield clean_df.iloc[start:end]


def run_condition(
    file_paths: list[str],
    window_seconds: int,
    condition: str,
    rng: np.random.Generator,
) -> tuple[WindowResult, pd.DataFrame | None]:
    """Run one (window, defense-condition) combination and return the result
    plus the raw feature dataframe (for feature-importance analysis)."""
    from . import defenses

    defense_fn = defenses.DEFENSE_TIERS[condition]
    rows_per_window = int(window_seconds * config.SAMPLING_RATE_HZ)
    step_rows = int(config.SLIDING_STEP_SECONDS * config.SAMPLING_RATE_HZ)

    all_features = []
    for file_path in file_paths:
        sub_id = subject_id_from_path(file_path)
        clean_df = load_and_clean(file_path)
        for chunk in _windows_for_file(clean_df, rows_per_window, step_rows):
            if defense_fn is not None:
                chunk = defense_fn(chunk, rng) if defense_fn.__code__.co_argcount > 1 else defense_fn(chunk)
            dna = extract_subject_dna(chunk, sub_id)
            if dna:
                all_features.append(dna)

    temp_df = pd.DataFrame(all_features).fillna(0)
    if temp_df.empty:
        return WindowResult(window_seconds, condition, 0, 0, float("nan"), float("nan"),
                             skipped_reason="no valid windows extracted"), None

    counts = temp_df["subject_id"].value_counts()
    valid_subjects = counts[counts >= config.MIN_SAMPLES_PER_SUBJECT].index
    filtered_df = temp_df[temp_df["subject_id"].isin(valid_subjects)]

    n_samples = len(filtered_df)
    n_classes = filtered_df["subject_id"].nunique()
    random_baseline_pct = 100.0 / n_classes if n_classes > 0 else float("nan")

    if n_classes < 2:
        return WindowResult(window_seconds, condition, n_samples, n_classes, float("nan"),
                             random_baseline_pct, skipped_reason=f"only {n_classes} class(es) survived filtering"), filtered_df

    test_size = max(n_classes + 1, int(n_samples * 0.3))
    if test_size >= n_samples:
        return WindowResult(window_seconds, condition, n_samples, n_classes, float("nan"),
                             random_baseline_pct,
                             skipped_reason=f"not enough samples ({n_samples}) for {n_classes} classes"), filtered_df

    X = filtered_df.drop(columns=["subject_id"])
    y = filtered_df["subject_id"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=config.GLOBAL_SEED
    )
    clf = RandomForestClassifier(n_estimators=100, random_state=config.GLOBAL_SEED)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test)) * 100.0

    result = WindowResult(window_seconds, condition, n_samples, n_classes, acc, random_baseline_pct)
    return result, filtered_df


def run_full_audit(
    file_paths: list[str] | None = None,
    conditions: list[str] | None = None,
    seed: int = config.GLOBAL_SEED,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """
    Run every (window, condition) combination once and return:
      - a tidy results dataframe (one row per window x condition)
      - a dict of condition -> the feature dataframe from the LARGEST window
        that had enough samples, for feature-importance analysis (explicit
        and logged, unlike the original notebooks which used whatever `rf`
        happened to still be in memory from the last loop iteration).
    """
    if file_paths is None:
        file_paths = discover_files()
    if conditions is None:
        conditions = list(config.DEFENSE_TIERS_TO_RUN)

    rng = np.random.default_rng(seed)
    rows = []
    feature_frames: dict[str, pd.DataFrame] = {}

    for condition in conditions:
        for window_seconds in config.TEST_WINDOWS_SECONDS:
            result, feat_df = run_condition(file_paths, window_seconds, condition, rng)
            rows.append(result.__dict__)
            if result.skipped_reason:
                print(f"[{condition} @ {window_seconds}s] SKIPPED: {result.skipped_reason}")
            else:
                print(f"[{condition} @ {window_seconds}s] n={result.n_samples} "
                      f"classes={result.n_classes} acc={result.accuracy_pct:.2f}% "
                      f"(chance={result.random_baseline_pct:.2f}%)")
            if feat_df is not None and not feat_df.empty:
                # Keep the largest valid feature set per condition for
                # feature-importance analysis -- explicit and reproducible,
                # rather than "whatever the last loop iteration left in memory".
                if condition not in feature_frames or len(feat_df) > len(feature_frames[condition]):
                    feature_frames[condition] = feat_df

    results_df = pd.DataFrame(rows)
    return results_df, feature_frames


def legacy_enrollment_audit(
    file_paths: list[str],
    window_seconds: int,
    condition: str,
    seed: int = config.GLOBAL_SEED,
) -> float:
    """
    The SECOND, different attacker framing that appeared in the original
    notebook's cells 37/42 but was never reconciled with the main analysis:
    train the classifier on CLEAN (raw) gaze, then test it on gaze that has
    been through a defense tier. This models a "stealth enrollment" scenario
    where the attacker already has a clean biometric profile from before the
    defense was deployed. Kept separate and explicitly labeled rather than
    silently blended with the adaptive-attacker numbers in run_full_audit().
    """
    from . import defenses

    defense_fn = defenses.DEFENSE_TIERS[condition]
    rng = np.random.default_rng(seed)
    rows_per_window = int(window_seconds * config.SAMPLING_RATE_HZ)
    step_rows = int(config.SLIDING_STEP_SECONDS * config.SAMPLING_RATE_HZ)

    clean_features, defended_features = [], []
    for file_path in file_paths:
        sub_id = subject_id_from_path(file_path)
        clean_df = load_and_clean(file_path)
        for chunk in _windows_for_file(clean_df, rows_per_window, step_rows):
            dna_clean = extract_subject_dna(chunk, sub_id)
            defended_chunk = defense_fn(chunk, rng) if defense_fn.__code__.co_argcount > 1 else defense_fn(chunk)
            dna_defended = extract_subject_dna(defended_chunk, sub_id)
            if dna_clean and dna_defended:
                clean_features.append(dna_clean)
                defended_features.append(dna_defended)

    df_clean = pd.DataFrame(clean_features).fillna(0)
    df_defended = pd.DataFrame(defended_features).fillna(0)

    X_train = df_clean.drop(columns=["subject_id"])
    y_train = df_clean["subject_id"]
    X_test = df_defended[X_train.columns]
    y_test = df_defended["subject_id"]

    clf = RandomForestClassifier(n_estimators=100, random_state=config.GLOBAL_SEED)
    clf.fit(X_train, y_train)
    return accuracy_score(y_test, clf.predict(X_test)) * 100.0
