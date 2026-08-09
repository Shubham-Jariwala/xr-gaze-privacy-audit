#!/usr/bin/env python3
"""
Single entry point to reproduce every number in the paper.

Usage:
    export GAZEBASEVR_DIR=/path/to/extracted/gazebasevr   # folder containing *_TEX.csv
    python scripts/run_all_experiments.py

Outputs (all written to ./results/):
    results.csv                 -- one row per (window, condition): n_samples,
                                    n_classes, accuracy_pct, random_baseline_pct
    feature_importance_<cond>.csv -- feature importances for the largest valid
                                      window per condition
    legacy_enrollment.csv       -- the separate "train-clean/test-defended"
                                    framing, run at the 25s window used in the
                                    original notebook's stealth-enrollment cells

This does NOT download GazeBaseVR for you -- see data/README.md for that,
since the dataset is not something this repo should redistribute.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src import config
from src.pipeline import discover_files, run_full_audit, legacy_enrollment_audit


def main():
    os.makedirs(config.RESULTS_DIR, exist_ok=True)

    file_paths = discover_files()
    print(f"Found {len(file_paths)} files under {config.DATA_DIR} "
          f"(N_FILES cap = {config.N_FILES})")
    if not file_paths:
        print("No files found. Set GAZEBASEVR_DIR or edit src/config.py:DATA_DIR. "
              "See data/README.md for how to obtain GazeBaseVR.")
        return

    results_df, feature_frames = run_full_audit(file_paths)
    results_path = os.path.join(config.RESULTS_DIR, "results.csv")
    results_df.to_csv(results_path, index=False)
    print(f"\nWrote {results_path}")

    # Feature importance per condition, from the largest valid window's data
    # -- explicit and logged, not "whatever model was left in memory".
    for condition, feat_df in feature_frames.items():
        X = feat_df.drop(columns=["subject_id"])
        y = feat_df["subject_id"]
        clf = RandomForestClassifier(n_estimators=100, random_state=config.GLOBAL_SEED)
        clf.fit(X, y)
        importances = pd.DataFrame({
            "feature": X.columns,
            "importance": clf.feature_importances_,
        }).sort_values("importance", ascending=False)
        out_path = os.path.join(config.RESULTS_DIR, f"feature_importance_{condition}.csv")
        importances.to_csv(out_path, index=False)
        print(f"Wrote {out_path} (n={len(feat_df)} samples, "
              f"{y.nunique()} subjects)")

    # Legacy-enrollment framing (separate from the main adaptive-attacker
    # numbers above -- see pipeline.legacy_enrollment_audit docstring).
    legacy_rows = []
    for condition in ["gaussian", "laplacian_quant", "laplacian_poly", "four_layer"]:
        acc = legacy_enrollment_audit(file_paths, window_seconds=25, condition=condition)
        legacy_rows.append({"condition": condition, "window_seconds": 25, "accuracy_pct": acc})
        print(f"[legacy enrollment @ 25s, {condition}] acc={acc:.2f}%")
    pd.DataFrame(legacy_rows).to_csv(
        os.path.join(config.RESULTS_DIR, "legacy_enrollment.csv"), index=False
    )

    print("\nDone. Re-run generate_figures.py in figures/ to regenerate charts from these CSVs.")


if __name__ == "__main__":
    main()
