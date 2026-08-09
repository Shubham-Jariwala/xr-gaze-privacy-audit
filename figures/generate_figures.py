#!/usr/bin/env python3
"""
Regenerates every data-driven figure in the paper FROM results/results.csv
(produced by scripts/run_all_experiments.py) -- not from hardcoded arrays.

This supersedes the earlier standalone generate_figures.py that shipped with
the merged manuscript, which had the table values hardcoded because the
original analysis code hadn't been found yet. Now that it has, this version
reads the real, reproducible numbers instead.

Usage:
    python figures/generate_figures.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from src import config

OUT = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUT, exist_ok=True)

RESULTS_CSV = os.path.join(config.RESULTS_DIR, "results.csv")

plt.rcParams.update({
    "figure.dpi": 200, "font.size": 12, "axes.grid": True,
    "grid.alpha": 0.3, "grid.linestyle": "--",
    "axes.spines.top": False, "axes.spines.right": False,
})
COLORS = {"gaussian": "#ED7D31", "laplacian_quant": "#548235",
          "laplacian_poly": "#2E75B6", "four_layer": "#C00000", "raw": "#1F3864"}
LABELS = {"gaussian": "Gaussian Noise", "laplacian_quant": "Laplacian + Quantization",
          "laplacian_poly": "Laplacian + Polynomial Warping", "four_layer": "Full 4-Layer Stack",
          "raw": "Raw (undefended)"}


def pct_axis(ax):
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.set_ylim(0, 105)


def annotate(ax, x, y, color="black", dy=3):
    for xi, yi in zip(x, y):
        if pd.isna(yi):
            continue
        ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points",
                     xytext=(0, dy), ha="center", fontsize=9, fontweight="bold", color=color)


def main():
    if not os.path.exists(RESULTS_CSV):
        print(f"No {RESULTS_CSV} found. Run scripts/run_all_experiments.py first.")
        return

    df = pd.read_csv(RESULTS_CSV)

    # ---- Figure: raw identification threshold ----
    raw = df[df.condition == "raw"].sort_values("window_seconds")
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    ax.plot(raw.window_seconds, raw.accuracy_pct, marker="o", color=COLORS["raw"],
            linewidth=2.5, markersize=7, label="Identification accuracy")
    # per-window random baseline, not a flat constant
    ax.plot(raw.window_seconds, raw.random_baseline_pct, color="red", linestyle="--",
            linewidth=1.8, label="Random baseline (1/n_classes, per window)")
    annotate(ax, raw.window_seconds, raw.accuracy_pct, color=COLORS["raw"])
    ax.set_xlabel("Gaze Exposure Time (seconds)")
    ax.set_ylabel("Identification Accuracy (%)")
    ax.set_title("The Identification Threshold: How Fast Privacy Is Lost")
    pct_axis(ax)
    ax.set_xticks(config.TEST_WINDOWS_SECONDS)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_identification_threshold.png")
    plt.close(fig)

    # ---- Figure: combined defense comparison ----
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    for condition in ["gaussian", "laplacian_quant", "laplacian_poly", "four_layer"]:
        sub = df[df.condition == condition].sort_values("window_seconds")
        ax.plot(sub.window_seconds, sub.accuracy_pct, marker="o", color=COLORS[condition],
                 linewidth=2.2, markersize=6, label=LABELS[condition])
    ax.set_xlabel("Gaze Exposure Time (seconds)")
    ax.set_ylabel("Identification Accuracy (%)")
    ax.set_title("Comparison of Privacy Defenses Across Exposure Windows")
    pct_axis(ax)
    ax.set_xticks(config.TEST_WINDOWS_SECONDS)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig_combined_comparison.png")
    plt.close(fig)

    # ---- Per-tier figures ----
    for condition in ["gaussian", "laplacian_quant", "laplacian_poly", "four_layer"]:
        sub = df[df.condition == condition].sort_values("window_seconds")
        rawsub = raw.set_index("window_seconds").reindex(sub.window_seconds)
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        ax.plot(sub.window_seconds, rawsub.accuracy_pct.values, marker="o", color="#999999",
                linewidth=2, markersize=6, linestyle=":", label="Raw baseline (undefended)")
        ax.plot(sub.window_seconds, sub.accuracy_pct, marker="s", color=COLORS[condition],
                linewidth=2.5, markersize=7, label="Defended")
        annotate(ax, sub.window_seconds, sub.accuracy_pct, color=COLORS[condition], dy=-14)
        ax.set_xlabel("Gaze Exposure Time (seconds)")
        ax.set_ylabel("Identification Accuracy (%)")
        ax.set_title(f"{LABELS[condition]} vs. Raw Baseline")
        pct_axis(ax)
        ax.set_xticks(config.TEST_WINDOWS_SECONDS)
        ax.legend(loc="upper left", frameon=True, fontsize=10)
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig_{condition}_defense.png")
        plt.close(fig)

    # ---- Feature importance (per condition, if the CSV exists) ----
    for condition in ["raw", "gaussian", "laplacian_quant", "laplacian_poly", "four_layer"]:
        fi_path = os.path.join(config.RESULTS_DIR, f"feature_importance_{condition}.csv")
        if not os.path.exists(fi_path):
            continue
        fi = pd.read_csv(fi_path).sort_values("importance")
        fig, ax = plt.subplots(figsize=(7.5, 4.8))
        colors = plt.cm.viridis_r([i / max(len(fi) - 1, 1) for i in range(len(fi))])
        bars = ax.barh(fi.feature, fi.importance, color=colors)
        for bar, val in zip(bars, fi.importance):
            ax.text(val + 0.002, bar.get_y() + bar.get_height() / 2, f"{val:.3f}",
                    va="center", fontsize=10, fontweight="bold")
        ax.set_xlabel("Importance Score")
        ax.set_ylabel("Gaze DNA Feature")
        ax.set_title(f"Biometric \u2018Leakiness\u2019 \u2014 condition: {condition}")
        fig.tight_layout()
        fig.savefig(f"{OUT}/fig_feature_importance_{condition}.png")
        plt.close(fig)

    print(f"Figures written to {OUT}")


if __name__ == "__main__":
    main()
