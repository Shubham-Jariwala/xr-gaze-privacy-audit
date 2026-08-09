"""
Shared configuration for the gaze-privacy audit pipeline.

Everything that was previously a magic number scattered across two
notebooks lives here, in one place, so a re-run is actually reproducible.
"""

import os

# --- Reproducibility --------------------------------------------------------
# THE fix for the #1 root-cause bug found in the original notebooks: neither
# apply_biometric_blur, apply_laplacian_defense, apply_polynomial_perturbation,
# nor apply_temporal_jitter ever seeded numpy's RNG. Every run therefore drew
# different noise, which is why the written paper, the original chart PNGs,
# and the notebooks all disagreed with each other for "the same" experiment.
GLOBAL_SEED = 42

# --- Data ---------------------------------------------------------------
# Directory containing the extracted GazeBaseVR *_TEX.csv files.
# Override with the GAZEBASEVR_DIR environment variable rather than editing
# this file, so paths don't drift between Colab / Kaggle / local machines
# the way they did across the original two notebooks (which hardcoded
# /kaggle/working/... and /kaggle/input/... paths that didn't even agree
# with each other).
DATA_DIR = os.environ.get("GAZEBASEVR_DIR", "./data/extracted")
FILE_GLOB_PATTERN = "**/*_TEX.csv"

# How many subject files to use. The original notebooks silently used
# file_paths[:30] ("first 30 files") and called it "N=30 subjects" in the
# paper -- these are not the same thing if any subject has multiple files.
# Set to None to use every file found.
N_FILES = 30

SAMPLING_RATE_HZ = 250
DT_SECONDS = 1.0 / SAMPLING_RATE_HZ

# --- Feature extraction -----------------------------------------------------
SACCADE_VELOCITY_THRESHOLD = 50  # deg/s, same as extract_subject_dna_v2

# --- Experiment windows ------------------------------------------------------
TEST_WINDOWS_SECONDS = [2, 5, 10, 15, 20, 25, 30]
SLIDING_STEP_SECONDS = 5
MIN_SAMPLES_PER_SUBJECT = 2  # subjects with fewer samples than this are dropped

# --- Defense hyperparameters -------------------------------------------------
# NOTE: the written paper says "Gaussian Blurring (sigma = 1.0)" but the
# notebook cell that actually produced the reported numbers used
# blur_sigma = 0.425. Pick the value you actually want to report and make
# sure the paper text says the same number.
GAUSSIAN_SIGMA = 1.0
LAPLACE_SCALE = 1.0
QUANTIZATION_STEP_DEG = 0.5
POLY_COEFFS = (0.05, -0.1, 1.2, 0.5)
TEMPORAL_JITTER_SAMPLES = 2

RESULTS_DIR = "./results"

# Which named conditions run_full_audit() runs by default. Keys must match
# defenses.DEFENSE_TIERS.
DEFENSE_TIERS_TO_RUN = ["raw", "gaussian", "laplacian_quant", "laplacian_poly", "four_layer"]

