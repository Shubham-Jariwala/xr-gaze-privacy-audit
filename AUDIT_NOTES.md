# Audit Notes

This documents what was found when the original Colab/Kaggle notebooks
(`notebooks/original/proposal-2-2.ipynb` and `proposal-3-v1.ipynb`) were
recovered and compared against the numbers that had made it into the paper.

## Root cause of nearly everything

**No random seed is set anywhere in either notebook** for the actual noise
injection. `train_test_split` and `RandomForestClassifier` use
`random_state=42`, but `apply_biometric_blur`, `apply_laplacian_defense`,
`apply_polynomial_perturbation`, and `apply_temporal_jitter` all call the
bare `np.random.*` global functions with no seed. Every execution of those
cells draws different noise, so every run of "the same" experiment produces
different accuracy numbers. This is why the written paper, the original
chart PNGs shipped in the submission folders, and this recovered notebook
all disagree with each other for nominally the same experiment.

**Fix**: `src/defenses.py` takes an explicit `np.random.Generator` seeded
once in `src/pipeline.py` from `config.GLOBAL_SEED`. Re-running
`scripts/run_all_experiments.py` with the same seed now reproduces the same
numbers every time.

## Specific bugs found

### 1. Gaussian defense loop only blurs half its samples

In `proposal-3-v1.ipynb`, the cell under the "Guassian" markdown header
slices each file two ways: an overlapping sliding-window loop, and a
non-overlapping multi-slice loop. Noise is applied inside the multi-slice
loop only — the sliding-window loop's line `#blurred_chunk =
apply_biometric_blur(...)` is commented out and the raw `chunk` is used
instead. The other three defenses (Laplacian, Laplacian+warp, 4-layer)
apply their transform in both loops correctly. Net effect: the "Gaussian
defended" training/test data was a mix of actually-defended and
actually-raw samples, which is not a clean measurement of the Gaussian
defense.

**Fix**: `src/pipeline.py::_windows_for_file` yields chunks from both
slicing strategies, and the defense function is applied uniformly to every
chunk before feature extraction, for every condition including Gaussian.

### 2. Two incompatible attacker framings, never reconciled

Cells computing the main `final_results` dict (Gaussian/Laplacian/Poly/
4-layer sweeps) train and test the classifier on the SAME condition's
distribution — e.g., train on Gaussian-blurred data, test on
Gaussian-blurred data. This matches the paper's stated "adaptive attacker"
threat model.

Separately, cells 37 and 42 in `proposal-3-v1.ipynb` do something different:
train the classifier on CLEAN data, then test it on DEFENDED data. This
models an attacker who already enrolled a biometric profile before the
defense was deployed ("legacy enrollment"). It reports a very different
number (10.00% accuracy at 25s, sigma=3.5) that never appears in any
version of the paper.

**Fix**: kept as two explicitly separate functions —
`pipeline.run_full_audit()` for the adaptive-attacker framing (the paper's
primary claim) and `pipeline.legacy_enrollment_audit()` for the
legacy-enrollment framing, run separately and reported separately, not
blended.

### 3. Random-chance baseline hardcoded at a flat 3.33%

Every plotting cell in both notebooks draws the random-chance line at a
constant 3.3% or 3.33% (`1/30`), regardless of how many subjects actually
survived the `>= 2 samples` filter for that specific window. Subject counts
drop hard at long windows (see below), so the true chance baseline rises as
the window grows — it is not a constant.

**Fix**: `pipeline.run_condition()` computes `random_baseline_pct =
100 / n_classes` per window and logs it alongside accuracy.

### 4. "N=30" is not 30 subjects

Both notebooks use `file_paths[:30]` — the first 30 *files* found by the
glob pattern — and the paper describes this as "a 30-subject pool." Whether
that's actually 30 distinct subjects depends on whether each subject
contributes exactly one file; this was never verified in either notebook.
Separately, real sample counts collapse at long windows:

| Window (s) | Samples (raw, identification run) |
|---|---|
| 2  | 528 |
| 5  | 280 |
| 10 | 171 |
| 15 | 115 |
| 20 | 76  |
| 25 | 42  |
| 30 | 13  |

13 total samples at the 30-second window is a very thin basis for a 100%
accuracy claim, regardless of how many subjects it spans.

### 5. Feature-importance chart uses whatever model was last in memory

In `proposal-2-2.ipynb`, the feature-importance plotting cells call
`rf.feature_importances_` on whatever `rf` object is currently in the
notebook's memory — which, by the time you reach that cell, is the model
from the LAST iteration of the window-sweep loop, i.e. the 30-second window
model trained on 13 samples. There is no deliberate choice of which window's
model to report feature importances for.

**Fix**: `pipeline.run_full_audit()` explicitly tracks and returns the
largest valid feature dataframe per condition, and
`scripts/run_all_experiments.py` trains one importance model per condition
from that, logging the sample size used.

### 6. Hyperparameter mismatch between paper text and code

The written paper states "Gaussian Blurring (sigma = 1.0)" but the notebook
cell that actually produced the reported Gaussian numbers used
`blur_sigma = 0.425` (after an earlier sweep tried values from 0.1 to 3.0
looking for the best-performing sigma). Decide which value you want to
report and make sure the paper text and the code agree — `src/config.py`
currently defaults to 1.0 to match the paper; change it there if you'd
rather report the 0.425 run.

## Real numbers recovered from the notebooks (single un-reseeded run)

These are what the recovered notebooks actually output, not what any
version of the paper says. Given bugs #1-#3 above, treat the identification
numbers (no randomness involved) as trustworthy, and the defense numbers as
**provisional pending a reseeded re-run** with the fixed code in `src/`.

**Identification threshold (raw, undefended) — deterministic, trustworthy:**

| Window (s) | Samples | Accuracy |
|---|---|---|
| 2  | 528 | 43.04% |
| 5  | 280 | 85.71% |
| 10 | 171 | 72.55% |
| 15 | 115 | 76.47% |
| 20 | 76  | 80.00% |
| 25 | 42  | 94.12% |
| 30 | 13  | 100.00% |

**Feature importance (computed on the 30s/13-sample model — see bug #5, treat with caution):**

movement_ratio 0.175, fix_jitter_rms 0.175, sac_peak_vel 0.155, sac_skew
0.138, sac_kurtosis 0.129, fix_dispersion 0.116, sac_mean_vel 0.112

**Defense tiers (provisional — see bugs #1, #2, #6 before trusting these):**

| Window (s) | Gaussian | Laplacian+Quant | Laplacian+Poly | 4-Layer |
|---|---|---|---|---|
| 2  | 9.30  | 10.47 | 16.00 | 10.00 |
| 5  | 18.48 | 13.04 | 6.52  | 10.87 |
| 10 | 35.09 | 22.81 | 25.00 | 11.11 |
| 15 | 47.50 | 37.50 | 33.33 | 33.33 |
| 20 | 51.85 | 44.44 | 42.11 | 15.79 |
| 25 | 33.33 | 50.00 | 54.55 | 63.64 |
| 30 | 45.45 | 81.82 | 50.00 | 62.50 |

## Recommended next step

1. Get GazeBaseVR onto a machine with real compute (see `data/README.md`).
2. `pip install -r requirements.txt`
3. `python scripts/run_all_experiments.py`
4. `python figures/generate_figures.py`
5. Compare the fresh `results/results.csv` against the provisional table
   above. If they're close, the provisional numbers were fine and the bugs
   didn't materially change the conclusions. If they're not close — trust
   the fresh run, and update `paper/` accordingly.
6. Re-run step 3 a second time with the same seed and confirm you get
   bit-for-bit identical numbers. That's the actual fix being verified, not
   just "different numbers that might be more correct."
