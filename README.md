# XR Gaze Privacy Audit

Code and data accompanying the manuscript **"Privacy at a Glance: Quantifying and Mitigating Gaze-Based Biometric Identification Risk in Extended Reality,"** submitted to *IEEE Transactions on Visualization and Computer Graphics*.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21857051.svg)](https://doi.org/10.5281/zenodo.21857051)
> **Anonymity notice:** this repository is maintained anonymously for the duration of double-anonymized peer review. Author identity will be added upon acceptance.

## What this is

This repository supports an empirical study of gaze data as a biometric identifier in Extended Reality (XR), in two parts:

1. **Identification threshold** — how quickly passive gaze exposure allows an adversary to re-identify a user, measured via a sliding-window audit over the [GazeBaseVR](https://www.nature.com/articles/s41597-022-01239-4) dataset.
2. **Obfuscation defenses** — four increasingly sophisticated privacy mechanisms (Gaussian noise → Laplacian + quantization → + polynomial warping → + temporal jitter), evaluated for both re-identification risk and interaction utility.

Full methodology, results, and discussion are in the manuscript; this repository provides the code and derived results needed to reproduce them.

## Status

⚠️ **Identification-threshold results (Part I) are final and deterministic.** No randomness is involved in that pipeline, so results are exactly reproducible.

⚠️ **Defense-evaluation results (Part II) are being finalized.** An earlier version of this pipeline had two issues, now fixed in `src/`:
- Noise injection was not seeded, so repeated runs produced different numbers.
- The Gaussian-noise defense condition had an evaluation bug that let raw, undefended samples leak into the "defended" dataset.

See `AUDIT_NOTES.md` for full details. `results/` contains both the original provisional numbers (clearly labeled) and, once re-run, the corrected values.

## Repository structure

```
├── AUDIT_NOTES.md              # Detailed writeup of issues found and fixed in the original pipeline
├── data/README.md              # How to obtain GazeBaseVR (not redistributed here — see Data below)
├── notebooks/original/         # Original exploratory notebooks, kept as-is for provenance
├── src/                        # Cleaned, seeded, reproducible pipeline
│   ├── config.py                 # All constants, paths, hyperparameters
│   ├── features.py                # Gaze DNA feature extraction
│   ├── defenses.py                 # Four obfuscation tiers (seeded)
│   └── pipeline.py                  # Experiment loops, both attacker framings
├── scripts/run_all_experiments.py  # Single entry point: reproduces every result
├── figures/generate_figures.py     # Regenerates every figure from results/*.csv
├── results/                    # CSV outputs (raw identification + all four defense tiers)
└── paper/                      # Manuscript (PDF)
```

## Data availability

This repository does **not** redistribute the GazeBaseVR dataset itself (a few GB, and not ours to redistribute). See `data/README.md` for the original source and citation. `results/*.csv` contains our **derived** results (accuracy figures, feature importances) computed from that dataset, which we do share here.

## Reproducing the results

```bash
pip install -r requirements.txt

# 1. Obtain GazeBaseVR (see data/README.md) and point the pipeline at it
export GAZEBASEVR_DIR=/path/to/extracted/gazebasevr

# 2. Run the full pipeline
python scripts/run_all_experiments.py      # writes results/*.csv
python figures/generate_figures.py          # writes figures/output/*.png

# 3. Verify determinism: re-run step 2 and diff the two results.csv files.
#    They should be identical — this is the reproducibility guarantee the
#    original pipeline lacked.
```

## Citation

If you use this code or these results, please cite the associated manuscript. Full citation details will be added upon publication; in the meantime, please cite this repository directly via its Zenodo DOI (badge above).

```bibtex
@misc{anonymous_xr_gaze_privacy,
  title        = {Privacy at a Glance: Quantifying and Mitigating Gaze-Based Biometric Identification Risk in Extended Reality},
  author       = {Anonymous},
  year         = {2026},
  note         = {Manuscript under review, IEEE Transactions on Visualization and Computer Graphics},
  howpublished = {\url{https://doi.org/PLACEHOLDER}}
}
```

The underlying dataset should be cited separately:

> Lohr, D.J., Komogortsev, O.V. GazeBaseVR, a large-scale longitudinal eye-tracking dataset in virtual reality. *Sci Data* 9, 271 (2022).

## License

Code in this repository is released under the [MIT License](LICENSE). This applies to the code and derived results only — it does not extend any rights to the GazeBaseVR dataset itself, which remains under its original authors' terms.
