# Data

This repo does not include the GazeBaseVR dataset itself (it's a few GB and
not ours to redistribute).

## Get it

Download from figshare and extract here:

```bash
wget -O gazebasevr.zip "https://figshare.com/ndownloader/articles/21308391/versions/1"
unzip -q gazebasevr.zip -d ./data/extracted
```

Then either:
- set `GAZEBASEVR_DIR=./data/extracted` before running scripts, or
- edit `DATA_DIR` in `src/config.py` directly.

The pipeline looks for files matching `**/*_TEX.csv` (the "Reading" task)
under that directory, same as both original notebooks.

## Citation

Lohr, D.J., Komogortsev, O.V. GazeBaseVR, a large-scale longitudinal
eye-tracking dataset in virtual reality. *Sci Data* 9, 271 (2022).
