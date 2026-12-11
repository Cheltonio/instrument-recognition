# Instrument recognition in real music (15.561 HW 4)

Can a model name the predominant instrument in a 3-second clip of real music? This project trains and
evaluates classical ML models on the [IRMAS](https://doi.org/10.5281/zenodo.1290750) dataset (11 instruments)
and compares them with two non-AI baselines. The webpage in `docs/` presents the problem, data, models,
evaluation, findings and limitations.

## What is in this repo

| Path | What it is |
|---|---|
| `src/download_data.py` | Downloads and unzips IRMAS from Zenodo (~11 GB), with checksum checks |
| `src/data.py` | Indexes the training/testing folders; guesses a recording id per excerpt so splits never share a song |
| `src/features.py` | Audio -> 88 features per 3-second window (numpy/scipy only, no librosa) |
| `src/rules.py` | The non-AI baseline: hand-written if-then rules |
| `src/train_eval.py` | Trains baselines + 3 models, evaluates, bootstraps, learning curve, writes `results/` and `docs/figures/` |
| `src/make_manifest.py` | Writes `manifest/*.csv`: every file, label and checksum used |
| `src/make_figures.py` | Redraws every figure from `results/results.json` (no retraining) |
| `src/build_webpage.py` | Builds `docs/index.html` from `results/results.json` (no number is typed by hand) |
| `tests/smoke_test.py` | End-to-end test on synthetic audio (needs no download) |
| `manifest/` | Committed file lists with labels and MD5 checksums (the evaluation data/test cases) |
| `results/` | `results.json` and `test_predictions.csv` from the real run |
| `docs/` | The webpage (serve with GitHub Pages from the `docs/` folder) |
| `writeup/findings.md` | The written interpretation of the results shown on the webpage |

## The audio is not in this repo

IRMAS is licensed CC BY-NC-SA 3.0 (non-commercial, no redistribution), so the audio is not committed.
`src/download_data.py` fetches it from Zenodo, and `manifest/` lists exactly which files and labels the
reported numbers were computed on, with checksums, so anyone can verify they have the same data.

## Reproduce every number and figure

Python 3.10+.

```bash
pip install -r requirements.txt

# 1. get the data (~11 GB, a while)
python src/download_data.py --out data

# 2. (optional) record exactly which files/labels were used
python src/make_manifest.py --train-dir data/IRMAS-TrainingData \
    --test-dirs data/IRMAS-TestingData-Part1 data/IRMAS-TestingData-Part2 data/IRMAS-TestingData-Part3

# 3. features + models + evaluation + figures  (results/results.json, docs/figures/*.png)
python src/train_eval.py --train-dir data/IRMAS-TrainingData \
    --test-dirs data/IRMAS-TestingData-Part1 data/IRMAS-TestingData-Part2 data/IRMAS-TestingData-Part3

# 4. webpage (docs/index.html)
python src/build_webpage.py

# (optional) redraw figures from results.json without retraining
python src/make_figures.py
```

Feature extraction is cached in `cache/`, so re-running step 3 is much faster. Everything is seeded
(`--seed 0` by default). Exact numbers can differ slightly across scikit-learn versions and CPU counts.

On Windows, run the same commands in PowerShell (replace the `\` line continuations with backticks or
put each command on one line).

### Quick check without the dataset

```bash
python tests/smoke_test.py
```

This generates a tiny fake IRMAS-shaped dataset of synthetic tones, runs the whole pipeline, and confirms
the code works, including skipping a deliberately corrupt file. Its numbers mean nothing about real music.

## Method in brief

* **Features:** MFCCs, spectral centroid/bandwidth/rolloff/flatness/contrast, flux, zero-crossing rate,
  loudness variation, bass-energy ratio; mean and standard deviation over each 3 s window.
* **Models:** logistic regression, random forest, gradient boosting. Chosen on a validation set that is
  split **by recording** from the training data.
* **Baselines (non-AI):** majority class; hand-written rules (`src/rules.py`).
* **Test:** the official IRMAS test split, evaluated once after model selection. Longer test excerpts are
  scored window by window and averaged. Reported: accuracy and macro-F1 (average score per instrument) on single-instrument excerpts,
  top-1 hit rate and mean average precision on all excerpts, 95% bootstrap intervals.
* **Error handling:** unreadable files are skipped and reported; mono/stereo and sample rates are normalised;
  short clips are zero-padded; unknown labels are ignored; missing folders give a clear message.

## Secrets

No API keys or credentials are used anywhere in this project.

## Citation

Bosch, J. J., Janer, J., Fuhrmann, F., & Herrera, P. (2012). *A Comparison of Sound Segregation Techniques
for Predominant Instrument Recognition in Musical Audio Signals.* ISMIR. Dataset: IRMAS, Zenodo,
doi:10.5281/zenodo.1290750.
