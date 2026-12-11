# DA-CFP: partial reproducibility package

**A small AIS–CCTV feature release for reproducing causal registration, AIS-CV evaluation and archived DA-CFP/shared-gate inference.**

[中文使用说明](README_zh.md) · [Data format](docs/DATA_FORMAT.md) · [Reproduction scope](docs/REPRODUCTION_SCOPE.md) · [Licensing status](LICENSE_STATUS.md)

This package accompanies *DA-CFP: Direction-Axis Fusion of Aging AIS Reports and Continuous Video for Vessel Trajectory Prediction in Bridge Waterways*, submitted to IEEE Transactions on Intelligent Transportation Systems. The repository is https://github.com/1932576475/DA-CFP-reproducibility and the archived release v1.0.0 is citable as **10.5281/zenodo.25085846** (concept DOI); see [docs/CITATION.md](docs/CITATION.md). The package does not redistribute the manuscript, raw video, third-party datasets or third-party baseline implementations.

## What is included

| Component | Included scope |
|---|---|
| Paired features | 8 de-identified vessels, 24 decisions, 117 condition-specific samples |
| Cutoff conditions | Natural, 10, 30, 60, 120 and 240 s |
| Labels | Actual recorded AIS positions at irregular queries `10 < h <= 180 s` |
| Data split | Original vessel-fold membership retained; 4 train / 2 validation / 2 test vessels |
| Registration | One real six-pair causal support window; translation-estimate replay |
| Archived models | One seed (`3`), one held-out fold (`1`), DA-CFP and shared-gate control |
| Training | Runnable from-scratch demonstration on the released subset |
| Metrics | Ship-macro ADE, final-query FDE, along-channel and cross-channel MAE, metres |

**These are partial reproduction results, not the full-paper five-seed/four-fold tables.** Archived checkpoints were trained on the original larger training set. Their released test vessels were held out. The subset training example has only the public training vessels and therefore is a different, smaller training experiment.

## Quick start: Numpy only

Use Python 3.10–3.12. Run these commands from this directory:

```bash
python -m pip install -e .
python scripts/run_demo.py
```

Without PyTorch, this validates the data and checksums, replays historical registration and reproduces the AIS-CV reference. No GPU, pandas, parquet reader or local private path is required.

## Replay the two neural checkpoints

```bash
python -m pip install -r requirements-model.txt
python scripts/run_demo.py
python -m unittest discover -s tests -v
```

The reference environment uses **PyTorch 2.3.1**, Numpy 1.26.4, Python 3.12 and CPU inference with one thread. The archived weights are Numpy arrays loaded with `allow_pickle=False`. PyTorch 2.5.0 CPU has also been tested for inference; exact floating-point identity across environments is not promised. Checkpoint metrics are checked against the original archived per-sequence records with a 0.001 m numerical tolerance. This is a software replay tolerance, not a prediction-accuracy claim.

Outputs:

```text
outputs/
  registration/support_pairs.csv
  baseline/per_sequence.csv
  baseline/summary.csv
  replay/per_sequence.csv
  replay/summary.csv
  replay/verification.json
  replay/*_predictions.npz
```

The summary reports each cutoff separately. `cutoff_s=0` means the natural reporting condition. Cutoff duration is not the prediction horizon.

## Train from scratch

```bash
python scripts/train_demo.py --gate axis --seed 3 --epochs 150
python scripts/train_demo.py --gate shared --seed 3 --epochs 150
```

Both runs retain the original compact backbone, optimizer, batch size, loss form and validation-selection logic. The sole gate difference matches the archived code. The training data are smaller than those behind the archived checkpoints. Use `--epochs 20` for a shorter smoke test; it is not a paper training run. A fresh output directory is required for every run, so existing results cannot be silently overwritten.

The training script uses validation vessels to select the checkpoint, then evaluates test vessels once. It does not tune on test data. Loss scales are fitted only on the released training samples. The primary configuration is **R+B+axis-specific G, cross-channel coefficient 1, fixed causal kernels, no optional L regularizers**. Shared gating averages the two gate logits before applying one common sigmoid weight, exactly as in the released archived implementation; it is not substituted with a newly designed head.

## Repository layout

```text
data/          portable NPZ features, public sample identities, schema
checkpoints/   archived inference weights and scoped protocol descriptions
reference/     original held-out metrics and local verification records
src/da_cfp/    model operations, loading and metric helpers
scripts/       validation, baseline, registration, checkpoint replay, training
tests/         data, mask, split and model-contract checks
docs/          feature definitions, reproduction scope and citation notes
outputs/       regenerated results; ignored by Git
```

`MANIFEST.sha256` covers the shipped files. A full raw-video preprocessing pipeline, all main-table baselines, external Area-I data and a complete five-seed/four-fold rerun are outside this partial release.

## License and citation

Code and data licensing require the authors' final confirmation; see `LICENSE_STATUS.md`. Do not infer redistribution permissions for raw videos or third-party resources from this package. For citation details, see `docs/CITATION.md`. No paper DOI or publication status is invented.
