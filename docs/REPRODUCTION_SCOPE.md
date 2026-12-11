# What the commands reproduce

| Command | Reproduces | Does not reproduce |
|---|---|---|
| `scripts/check_data.py` | File integrity, causal masks and disjoint vessel roles | Independent provenance of raw acquisition |
| `scripts/reproduce_registration.py` | Original mean-translation estimate for one real historical window | Full coordinate calibration, identity association, held-out registration CDF |
| `scripts/reproduce_baseline.py` | AIS-CV metrics on 26 public test condition samples | Full-paper AIS-only benchmark table |
| `scripts/evaluate_checkpoints.py` | Seed-3/fold-1 DA-CFP and shared-gate predictions for two held-out vessels | Five-seed/four-fold aggregate results |
| `scripts/train_demo.py` | Model training, train-only scales, inner validation selection and held-out testing on public data | The larger original training data or its archived optimum |

The eight vessels are selected before performance inspection: two smallest original vessel identifiers per existing fold among vessels with support for all six cutoffs somewhere in their records. Conditions within the chosen vessels retain their original eligibility; missing long-cutoff decisions are not invented. Public identifiers replace the original identifiers. No error-based screening or post-hoc favourable-case selection is used.

The original model operation files are retained with package-local imports and unused top-level wrappers removed. Fixed-kernel mode freezes the AIS decay parameters at zero. Module G predicts two weights for axis-specific fusion. In the archived shared control, the two logits are averaged and broadcast before sigmoid. No new model operation or alternative gate is substituted during packaging.

Checkpoints are from models trained without the released test fold. They may contain information learned from original training vessels absent from this small release. Replaying them and retraining only on the released subset are intentionally separate commands.

The released features are already aligned. The raw video-to-geography calibration, identity matching, source sampling and complete observational archive are not included. The package cannot be used to claim an independent reconstruction of those upstream stages.

Reference CSVs contain genuine archived metrics restricted to the released held-out vessels. The local verification records document numerical replay, not new scientific estimates or proof of out-of-domain generalisation. No model ranking is required for the package to pass its software checks.

The repository does not include third-party implementations, external Area-I material, manuscript files, author emails, review instructions or private identifier maps. Data and code licensing are listed separately in `LICENSE_STATUS.md`.
