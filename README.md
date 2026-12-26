# Fairness-Aware Drift Detection & Retraining Pipeline

An end-to-end ML engineering pipeline for loan-approval classification. It trains a baseline model, audits it for fairness and explainability, simulates production drift, and triggers a governed retraining workflow. Everything is tracked in a local MLflow Model Registry.

Dataset: [Loan Approval Classification Data (Kaggle)](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data). It has 45,000 rows, 13 features and the target `loan_status` (1 = approved).

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_pipeline.py            # single end-to-end run (~3 min)
python -m pytest -q               # unit tests for the governance gates
mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs + registry at http://127.0.0.1:5000
```

The dataset is downloaded automatically through the Kaggle API, which needs `~/.kaggle/kaggle.json`. You can also place `loan_data.csv` in `data/` yourself.

Optional flags: `--dp-threshold 0.05`, `--f1-sla 0.85` and `--drift-share 0.30`. For example, `python run_pipeline.py --dp-threshold 0.01` shows the fairness gate blocking promotion of both versions.

## What the pipeline does

| Step | Implementation |
|---|---|
| **1. Baseline** | `Pipeline(ColumnTransformer[StandardScaler, OneHotEncoder], LGBMClassifier)`. Uses 5-fold stratified CV (macro-F1, ROC-AUC). Hyperparameters, metrics and the model are logged to MLflow (SQLite backend, Model Registry). The reference snapshot and explicit schema (numerical / categorical / target / prediction) are saved to `artifacts/reference/`. |
| **2. Fairness audit** | Fairlearn `MetricFrame` gives selection rate, TPR, FPR and F1 per group. It also reports the demographic parity difference and the equalized odds difference. `person_gender` is the protected attribute for mitigation and gating; `age_group` is audited and reported. |
| **2. Mitigation** | Fairlearn `ThresholdOptimizer` (demographic-parity constraint) post-processes the fitted pipeline, using a held-out calibration slice. |
| **2. Explainability** | SHAP `TreeExplainer`: a global beeswarm, global importance aggregated back to the original features, and local waterfalls for the highest- and lowest-scored applicants. The pipeline checks that `person_gender` and `person_age` are not among the top-3 drivers. Plots and JSON are logged to the run and summarised as model-version tags. |
| **3. Drift simulation** | A held-out production pool, split into 5 time windows, simulates an economic downturn. Covariate drift: income -30%, loan amount +35%, interest rate +3 pp, credit score -45, shorter credit history. Concept drift: a lending-policy change. Most applicants with loan/income > 0.40 are now rejected, and more prime, low-leverage applicants are approved. Drift ramps up over windows 0-2, then holds. |
| **3. Monitoring** | Evidently `DataDriftPreset`, with KS tests for numerical and chi-square tests for categorical features (alpha = 0.05). Produces an HTML + JSON report and a compact `drift_summary.json`. Rolling macro-F1 is computed over the production windows. |
| **3. Trigger** | Retraining runs if **> 30% of features drift** OR **rolling macro-F1 < SLA (0.85)**. |
| **3. Retraining** | v2 is trained on the original training data plus the labelled early production windows (weighted 3x). Its fairness thresholds are fitted on recent production data. It is evaluated on the latest, unseen windows. |
| **Governance gate** | Promotion to the `production` alias is **blocked** if mitigated DP difference >= threshold (0.05), or if a sensitive attribute is a top-3 SHAP driver. For v2, it is also blocked if the challenger does not beat the champion on the latest production data. |

## Results (default run)

| Version | Alias | Eval data | Macro-F1 | ROC-AUC | DP diff (gender) | EO diff | Gate |
|---|---|---|---|---|---|---|---|
| 1 | `v1-baseline` | reference test set | 0.898 (CV 0.898) | 0.977 | 0.014 | 0.027 | PASSED → production |
| 2 | `v2-retrained` | latest drifted windows | 0.743 (v1 on same data: 0.660) | 0.900 | 0.034 | 0.067 | PASSED, beats champion → **production** |

Monitoring results:

- **Drifted features:** 7 of 13 (54%): `loan_int_rate`, `loan_percent_income`, `credit_score`, `person_income`, `loan_amnt`, `cb_person_cred_hist_length` and `person_gender` (borderline false positive, see notes).
- **v1 macro-F1 by window:** 0.847 → 0.758 → 0.684 → 0.651 → 0.667. The rolling value (last 2 windows) is 0.659, below the 0.85 SLA.
- **Result:** both trigger conditions fired, so retraining ran automatically.
- **v2 on the original (pre-drift) test set:** macro-F1 0.843. It trades some old-regime accuracy for the new regime.
- **Age-group audit (reported, not gated):** DP difference 0.059 for v1 and 0.173 for v2. This is driven mostly by the small 50+ group (about 1% of rows), so the estimates are noisy.
- **SHAP:** the top drivers are `previous_loan_defaults_on_file`, `loan_percent_income` and `loan_int_rate`. Gender accounts for about 0.3% of total |SHAP| and age for about 1%.

## Acceptance criteria → where to verify

1. **Tracked lineage.** Look at registered model `loan_approval_classifier`, versions 1 and 2, with aliases `v1-baseline` and `v2-retrained` (plus `production`). Each version has tags for F1, ROC-AUC, DP diff, EO diff, SHAP top features, SHAP sensitive share and the gate outcome. Each run holds `shap/*.png`, `shap/shap_summary.json`, `fairness/*.csv` and `governance/promotion_gate.json`.
2. **Drift report.** See `artifacts/drift/drift_report.html` (Evidently, drifted columns highlighted), `drift_report.json` and `drift_summary.json`, which lists `drifted_features` with p-values and mean shifts. These are also logged to the `monitoring-drift-check` MLflow run.
3. **Automated gate.** The logic is in `pipeline/gate.py::promotion_gate` and is applied in `run_pipeline.py`. It is covered by `tests/test_gates.py`, and the `--dp-threshold 0.01` run shows it blocking.

## Project layout

```
run_pipeline.py          # single end-to-end orchestration script
pipeline/
  config.py              # schema, hyperparameters, governance thresholds
  data.py                # Kaggle download, cleaning, reference snapshot + schema
  model.py               # sklearn Pipeline + LightGBM, CV, metrics
  fairness.py            # Fairlearn audit + ThresholdOptimizer wrapper
  explain.py             # SHAP global/local explanations
  simulate.py            # synthetic covariate + concept drift
  drift.py               # Evidently drift report + rolling F1
  gate.py                # promotion gate + retraining trigger
  registry.py            # MLflow logging, registry, aliases
tests/test_gates.py
artifacts/               # generated reports, plots, summaries
```

## Notes & limitations

- **The baseline is already near parity on gender** (raw DP diff about 0.004). `ThresholdOptimizer` is randomized and fitted on a held-out slice, so out-of-sample DP difference can move by a couple of points either way. In this run it rose slightly while staying well under 0.05. With a genuinely biased model it would close the gap. Re-weighting would be a gentler alternative when the raw model already passes.
- **Age is audited but not gated.** Its DP difference is above 0.05, mostly because the 50+ group is tiny. The next step would be to add `age_group` to the gate as well (with a minimum group size or confidence intervals).
- **`person_gender` drift (p ≈ 0.01) is not simulated.** Evidently's chi-square test uses the reference proportions as fixed expected values, so it slightly overstates drift between two random samples. The trigger would still fire without it (6/13 = 46%).
- In a real system the gate would run before deployment, and the retraining job would be scheduled (e.g. Airflow or cron) on a stream of new batches. This script runs the whole lifecycle once, in order, so it can be reproduced.
- Each run resets `mlflow.db`, `mlruns/` and `artifacts/`, so the registry always shows one clean v1 → v2 lineage.
