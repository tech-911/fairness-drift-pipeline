"""End-to-end Fairness-Aware Drift Detection & Retraining Pipeline.

    python run_pipeline.py

Step 1  Train + log + register baseline model (v1-baseline), save reference snapshot/schema
Step 2  Fairness audit (Fairlearn), ThresholdOptimizer mitigation, SHAP, promotion gate
Step 3  Simulated production drift -> Evidently drift report -> conditional retraining
        trigger -> v2-retrained trained, audited, gated, registered
"""
import argparse
import json
import os
import shutil
import sys
import warnings

import mlflow
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pipeline import config as C
from pipeline import data, drift, explain, fairness, gate, model, registry, simulate

warnings.filterwarnings("ignore")


def banner(msg: str) -> None:
    print("\n" + "=" * 78 + f"\n{msg}\n" + "=" * 78, flush=True)


def train_cycle(label: str, train_df: pd.DataFrame, eval_df: pd.DataFrame,
                client, prod_weight: float | None = None, extra_eval: dict | None = None) -> dict:
    """Train -> CV -> mitigate -> audit -> explain -> gate -> register one model version."""
    out_dir = C.ARTIFACTS_DIR / label
    out_dir.mkdir(parents=True, exist_ok=True)

    # Hold out a calibration slice for the ThresholdOptimizer (avoids fitting
    # group thresholds on in-sample, over-confident scores).
    # When recent production labels are available, calibrate on those so the
    # group thresholds reflect the current regime.
    if "is_production" in train_df and train_df["is_production"].any():
        prod_rows = train_df[train_df["is_production"]]
        _, calib_df = train_test_split(prod_rows, test_size=0.3, stratify=prod_rows[C.TARGET],
                                       random_state=C.RANDOM_STATE)
        fit_df = train_df.drop(index=calib_df.index)
    else:
        fit_df, calib_df = train_test_split(train_df, test_size=0.15, stratify=train_df[C.TARGET],
                                            random_state=C.RANDOM_STATE)
    X_tr, y_tr = train_df[C.FEATURES], train_df[C.TARGET]

    with mlflow.start_run(run_name=label) as run:
        mlflow.set_tags({"model_version_label": label, "sensitive_feature": C.SENSITIVE_FEATURE})
        mlflow.log_params({f"lgbm_{k}": v for k, v in C.LGBM_PARAMS.items()})
        mlflow.log_params({
            "model_type": "LightGBM in sklearn Pipeline(ColumnTransformer)",
            "mitigation": "fairlearn.ThresholdOptimizer(demographic_parity)",
            "dp_threshold": C.DP_DIFF_THRESHOLD, "cv_folds": C.CV_FOLDS,
            "n_train": len(train_df), "n_eval": len(eval_df),
            "production_sample_weight": prod_weight or 1.0,
        })

        # --- Cross-validation ------------------------------------------------
        cv_metrics = model.cross_validate_pipeline(model.build_pipeline(), X_tr, y_tr)
        mlflow.log_metrics(cv_metrics)
        print(f"[{label}] CV macro-F1 {cv_metrics['cv_f1_macro_mean']:.4f} "
              f"| CV ROC-AUC {cv_metrics['cv_roc_auc_mean']:.4f}")

        # --- Fit + raw evaluation -------------------------------------------
        pipe = model.build_pipeline()
        fit_kwargs = {}
        if prod_weight and "is_production" in fit_df:
            fit_kwargs["clf__sample_weight"] = np.where(fit_df["is_production"], prod_weight, 1.0)
        pipe.fit(fit_df[C.FEATURES], fit_df[C.TARGET], **fit_kwargs)

        y_ev = eval_df[C.TARGET]
        proba = pipe.predict_proba(eval_df[C.FEATURES])[:, 1]
        raw_pred = (proba >= 0.5).astype(int)
        raw_metrics = model.evaluate(y_ev, raw_pred, proba, prefix="test_raw_")
        raw_fair, raw_groups = fairness.audit(y_ev, raw_pred, eval_df[C.SENSITIVE_FEATURE], "raw_")

        # --- Mitigation ------------------------------------------------------
        fair_model = fairness.FairModel(pipe).fit(calib_df, calib_df[C.TARGET])
        fair_pred = fair_model.predict(eval_df)
        fair_metrics = model.evaluate(y_ev, fair_pred, proba, prefix="test_")
        mit_fair, mit_groups = fairness.audit(y_ev, fair_pred, eval_df[C.SENSITIVE_FEATURE], "mitigated_")
        age_fair, age_groups = fairness.audit(y_ev, fair_pred, eval_df["age_group"], "age_audit_")

        all_metrics = {**raw_metrics, **fair_metrics, **raw_fair, **mit_fair, **age_fair}
        if extra_eval:
            for name, df in extra_eval.items():
                p = fair_model.predict(df)
                all_metrics.update(model.evaluate(df[C.TARGET], p, fair_model.predict_proba(df)[:, 1],
                                                  prefix=f"{name}_"))
        mlflow.log_metrics(all_metrics)
        registry.log_frame(raw_groups, "fairness/by_gender_raw.csv")
        registry.log_frame(mit_groups, "fairness/by_gender_mitigated.csv")
        registry.log_frame(age_groups, "fairness/by_age_group_mitigated.csv")
        print(f"[{label}] eval macro-F1 raw {raw_metrics['test_raw_f1_macro']:.4f} -> "
              f"mitigated {fair_metrics['test_f1_macro']:.4f}")
        print(f"[{label}] demographic parity diff raw {raw_fair['raw_demographic_parity_diff']:.4f} -> "
              f"mitigated {mit_fair['mitigated_demographic_parity_diff']:.4f} "
              f"| equalized odds diff {mit_fair['mitigated_equalized_odds_diff']:.4f}")
        print(mit_groups.round(4).to_string())

        # --- SHAP ------------------------------------------------------------
        sample = eval_df.sample(min(1000, len(eval_df)), random_state=C.RANDOM_STATE)
        shap_res = explain.explain(pipe, sample, out_dir, label)
        for p in shap_res["plots"].values():
            mlflow.log_artifact(str(p), artifact_path="shap")
        registry.log_json(shap_res["summary"], "shap/shap_summary.json")
        mlflow.log_metrics({f"shap_share_{k}": v for k, v in
                            shap_res["summary"]["sensitive_importance_share"].items()})
        print(f"[{label}] SHAP top-{C.SHAP_TOP_K}: {shap_res['summary']['top_k_features']} "
              f"| sensitive share: {shap_res['summary']['sensitive_importance_share']}")

        # --- Promotion gate --------------------------------------------------
        g = gate.promotion_gate(mit_fair["mitigated_demographic_parity_diff"],
                                shap_res["summary"]["sensitive_in_top_k"])
        registry.log_json(g.as_dict(), "governance/promotion_gate.json")
        mlflow.set_tag("promotion_gate", "PASSED" if g.passed else "BLOCKED")

        # --- Register --------------------------------------------------------
        version = registry.log_and_register(
            fair_model, eval_df, alias=label, client=client,
            tags={
                "label": label,
                "f1_macro": f"{fair_metrics['test_f1_macro']:.4f}",
                "roc_auc": f"{fair_metrics.get('test_roc_auc', float('nan')):.4f}",
                "cv_f1_macro": f"{cv_metrics['cv_f1_macro_mean']:.4f}",
                "demographic_parity_diff": f"{mit_fair['mitigated_demographic_parity_diff']:.4f}",
                "equalized_odds_diff": f"{mit_fair['mitigated_equalized_odds_diff']:.4f}",
                "shap_top_features": shap_res["summary"]["top_k_features"],
                "shap_sensitive_share": shap_res["summary"]["sensitive_importance_share"],
                "run_id": run.info.run_id,
            },
        )
        print(f"[{label}] registered '{C.REGISTERED_MODEL_NAME}' version {version} "
              f"(alias '{label}') | promotion gate: {'PASSED' if g.passed else 'BLOCKED'} {g.reasons}")

        summary = {
            "label": label, "registry_version": version, "run_id": run.info.run_id,
            "metrics": {**cv_metrics, **all_metrics}, "promotion_gate": g.as_dict(),
            "shap": shap_res["summary"],
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return {"summary": summary, "fair_model": fair_model, "gate": g, "version": version}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dp-threshold", type=float, default=C.DP_DIFF_THRESHOLD,
                    help="max demographic parity difference allowed for promotion (default %(default)s)")
    ap.add_argument("--f1-sla", type=float, default=C.F1_SLA,
                    help="rolling macro-F1 SLA that triggers retraining (default %(default)s)")
    ap.add_argument("--drift-share", type=float, default=C.DRIFT_SHARE_THRESHOLD,
                    help="share of drifted features that triggers retraining (default %(default)s)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    C.DP_DIFF_THRESHOLD, C.F1_SLA, C.DRIFT_SHARE_THRESHOLD = args.dp_threshold, args.f1_sla, args.drift_share
    print(f"Thresholds: DP diff < {C.DP_DIFF_THRESHOLD} | F1 SLA {C.F1_SLA} | drift share > {C.DRIFT_SHARE_THRESHOLD}")
    for p in [C.ARTIFACTS_DIR, C.ROOT / "mlruns"]:
        shutil.rmtree(p, ignore_errors=True)
    (C.ROOT / "mlflow.db").unlink(missing_ok=True)
    C.ARTIFACTS_DIR.mkdir(parents=True)
    client = registry.setup()

    # ---------------------------------------------------------------- Step 1
    banner("STEP 1 - Train & register baseline model")
    df = data.load_data()
    print(f"Loaded {len(df):,} rows | approval rate {df[C.TARGET].mean():.3f}")
    train_df, rest = train_test_split(df, test_size=0.4, stratify=df[C.TARGET],
                                      random_state=C.RANDOM_STATE)
    test_df, prod_pool = train_test_split(rest, test_size=0.5, stratify=rest[C.TARGET],
                                          random_state=C.RANDOM_STATE)
    print(f"train {len(train_df):,} | reference/test {len(test_df):,} | production pool {len(prod_pool):,}")

    # ---------------------------------------------------------------- Step 2
    banner("STEP 2 - Fairness & explainability audit -> v1-baseline")
    v1 = train_cycle("v1-baseline", train_df, test_df, client)
    print("Promotion:", registry.promote(client, v1["version"], v1["gate"].passed, v1["gate"].reasons))

    # Reference snapshot = held-out test data + v1 predictions (production baseline).
    reference = test_df.copy()
    reference[C.PREDICTION] = v1["fair_model"].predict(reference)
    ref_paths = data.save_reference(reference, C.ARTIFACTS_DIR / "reference")
    with mlflow.start_run(run_id=v1["summary"]["run_id"]):
        mlflow.log_artifact(str(ref_paths["reference"]), "reference")
        mlflow.log_artifact(str(ref_paths["schema"]), "reference")

    # ---------------------------------------------------------------- Step 3
    banner("STEP 3 - Simulated production drift & monitoring")
    prod = simulate.make_production_batch(prod_pool)
    prod[C.PREDICTION] = v1["fair_model"].predict(prod)
    prod.to_csv(C.ARTIFACTS_DIR / "production_batch.csv", index=False)
    print(f"Production batch: {len(prod):,} rows, {prod.attrs['n_label_flips']} labels flipped (concept drift)")

    with mlflow.start_run(run_name="monitoring-drift-check") as mrun:
        drift_res = drift.drift_report(reference, prod, C.ARTIFACTS_DIR / "drift")
        rolling = drift.rolling_f1(prod)
        trig = gate.retrain_trigger(drift_res["drift_share"], rolling["rolling_f1_latest"])
        mlflow.log_metrics({"drift_share": drift_res["drift_share"],
                            "n_drifted_features": drift_res["n_drifted"],
                            "rolling_f1_latest": rolling["rolling_f1_latest"]})
        for i, f1 in enumerate(rolling["window_f1"]):
            mlflow.log_metric("window_f1_macro", f1, step=i)
        for p in drift_res["paths"].values():
            mlflow.log_artifact(str(p), "drift")
        registry.log_json({"trigger": trig.as_dict(), "rolling": rolling}, "governance/retrain_trigger.json")
        mlflow.set_tag("retrain_triggered", str(trig.passed))

    print(f"Drifted features ({drift_res['n_drifted']}/{drift_res['n_features']} = "
          f"{drift_res['drift_share']:.0%}): {drift_res['drifted_features']}")
    print(f"Window macro-F1 (v1): {[round(x, 4) for x in rolling['window_f1']]} | "
          f"rolling (last {rolling['rolling_k']}): {rolling['rolling_f1_latest']:.4f} | SLA {C.F1_SLA}")
    print(f"Drift report: {drift_res['paths']['html']}")

    result = {"v1": v1["summary"], "drift": {k: v for k, v in drift_res.items() if k != "paths"},
              "rolling_f1": rolling, "retrain_trigger": trig.as_dict()}

    if trig.passed:
        print("ALERT: retraining triggered ->", "; ".join(trig.reasons))
        banner("STEP 3b - Automated retraining -> v2-retrained")
        # Labels for the earlier production windows have "arrived"; latest windows are held out.
        cutoff = C.ROLLING_WINDOWS - 2
        labelled = prod[prod["window"] < cutoff].assign(is_production=True)
        holdout = prod[prod["window"] >= cutoff]
        retrain_df = pd.concat([train_df.assign(is_production=False), labelled], ignore_index=True)
        v2 = train_cycle("v2-retrained", retrain_df, holdout, client, prod_weight=3.0,
                         extra_eval={"orig_test": test_df})

        # Champion / challenger on the latest production windows.
        v1_hold = model.evaluate(holdout[C.TARGET], v1["fair_model"].predict(holdout))["f1_macro"]
        v2_hold = v2["summary"]["metrics"]["test_f1_macro"]
        better = v2_hold >= v1_hold
        print(f"Champion/challenger on latest production windows: v1 F1 {v1_hold:.4f} vs v2 F1 {v2_hold:.4f}")
        reasons = list(v2["gate"].reasons) + ([] if better else ["challenger does not beat champion"])
        print("Promotion:", registry.promote(client, v2["version"], v2["gate"].passed and better, reasons))
        result.update({"v2": v2["summary"],
                       "champion_challenger": {"v1_holdout_f1": v1_hold, "v2_holdout_f1": v2_hold}})
    else:
        print("No retraining needed.")

    prod_alias = client.get_model_version_by_alias(C.REGISTERED_MODEL_NAME, "production") \
        if "production" in client.get_registered_model(C.REGISTERED_MODEL_NAME).aliases else None
    result["production_version"] = prod_alias.version if prod_alias else None
    (C.ARTIFACTS_DIR / "run_summary.json").write_text(json.dumps(result, indent=2, default=str))

    banner("DONE")
    for mv in client.search_model_versions(f"name='{C.REGISTERED_MODEL_NAME}'"):
        print(f"  version {mv.version}: label={mv.tags.get('label')} f1={mv.tags.get('f1_macro')} "
              f"dp_diff={mv.tags.get('demographic_parity_diff')} gate={mv.tags.get('promotion_gate')}")
    print(f"  production alias -> version {result['production_version']}")
    print(f"  Summary: {C.ARTIFACTS_DIR / 'run_summary.json'}")
    print(f"  MLflow UI: mlflow ui --backend-store-uri {C.MLFLOW_TRACKING_URI}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
