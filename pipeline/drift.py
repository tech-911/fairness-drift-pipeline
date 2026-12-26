"""Production health: Evidently data-drift report + rolling F1."""
import json
from pathlib import Path

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score

from . import config as C


def drift_report(reference: pd.DataFrame, current: pd.DataFrame, out_dir: Path) -> dict:
    """Run statistical drift tests per feature (KS for numerical, chi-square for
    categorical, alpha = DRIFT_P_VALUE). Saves Evidently HTML + JSON and a
    compact JSON summary listing which features drifted."""
    out_dir.mkdir(parents=True, exist_ok=True)
    definition = DataDefinition(numerical_columns=C.NUMERICAL_FEATURES,
                                categorical_columns=C.CATEGORICAL_FEATURES)
    report = Report([DataDriftPreset(
        columns=C.FEATURES, num_method="ks", cat_method="chisquare",
        threshold=C.DRIFT_P_VALUE, drift_share=C.DRIFT_SHARE_THRESHOLD,
    )])
    snapshot = report.run(
        current_data=Dataset.from_pandas(current[C.FEATURES], data_definition=definition),
        reference_data=Dataset.from_pandas(reference[C.FEATURES], data_definition=definition),
    )
    paths = {"html": out_dir / "drift_report.html", "json": out_dir / "drift_report.json",
             "summary": out_dir / "drift_summary.json"}
    snapshot.save_html(str(paths["html"]))
    snapshot.save_json(str(paths["json"]))

    per_feature = {}
    for m in snapshot.dict()["metrics"]:
        cfg = m.get("config", {})
        if cfg.get("type", "").endswith("ValueDrift"):
            p = float(m["value"])
            per_feature[cfg["column"]] = {
                "test": cfg["method"], "p_value": p, "drift_detected": p < C.DRIFT_P_VALUE,
                "type": "numerical" if cfg["column"] in C.NUMERICAL_FEATURES else "categorical",
            }
    for f, info in per_feature.items():  # magnitude of shift for readability
        if info["type"] == "numerical":
            info["reference_mean"] = round(float(reference[f].mean()), 3)
            info["current_mean"] = round(float(current[f].mean()), 3)

    drifted = sorted([f for f, v in per_feature.items() if v["drift_detected"]],
                     key=lambda f: per_feature[f]["p_value"])
    summary = {
        "n_features": len(per_feature), "n_drifted": len(drifted),
        "drift_share": len(drifted) / max(len(per_feature), 1),
        "drift_share_threshold": C.DRIFT_SHARE_THRESHOLD, "alpha": C.DRIFT_P_VALUE,
        "dataset_drift": len(drifted) / max(len(per_feature), 1) > C.DRIFT_SHARE_THRESHOLD,
        "drifted_features": drifted,
        "per_feature": per_feature,
    }
    paths["summary"].write_text(json.dumps(summary, indent=2))
    return {**summary, "paths": paths}


def rolling_f1(prod: pd.DataFrame, k: int = 2) -> dict:
    """Macro-F1 per production window and a rolling mean over the last k windows."""
    window_f1 = [
        float(f1_score(g[C.TARGET], g[C.PREDICTION], average="macro"))
        for _, g in prod.groupby("window", sort=True)
    ]
    rolling = pd.Series(window_f1).rolling(k, min_periods=1).mean().tolist()
    return {"window_f1": window_f1, "rolling_f1": rolling, "rolling_k": k,
            "rolling_f1_latest": rolling[-1], "f1_sla": C.F1_SLA}
