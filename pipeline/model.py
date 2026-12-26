"""Model definition, cross-validation and evaluation."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C


def build_pipeline(params: dict | None = None) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), C.NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             C.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return Pipeline([
        ("preprocess", pre),
        ("clf", LGBMClassifier(**(params or C.LGBM_PARAMS))),
    ])


def cross_validate_pipeline(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE)
    res = cross_validate(pipe, X, y, cv=cv, scoring={"f1_macro": "f1_macro", "roc_auc": "roc_auc"})
    return {
        "cv_f1_macro_mean": float(np.mean(res["test_f1_macro"])),
        "cv_f1_macro_std": float(np.std(res["test_f1_macro"])),
        "cv_roc_auc_mean": float(np.mean(res["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(res["test_roc_auc"])),
    }


def evaluate(y_true, y_pred, y_proba=None, prefix: str = "") -> dict:
    out = {
        f"{prefix}f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        f"{prefix}accuracy": float(accuracy_score(y_true, y_pred)),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        out[f"{prefix}roc_auc"] = float(roc_auc_score(y_true, y_proba))
    return out
