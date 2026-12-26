"""Fairness audit (Fairlearn) and post-processing mitigation."""
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from fairlearn.postprocessing import ThresholdOptimizer
from sklearn.metrics import f1_score

from . import config as C


def audit(y_true, y_pred, sensitive: pd.Series, prefix: str = "") -> tuple[dict, pd.DataFrame]:
    """Return scalar disparity metrics and a per-group breakdown."""
    mf = MetricFrame(
        metrics={
            "selection_rate": selection_rate,
            "tpr": true_positive_rate,
            "fpr": false_positive_rate,
            "f1_macro": lambda yt, yp: f1_score(yt, yp, average="macro"),
        },
        y_true=y_true, y_pred=y_pred, sensitive_features=sensitive,
    )
    by_group = mf.by_group.copy()
    by_group["count"] = sensitive.value_counts().reindex(by_group.index)
    metrics = {
        f"{prefix}demographic_parity_diff": float(
            demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive)),
        f"{prefix}equalized_odds_diff": float(
            equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive)),
        f"{prefix}selection_rate_min": float(by_group["selection_rate"].min()),
        f"{prefix}selection_rate_max": float(by_group["selection_rate"].max()),
    }
    return metrics, by_group


class FairModel:
    """A fitted pipeline wrapped by a Fairlearn ThresholdOptimizer.

    Group-specific decision thresholds are chosen to satisfy demographic parity.
    `predict` needs the sensitive feature, which is read from the input frame.
    """

    def __init__(self, pipeline, sensitive_feature: str = C.SENSITIVE_FEATURE):
        self.pipeline = pipeline
        self.sensitive_feature = sensitive_feature
        self.optimizer = ThresholdOptimizer(
            estimator=pipeline,
            constraints="demographic_parity",
            objective="accuracy_score",
            predict_method="predict_proba",
            prefit=True,
        )

    def fit(self, X: pd.DataFrame, y):
        self.optimizer.fit(X[C.FEATURES], y, sensitive_features=X[self.sensitive_feature])
        return self

    def predict(self, X: pd.DataFrame):
        return self.optimizer.predict(
            X[C.FEATURES], sensitive_features=X[self.sensitive_feature],
            random_state=C.RANDOM_STATE,
        )

    def predict_proba(self, X: pd.DataFrame):
        # Scores from the underlying model (thresholds are applied in predict).
        return self.pipeline.predict_proba(X[C.FEATURES])
