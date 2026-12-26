"""Governance gates: promotion gate and retraining trigger."""
from dataclasses import dataclass, field

from . import config as C


@dataclass
class GateResult:
    passed: bool
    reasons: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"passed": self.passed, "reasons": self.reasons}


def promotion_gate(dp_diff: float, sensitive_in_top_k: list,
                   dp_threshold: float | None = None) -> GateResult:
    """Block promotion if fairness disparity exceeds threshold or sensitive
    attributes dominate the model's top decision drivers."""
    dp_threshold = C.DP_DIFF_THRESHOLD if dp_threshold is None else dp_threshold
    reasons = []
    if dp_diff >= dp_threshold:
        reasons.append(f"demographic parity difference {dp_diff:.4f} >= threshold {dp_threshold}")
    if sensitive_in_top_k:
        reasons.append(f"sensitive features in top-{C.SHAP_TOP_K} SHAP drivers: {sensitive_in_top_k}")
    return GateResult(passed=not reasons, reasons=reasons or ["all fairness checks passed"])


def retrain_trigger(drift_share: float, rolling_f1: float,
                    drift_threshold: float | None = None,
                    f1_sla: float | None = None) -> GateResult:
    """Return passed=True when retraining should be TRIGGERED."""
    drift_threshold = C.DRIFT_SHARE_THRESHOLD if drift_threshold is None else drift_threshold
    f1_sla = C.F1_SLA if f1_sla is None else f1_sla
    reasons = []
    if drift_share > drift_threshold:
        reasons.append(f"{drift_share:.0%} of features drifted (> {drift_threshold:.0%})")
    if rolling_f1 < f1_sla:
        reasons.append(f"rolling macro-F1 {rolling_f1:.4f} below SLA {f1_sla}")
    return GateResult(passed=bool(reasons), reasons=reasons or ["model healthy"])
