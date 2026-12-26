"""Unit tests for the governance gates (run: python -m pytest -q)."""
from pipeline import config as C
from pipeline.gate import promotion_gate, retrain_trigger


def test_promotion_passes_when_fair():
    g = promotion_gate(dp_diff=0.01, sensitive_in_top_k=[])
    assert g.passed


def test_promotion_blocked_when_disparity_exceeds_threshold():
    g = promotion_gate(dp_diff=C.DP_DIFF_THRESHOLD + 0.01, sensitive_in_top_k=[])
    assert not g.passed
    assert "demographic parity" in g.reasons[0]


def test_promotion_blocked_at_exact_threshold():
    assert not promotion_gate(dp_diff=C.DP_DIFF_THRESHOLD, sensitive_in_top_k=[]).passed


def test_promotion_blocked_when_sensitive_feature_dominates_shap():
    g = promotion_gate(dp_diff=0.0, sensitive_in_top_k=["person_gender"])
    assert not g.passed


def test_retrain_triggered_by_drift_share():
    assert retrain_trigger(drift_share=0.31, rolling_f1=0.99).passed


def test_retrain_triggered_by_f1_below_sla():
    assert retrain_trigger(drift_share=0.0, rolling_f1=C.F1_SLA - 0.01).passed


def test_no_retrain_when_healthy():
    g = retrain_trigger(drift_share=0.30, rolling_f1=C.F1_SLA + 0.01)
    assert not g.passed and g.reasons == ["model healthy"]
