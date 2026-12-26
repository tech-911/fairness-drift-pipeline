"""Central configuration for the fairness-aware drift detection pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
RAW_DATA_PATH = DATA_DIR / "loan_data.csv"
KAGGLE_DATASET = "taweilo/loan-approval-classification-data"

# MLflow: a local SQLite backend is needed for the Model Registry.
MLFLOW_TRACKING_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
MLFLOW_ARTIFACT_ROOT = (ROOT / "mlruns").as_uri()
EXPERIMENT_NAME = "loan-approval-fairness-drift"
REGISTERED_MODEL_NAME = "loan_approval_classifier"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# ---- Data schema -----------------------------------------------------------
TARGET = "loan_status"          # 1 = approved, 0 = rejected
PREDICTION = "prediction"
NUMERICAL_FEATURES = [
    "person_age",
    "person_income",
    "person_emp_exp",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
    "credit_score",
]
CATEGORICAL_FEATURES = [
    "person_gender",
    "person_education",
    "person_home_ownership",
    "loan_intent",
    "previous_loan_defaults_on_file",
]
FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

# Protected attributes. Gender is the primary sensitive feature used for the
# mitigation + promotion gate; age group is audited and reported as well.
SENSITIVE_FEATURE = "person_gender"
AUDIT_ONLY_SENSITIVE = ["age_group"]
# Features treated as direct sensitive attributes / strong proxies in SHAP checks.
SENSITIVE_SHAP_FEATURES = ["person_gender", "person_age"]

# ---- Model hyper-parameters (LightGBM) --------------------------------------
LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": -1,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "random_state": RANDOM_STATE,
    "verbose": -1,
}

# ---- Governance thresholds --------------------------------------------------
DP_DIFF_THRESHOLD = 0.05          # max demographic parity difference allowed
SHAP_TOP_K = 3                    # sensitive features must not be in top-k drivers
DRIFT_SHARE_THRESHOLD = 0.30      # retrain if > 30% of features drift
DRIFT_P_VALUE = 0.05              # significance level for per-feature drift tests
F1_SLA = 0.85                     # rolling macro-F1 SLA in production
ROLLING_WINDOWS = 5               # number of production "time" windows
