"""MLflow tracking + model registry helpers."""
import json
import os
import warnings
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient

from . import config as C

os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")

warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")


class FairModelPyfunc(mlflow.pyfunc.PythonModel):
    """pyfunc wrapper so the mitigated model can be served from the registry."""

    def __init__(self, fair_model):
        self.fair_model = fair_model

    def predict(self, context, model_input: pd.DataFrame, params=None):
        return self.fair_model.predict(model_input)


def setup() -> MlflowClient:
    mlflow.set_tracking_uri(C.MLFLOW_TRACKING_URI)
    if mlflow.get_experiment_by_name(C.EXPERIMENT_NAME) is None:
        mlflow.create_experiment(C.EXPERIMENT_NAME, artifact_location=C.MLFLOW_ARTIFACT_ROOT)
    mlflow.set_experiment(C.EXPERIMENT_NAME)
    return MlflowClient()


def log_json(obj, name: str) -> None:
    mlflow.log_dict(obj, name)


def log_frame(df: pd.DataFrame, name: str) -> None:
    mlflow.log_text(df.to_csv(), name)


def log_and_register(fair_model, X_example: pd.DataFrame, alias: str,
                     tags: dict, client: MlflowClient) -> str:
    """Log the mitigated model as pyfunc + the raw sklearn pipeline, register
    the pyfunc in the Model Registry and tag/alias the new version."""
    X_example = X_example[C.FEATURES].head(50)
    signature = infer_signature(X_example, fair_model.predict(X_example))
    code_dir = str(Path(__file__).resolve().parent)
    info = mlflow.pyfunc.log_model(
        name="model",
        python_model=FairModelPyfunc(fair_model),
        signature=signature,
        input_example=X_example.head(5),
        code_paths=[code_dir],
        registered_model_name=C.REGISTERED_MODEL_NAME,
    )
    mlflow.sklearn.log_model(
        fair_model.pipeline, name="raw_pipeline",
        signature=infer_signature(X_example, fair_model.pipeline.predict(X_example)),
        skops_trusted_types=["collections.OrderedDict", "lightgbm.basic.Booster",
                             "lightgbm.sklearn.LGBMClassifier"],
    )
    version = str(info.registered_model_version)
    for k, v in tags.items():
        client.set_model_version_tag(C.REGISTERED_MODEL_NAME, version, k,
                                     v if isinstance(v, str) else json.dumps(v))
    client.set_registered_model_alias(C.REGISTERED_MODEL_NAME, alias, version)
    return version


def promote(client: MlflowClient, version: str, gate_passed: bool, reasons: list) -> str:
    client.set_model_version_tag(C.REGISTERED_MODEL_NAME, version, "promotion_gate",
                                 "PASSED" if gate_passed else "BLOCKED")
    client.set_model_version_tag(C.REGISTERED_MODEL_NAME, version, "promotion_gate_reasons",
                                 "; ".join(reasons))
    if gate_passed:
        client.set_registered_model_alias(C.REGISTERED_MODEL_NAME, "production", version)
        return "PROMOTED to alias 'production'"
    return "BLOCKED - not promoted"
