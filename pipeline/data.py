"""Data loading, schema definition and reference snapshot."""
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as C


def download_dataset() -> None:
    """Download the Kaggle dataset if it is not present locally."""
    if C.RAW_DATA_PATH.exists():
        return
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            f"{C.RAW_DATA_PATH} not found and the kaggle package is not installed. "
            f"Download https://www.kaggle.com/datasets/{C.KAGGLE_DATASET} manually."
        ) from exc
    api = KaggleApi()
    api.authenticate()
    api.dataset_download_files(C.KAGGLE_DATASET, path=str(C.DATA_DIR), unzip=False)
    for z in C.DATA_DIR.glob("*.zip"):
        with zipfile.ZipFile(z) as zf:
            zf.extractall(C.DATA_DIR)
        z.unlink()
    if not C.RAW_DATA_PATH.exists():
        raise FileNotFoundError(f"Expected {C.RAW_DATA_PATH} after download")


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["age_group"] = pd.cut(
        df["person_age"], bins=[0, 25, 35, 50, np.inf],
        labels=["<25", "25-34", "35-49", "50+"], right=False,
    ).astype(str)
    return df


def load_data() -> pd.DataFrame:
    download_dataset()
    df = pd.read_csv(C.RAW_DATA_PATH)
    missing = set(C.FEATURES + [C.TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset missing expected columns: {missing}")
    df = df[C.FEATURES + [C.TARGET]].dropna()
    # Remove physically implausible records (e.g. age > 100 exists in raw data).
    df = df[(df["person_age"] <= 100) & (df["person_emp_exp"] <= 80)]
    for col in C.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)
    df[C.TARGET] = df[C.TARGET].astype(int)
    return add_age_group(df).reset_index(drop=True)


def split(df: pd.DataFrame):
    return train_test_split(
        df, test_size=C.TEST_SIZE, stratify=df[C.TARGET], random_state=C.RANDOM_STATE
    )


def schema_dict() -> dict:
    return {
        "numerical_features": C.NUMERICAL_FEATURES,
        "categorical_features": C.CATEGORICAL_FEATURES,
        "target": C.TARGET,
        "prediction": C.PREDICTION,
        "sensitive_features": [C.SENSITIVE_FEATURE] + C.AUDIT_ONLY_SENSITIVE,
    }


def save_reference(reference: pd.DataFrame, out_dir) -> dict:
    """Persist the production baseline: reference snapshot + explicit schema."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path = out_dir / "reference_snapshot.csv"
    schema_path = out_dir / "schema.json"
    reference.to_csv(ref_path, index=False)
    schema = schema_dict()
    schema["dtypes"] = {c: str(t) for c, t in reference.dtypes.items()}
    schema["n_rows"] = int(len(reference))
    schema_path.write_text(json.dumps(schema, indent=2))
    return {"reference": ref_path, "schema": schema_path}
