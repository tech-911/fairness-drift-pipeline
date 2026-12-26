"""Synthetic production batch with covariate drift and concept drift."""
import numpy as np
import pandas as pd

from . import config as C


def make_production_batch(source: pd.DataFrame, seed: int = C.RANDOM_STATE) -> pd.DataFrame:
    """Simulate an economic downturn on held-out data.

    Covariate drift: lower incomes, larger loans, higher interest rates, lower
    credit scores, shorter credit histories (younger applicants).
    Concept drift: lending policy changes - most highly leveraged applicants
    are now rejected and more prime, low-leverage applicants are approved.
    The batch is ordered into `ROLLING_WINDOWS` time windows; drift intensity
    ramps up over the first three windows and then stays at full strength.
    """
    rng = np.random.default_rng(seed)
    df = source.sample(frac=1.0, random_state=seed).reset_index(drop=True).copy()
    n = len(df)
    # Drift ramps up over the first windows, then the new regime persists:
    # intensity 0.33, 0.67, 1.0, 1.0, 1.0
    window = np.minimum((np.arange(n) * C.ROLLING_WINDOWS) // n, C.ROLLING_WINDOWS - 1)
    intensity = np.minimum(1.0, (window + 1) / 3)
    df["window"] = window

    df["person_income"] = df["person_income"] * (1 - 0.30 * intensity) * rng.normal(1, 0.05, n)
    df["loan_amnt"] = df["loan_amnt"] * (1 + 0.35 * intensity) * rng.normal(1, 0.05, n)
    df["loan_int_rate"] = (df["loan_int_rate"] + 3.0 * intensity + rng.normal(0, 0.5, n)).clip(5, 25)
    df["credit_score"] = (df["credit_score"] - 45 * intensity + rng.normal(0, 10, n)).round()
    df["loan_percent_income"] = (df["loan_amnt"] / df["person_income"]).clip(0, 1).round(2)
    df["cb_person_cred_hist_length"] = (
        df["cb_person_cred_hist_length"] * (1 - 0.25 * intensity)).round().clip(lower=1)

    # Concept drift (rule-based policy change, so P(y | x) shifts systematically):
    # 1) lenders now reject most highly leveraged applicants ...
    tightened = (df[C.TARGET] == 1) & (df["loan_percent_income"] > 0.40) \
        & (rng.random(n) < 0.85 * intensity)
    # 2) ... and approve more prime applicants with no default history.
    prime = (df["credit_score"] >= 650) & (df["previous_loan_defaults_on_file"] == "No") \
        & (df["loan_percent_income"] < 0.20)
    loosened = (df[C.TARGET] == 0) & prime & (rng.random(n) < 0.50 * intensity)
    df.loc[tightened, C.TARGET] = 0
    df.loc[loosened, C.TARGET] = 1
    flip, flip_up = tightened, loosened

    df.attrs["n_label_flips"] = int(flip.sum() + flip_up.sum())
    return df
