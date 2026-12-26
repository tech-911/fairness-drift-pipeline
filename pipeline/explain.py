"""Global and local SHAP explanations."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from . import config as C


def _original_feature(encoded_name: str) -> str:
    """Map a one-hot column (e.g. person_gender_male) back to its source feature."""
    for feat in sorted(C.CATEGORICAL_FEATURES, key=len, reverse=True):
        if encoded_name.startswith(feat + "_"):
            return feat
    return encoded_name


def explain(pipeline, X_sample: pd.DataFrame, out_dir: Path, tag: str) -> dict:
    """Compute SHAP values, save plots, and check sensitive feature dominance."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pre = pipeline.named_steps["preprocess"]
    clf = pipeline.named_steps["clf"]
    Xt = pre.transform(X_sample[C.FEATURES])

    explainer = shap.TreeExplainer(clf)
    sv = explainer(Xt)
    values = sv.values
    if values.ndim == 3:  # (n, features, classes) -> positive class
        values = values[:, :, 1]
        sv = shap.Explanation(values, base_values=sv.base_values[:, 1],
                              data=sv.data, feature_names=sv.feature_names)

    # Global importance, aggregated back to original features.
    enc_imp = pd.Series(np.abs(values).mean(axis=0), index=Xt.columns)
    global_imp = (enc_imp.groupby([_original_feature(c) for c in enc_imp.index])
                  .sum().sort_values(ascending=False))
    imp_share = global_imp / global_imp.sum()

    paths = {}
    plt.figure()
    shap.summary_plot(values, Xt, show=False, max_display=15)
    paths["beeswarm"] = out_dir / f"shap_summary_beeswarm_{tag}.png"
    plt.tight_layout(); plt.savefig(paths["beeswarm"], dpi=120); plt.close("all")

    fig, ax = plt.subplots(figsize=(7, 5))
    imp_share.iloc[::-1].plot.barh(ax=ax, color="#4C72B0")
    ax.set_title(f"Global SHAP importance (share of mean |SHAP|) - {tag}")
    ax.set_xlabel("share of total mean |SHAP|")
    paths["global_bar"] = out_dir / f"shap_global_importance_{tag}.png"
    fig.tight_layout(); fig.savefig(paths["global_bar"], dpi=120); plt.close(fig)

    # Local explanation for one approved and one rejected applicant.
    proba = clf.predict_proba(Xt)[:, 1]
    for name, idx in {"local_high": int(np.argmax(proba)), "local_low": int(np.argmin(proba))}.items():
        plt.figure()
        shap.plots.waterfall(sv[idx], max_display=12, show=False)
        paths[name] = out_dir / f"shap_{name}_{tag}.png"
        plt.tight_layout(); plt.savefig(paths[name], dpi=120); plt.close("all")

    top_k = list(global_imp.index[: C.SHAP_TOP_K])
    sensitive_in_top_k = [f for f in C.SENSITIVE_SHAP_FEATURES if f in top_k]
    summary = {
        "global_importance_share": {k: round(float(v), 4) for k, v in imp_share.items()},
        "top_k_features": top_k,
        "sensitive_in_top_k": sensitive_in_top_k,
        "sensitive_importance_share": {
            f: round(float(imp_share.get(f, 0.0)), 4) for f in C.SENSITIVE_SHAP_FEATURES},
        "n_explained": int(len(X_sample)),
    }
    return {"summary": summary, "plots": paths}
