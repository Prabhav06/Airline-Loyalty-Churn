"""Read and validate dashboard inputs without importing Streamlit or model code."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = {
    "Loyalty Card", "risk_tier", "segment_name", "CLV", "flights",
    "active_months", "churn", "churn_prob", "churn_prob_pct",
}
FILES = ("outputs/master_output.csv", "outputs/feature_importance.csv", "evaluation.json")


def signature(root: Path):
    """Invalidate cached inputs on file replacement, timestamp or size changes."""
    stamps = []
    for name in FILES:
        info = (root / name).stat()
        stamps.append((info.st_ino, info.st_mtime_ns, info.st_size))
    return tuple(stamps)


def validate(master, importance, report):
    missing = REQUIRED.difference(master.columns)
    if missing:
        raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
    if master.empty or master.index.hasnans or not master.index.is_unique:
        raise ValueError("Expected one row per member")
    if master[list(REQUIRED)].isna().any().any():
        raise ValueError("Incomplete member data")
    for name in ("churn_prob", "churn_prob_pct", "CLV", "flights", "active_months"):
        if not pd.api.types.is_numeric_dtype(master[name]) or not np.isfinite(master[name]).all():
            raise ValueError("Expected finite numbers in " + name)
    if not master.churn.isin([0, 1]).all() or not master.churn_prob.between(0, 1).all():
        raise ValueError("Invalid churn label or score")
    if not master.churn_prob_pct.between(0, 100).all():
        raise ValueError("Invalid churn percentage")
    if importance.empty or importance.shape[1] != 1:
        raise ValueError("Expected a single feature importance column")
    if not isinstance(report, dict) or not isinstance(report.get("xgb_mean_absolute_shap_log_odds"), dict):
        raise ValueError("Missing SHAP results")
    for model in ("forest", "xgboost"):
        if not isinstance(report.get(model), dict):
            raise ValueError("Missing evaluation for " + model)
    if not isinstance(report["forest"].get("scenarios"), list):
        raise ValueError("Missing cost scenarios")


def load_bundle(root: Path, stamp):
    master = pd.read_csv(root / FILES[0], index_col=0)
    importance = pd.read_csv(root / FILES[1], index_col=0)
    report = json.loads((root / FILES[2]).read_text(encoding="utf-8"))
    validate(master, importance, report)
    if signature(root) != stamp:
        raise ValueError("Inputs changed while reading")
    importance.columns = ["importance"]
    return master, importance, report
