"""Export the trusted FinNotebooks/GoodMoments5 MU fit without a runtime pickle.

Run ../FinNotebooks/.venv/bin/python scripts/export_goodmoments5.py after a refit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]


def export(project: Path) -> dict:
    models = project / "models"
    saved = joblib.load(models / "mu.joblib")
    meta = json.loads((models / "metadata.json").read_text())
    policy = json.loads((models / "policy.json").read_text())
    if (saved["metadata"] != meta or saved["features"] != meta["features"]
            or saved["name"] != meta["winner"] or saved["calibrator"] is not None
            or meta["symbol"] != "MU" or meta["winner"] != "volatility_tree"):
        raise ValueError("Expected the uncalibrated GoodMoments5 MU volatility tree")
    trees = saved["model"].booster_.model_to_string()
    model = lgb.Booster(model_str=trees)
    if model.feature_name() != meta["features"]:
        raise ValueError("Feature order differs from the fitted model")
    # Verify the serialized booster, including the last-minute override.
    rows = pd.read_parquet(project / "data/processed/predictions.parquet",
                           columns=[*meta["features"], "probability"])
    if rows.empty:
        raise ValueError("Missing held-out predictions")
    p = model.predict(rows[meta["features"]], num_threads=1)
    np.testing.assert_allclose(np.where(rows.minutes_left == 0, 0, p), rows.probability,
                               atol=1e-12, rtol=0)
    splits = pd.read_csv(project / "reports/splits.csv", index_col="split")
    scores = pd.read_csv(project / "reports/test_metrics.csv", index_col="model")
    return {
        "kind": "goodmoments5", "layout": 1, "ticker": "MU", "trees": trees, "policy": policy,
        "metadata": {
            **meta, "fit_through": splits.loc["train", "end"],
            "test_window": splits.loc["test", ["start", "end"]].tolist(),
            "test_sessions": int(splits.loc["test", "sessions"]),
            "test_metrics": scores.loc[meta["winner"], ["log_loss", "auc", "brier"]].to_dict(),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=CODE / "FinNotebooks" / "GoodMoments5")
    parser.add_argument("--output", type=Path, default=CODE / "Models" / "goodmoments5_MU.json")
    args = parser.parse_args()
    content = json.dumps(export(args.project), allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content + "\n")
    print(args.output)
