"""Export the trusted FinNotebooks/HighLow3 fits with the notebook's Python.

Run ../FinNotebooks/.venv/bin/python scripts/export_highlow3.py after a refit.
Only this step needs the project's pickle classes and its scikit-learn version.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

CODE = Path(__file__).resolve().parents[2]


def export(project: Path) -> dict:
    sys.path.insert(0, str(project.resolve()))
    from highlow.predict import load_model  # verifies both digests and manifest fields

    manifest = project / "models" / "manifest.json"
    spec = json.loads(manifest.read_text())
    if spec["symbol"] != "AAPL" or spec["cutoff"] != "09:35 America/New_York":
        raise ValueError("Expected HighLow3's AAPL 09:35 fit")

    # Check the exported arithmetic on every held-out row before writing it.
    # The app requires complete inputs, so it never needs the fitted imputer.
    test = pd.read_csv(project / "reports" / "predictions.csv", index_col="date", parse_dates=True)
    features = pd.read_parquet(project / "data" / "features.parquet").loc[test.index]
    if test.empty or test.index.min() <= pd.Timestamp(spec["through"]):
        raise ValueError("Expected predictions strictly after the training period")
    pack = {"kind": "highlow3", "layout": 1, "ticker": spec["symbol"], "opening_minutes": 5}
    scores = {}
    for side, winner in (("high", "scaled_median"), ("low", "autoregression")):
        model = load_model(side)
        if (model.name != winner or model.through != pd.Timestamp(spec["through"])
                or list(model.fitted.feature_names_in_) != model.columns):
            raise ValueError(f"Unexpected HighLow3 {side} fit")
        _, scaler, reg = model.fitted
        pack[side] = {
            "name": winner, "columns": model.columns, "sha256": spec[side]["sha256"],
            "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coef": reg.coef_.tolist(), "intercept": float(reg.intercept_),
        }
        z = (features[model.columns].to_numpy() - scaler.mean_) / scaler.scale_
        y = z @ reg.coef_ + reg.intercept_
        if side == "high":
            distance = y * features.expected_range
            price = np.maximum(test.seen_high, test.anchor * np.exp(distance / 10000))
        else:
            price = np.minimum(test.seen_low, test.anchor * np.exp(-np.expm1(y) / 10000))
        np.testing.assert_allclose(price, test["pred_" + side], atol=1e-9, rtol=0)
        scores["mae_" + side] = float(np.log(price / test[side]).abs().mean())
        scores["mae_usd_" + side] = float((price - test[side]).abs().mean())
    for prefix in ("mae_", "mae_usd_"):
        scores[prefix + "mean"] = (scores[prefix + "high"] + scores[prefix + "low"]) / 2
    pack["metadata"] = {
        "created": datetime.fromtimestamp(manifest.stat().st_mtime, timezone.utc).isoformat(),
        "data": {"fit_through": spec["through"], "sessions": spec["n_fit"]},
        "training_hash": spec["training_hash"],
        "versions": {key: spec[key] for key in ("python", "sklearn")},
        "test_window": [str(test.index[i].date()) for i in (0, -1)],
        "test_sessions": len(test), "test_metrics": scores,
    }
    return pack


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=CODE / "FinNotebooks" / "HighLow3")
    parser.add_argument("--output", type=Path, default=CODE / "Models" / "highlow3_AAPL.json")
    args = parser.parse_args()
    content = json.dumps(export(args.project), indent=2, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content + "\n")
    print(args.output)
