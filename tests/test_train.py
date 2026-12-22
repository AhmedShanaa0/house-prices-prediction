import json

import joblib
import numpy as np
import pandas as pd
from synthetic import make_frame

from house_prices.train import main


def test_end_to_end_on_tiny_data(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    make_frame(260, 1, True, seed=0).to_csv(data / "train.csv", index=False)
    test = make_frame(80, 1000, False, seed=1, test_like=True)
    test.to_csv(data / "test.csv", index=False)

    main(["--data-dir", str(data), "--output-dir", str(tmp_path), "--n-iter", "2", "--folds", "2"])

    sub = pd.read_csv(tmp_path / "submissions" / "submission.csv")
    assert list(sub.columns) == ["Id", "SalePrice"] and len(sub) == 80
    assert sub["Id"].tolist() == test["Id"].tolist()
    assert (sub["SalePrice"] > 0).all() and np.isfinite(sub["SalePrice"]).all()

    metrics = json.loads((tmp_path / "reports" / "metrics.json").read_text())
    assert set(metrics["oof_rmse"]) == {"cat", "xgb", "lgbm", "ridge", "lasso"}
    assert 0 < metrics["blend_rmse"] < 1

    # same schema as the committed reports/metrics.json: a `source` field, canonical
    # per-model order, and best_params keys without the pipeline's `model__` prefix
    assert isinstance(metrics["source"], str) and metrics["source"]
    for section in ("search_cv_rmse", "oof_rmse", "blend_weights", "best_params"):
        assert list(metrics[section]) == ["cat", "xgb", "lgbm", "ridge", "lasso"], section
    for params in metrics["best_params"].values():
        assert params and not any(p.startswith("model__") for p in params)
    assert "optimistic" in metrics["evaluation_protocol"]

    models = joblib.load(tmp_path / "models" / "tuned_models.joblib")  # saved pipelines reload
    # pipelines take raw features: imputation/feature engineering are steps inside them
    X_new = make_frame(5, 5000, False, seed=3, test_like=True).drop(columns=["Id"])
    assert models["cat"].predict(X_new).shape == (5,)
