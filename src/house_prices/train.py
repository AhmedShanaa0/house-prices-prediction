"""Train from the command line: same steps as the notebook.

uv run house-train                 # full run (30 search iterations per model, 5-fold CV)
uv run house-train --n-iter 3      # quick run
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.model_selection import KFold, cross_val_predict

from .config import DATA_DIR, ID_COL, ROOT, SEED
from .features import drop_outliers
from .models import BLEND_WEIGHTS, make_search

log = logging.getLogger("house_prices")

# same order as in the notebook
SEARCH_ORDER = ["xgb", "ridge", "lgbm", "cat", "lasso"]

# canonical order for every per-model mapping written to metrics.json
MODEL_ORDER = ["cat", "xgb", "lgbm", "ridge", "lasso"]


def _py(value):
    """numpy scalar -> plain Python, so it can be written to JSON."""
    return value.item() if hasattr(value, "item") else value


def _best_params(search) -> dict:
    """Best hyperparameters without the pipeline's ``model__`` prefix, sorted by name.

    This is the schema of the committed reports/metrics.json, so a fresh
    ``house-train`` run writes the same shape (only the ``source`` text and
    the numbers differ).
    """
    return {p.removeprefix("model__"): _py(v) for p, v in sorted(search.best_params_.items())}


def run(data_dir: Path, output_dir: Path, n_iter: int = 30, folds: int = 5, seed: int = SEED) -> dict:
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    log.info("train %s | test %s", train.shape, test.shape)

    train = drop_outliers(train)
    # Raw features enter the pipeline; imputation/feature engineering are fit per fold.
    X = train.drop(columns=["SalePrice", ID_COL])
    y = np.log1p(train["SalePrice"])
    log.info("after outlier removal: X %s (raw features; engineering is inside the pipeline)", X.shape)

    searches = {}
    for name in SEARCH_ORDER:
        log.info("Bayesian search: %s (%d iterations x %d-fold CV) ...", name, n_iter, folds)
        searches[name] = make_search(name, n_iter=n_iter, folds=folds, seed=seed).fit(X, y)
        log.info("  best CV RMSE: %.5f", -searches[name].best_score_)

    models = {k: searches[k].best_estimator_ for k in MODEL_ORDER}

    cv = KFold(folds, shuffle=True, random_state=seed)
    oof = pd.DataFrame({k: cross_val_predict(m, X, y, cv=cv) for k, m in models.items()})

    def rmse(p):
        return float(np.sqrt(np.mean((y.values - p) ** 2)))

    baseline_oof = cross_val_predict(DummyRegressor(strategy="median"), X, y, cv=cv)
    baseline_rmse = rmse(baseline_oof)
    oof_rmse = {k: rmse(oof[k].values) for k in oof}
    blend = sum(oof[k] * w for k, w in BLEND_WEIGHTS.items())
    blend_rmse = rmse(blend.values)
    log.info("OOF RMSE: %s", {k: round(v, 5) for k, v in oof_rmse.items()})
    log.info("Blend RMSE: %.6f", blend_rmse)

    X_test = test.drop(columns=[ID_COL])
    pred_log = sum(models[k].predict(X_test) * w for k, w in BLEND_WEIGHTS.items())
    pred = np.expm1(pred_log)

    for sub_dir in ("models", "reports", "submissions"):
        (output_dir / sub_dir).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"Id": test[ID_COL], "SalePrice": pred}).to_csv(
        output_dir / "submissions" / "submission.csv", index=False
    )
    joblib.dump(models, output_dir / "models" / "tuned_models.joblib")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig_dir = output_dir / "reports" / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plt.figure()
        plt.scatter(blend, y - blend, s=8, alpha=0.6)
        plt.axhline(0, color="red")
        plt.xlabel("Blend OOF prediction (log1p price)")
        plt.ylabel("Residual (log scale)")
        plt.title("Exploratory blend residuals (same folds as tuning)")
        plt.tight_layout()
        plt.savefig(fig_dir / "residuals_blend_exploratory.png", dpi=150)
        plt.close()
    except ImportError:
        log.info("matplotlib not installed; skipping residual figure")

    metrics = {
        "source": "house-train run (src/house_prices/train.py); LotFrontage imputation inside CV",
        "target": "log1p(SalePrice)",
        "metric": "RMSE",
        "cv_folds": folds,
        "search_iterations": n_iter,
        "seed": seed,
        "n_train_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "search_cv_rmse": {k: float(-searches[k].best_score_) for k in MODEL_ORDER},
        "oof_rmse": {k: oof_rmse[k] for k in MODEL_ORDER},
        "blend_weights": {k: BLEND_WEIGHTS[k] for k in MODEL_ORDER},
        "blend_rmse": blend_rmse,
        "baseline_oof_rmse": baseline_rmse,
        "evaluation_protocol": (
            "Hyperparameters were selected on the same folds used for the OOF predictions, so every "
            "OOF RMSE (per-model and blend) is optimistic; blend weights are hand-set. Outlier removal "
            "and the EDA-derived fill values / skewed-column list were fixed before CV. "
            "Not an unseen-test estimate."
        ),
        "residual_summary_blend_exploratory": {
            "mean_residual_log": float(np.mean(y.values - blend.values)),
            "mae_log": float(np.mean(np.abs(y.values - blend.values))),
        },
        "best_params": {k: _best_params(searches[k]) for k in MODEL_ORDER},
    }
    (output_dir / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=DATA_DIR, help="folder with train.csv and test.csv")
    p.add_argument("--output-dir", type=Path, default=ROOT, help="models/, reports/ and submissions/ go here")
    p.add_argument("--n-iter", type=int, default=30, help="BayesSearchCV iterations per model")
    p.add_argument("--folds", type=int, default=5, help="KFold splits")
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    metrics = run(a.data_dir, a.output_dir, a.n_iter, a.folds, a.seed)
    log.info("Saved models, submission and metrics. Blend RMSE = %.5f", metrics["blend_rmse"])


if __name__ == "__main__":
    main()
