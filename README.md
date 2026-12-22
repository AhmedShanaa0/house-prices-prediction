# House Price Prediction (Ames, Iowa)

[![CI](https://github.com/AhmedShanaa0/house-prices-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/AhmedShanaa0/house-prices-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Predicting house sale prices from 79 descriptive features. The target is modeled as `log1p(SalePrice)` and scored
with RMSE. Five models (XGBoost, LightGBM, CatBoost, Ridge, Lasso) are tuned with Bayesian optimization inside
scikit-learn pipelines, then combined into a weighted blend.

> **Dataset:** [House Prices: Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).
> The data is not stored in this repo, see [`data/README.md`](data/README.md).

## Results

RMSE on `log1p(SalePrice)` (lower is better), 5-fold shuffled `KFold`, 30 search iterations per model.

| Model | Search CV RMSE | Out-of-fold RMSE |
|---|---|---|
| CatBoost | 0.1115 | 0.1118 |
| Lasso | 0.1137 | 0.1140 |
| XGBoost | 0.1159 | 0.1162 |
| Ridge | 0.1183 | 0.1186 |
| LightGBM | 0.1207 | 0.1210 |
| **Weighted blend** | n/a | **0.1092** |

Blend weights: CatBoost 0.30, Lasso 0.30, XGBoost 0.15, Ridge 0.15, LightGBM 0.10.
All best hyperparameters are in [`reports/metrics.json`](reports/metrics.json) (keys without the pipeline's
`model__` prefix, the same schema `house-train` writes).

> **Status and caveats — read before citing any number above:**
>
> * **Provenance:** the table is from the corrected rerun with `LotFrontage` imputation inside cross-validation,
>   assembled from per-model checkpoint stages rather than one single `house-train` invocation (see the `source`
>   field in `reports/metrics.json`; a fresh `house-train` run writes its own `source` text in the same schema).
>   A median baseline has OOF RMSE 0.4003.
> * **Every OOF figure is optimistic, not just the blend.** Each model's hyperparameters were selected by
>   `BayesSearchCV` on the same 5 folds that then produced its out-of-fold predictions, so the per-model OOF
>   RMSEs (CatBoost 0.1118 included) reuse the tuning folds and are biased low as estimates of unseen-data error.
>   The blend adds a second layer: its weights were set by hand after seeing those OOF results, so **0.1092 is an
>   exploratory figure — not an unseen-test estimate and not the headline claim**. An unbiased estimate would
>   need nested cross-validation or a held-out test set.
> * **Some choices were fixed before cross-validation** and are therefore not accounted for by the CV scores:
>   the outlier rule (two houses with `GrLivArea` > 4000 and `SalePrice` < 300000 removed from the full training
>   set, using the target), the constant fill values in feature engineering (e.g. `MSZoning` -> `RL`,
>   `Electrical` -> `SBrkr`, chosen from EDA on the full data), and the list of skewed columns given a `log1p`
>   transform. Only the fold-fitted steps (neighborhood `LotFrontage` medians, median imputation, encoders,
>   scaler) are re-estimated inside each training fold.
>
> ![Exploratory blend residuals](reports/figures/residuals_blend_exploratory.png)

## Approach

1. **Inspection and EDA:** missing values, unique values per column, distributions of ordinal, nominal and
   numerical features.
2. **Cleaning (before CV):** two large houses (`GrLivArea` > 4000) with a low sale price (< 300000) are removed
   from the full training set. This rule uses the target and is applied once, outside cross-validation.
3. **Pipeline** (raw features in; every step below runs inside each CV fold):
   `LotFrontage` filled with neighborhood medians fitted on the training fold only (an unseen neighborhood
   falls back to the training-fold global median), then feature engineering as fixed rules (total area, total
   bathrooms, outdoor area, house / garage / remodel age, "has ..." flags, quality x area interactions, constant
   fill values and `log1p` on a skewed-column list — both chosen from EDA before CV, see the caveats above),
   then "feature absent" labels for columns where a missing value means no garage, basement, pool, ..., median
   imputation for numbers, one-hot encoding for nominal features, ordered encoding for ordinal features, and
   `StandardScaler(with_mean=False)`.
4. **Models:** XGBoost, Ridge, LightGBM, CatBoost and Lasso, each tuned with `BayesSearchCV`
   (30 iterations, scoring `neg_root_mean_squared_error`) on the same 5 folds later used for the OOF predictions.
5. **Blend:** weighted average of the five models on the log scale with hand-set weights, then `expm1` back to
   prices. Exploratory only, for the reasons above.

## Project structure

```
.
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # step-by-step walkthrough (EDA outputs kept; modeling outputs cleared, see below)
├── src/house_prices/               # the same pipeline as an installable package
│   ├── config.py                   #   feature groups and category orders
│   ├── features.py                 #   outlier removal + feature engineering
│   ├── preprocessing.py            #   imputation and encoding transformers
│   ├── models.py                   #   pipelines, search spaces, blend weights
│   └── train.py                    #   command line entry point (house-train)
├── tests/                          # pytest, runs on small synthetic data
├── data/                           # put train.csv and test.csv here (git-ignored)
├── models/                         # tuned models (git-ignored)
├── reports/
│   ├── metrics.json                # corrected-rerun metrics (checkpoint stages; see its `source` field)
│   └── figures/
│       └── residuals_blend_exploratory.png
├── submissions/                    # generated submission.csv (git-ignored)
├── .github/                        # CI workflow + Dependabot
├── pyproject.toml                  # dependencies, tool config, `house-train` command
├── uv.lock                         # exact versions, for reproducible installs
└── .pre-commit-config.yaml
```

The notebook is a self-contained walkthrough whose code matches `src/`. It was verified end to end by a full
Restart & Run All in a temporary copy after the `LotFrontage` correction (all 73 code cells completed, matching
`reports/metrics.json` within ~1e-6), but that verification copy was not saved back: its saved EDA/inspection outputs are from the original run,
and the pre-fix modeling outputs (best parameters, OOF/blend RMSE, submission summary) were removed rather than
left in place to be misread as current results. The corrected numbers above come from the checkpoint rerun of the
`src/` pipeline recorded in `reports/metrics.json`. `src/` holds the same code as a package so the whole pipeline
can be rerun with one command.

## Quickstart

This project uses [uv](https://docs.astral.sh/uv/) (install: `winget install --id=astral-sh.uv -e` on Windows,
`brew install uv` on macOS).

```bash
git clone https://github.com/AhmedShanaa0/house-prices-prediction.git
cd house-prices-prediction

uv sync --extra notebooks        # creates .venv with the exact locked versions

# put data/train.csv and data/test.csv in place (see data/README.md), then either:
uv run jupyter lab               # open notebooks/01_eda_and_modeling.ipynb
uv run house-train               # full run: saves models, submission and reports/metrics.json
uv run house-train --n-iter 3    # quick run
```

The full run tunes five models with 30 Bayesian iterations x 5 folds each, so it is slow. Use `--n-iter 3` to try the
pipeline quickly. Without uv: `pip install -e ".[notebooks]"` also works (the `scikit-learn<1.10` pin in
`pyproject.toml` matters, see below).

## Development

```bash
uv sync                          # includes the dev tools (pytest, ruff, pre-commit)
uv run ruff check . && uv run ruff format --check .
uv run pytest
uv run pre-commit install        # optional: lint and format on every commit
```

CI runs the same checks on every push and pull request.

## Notes

* `scikit-optimize` is no longer maintained and breaks with `scikit-learn` 1.10, so `scikit-learn` is pinned below 1.10.
* The notebook keeps its EDA/inspection outputs from the original run (the large interactive estimator diagrams
  were removed from 7 outputs to keep the file light; the text version of each output is kept). Its modeling
  outputs were cleared after the `LotFrontage` correction. A full Restart & Run All in a temporary copy verified
  the notebook end to end, but its saved outputs were not updated, so it shows no current model results — use
  `reports/metrics.json` for those.

## Ideas for improvement

* Several best hyperparameters from the corrected rerun sit on the edge of their search space (XGBoost
  `colsample_bytree=0.5`, `learning_rate=0.01`, `min_child_weight=10`; LightGBM `learning_rate=0.01`,
  `num_leaves=31`, `max_depth=8`, `colsample_bytree=1.0`, `subsample=1.0`), so widening those ranges may help.
* Estimate performance with nested cross-validation (tuning and blend-weight learning inside the inner loop), or
  hold out a test set, instead of reusing the tuning folds for OOF predictions and hand-setting the blend weights.
* Move the pre-CV choices inside the folds — or at least sensitivity-check them: the outlier rule, the EDA-derived
  constant fill values, and the skewed-column list are currently fixed before cross-validation.
* Save a fresh end-to-end notebook run so its stored outputs match `src/` again (execution itself is verified).
* Add early stopping to the boosted models.

## License

MIT, see [LICENSE](LICENSE).
