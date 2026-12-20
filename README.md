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
| CatBoost | 0.1116 | 0.1119 |
| Lasso | 0.1137 | 0.1140 |
| XGBoost | 0.1138 | 0.1136 |
| Ridge | 0.1183 | 0.1186 |
| LightGBM | 0.1185 | 0.1189 |
| **Weighted blend** | n/a | **0.1086** |

Blend weights: CatBoost 0.30, Lasso 0.30, XGBoost 0.15, Ridge 0.15, LightGBM 0.10.
All best hyperparameters are in [`reports/metrics.json`](reports/metrics.json).

The out-of-fold predictions use the same folds the hyperparameters were tuned on, and the blend weights were set by
hand, so these numbers are somewhat optimistic compared to a truly unseen test set.

## Approach

1. **Inspection and EDA:** missing values, unique values per column, distributions of ordinal, nominal and
   numerical features.
2. **Cleaning:** two large houses (`GrLivArea` > 4000) with a low sale price are removed.
3. **Feature engineering:** total area, total bathrooms, outdoor area, house / garage / remodel age, "has ..." flags,
   quality x area interactions, and `log1p` on skewed area columns.
4. **Preprocessing** (inside the pipeline): "feature absent" labels for columns where a missing value means no
   garage, basement, pool, ..., median imputation for numbers, one-hot encoding for nominal features, ordered
   encoding for ordinal features, `StandardScaler(with_mean=False)`.
5. **Models:** XGBoost, Ridge, LightGBM, CatBoost and Lasso, each tuned with `BayesSearchCV`
   (30 iterations, scoring `neg_root_mean_squared_error`).
6. **Blend:** weighted average of the five models on the log scale, then `expm1` back to prices.

## Project structure

```
.
├── notebooks/
│   └── 01_eda_and_modeling.ipynb   # step-by-step walkthrough with the results of the original run
├── src/house_prices/               # the same pipeline as an installable package
│   ├── config.py                   #   feature groups and category orders
│   ├── features.py                 #   outlier removal + feature engineering
│   ├── preprocessing.py            #   imputation and encoding transformers
│   ├── models.py                   #   pipelines, search spaces, blend weights
│   └── train.py                    #   command line entry point (house-train)
├── tests/                          # pytest, runs on small synthetic data
├── data/                           # put train.csv and test.csv here (git-ignored)
├── models/                         # tuned models (git-ignored)
├── reports/                        # metrics.json
├── submissions/                    # generated submission.csv (git-ignored)
├── .github/                        # CI workflow + Dependabot
├── pyproject.toml                  # dependencies, tool config, `house-train` command
├── uv.lock                         # exact versions, for reproducible installs
└── .pre-commit-config.yaml
```

The notebook is self-contained and shows the analysis with its outputs. `src/` holds the same code as a package so
the whole pipeline can be rerun with one command.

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
* The notebook is stored with its outputs; the large interactive estimator diagrams were removed from 7 outputs to
  keep the file light (the text version of each output is kept).

## Ideas for improvement

* Several best hyperparameters sit on the edge of the search space (for example XGBoost `max_depth=2`,
  `colsample_bytree=0.5`, `n_estimators=1500`; LightGBM `n_estimators=1500`), so widening those ranges may help.
* Estimate the blend with nested cross-validation, and learn the weights (or stack the models) instead of fixing them.
* Compute the `LotFrontage` neighborhood medians on the training data only and reuse them for the test set.
* Add early stopping to the boosted models.

## License

MIT, see [LICENSE](LICENSE).
