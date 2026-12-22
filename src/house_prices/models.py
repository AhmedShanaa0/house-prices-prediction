"""Pipelines, hyperparameter search spaces and blend weights (copied from the notebook)."""

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer, Real
from xgboost import XGBRegressor

from .config import SEED
from .features import feature_engineering
from .preprocessing import NeighborhoodMedianImputer, build_preprocessor_ohe, build_preprocessor_si

search_space_XG = {
    "model__n_estimators": Integer(300, 1500),
    "model__learning_rate": Real(0.01, 0.2, prior="log-uniform"),
    "model__max_depth": Integer(2, 8),
    "model__min_child_weight": Integer(1, 10),
    "model__gamma": Real(0, 5),
    "model__subsample": Real(0.6, 1.0),
    "model__colsample_bytree": Real(0.5, 1.0),
    "model__reg_alpha": Real(1e-8, 10, prior="log-uniform"),
    "model__reg_lambda": Real(0.1, 20, prior="log-uniform"),
}

search_space_ridge = {
    "model__alpha": Real(1e-4, 1e4, prior="log-uniform"),
    "model__solver": Categorical(["auto", "svd", "cholesky", "lsqr"]),
}

search_space_lgbm = {
    "model__n_estimators": Integer(300, 1500),
    "model__learning_rate": Real(0.01, 0.15, prior="log-uniform"),
    "model__num_leaves": Integer(7, 31),
    "model__max_depth": Integer(3, 8),
    "model__min_child_samples": Integer(10, 40),
    "model__subsample": Real(0.6, 1.0),
    "model__colsample_bytree": Real(0.6, 1.0),
    "model__reg_alpha": Real(1e-8, 10, prior="log-uniform"),
    "model__reg_lambda": Real(0.1, 30, prior="log-uniform"),
    "model__min_split_gain": Real(0, 1.0),
}

search_space_cat = {
    "model__iterations": Integer(500, 1500),
    "model__learning_rate": Real(0.01, 0.15, prior="log-uniform"),
    "model__depth": Integer(4, 8),
    "model__l2_leaf_reg": Real(1, 20, prior="log-uniform"),
    "model__random_strength": Real(0, 2),
    "model__bagging_temperature": Real(0, 5),
    "model__border_count": Integer(32, 254),
}

search_space_lasso = {"model__alpha": Real(1e-5, 1e-1, prior="log-uniform")}


BLEND_WEIGHTS = {"cat": 0.3, "xgb": 0.15, "lgbm": 0.1, "ridge": 0.15, "lasso": 0.3}

SEARCH_SPACES = {
    "xgb": search_space_XG,
    "ridge": search_space_ridge,
    "lgbm": search_space_lgbm,
    "cat": search_space_cat,
    "lasso": search_space_lasso,
}


def make_estimators():
    return {
        "xgb": XGBRegressor(),
        "ridge": Ridge(),
        "lgbm": LGBMRegressor(),
        "cat": CatBoostRegressor(
            loss_function="RMSE",
            random_seed=42,
            thread_count=1,
            verbose=0,
            allow_writing_files=False,
        ),
        "lasso": Lasso(max_iter=50000),
    }


def make_pipeline(model):
    return Pipeline(
        [
            ("lot_frontage", NeighborhoodMedianImputer()),
            ("features", FunctionTransformer(feature_engineering, validate=False)),
            ("SI", build_preprocessor_si()),
            ("OHE", build_preprocessor_ohe()),
            ("scaler", StandardScaler(with_mean=False)),
            ("model", model),
        ]
    )


def make_search(model_name, n_iter=30, folds=5, seed=SEED):
    return BayesSearchCV(
        estimator=make_pipeline(make_estimators()[model_name]),
        search_spaces=SEARCH_SPACES[model_name],
        n_iter=n_iter,
        cv=KFold(folds, shuffle=True, random_state=seed),
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=seed,
        verbose=1,
    )
