"""Small synthetic frames with the real column names (tests only; the numbers mean nothing).

The columns and category labels come from the package config, so the generator cannot drift away from it.
"""

import numpy as np
import pandas as pd

from house_prices import config as cfg

ALL_NUMERIC = ["MoSold"] + [c for c in cfg.numerical_features if c not in cfg.new_num]
NO_FEATURE_COLS = set(
    cfg.no_garage
    + cfg.no_basement
    + cfg.no_veneer
    + cfg.no_alley
    + cfg.no_feature
    + cfg.no_fence
    + cfg.no_pool
    + cfg.no_fireplace
)
FILLED_IN_FE = [
    "MSZoning",
    "Utilities",
    "Exterior1st",
    "Exterior2nd",
    "KitchenQual",
    "Functional",
    "SaleType",
    "Electrical",
]


def make_frame(n, start_id=1, with_target=True, seed=0, test_like=False):
    rng = np.random.default_rng(seed)
    d = {"Id": np.arange(start_id, start_id + n)}

    qual = rng.integers(3, 10, n)
    area = np.round(rng.normal(1500, 400, n).clip(500, 3500))
    year = rng.integers(1900, 2010, n)
    for c in ALL_NUMERIC:
        d[c] = np.round(rng.gamma(2, 50, n))
    d.update(
        {
            "LotFrontage": np.where(
                rng.random(n) < 0.15, np.nan, np.round(rng.normal(70, 20, n).clip(20, 200))
            ),
            "LotArea": np.round(rng.lognormal(9.1, 0.4, n)),
            "YearBuilt": year,
            "YearRemodAdd": year + rng.integers(0, 20, n).clip(0, 2010 - year),
            "MasVnrArea": np.where(rng.random(n) < 0.05, np.nan, np.round(rng.gamma(1, 60, n))),
            "TotalBsmtSF": np.round(rng.normal(1000, 300, n).clip(0, 3000)),
            "1stFlrSF": np.round(rng.normal(1100, 300, n).clip(400, 3000)),
            "2ndFlrSF": np.where(rng.random(n) < 0.4, np.round(rng.normal(600, 150, n).clip(0)), 0.0),
            "GrLivArea": area,
            "BsmtFullBath": rng.integers(0, 2, n),
            "BsmtHalfBath": rng.integers(0, 2, n),
            "FullBath": rng.integers(1, 3, n),
            "HalfBath": rng.integers(0, 2, n),
            "BedroomAbvGr": rng.integers(1, 5, n),
            "KitchenAbvGr": rng.integers(1, 2, n),
            "TotRmsAbvGrd": rng.integers(3, 10, n),
            "Fireplaces": rng.integers(0, 3, n),
            "GarageYrBlt": np.where(
                rng.random(n) < 0.06, np.nan, year + rng.integers(0, 5, n).clip(0, 2010 - year)
            ),
            "GarageCars": rng.integers(0, 4, n),
            "GarageArea": np.round(rng.normal(450, 200, n).clip(0, 1200)),
            "PoolArea": np.where(rng.random(n) < 0.01, 300.0, 0.0),
            "MoSold": rng.integers(1, 13, n),
            "YrSold": rng.integers(2006, 2011, n),
        }
    )
    for c in cfg.nominal_features:
        if c in ("MoSold",):
            continue
        d[c] = rng.choice(["A", "B", "C"], n) if c != "MSSubClass" else rng.choice([20, 60, 120], n)
    d["MSZoning"] = rng.choice(["RL", "RM", "FV"], n)
    d["Neighborhood"] = rng.choice(["NAmes", "CollgCr", "OldTown", "Edwards"], n)
    d["Utilities"], d["Electrical"] = np.full(n, "AllPub"), rng.choice(["SBrkr", "FuseA"], n)
    d["Exterior1st"] = d["Exterior2nd"] = rng.choice(["VinylSd", "HdBoard"], n)
    d["SaleType"] = rng.choice(["WD", "New"], n)
    for c in cfg.ordinal_features:
        levels = [lv for lv in cfg.ordinal_order[c] if not str(lv).startswith("No ")]
        d[c] = rng.choice(levels, n)
    d["OverallQual"] = qual
    for c in NO_FEATURE_COLS:  # NaN means "feature absent" in the real data
        d[c] = np.where(rng.random(n) < 0.1, None, d[c]).astype(object)
    if test_like:  # real test data has a few NaN the pipeline must fill
        for c in FILLED_IN_FE:
            col = np.array(d[c], dtype=object)
            col[rng.random(n) < 0.03] = None
            d[c] = col
    out = pd.DataFrame(d)
    if with_target:
        out["SalePrice"] = np.round(np.exp(10.5 + 0.12 * qual + 0.0004 * area + rng.normal(0, 0.12, n)))
    return out
