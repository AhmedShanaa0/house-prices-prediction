import numpy as np
import pandas as pd
from synthetic import make_frame

from house_prices.preprocessing import NeighborhoodMedianImputer


def test_neighborhood_median_uses_training_fold_only():
    train = pd.DataFrame({"Neighborhood": ["A", "A", "B"], "LotFrontage": [10.0, 30.0, 100.0]})
    test = pd.DataFrame({"Neighborhood": ["A", "C"], "LotFrontage": [np.nan, np.nan]})
    out = NeighborhoodMedianImputer().fit(train).transform(test)
    assert out["LotFrontage"].tolist() == [20.0, 30.0]  # A median; unseen C gets train global median


def test_pipeline_predicts_unseen_neighborhood_and_shuffled_columns():
    from sklearn.linear_model import Ridge

    from house_prices.models import make_pipeline

    train = make_frame(200, seed=0)
    X = train.drop(columns=["SalePrice", "Id"])
    y = np.log1p(train["SalePrice"])
    pipe = make_pipeline(Ridge()).fit(X, y)

    new = make_frame(20, start_id=5000, with_target=False, seed=5, test_like=True).drop(columns=["Id"])
    new["Neighborhood"] = "NeverSeenHood"  # no fitted median: falls back to the global median
    new["LotFrontage"] = np.nan
    new["MSZoning"] = "XX_UNSEEN"  # unseen nominal category: one-hot ignores it
    new = new[list(reversed(new.columns))]  # same columns, different order

    pred = pipe.predict(new)
    assert pred.shape == (20,)
    assert np.isfinite(pred).all()
