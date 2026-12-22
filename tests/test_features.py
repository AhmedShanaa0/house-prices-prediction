import numpy as np
from synthetic import make_frame

from house_prices import config as cfg
from house_prices.features import drop_outliers, feature_engineering


def test_drop_outliers_removes_only_big_cheap_houses():
    df = make_frame(300)
    df.loc[0, ["GrLivArea", "SalePrice"]] = [4500, 200_000]  # outlier
    df.loc[1, ["GrLivArea", "SalePrice"]] = [4500, 700_000]  # big but expensive: stays
    out = drop_outliers(df)
    assert len(out) == len(df) - 1
    assert out["Id"].tolist()[:2] == [2, 3]
    assert list(out.index) == list(range(len(out)))


def test_feature_engineering_adds_features_and_keeps_input_untouched():
    df = make_frame(200)
    before = df.copy()
    out = feature_engineering(df)
    assert all(c in out.columns for c in cfg.new_num)
    assert df.equals(before)
    assert out["MoSold"].map(type).eq(str).all()


def test_missing_values_are_filled_for_test_like_data():
    out = feature_engineering(make_frame(300, with_target=False, test_like=True))
    for c in ["MSZoning", "KitchenQual", "Functional", "Electrical", "GarageAge"]:
        assert out[c].notna().all(), c
    assert np.isfinite(out[cfg.new_num].to_numpy(dtype=float)).all()


def test_skewed_columns_are_log_transformed():
    df = make_frame(100)
    out = feature_engineering(df)
    assert np.allclose(out["LotArea"], np.log1p(df["LotArea"]))


def test_lot_frontage_is_not_imputed_before_cv():
    df = make_frame(100)
    out = feature_engineering(df)
    assert out["LotFrontage"].isna().sum() == df["LotFrontage"].isna().sum()
