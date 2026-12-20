import numpy as np
from synthetic import make_frame

from house_prices import config as cfg
from house_prices.features import feature_engineering


def test_ordinal_features_have_a_category_order():
    assert set(cfg.ordinal_features) == set(cfg.ordinal_order)


def test_lists_have_no_duplicates():
    for name in ("numerical_features", "nominal_features", "ordinal_features"):
        values = getattr(cfg, name)
        assert len(values) == len(set(values)), name


def test_moSold_is_nominal_not_numerical():
    assert "MoSold" in cfg.nominal_features and "MoSold" not in cfg.numerical_features


def test_blend_weights_sum_to_one():
    from house_prices.models import BLEND_WEIGHTS

    assert np.isclose(sum(BLEND_WEIGHTS.values()), 1.0)


def test_feature_groups_cover_every_model_column():
    X = feature_engineering(make_frame(200)).drop(columns=["SalePrice", "Id"])
    grouped = set(cfg.numerical_features) | set(cfg.nominal_features) | set(cfg.ordinal_features)
    assert set(X.columns) == grouped
    assert X.shape[1] == 94  # same width as in the notebook
