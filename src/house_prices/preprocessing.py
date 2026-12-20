"""Imputation and encoding transformers (copied unchanged from the notebook)."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .config import (
    no_alley,
    no_basement,
    no_feature,
    no_fence,
    no_fireplace,
    no_garage,
    no_pool,
    no_veneer,
    nominal_features,
    numerical_features,
    ordinal_features,
    ordinal_order,
)


def build_preprocessor_si():
    preprocessor_SI = ColumnTransformer(
        transformers=[
            ("garage", SimpleImputer(strategy="constant", fill_value="No Garage"), no_garage),
            ("basement", SimpleImputer(strategy="constant", fill_value="No Basement"), no_basement),
            ("veneer", SimpleImputer(strategy="constant", fill_value="No Veneer"), no_veneer),
            ("alley", SimpleImputer(strategy="constant", fill_value="No Alley"), no_alley),
            ("misc", SimpleImputer(strategy="constant", fill_value="None"), no_feature),
            ("fence", SimpleImputer(strategy="constant", fill_value="No Fence"), no_fence),
            ("pool", SimpleImputer(strategy="constant", fill_value="No Pool"), no_pool),
            ("fireplace", SimpleImputer(strategy="constant", fill_value="No Fireplace"), no_fireplace),
            ("num", SimpleImputer(strategy="median"), numerical_features),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    preprocessor_SI.set_output(transform="pandas")
    return preprocessor_SI


def build_preprocessor_ohe():
    preprocessor_OHE = ColumnTransformer(
        transformers=[
            ("nominal", OneHotEncoder(handle_unknown="ignore", sparse_output=False), nominal_features),
            (
                "ordinal",
                OrdinalEncoder(
                    categories=[ordinal_order[c] for c in ordinal_features],
                    handle_unknown="use_encoded_value",
                    unknown_value=-1,
                ),
                ordinal_features,
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    preprocessor_OHE.set_output(transform="pandas")
    return preprocessor_OHE
