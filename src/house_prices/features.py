"""Cleaning and feature engineering (copied unchanged from the notebook)."""

import numpy as np


def drop_outliers(train):
    """Large houses with a low sale price."""
    train = train[~((train["GrLivArea"] > 4000) & (train["SalePrice"] < 300000))].reset_index(drop=True)
    return train


def feature_engineering(df):
    df = df.copy()

    fill_values = {
        "MSZoning": "RL",
        "Utilities": "AllPub",
        "Exterior1st": "VinylSd",
        "Exterior2nd": "VinylSd",
        "KitchenQual": "TA",
        "Functional": "Typ",
        "SaleType": "WD",
        "Electrical": "SBrkr",
        "BsmtFinSF1": 0,
        "BsmtFinSF2": 0,
        "BsmtUnfSF": 0,
        "TotalBsmtSF": 0,
        "BsmtFullBath": 0,
        "BsmtHalfBath": 0,
        "GarageCars": 0,
        "GarageArea": 0,
        "MasVnrArea": 0,
    }
    df = df.fillna(value=fill_values)

    df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(lambda s: s.fillna(s.median()))
    df["MasVnrType"] = df["MasVnrType"].fillna("None")

    df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]
    df["TotalBathrooms"] = (
        df["FullBath"] + 0.5 * df["HalfBath"] + df["BsmtFullBath"] + 0.5 * df["BsmtHalfBath"]
    )
    df["TotalOutdoorSF"] = (
        df["WoodDeckSF"] + df["OpenPorchSF"] + df["EnclosedPorch"] + df["3SsnPorch"] + df["ScreenPorch"]
    )
    df["HouseAge"] = (df["YrSold"] - df["YearBuilt"]).clip(lower=0)
    df["YearsSinceRemod"] = (df["YrSold"] - df["YearRemodAdd"]).clip(lower=0)
    df["GarageAge"] = (df["YrSold"] - df["GarageYrBlt"]).clip(lower=0).fillna(0)

    df["HasGarage"] = (df["GarageArea"] > 0).astype(int)
    df["HasBsmt"] = (df["TotalBsmtSF"] > 0).astype(int)
    df["Has2ndFlr"] = (df["2ndFlrSF"] > 0).astype(int)
    df["HasFireplace"] = (df["Fireplaces"] > 0).astype(int)
    df["HasPool"] = (df["PoolArea"] > 0).astype(int)
    df["IsRemodeled"] = (df["YearRemodAdd"] != df["YearBuilt"]).astype(int)
    df["IsNew"] = (df["YrSold"] == df["YearBuilt"]).astype(int)
    df["QualSF"] = df["OverallQual"] * df["GrLivArea"]
    df["QualTotalSF"] = df["OverallQual"] * df["TotalSF"]
    df["MoSold"] = df["MoSold"].astype(str)

    skewed = [
        "LotArea",
        "GrLivArea",
        "TotalSF",
        "1stFlrSF",
        "MasVnrArea",
        "LotFrontage",
        "BsmtFinSF1",
        "BsmtUnfSF",
        "2ndFlrSF",
        "WoodDeckSF",
        "OpenPorchSF",
        "TotalOutdoorSF",
        "QualSF",
        "QualTotalSF",
    ]
    for c in skewed:
        df[c] = np.log1p(df[c])
    return df
