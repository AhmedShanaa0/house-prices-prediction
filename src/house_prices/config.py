"""Paths, constants and feature groups (copied unchanged from the notebook)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"

SEED = 42
ID_COL = "Id"

# ---- numerical features: base list + engineered features, without MoSold
numerical_features = [
    "LotFrontage",
    "LotArea",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
]

new_num = [
    "GarageAge",
    "TotalSF",
    "TotalBathrooms",
    "TotalOutdoorSF",
    "HouseAge",
    "YearsSinceRemod",
    "HasGarage",
    "HasBsmt",
    "Has2ndFlr",
    "HasFireplace",
    "HasPool",
    "IsRemodeled",
    "IsNew",
    "QualSF",
    "QualTotalSF",
]
for c in new_num:
    if c not in numerical_features:
        numerical_features.append(c)

numerical_features.remove("MoSold")

# ---- groups where a missing value means "the feature is absent"
no_garage = ["GarageType", "GarageCond", "GarageFinish", "GarageQual"]

no_basement = ["BsmtFinType1", "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType2"]

no_veneer = ["MasVnrType"]
no_alley = ["Alley"]
no_feature = ["MiscFeature"]
no_fence = ["Fence"]
no_pool = ["PoolQC"]
no_fireplace = ["FireplaceQu"]

# ---- nominal / ordinal features used by the encoders
nominal_features = [
    "MSSubClass",
    "MSZoning",
    "Street",
    "Alley",
    "LandContour",
    "Utilities",
    "LotConfig",
    "Neighborhood",
    "Condition1",
    "Condition2",
    "BldgType",
    "HouseStyle",
    "RoofStyle",
    "RoofMatl",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "Foundation",
    "Heating",
    "CentralAir",
    "Electrical",
    "GarageType",
    "Fence",
    "MiscFeature",
    "SaleType",
    "SaleCondition",
    "MoSold",
]

ordinal_features = [
    "LotShape",
    "LandSlope",
    "OverallQual",
    "OverallCond",
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "HeatingQC",
    "KitchenQual",
    "Functional",
    "FireplaceQu",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "PavedDrive",
    "BsmtFinType1",
    "BsmtFinType2",
]

# ---- explicit category order for the ordinal encoder
qual5 = ["Po", "Fa", "TA", "Gd", "Ex"]
bsmt_fin = ["No Basement", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"]

ordinal_order = {
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "OverallQual": list(range(1, 11)),
    "OverallCond": list(range(1, 11)),
    "ExterQual": qual5,
    "ExterCond": qual5,
    "BsmtQual": ["No Basement"] + qual5,
    "BsmtCond": ["No Basement"] + qual5,
    "BsmtExposure": ["No Basement", "No", "Mn", "Av", "Gd"],
    "HeatingQC": qual5,
    "KitchenQual": qual5,
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "FireplaceQu": ["No Fireplace"] + qual5,
    "GarageFinish": ["No Garage", "Unf", "RFn", "Fin"],
    "GarageQual": ["No Garage"] + qual5,
    "GarageCond": ["No Garage"] + qual5,
    "PoolQC": ["No Pool", "Fa", "TA", "Gd", "Ex"],
    "PavedDrive": ["N", "P", "Y"],
    "BsmtFinType1": bsmt_fin,
    "BsmtFinType2": bsmt_fin,
}
