# Data

The dataset is **not** included in this repository.

1. Download `train.csv` and `test.csv` from
   [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
   (Kaggle, a free account is required and the competition rules must be accepted).
2. Put both files in this folder (`data/train.csv`, `data/test.csv`).

| File | Shape | Notes |
|---|---|---|
| `train.csv` | 1,460 rows x 81 columns | includes `Id` and the target `SalePrice` |
| `test.csv` | 1,459 rows | same columns without `SalePrice` |

The 79 features describe each house: lot and building characteristics, quality and condition ratings, basement,
garage, porch and pool details, and the sale. In many columns a missing value means the feature does not exist
(for example no garage or no basement); the pipeline fills those with an explicit label.
