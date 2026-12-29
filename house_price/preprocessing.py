"""Данные Ames Housing и подготовка признаков для регрессии."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def prepare_features(df, extra=False):
    """Преобразования одной строки. Метки и статистики других домов не используются."""
    X = df.drop(columns=["Id", "SalePrice"], errors="ignore").copy()
    X["MSSubClass"] = X["MSSubClass"].astype("str")  # Код типа здания.

    # Площадь или число объектов помогают отличить их отсутствие от неизвестного качества.
    groups = [
        ("PoolArea", "NoPool", ["PoolQC"]),
        ("Fireplaces", "NoFireplace", ["FireplaceQu"]),
        ("MasVnrArea", "NoVeneer", ["MasVnrType"]),
        ("GarageArea", "NoGarage", ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]),
        ("TotalBsmtSF", "NoBasement",
         ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]),
    ]
    for indicator, label, columns in groups:
        for column in columns:
            mask = X[column].isna() & (X[indicator] == 0)
            X.loc[mask, column] = label

    for column in ["Alley", "Fence", "MiscFeature"]:
        X[column] = X[column].fillna("No" + column)

    for column in X.select_dtypes(exclude="number"):
        X[column] = X[column].fillna("Unknown").astype(str)

    if extra:
        X["HouseAge"] = (X["YrSold"] - X["YearBuilt"]).clip(lower=0)
        X["YearsSinceRemodel"] = (X["YrSold"] - X["YearRemodAdd"]).clip(lower=0)
        X["TotalArea"] = X["GrLivArea"] + X["TotalBsmtSF"]
        X["QualityArea"] = X["OverallQual"] * X["GrLivArea"]
    return X


def load_data(extra=False):
    """Вернуть признаки train и натуральный логарифм цены."""
    train = pd.read_csv(DATA / "train.csv")
    return prepare_features(train, extra), np.log(train["SalePrice"])


def make_preprocessor(X, scale=True, encoding="onehot"):
    """По типам столбцов задать обработку. Обучение происходит внутри каждого фолда."""
    numeric = X.select_dtypes(include="number").columns
    categorical = X.select_dtypes(exclude="number").columns
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())

    if encoding == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    else:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    return ColumnTransformer([
        ("numeric", make_pipeline(*steps), numeric),
        ("categorical", encoder, categorical),
    ])
