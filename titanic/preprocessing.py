"""Общая загрузка и предобработка Titanic для всех моделей."""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"

NUMERIC_FEATURES = [
    "Pclass", "Age", "SibSp", "Parch",
    "Fare", "HasCabin", "HasAge",
]
CATEGORICAL_FEATURES = ["Sex", "Embarked"]
FAMILY_FEATURES = ["FamilySize", "IsAlone"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Создать признаки наличия информации до заполнения пропусков."""
    df = df.copy()
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["HasAge"] = df["Age"].notna().astype(int)
    return df


def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавить размер семьи с учётом самого пассажира и признак поездки без родных."""
    result = df.copy()
    result["FamilySize"] = result["SibSp"] + result["Parch"] + 1
    result["IsAlone"] = (result["FamilySize"] == 1).astype(int)
    return result


def prepare_catboost_features(
    df: pd.DataFrame,
    numeric_features: list[str] | None = None,
) -> pd.DataFrame:
    """Выбрать признаки для CatBoost и заполнить пропуски только в категориях."""
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES

    result = df[numeric_features + CATEGORICAL_FEATURES].copy()
    for column in CATEGORICAL_FEATURES:
        result[column] = result[column].fillna("Unknown").astype(str)
    return result


def load_data():
    """Загрузить признаки и целевую переменную из train.csv."""
    train = add_features(pd.read_csv(DATA_DIR / "train.csv"))

    X = train.drop(columns=["Survived", "PassengerId"])
    y = train["Survived"]

    return X, y


def make_preprocessor(
    scale_numeric: bool = True,
    numeric_features: list[str] | None = None,
    categorical_features: list[str] | None = None,
) -> ColumnTransformer:
    """Создать необученный преобразователь; без дополнительных аргументов — прежний набор признаков."""
    if numeric_features is None:
        numeric_features = NUMERIC_FEATURES
    else:
        numeric_features = list(numeric_features)

    if categorical_features is None:
        categorical_features = CATEGORICAL_FEATURES
    else:
        categorical_features = list(categorical_features)
    numeric_steps = [SimpleImputer(strategy="median")]
    if scale_numeric:
        numeric_steps.append(StandardScaler())

    numeric_pipeline = make_pipeline(*numeric_steps)
    categorical_pipeline = make_pipeline(
        SimpleImputer(strategy="constant", fill_value="Unknown"),
        OneHotEncoder(handle_unknown="ignore"),
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )
