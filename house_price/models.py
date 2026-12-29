"""Модели House Prices. Параметры финального запуска задаются в config.yaml."""

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .preprocessing import make_preprocessor

MODEL_CLASSES = {
    "linear": LinearRegression,
    "ridge": Ridge,
    "lasso": Lasso,
    "elastic_net": ElasticNet,
    "knn": KNeighborsRegressor,
    "tree": DecisionTreeRegressor,
    "random_forest": RandomForestRegressor,
    "gradient_boosting": GradientBoostingRegressor,
    "catboost": CatBoostRegressor,
    "lightgbm": LGBMRegressor,
    "xgboost": XGBRegressor,
    "mlp": MLPRegressor,
}


def make_model(name, X, params, encoding="onehot"):
    """Создать новую модель с подходящей для неё предобработкой."""
    if name == "catboost":
        categories = tuple(X.select_dtypes(exclude="number").columns)
        return CatBoostRegressor(cat_features=categories, **params)

    model = MODEL_CLASSES[name](**params)
    scale = name in {"linear", "ridge", "lasso", "elastic_net", "knn", "mlp"}
    if name == "mlp":
        # Сеть учится на стандартизованном log(цены), predict возвращает log(цены).
        model = TransformedTargetRegressor(regressor=model, transformer=StandardScaler())

    return Pipeline([
        ("prep", make_preprocessor(X, scale=scale, encoding=encoding)),
        ("model", model),
    ])
