"""Создание и оценка моделей Titanic с настройками из YAML."""

from catboost import CatBoostClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier

from titanic.preprocessing import (
    FAMILY_FEATURES,
    NUMERIC_FEATURES,
    add_family_features,
    make_preprocessor,
    prepare_catboost_features,
)

# Ключ из YAML соответствует классу модели.
MODEL_CLASSES = {
    "logistic_regression": LogisticRegression,
    "knn": KNeighborsClassifier,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "catboost": CatBoostClassifier,
    "mlp": MLPClassifier,
}


def evaluate_model(name, settings, X, y, cv):
    """Подготовить признаки, создать модель и вернуть accuracy по фолдам."""
    numeric_features = NUMERIC_FEATURES.copy()
    if not isinstance(settings["use_family_features"], bool):
        raise ValueError("Укажи use_family_features как true или false без кавычек.")
    if settings["use_family_features"]:
        X = add_family_features(X)
        numeric_features.extend(FAMILY_FEATURES)

    params = settings["params"].copy()
    # CatBoost должен сохранять параметр cat_features при sklearn.clone.
    if name == "catboost":
        params["cat_features"] = tuple(params["cat_features"])
    model = MODEL_CLASSES[name](**params)

    if name == "catboost":
        X = prepare_catboost_features(X, numeric_features)
        estimator = model
    else:
        estimator = make_pipeline(
            make_preprocessor(
                scale_numeric=settings["scale_numeric"],
                numeric_features=numeric_features,
            ),
            model,
        )

    return cross_val_score(estimator, X, y, cv=cv, scoring="accuracy", error_score="raise")
