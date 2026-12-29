"""Валидация, подбор параметров и журнал экспериментов."""

import json

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score

from .preprocessing import ROOT


def read_config():
    """Прочитать настройки из папки House Prices."""
    with open(ROOT / "config.yaml", encoding="utf-8") as file:
        return yaml.safe_load(file)


def make_folds(y, n_splits=5, random_state=42):
    """Стратифицировать по десяти диапазонам цены. Модель по-прежнему решает регрессию."""
    bands = pd.qcut(y, q=10, labels=False, duplicates="drop")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    return list(cv.split(np.zeros(len(y)), bands))


def evaluate(model, X, y, folds):
    """Вернуть положительные значения RMSE на шкале log(цены). Меньше — лучше."""
    scores = cross_val_score(model, X, y, cv=folds,
                             scoring="neg_root_mean_squared_error", error_score="raise")
    return -scores


def search(model, grid, X, y, folds, params):
    """Вернуть таблицу, ошибки по фолдам и параметры победителя."""
    search_cv = GridSearchCV(
        model, grid, cv=folds, scoring="neg_root_mean_squared_error",
        refit=False, error_score="raise",
    )
    search_cv.fit(X, y)
    results = search_cv.cv_results_
    table = pd.DataFrame(results["params"])
    table["log_rmse"] = -results["mean_test_score"]
    table["std"] = results["std_test_score"]
    table = table.sort_values("log_rmse", kind="stable").reset_index(drop=True)

    # В sklearn ошибки записаны со знаком минус. Берём фолды одной лучшей комбинации.
    scores = np.array([
        -results[f"split{i}_test_score"][search_cv.best_index_]
        for i in range(search_cv.n_splits_)
    ])
    best_params = params.copy()
    for key, value in search_cv.best_params_.items():
        # model__regressor__alpha и model__alpha в журнале записываем как alpha.
        best_params[key.split("__")[-1]] = value
    return table, scores, best_params


def log_result(model, experiment, scores, params, notes=""):
    """Обновить одну запись, сохранив остальные эксперименты."""
    path = ROOT / "results.csv"
    row = {
        "model": model,
        "experiment": experiment,
        "log_rmse": scores.mean(),
        "std": scores.std(),
        "fold_scores": json.dumps(scores.tolist()),
        "params": json.dumps(params, ensure_ascii=False),
        "notes": notes,
    }
    table = pd.DataFrame([row])
    if path.exists():
        previous = pd.read_csv(path, dtype=str, keep_default_na=False)
        same = (previous["model"] == model) & (previous["experiment"] == experiment)
        table = pd.concat([previous.loc[~same], table], ignore_index=True)

    table.to_csv(path, index=False)
