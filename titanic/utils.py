"""Воспроизводимая валидация и запись результатов экспериментов."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

RESULTS_PATH = Path(__file__).resolve().parent / "results.csv"


def make_cv(n_splits=5, shuffle=True, random_state=42) -> StratifiedKFold:
    """Создать стратифицированную CV; по умолчанию — прежние пять фолдов."""
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )


def print_metrics(val_scores, train_accuracy: float | None = None) -> None:
    """Вывести среднюю accuracy, разброс по фолдам и, если доступен, разрыв с train."""
    val_accuracy = np.mean(val_scores)
    if train_accuracy is not None:
        print(f"Train Accuracy: {train_accuracy:.2%}")
    print(f"Validation Accuracy: {val_accuracy:.2%}")
    print(f"Validation STD: {np.std(val_scores) * 100:.2f} п.п.")
    if train_accuracy is not None:
        print(f"Train − Validation: {(train_accuracy - val_accuracy) * 100:.2f} п.п.")


def log_result(model_name, experiment, scores, params=None, notes=""):
    """Записать метрики; повторный запуск обновляет только тот же эксперимент."""
    scores = np.asarray(scores, dtype=float)
    row = {
        "model": model_name,
        "experiment": experiment,
        "mean_accuracy": float(scores.mean()),
        "std_accuracy": float(scores.std()),
        "fold_scores": json.dumps(scores.tolist()),
        "params": json.dumps(params or {}, ensure_ascii=False, sort_keys=True),
        "notes": notes,
    }
    new = pd.DataFrame([row])

    if RESULTS_PATH.exists():
        old = pd.read_csv(RESULTS_PATH)
        same = (old["model"] == model_name) & (old["experiment"] == experiment)
        new = pd.concat([old.loc[~same], new], ignore_index=True)

    new.to_csv(RESULTS_PATH, index=False)
    return row


def best_grid_scores(grid):
    """Извлечь оценки пяти фолдов для победителя GridSearchCV."""
    results = grid.cv_results_
    return np.array([
        results[f"split{i}_test_score"][grid.best_index_]
        for i in range(grid.n_splits_)
    ])
