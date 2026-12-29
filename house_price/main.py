"""Из корня classic_ml выполните python -m house_price.main."""

import pandas as pd

from .models import make_model
from .preprocessing import load_data
from .utils import evaluate, make_folds, read_config


def main():
    """Оценить выбранные модели на одинаковых фолдах без изменения журнала."""
    config = read_config()
    models = config["models"]
    selected = config["model"]
    if selected != "all" and selected not in models:
        raise ValueError(f"Выбери all или один из ключей {list(models)}")
    names = list(models) if selected == "all" else [selected]

    X, y = load_data(extra=config["extra_features"])
    folds = make_folds(y, **config["validation"])
    results = []
    for name in names:
        model = make_model(name, X, models[name])
        scores = evaluate(model, X, y, folds)
        print(name, scores.round(4), flush=True)
        results.append({"model": name, "log_rmse": scores.mean(), "std": scores.std()})

    table = pd.DataFrame(results).sort_values("log_rmse")
    print(table.to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
