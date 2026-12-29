"""Запуск экспериментов Titanic из терминала командой python -m titanic.main из корня проекта."""

import pandas as pd
import yaml

from titanic.models import evaluate_model
from titanic.preprocessing import PROJECT_ROOT, load_data
from titanic.utils import make_cv, print_metrics


def main():
    with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    models = config["models"]
    selected_model = config["model"]
    if selected_model == "all":
        model_names = list(models)
    elif selected_model in models:
        model_names = [selected_model]
    else:
        raise ValueError(f"Неизвестная модель: {selected_model}. Доступны: all, {', '.join(models)}")

    X, y = load_data()
    cv = make_cv(**config["validation"])
    results = []

    for name in model_names:
        print(f"Оценка {name}...", flush=True)
        scores = evaluate_model(name, models[name], X, y, cv)
        if len(model_names) == 1:
            print("Accuracy по фолдам:", scores)
            print_metrics(scores)
        results.append({
            "Model": name,
            "Accuracy": scores.mean(),
            "STD (п.п.)": scores.std() * 100,
        })

    if len(model_names) > 1:
        table = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
        print("\nСравнение моделей:")
        print(table.to_string(index=False, formatters={
            "Accuracy": "{:.2%}".format,
            "STD (п.п.)": "{:.2f}".format,
        }))


if __name__ == "__main__":
    main()
