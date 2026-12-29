# Titanic — прогноз выживаемости пассажиров

Источник: [Kaggle Titanic](https://www.kaggle.com/competitions/titanic). Бинарная классификация, 891 размеченный объект; целевая переменная `Survived` (0/1).

## Результаты

Метрика — средняя accuracy по пяти фолдам `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. STD — стандартное отклонение оценок по фолдам в процентных пунктах. Baseline означает начальную конфигурацию модели, итоговая — выбранные параметры и набор признаков.

| Модель | Baseline accuracy | Итоговая accuracy | STD, п.п. | Эксперимент |
|---|---:|---:|---:|---|
| GradientBoosting | 83,72% | 84,51% | 1,46 | `fe_family` |
| CatBoost | 80,70% | 84,40% | 2,07 | `fe_original` |
| SoftVoting | — | 84,28% | 2,45 | `equal_weights` |
| Stacking | — | 84,06% | 2,31 | `logistic_meta` |
| RandomForest | 81,59% | 83,50% | 1,98 | `fe_family` |
| DecisionTree | 78,23% | 82,15% | 1,31 | `grid_full_best` |
| KNN | 78,79% | 81,71% | 1,72 | `grid_best` |
| MLP | 77,32% | 81,03% | 2,73 | `grid_full_best` |
| LogisticRegression | 79,91% | 79,91% | 2,40 | `baseline` |

**Вывод.** GradientBoosting + FamilySize/IsAlone показал 84,51%, на 4,60 п.п. лучше baseline LogisticRegression (79,91%). CatBoost близок по качеству (84,40%). Семейные признаки улучшили GradientBoosting и RandomForest, но ухудшили CatBoost. Сравнение Soft Voting и Stacking не показало преимущества над лучшей одиночной моделью.

### Feature Engineering

| Модель | Исходные признаки | Семейные признаки |
|---|---:|---:|
| GradientBoosting | 83,72% | 84,51% |
| RandomForest | 83,39% | 83,50% |
| CatBoost | 84,40% | 83,39% |

## Данные и методика

- 549 объектов класса 0 и 342 класса 1. Предсказание наиболее частого класса на всём train даёт 61,62%; правило по Sex — 78,68% на всём train (описательные ориентиры, не CV-оценки).
- `Cabin` отсутствует в 77,10% строк, `Age` — в 19,87%, `Embarked` — в 0,22%. Созданы индикаторы `HasCabin` и `HasAge`.
- В sklearn числовые пропуски заполняются медианой, категории — `Unknown` и OneHotEncoder. StandardScaler применяется к LogisticRegression, KNN, MLP. Imputer, encoder и scaler находятся в Pipeline и обучаются на train каждого фолда. CatBoost обрабатывает категории нативно, числовые пропуски не заполняются заранее.
- Модели используют заданный список признаков: `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `HasCabin`, `HasAge`, `Sex`, `Embarked` и, опционально, `FamilySize`, `IsAlone`. Идентификатор и таргет не используются как признаки.
- Soft Voting усредняет вероятности класса 1 от RandomForest, GradientBoosting и CatBoost. Stacking строит OOF-вероятности внутри каждого внешнего train и использует LogisticRegression как мета-модель.

## Воспроизведение

Из корня архива после установки зависимостей:

```bash
python -m titanic.main
```

`config.yaml` задаёт семь отдельных моделей; Voting и Stacking воспроизводятся в ноутбуке 10. Запуск одной модели: измените `model` в конфигурации, например на `gradient_boosting`.

| Ноутбук | Содержание |
|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | EDA |
| [02_logistic_regression.ipynb](notebooks/02_logistic_regression.ipynb) | Logistic Regression — baseline |
| [03_knn.ipynb](notebooks/03_knn.ipynb) | KNN, ручной перебор и GridSearchCV |
| [04_decision_tree.ipynb](notebooks/04_decision_tree.ipynb) | Decision Tree, train/validation и важность признаков |
| [05_random_forest.ipynb](notebooks/05_random_forest.ipynb) | Random Forest |
| [06_gradient_boosting.ipynb](notebooks/06_gradient_boosting.ipynb) | Gradient Boosting |
| [07_catboost.ipynb](notebooks/07_catboost.ipynb) | CatBoost |
| [08_mlp.ipynb](notebooks/08_mlp.ipynb) | MLP |
| [09_feature_engineering.ipynb](notebooks/09_feature_engineering.ipynb) | Feature Engineering |
| [10_ensembles.ipynb](notebooks/10_ensembles.ipynb) | Soft Voting и Stacking |

Полный журнал 28 экспериментов: [results.csv](results.csv). Полная сетка KNN: [knn_grid_results.csv](knn_grid_results.csv). Независимого test score нет: наборы признаков и параметры выбирались на тех же CV-фолдах.
