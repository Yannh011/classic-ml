# House Prices — прогноз стоимости жилья

Источник: [Kaggle House Prices](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/overview). Регрессия: 1460 размеченных домов и 1459 строк для прогноза. Целевая переменная `SalePrice` преобразуется натуральным логарифмом.

## Результаты

Метрика — RMSE между ln(фактической цены) и предсказанным ln(цены), усреднённая по пяти фолдам. Меньше — лучше. STD на той же шкале; это не доллары и не проценты.

| Модель | Baseline | После подбора | STD итоговой |
|---|---:|---:|---:|
| LinearRegression | 0,15830 | — | 0,04000 |
| Ridge | 0,14810 | 0,14259 | 0,04345 |
| Lasso | 0,39918 | 0,13928 | 0,04433 |
| ElasticNet | 0,39918 | 0,13865 | 0,04457 |
| KNN | 0,17592 | 0,16562 | 0,01575 |
| DecisionTree | 0,22125 | 0,19469 | 0,01559 |
| RandomForest | 0,14604 | 0,14291 | 0,02140 |
| GradientBoosting | 0,13725 | 0,13484 | 0,01755 |
| CatBoost | 0,13369 | 0,12816 | 0,01953 |
| LightGBM | 0,13894 | 0,13367 | 0,01973 |
| XGBoost | 0,15240 | 0,13363 | 0,01824 |
| MLP | 0,15668 | 0,14866 | 0,03409 |

### Дополнительные признаки и ансамбли

| Модель | Эксперимент | RMSE | STD |
|---|---|---:|---:|
| CatBoost | `fe_extra` | 0,12657 | 0,02068 |
| Voting | `mean` | 0,12780 | 0,02774 |
| Voting | `weighted_voting` | 0,12845 | 0,02543 |
| Stacking | `stack_ridge` | 0,13318 | 0,03261 |
| Stacking | `stack_linear` | 0,13454 | 0,03421 |
| Ridge | `fe_original` | 0,14259 | 0,04345 |
| Ridge | `fe_extra` | 0,14320 | 0,04580 |
| GradientBoosting | `fe_original` | 0,13484 | 0,01755 |
| GradientBoosting | `fe_extra` | 0,13642 | 0,02041 |
| CatBoost | `fe_original` | 0,12816 | 0,01953 |

**Вывод.** Лучший результат среди проверенных конфигураций — CatBoost с четырьмя новыми признаками (0,12657). Простое среднее ElasticNet, LightGBM и XGBoost показало 0,12780; Stacking не улучшил результат. Разница между лидерами мала относительно разброса по фолдам. Регуляризация улучшила линейные модели; при исходном alpha=1 Lasso и ElasticNet обнулили веса признаков.

## Данные и методика

- `Id` исключён из X; `SalePrice` используется только как target. `MSSubClass` трактуется как категория. Отсутствие гаража, подвала, бассейна и иных объектов отделено от неизвестного значения, где это возможно по признакам того же дома. Все наблюдения сохранены.
- Числовые медианы, StandardScaler и OneHotEncoder обучаются внутри Pipeline на train каждого фолда. Для бустингов и деревьев масштабирование не применяется; CatBoost принимает исходные категории и числовые пропуски. Цель MLP дополнительно стандартизуется внутри `TransformedTargetRegressor`.
- Пять фолдов формируются `StratifiedKFold` по десяти квантильным группам log-цены; `shuffle=True`, `random_state=42`. Регрессоры по-прежнему обучаются на непрерывных значениях target.
- Четыре новых признака: HouseAge, YearsSinceRemodel, TotalArea, QualityArea. Для расчёта не требуются значения SalePrice. Для отрицательного возраста и времени после ремонта применяется ограничение снизу нулём.
- VotingRegressor объединяет прогнозы в логарифмах. StackingRegressor использует внутренний KFold для получения OOF-прогнозов в каждом внешнем train.
- Финальные предсказания CatBoost получены после обучения на всех 1460 размеченных домах. Переход к цене в долларах выполнен через exp. В [submission.csv](submission.csv) 1459 строк, колонки `Id,SalePrice`; файл не отправлялся на Kaggle.

## Воспроизведение

Из корня архива после установки зависимостей:

```bash
python -m house_price.main
```

Для всех 12 моделей в `config.yaml` используются `model: all`, `extra_features: false`. Для лучшего варианта укажите `model: catboost`, `extra_features: true`. Для повторного подбора параметров и прогноза последовательно запустите ноутбуки 01–11.

| Ноутбук | Содержание |
|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | EDA |
| [02_linear_regression.ipynb](notebooks/02_linear_regression.ipynb) | Линейная регрессия и сравнение предобработки |
| [03_regularization.ipynb](notebooks/03_regularization.ipynb) | Ridge, Lasso, ElasticNet |
| [04_knn.ipynb](notebooks/04_knn.ipynb) | KNN |
| [05_decision_tree.ipynb](notebooks/05_decision_tree.ipynb) | Decision Tree |
| [06_random_forest.ipynb](notebooks/06_random_forest.ipynb) | Random Forest |
| [07_boosting.ipynb](notebooks/07_boosting.ipynb) | GradientBoosting, CatBoost, LightGBM, XGBoost |
| [08_mlp.ipynb](notebooks/08_mlp.ipynb) | MLP |
| [09_feature_engineering.ipynb](notebooks/09_feature_engineering.ipynb) | Feature Engineering |
| [10_ensembles.ipynb](notebooks/10_ensembles.ipynb) | Voting и Stacking |
| [11_results.ipynb](notebooks/11_results.ipynb) | Сравнение результатов, анализ ошибок и submission |

Полный журнал 40 экспериментов со значениями каждого фолда и параметрами: [results.csv](results.csv). Внешние фолды использовались для выбора гиперпараметров и признаков; оценки могут быть оптимистичными. Независимой оценки и leaderboard score нет. Если модель предназначена для прогноза до сделки, необходимо отдельно проверить доступность `SaleCondition` и прочих признаков на момент предсказания.
