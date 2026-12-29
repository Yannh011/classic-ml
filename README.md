# Classic ML — Titanic и House Prices

Два учебных проекта по классическому машинному обучению: бинарная классификация и регрессия на табличных данных. Сравнение baseline, настроенных моделей, дополнительных признаков и ансамблей на фиксированных разбиениях.

## Результаты

| Задача | Лучшая конфигурация среди проверенных | Средняя CV-метрика | STD |
|---|---|---:|---:|
| [Titanic](titanic/README.md) | Gradient Boosting + семейные признаки | Accuracy 84,51% | 1,46 п.п. |
| [House Prices](house_price/README.md) | CatBoost + четыре дополнительных признака | RMSE логарифмов цены 0,12657 | 0,02068 |

Подробные таблицы, методика и ограничения: [Titanic](titanic/README.md), [House Prices](house_price/README.md). Полные журналы: [Titanic results.csv](titanic/results.csv), [House Prices results.csv](house_price/results.csv). [Вопросы и комментарии для ревью](REVIEW.md).

## Быстрый запуск

Распакуйте архив и откройте терминал в папке `classic_ml_review` (рядом с `requirements.txt`). Рекомендуется Python 3.14; эксперименты выполнены на Python 3.14.9. Исходные CSV, необходимые для запуска, уже находятся в `data/` каждой задачи. Интернет нужен только для установки зависимостей.

Создайте окружение:

```bash
python -m venv .venv
```

Активируйте его:

- macOS/Linux: `source .venv/bin/activate`
- Windows PowerShell: `.\.venv\Scripts\Activate.ps1`
- Если команда `python` недоступна на macOS/Linux, используйте `python3` при создании окружения.

Установите зависимости и запустите:

```bash
python -m pip install -r requirements.txt
python -m titanic.main
python -m house_price.main
```

На macOS при ошибке загрузки OpenMP для LightGBM/XGBoost установите `libomp` (`brew install libomp`) и повторите запуск. Скрипты запускаются без Jupyter.

По умолчанию `model: all` в каждом `config.yaml` запускает все отдельные модели (7 для Titanic, 12 для House Prices). Чтобы проверить одну модель, задайте её ключ, например `model: gradient_boosting` для Titanic или `model: ridge` для House Prices. В House Prices для воспроизведения лучшей конфигурации установите `model: catboost` и `extra_features: true`. Для сравнения исходных признаков верните `extra_features: false`.

Терминальный запуск выполняет CV с уже выбранными параметрами; GridSearchCV, feature engineering, ансамбли и анализ ошибок находятся в ноутбуках. Основные скрипты не перезаписывают `results.csv`.

## Ноутбуки

Откройте `.ipynb` в IDE с поддержкой Jupyter либо установите и запустите JupyterLab из активированного окружения:

```bash
python -m pip install jupyterlab==4.6.6
python -m jupyterlab
```

Выберите ядро созданного окружения. В каждой задаче запускайте ноутбуки по номеру через Run All (в отдельном ядре). Повторный запуск обновляет строки результатов по ключу `(model, experiment)`. Для House Prices последний ноутбук также формирует `submission.csv`. Сохранённые выводы ячеек позволяют изучать результаты без повторного обучения.

## Структура

```text
classic_ml_review/
├── README.md
├── REVIEW.md
├── requirements.txt
├── titanic/
│   ├── README.md
│   ├── main.py, models.py, preprocessing.py, utils.py, config.yaml
│   ├── data/train.csv
│   ├── notebooks/       # 10 ноутбуков
│   ├── results.csv
│   └── knn_grid_results.csv
└── house_price/
    ├── README.md
    ├── main.py, models.py, preprocessing.py, utils.py, config.yaml
    ├── data/           # train, test, описание признаков
    ├── notebooks/      # 11 ноутбуков
    ├── results.csv
    └── submission.csv
```

Оценки являются локальной кросс-валидацией, а не независимым тестом: гиперпараметры и наборы признаков выбирались по тем же фолдам. На Kaggle прогнозы не отправлялись, оценки лидерборда нет.
