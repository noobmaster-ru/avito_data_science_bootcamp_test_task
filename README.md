# Avito Data Science Bootcamp

В репозитории два независимых задания. У каждого своя папка с описанием задачи и инструкциями для локального запуска.

| Задание | Что нужно получить | Метрика | Результат |
|---|---|---|---|
| [1. Поиск услуг](task_1/) | До 50 релевантных объявлений на запрос | Recall@50 | **0,882** на лидерборде |
| [2. Цена покупателя в чате](task_2/) | Точный фрагмент с максимальной приемлемой ценой или `NONE` | Macro-F1 по четырём вертикалям | **0,9040** на `val.csv` (v4 + QA), v5 — 0,8967 |

[Сравнение v5 и v4](task_2/reports/model_v5.md) · [v5 в PDF](task_2/reports/model_v5.pdf) · [Сравнение v4 и предыдущих версий](task_2/reports/model_v4.md) · [v4 в PDF](task_2/reports/model_v4.pdf) · [Сравнение v3 и v2](task_2/reports/model_v3.md) · [Отчёт в PDF](task_2/reports/model_v3.pdf) · [Результаты v2 и v1](task_2/reports/model_v2.md) · [Запуск v2 в Colab](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v2.ipynb) · [Первая версия](task_2/reports/model_v1.md)

## Как начать

```bash
git clone https://github.com/noobmaster-ru/avito_data_science_bootcamp_test_task.git
cd avito_data_science_bootcamp_test_task
```

- В [инструкции к первому заданию](task_1/README.md) описаны установка зависимостей, загрузка весов и воспроизведение [отправленного ответа](task_1/submissions/answer.csv). Все команды после клонирования выполняются из `task_1/`.
- Для [второго задания](task_2/README.md) откройте [ноутбук v2 в Colab](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v2.ipynb), выберите GPU T4 и загрузите исходный ZIP по запросу. В архиве результатов `avito_qa_v2_results.zip` будет ответ v2 с результатом 0,8954 на валидации. Для запуска v3 укажите `SAVE_MODEL = True` перед обучением v2. [Локальная инструкция для GPU](task_2/qa/README.md) воспроизводит тот же эксперимент.
- Для [ансамбля v5](task_2/ensemble/README.md) нужны веса v2 и результаты классификатора v4. Выполните `python -m ensemble.prepare` из `task_2/`, запустите [ноутбук v5](task_2/Avito_ruRoBERTa_v5.ipynb) в Colab и распакуйте два архива с логитами. Команда `python -m ensemble.evaluate --predict` обучит ранжировщик и создаст `task_2/submissions/v5/answer.csv`.
- Для [v4 с отдельным классификатором](task_2/presence/README.md) сохраните веса v2, подготовьте входной файл командой `python -m presence.prepare` и запустите [ноутбук v4](task_2/Avito_ruRoBERTa_v4.ipynb) в Colab. После загрузки результатов команда `python -m presence.evaluate --predict` из каталога `task_2/` соберёт ответы и проверит качество.
- Для [v3 с CatBoost](task_2/reports/model_v3.md) сохраните веса v2 в `task_2/models/qa_v2/`, установите [зависимости](task_2/requirements-rerank.txt) и из папки `task_2/` запустите `python -m qa.rerank --predict`. Результат записывается в `task_2/submissions/v3/answer.csv`.
- Для [версии v1 на CPU](task_2/reports/model_v1.md) установите [зависимости](task_2/requirements.txt) в окружении Python 3.12 и выполните `python task_2/train.py --predict`. Результат v1 на валидации — 0,8303. Веса первого задания нужны только для дополнительного эксперимента с E5.

Исходные датасеты в Git не входят. Для локального запуска файлы каждого задания нужно положить в его собственную папку `data/`. Переписки и предсказания по чатам остаются за пределами репозитория.
