# Avito Data Science Bootcamp

В репозитории два независимых задания. У каждого своя папка с описанием задачи и инструкциями для локального запуска.

| Задание | Что нужно получить | Метрика | Результат |
|---|---|---|---|
| [1. Поиск услуг](task_1/) | До 50 релевантных объявлений на запрос | Recall@50 | **0,882** на лидерборде |
| [2. Цена покупателя в чате](task_2/) | Точный фрагмент с максимальной приемлемой ценой или `NONE` | Macro-F1 по четырём вертикалям | **0,8954** на `val.csv` (ruRoBERTa-large) |

[Сравнение v2 и v1](task_2/reports/model_v2.md) · [Отчёт в PDF](task_2/reports/model_v2.pdf) · [Запуск v2 в Colab](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v2.ipynb) · [Первая версия](task_2/reports/model_v1.md)

## Как начать

```bash
git clone https://github.com/noobmaster-ru/avito_data_science_bootcamp_test_task.git
cd avito_data_science_bootcamp_test_task
```

- В [инструкции к первому заданию](task_1/README.md) описаны установка зависимостей, загрузка весов и воспроизведение [отправленного ответа](task_1/submissions/answer.csv). Все команды после клонирования выполняются из `task_1/`.
- Для [второго задания](task_2/README.md) откройте [ноутбук v2 в Colab](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v2.ipynb), выберите GPU T4 и загрузите исходный ZIP по запросу. В архиве результатов `avito_qa_v2_results.zip` будет файл `answer.csv` для Stepik. [Локальная инструкция для GPU](task_2/qa/README.md) воспроизводит тот же эксперимент.
- Для [версии v1 на CPU](task_2/reports/model_v1.md) установите [зависимости](task_2/requirements.txt) в окружении Python 3.12 и выполните `python task_2/train.py --predict`. Результат v1 на валидации — 0,8303. Веса первого задания нужны только для дополнительного эксперимента с E5.

Исходные датасеты в Git не входят. Для локального запуска файлы каждого задания нужно положить в его собственную папку `data/`. Переписки и предсказания по чатам остаются за пределами репозитория.
