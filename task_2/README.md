# Максимальная цена покупателя в чате

Для каждого диалога нужно найти максимальную сумму, которую покупатель готов заплатить. Ответ копируется из его сообщения с сохранением исходного написания. Например, из «За 12,5к заберу» нужно извлечь `12,5к`. Если покупатель не назвал подходящую цену, ответ — `NONE`.

## Как запустить

Для обучения **v4 + QA** нужны Python 3.12, три CSV из архива задания и GPU с CUDA или Google Colab. Начните в корне репозитория.

```bash
cd task_2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-rerank.txt
mkdir -p data
```

Распакуйте `train.csv`, `val.csv` и `test.csv` в `task_2/data/`. Для локального запуска с CUDA выполните из `task_2/` четыре команды. Исходные веса ruRoBERTa-large загрузятся с Hugging Face.

```bash
python -m qa.run --predict
python -m presence.prepare
python -m presence.train \
  --inputs models/presence_v4/avito_v4_inputs.npz \
  --output models/presence_v4/results
python -m presence.evaluate --predict
```

**Файл для Stepik — `submissions/v4/stack/answer.csv`**. В нём 3 349 строк данных и две колонки — `chat_id` и `target_price`. Метрики сохраняются в `submissions/v4/metrics.json`. Запустить тесты без GPU можно командой `python -m unittest -q`.

<details>
<summary>Как обучить модели в Google Colab без локального GPU</summary>

Подготовьте окружение и папку `data/` по инструкции выше. Для обоих ноутбуков выберите среду с GPU.

1. В [ноутбуке v2](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v2.ipynb) задайте `SAVE_MODEL = True` и запустите все ячейки. Загрузите исходный ZIP по запросу. Содержимое `avito_qa_v2_model.zip` распакуйте локально в `models/qa_v2/`.
2. Из `task_2/` выполните `python -m presence.prepare`.
3. Запустите [ноутбук v4](https://colab.research.google.com/github/noobmaster-ru/avito_data_science_bootcamp_test_task/blob/main/task_2/Avito_ruRoBERTa_v4.ipynb) и загрузите `models/presence_v4/avito_v4_inputs.npz`. Распакуйте `scores.npz` и `run.json` из `avito_v4_results.zip` в `models/presence_v4/results/`.
4. Локально выполните `python -m presence.evaluate --predict`.

По токенам можно восстановить переписку. Не публикуйте исходные CSV и файлы `.npz`.

</details>

## Как работает модель

[Первая ruRoBERTa-large](qa/README.md) выбирает фрагмент с ценой в сообщении покупателя. [Вторая](presence/README.md) оценивает, предложил ли покупатель цену. Логистическая регрессия объединяет обе оценки и решает, вернуть фрагмент или `NONE`.

В одном диалоге классификатор принял число из вопроса о доставке за цену покупки. С учётом уверенности первой модели ответ изменился на `NONE`. По всей валидации число лишних цен снизилось с 55 до 45, а число точных совпадений осталось прежним — 1 189.

## Результаты

Эпохи и пороги для каждой категории выбраны на 3 972 диалогах из `train.csv`. Качество проверено на 3 621 диалоге из `val.csv`. Цена засчитывается только при посимвольном совпадении. Macro-F1 — среднее четырёх F1 с равными весами.

| Выборка | Goods | Transport | Realty | Services | Macro-F1 |
|---|---:|---:|---:|---:|---:|
| Валидация | 0,9474 | 0,9416 | 0,8938 | 0,8333 | **0,9040** |
| Закрытый тест Stepik | 0,937 | 0,927 | 0,910 | 0,743 | **0,87938** |

[Разбор ошибок v4](reports/model_v4.md) · [Почему выбрана v4 вместо v5](reports/model_v5.md) · [Все отчёты в Markdown и PDF](reports/)

## Как повторить остальные эксперименты

- [v1 на CPU](reports/model_v1.md) — `python train.py --predict`.
- [v3 с CatBoost](reports/model_v3.md) — `python -m qa.rerank --predict` после обучения v2.
- [v5 с тремя моделями QA](ensemble/README.md) — подготовка данных, обучение и сборка ансамбля.
