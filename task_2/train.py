"""Обучение на train с порогами по отложенным фолдам и оценкой на полном val."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

import numpy as np
from catboost import CatBoostClassifier
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from baseline import NONE, ROOT, VERTICALS, exact_f1, read_rows, save_answer
from features import features

SEED = 42
FOLDS = 5


def clean_train(rows, validation):
    """Каждый уникальный payload остаётся в одном фолде. Метки val не читаются."""
    blocked = {r["payload"] for r in validation}
    unique = {}
    for row in rows:
        key = row["payload"]
        if key in unique and unique[key]["target"] != row["target"]:
            blocked.add(key)
        unique.setdefault(key, row)
    return [row for key, row in unique.items() if key not in blocked]


@dataclass
class Dataset:
    rows: list
    chat: np.ndarray
    spans: list
    matrix: np.ndarray
    contexts: np.ndarray
    y: np.ndarray

    @classmethod
    def build(cls, rows):
        chat, spans, matrix, contexts, targets = [], [], [], [], []
        for i, row in enumerate(rows):
            for span, values, context in features(row):
                chat.append(i)
                spans.append(span.text)
                matrix.append(values)
                contexts.append(context)
                targets.append(span.text == row.get("target"))
        return cls(rows, np.array(chat, dtype=int), spans, np.asarray(matrix, dtype=np.float32),
                   np.array(contexts, dtype=object), np.array(targets, dtype=int))

    def top(self, scores):
        # Изначально даже чаты без единого кандидата имеют предсказание.
        best = np.full(len(self.rows), -1.0)
        strings = [NONE] * len(self.rows)
        for i, text, score in zip(self.chat, self.spans, scores, strict=True):
            if score > best[i]:
                best[i], strings[i] = score, text
        return best, strings


def folds(rows):
    strata = [r["vertical"] + str(r["target"] != NONE) for r in rows]
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    for train_idx, valid_idx in cv.split(rows, strata):
        yield train_idx, valid_idx


def fit_predict(data, split_at):
    """OOF для train. Для остальных чатов усредняем оценки пяти моделей."""
    tree = np.zeros(len(data.chat))
    linear = np.zeros(len(data.chat))
    inference = data.chat >= split_at
    for fold, (train, valid) in enumerate(folds(data.rows[:split_at])):
        fit = np.isin(data.chat, train)
        score = np.isin(data.chat, valid) | inference
        weights = np.where(inference[score], 1 / FOLDS, 1)
        model = CatBoostClassifier(
            iterations=450, learning_rate=0.07, depth=6, l2_leaf_reg=4,
            random_seed=SEED + fold, allow_writing_files=False, verbose=False, thread_count=4,
        )
        model.fit(data.matrix[fit], data.y[fit])
        tree[score] += weights * model.predict_proba(data.matrix[score], thread_count=4)[:, 1]

        text = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=4, sublinear_tf=True)
        scaler = StandardScaler()

        def transform(mask, *, train=False):
            tf = text.fit_transform if train else text.transform
            scale = scaler.fit_transform if train else scaler.transform
            return hstack([tf(data.contexts[mask]), 0.1 * scale(data.matrix[mask])], format="csr")

        lr = LogisticRegression(solver="liblinear", C=5, random_state=SEED, max_iter=300)
        lr.fit(transform(fit, train=True), data.y[fit])
        linear[score] += weights * lr.predict_proba(transform(score))[:, 1]
        print(f"Fold {fold + 1}/{FOLDS}", flush=True)
    return {"CatBoost": tree, "TF-IDF+LR": linear, "Blend": 0.6 * tree + 0.4 * linear}


def thresholds(rows, scores, strings):
    """Оптимизируем точное совпадение на уровне чата, включая ошибочные суммы."""
    result = {}
    for v in VERTICALS:
        idx = [i for i, r in enumerate(rows) if r["vertical"] == v]
        positives = sum(rows[i]["target"] != NONE for i in idx)
        matched = np.array([strings[i] == rows[i]["target"] != NONE for i in idx], dtype=bool)
        scores_v = scores[idx]

        def objective(t):
            keep = scores_v >= t
            return 2 * (matched & keep).sum() / max(1, positives + keep.sum())

        result[v] = max((i / 100 for i in range(10, 91, 2)), key=objective)
    return result


def decide(rows, scores, strings, cutoffs):
    return [text if score >= cutoffs[row["vertical"]] else NONE
            for row, score, text in zip(rows, scores, strings, strict=True)]


def report(label, rows, answers):
    results = []
    for v in VERTICALS:
        pairs = [(r["target"], a) for r, a in zip(rows, answers, strict=True) if r["vertical"] == v]
        results.append(exact_f1(pairs))
    print(f"{label:18s}", " ".join(f"{n:.4f}" for n in [*results, mean(results)]))
    return mean(results)


def errors(rows, answers):
    """Дополнительная диагностика. Тексты и идентификаторы не выводятся."""
    print("Вертикаль     Верно   Лишние   Другая сумма   Пропуски")
    for v in VERTICALS:
        pairs = [(r["target"], a) for r, a in zip(rows, answers, strict=True) if r["vertical"] == v]
        correct = sum(t == a != NONE for t, a in pairs)
        extra = sum(t == NONE and a != NONE for t, a in pairs)
        wrong = sum(t != a and a != NONE and t != NONE for t, a in pairs)
        missed = sum(t != NONE and a == NONE for t, a in pairs)
        print(f"{v:12s} {correct:6d} {extra:8d} {wrong:14d} {missed:10d}")


def paired_interval(rows, first, second, repeats=2000):
    """Парный бутстрэп разницы Macro-F1 (вторая модель минус первая)."""
    rng = np.random.default_rng(SEED)
    delta = np.zeros(repeats)
    for v in VERTICALS:
        idx = [i for i, row in enumerate(rows) if row["vertical"] == v]
        # Обе модели оцениваем на одних и тех же перевыбранных диалогах.
        draw = rng.integers(len(idx), size=(repeats, len(idx)))
        gold = np.array([rows[i]["target"] for i in idx])
        for weight, answers in ((-1, first), (1, second)):
            pred = np.array([answers[i] for i in idx])
            correct = ((gold == pred) & (gold != NONE))[draw].sum(axis=1)
            denom = ((gold != NONE).astype(int) + (pred != NONE))[draw].sum(axis=1)
            delta += weight * 2 * correct / np.maximum(1, denom) / len(VERTICALS)
    return np.quantile(delta, [0.025, 0.975])


def evaluate(data, start, end, predictions, *, calibration=None):
    """Подбор порогов только на out-of-fold прогнозах обучающей выборки."""
    if calibration is None:
        calibration = np.arange(start)
    if len(calibration) == 0 or min(calibration) < 0 or max(calibration) >= start:
        raise ValueError("Для подбора порогов разрешены только строки train")
    calibration_rows = [data.rows[i] for i in calibration]
    outputs = {}
    print(" " * 18, *VERTICALS, "Macro-F1")
    for label, scores in predictions.items():
        best, strings = data.top(scores)
        cutoffs = thresholds(calibration_rows, best[calibration], [strings[i] for i in calibration])
        answers = decide(data.rows, best, strings, cutoffs)
        print("Пороги", cutoffs)
        report(label + " train*", calibration_rows, [answers[i] for i in calibration])
        report(label + " val", data.rows[start:end], answers[start:end])
        outputs[label] = answers
    return outputs


def run(predict, encoder_path=None):
    if encoder_path and not (encoder_path / "model.safetensors").is_file():
        raise FileNotFoundError("Укажите в --encoder папку e5s_ft_v1 с model.safetensors")
    val = list(read_rows(ROOT / "data/val.csv"))
    train = clean_train(read_rows(ROOT / "data/train.csv"), val)
    test = list(read_rows(ROOT / "data/test.csv")) if predict else []
    start, end = len(train), len(train) + len(val)
    data = Dataset.build(train + val + test)
    print(f"Диалогов train/val/test: {start}/{len(val)}/{len(test)}. Кандидатов: {len(data.chat)}")
    covered = len(set(data.chat[(data.chat >= start) & (data.chat < end) & (data.y == 1)]))
    print(f"Точный ответ среди кандидатов val: {covered}/{sum(r['target'] != NONE for r in val)}")
    predictions = fit_predict(data, start)
    print("train* — оценка на данных подбора порогов, val — отдельная выборка")
    classic = evaluate(data, start, end, predictions)
    answers = classic["Blend"]
    errors(val, answers[start:end])
    print("Разница с CatBoost, 95% ДИ", paired_interval(val, classic["CatBoost"][start:end], answers[start:end]))
    if predict:
        save_answer(test, answers[end:], ROOT / "submissions/answer.csv")

    if encoder_path:
        from encoder import neural_scores

        fit, hold = next(folds(train))
        neural = neural_scores(data, fit, encoder_path, SEED)
        combined = {"E5": neural, "Blend+E5": 0.5 * (neural + predictions["Blend"])}
        answers = evaluate(data, start, end, combined, calibration=hold)["Blend+E5"]
        errors(val, answers[start:end])
        print("Разница со смесью без E5, 95% ДИ", paired_interval(val, classic["Blend"][start:end], answers[start:end]))
        if predict:
            save_answer(test, answers[end:], ROOT / "submissions/ensemble/answer.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="собрать ответ для test.csv")
    parser.add_argument("--encoder", type=Path, help="путь к локальной модели e5s_ft_v1 из task_1")
    args = parser.parse_args()
    run(args.predict, args.encoder)
