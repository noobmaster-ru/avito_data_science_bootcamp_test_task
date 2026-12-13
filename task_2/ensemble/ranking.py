"""Выбор точной строки среди восьми фрагментов с наибольшим средним отрывом QA."""

import json
from collections import Counter
from dataclasses import dataclass

import numpy as np
from catboost import CatBoostRanker

from baseline import NONE
from qa.candidates import candidate_features, top_k
from qa.rerank import Table
from splits import SEED, folds

K = 8


def first(groups):
    return [(g[0].score, g[0].text) if g else (-np.inf, NONE) for g in groups]


def agreement(candidate, votes):
    """Сравниваем строки, даже когда окна или номера вхождений у моделей разные."""
    ranks = []
    costs = []
    for group in votes:
        pos = next((i for i, c in enumerate(group) if c.text == candidate.text), K)
        ranks.append(pos)
        costs.append(min(20., group[0].score - group[pos].score) if pos < K else 20.)
    return dict(votes=ranks.count(0), within_k=len(votes)-ranks.count(K),
                best_rank=min(ranks), worst_rank=max(ranks), reciprocal_rank=sum(
                    1 / (r + 1) for r in ranks if r < K) / len(votes),
                min_cost=min(costs), max_cost=max(costs), mean_cost=sum(costs) / len(votes))


def features(row, group, votes, n_windows):
    if not group:
        return
    base = candidate_features(row, group, n_windows, {})
    messages = json.loads(row["payload"])
    for c, vector in zip(group, base, strict=True):
        x = {name: value for name, value in vector.items() if not name.startswith("v1_")}
        x.update(agreement(c, votes))
        text = messages[c.turn]["text"]
        before = text[:c.start]
        after = text[c.end:]
        # Отдельно различаем знак препинания в конце фразы и точку в сокращении.
        x.update(ends_digit=c.text[-1].isdigit(), starts_digit=c.text[0].isdigit(),
                 after_letter=after[:1].isalpha(), before_letter=before[-1:].isalpha(),
                 after_question=after.startswith("?"), after_space=after[:1].isspace(),
                 decimal_comma="," in c.text, final_dot=text[c.end:].strip() == ".",
                 ends_letter=c.text[-1].isalpha(), same_turn=c.turn == group[0].turn,
                 same_left=(c.turn, c.start) == (group[0].turn, group[0].start),
                 same_right=(c.turn, c.end) == (group[0].turn, group[0].end))
        yield x


@dataclass
class Candidates:
    members: dict
    groups: list
    table: Table

    @classmethod
    def build(cls, rows, windows, logits):
        if not logits or not all(a.shape == next(iter(logits.values())).shape
                                 and np.isfinite(a).all() for a in logits.values()):
            raise ValueError("Наборы логитов не совпадают или содержат NaN")
        mean = np.mean(list(logits.values()), axis=0, dtype=np.float32)
        groups = top_k(windows, mean, len(rows), K)
        members = {seed: top_k(windows, a, len(rows), K) for seed, a in logits.items()}
        counts = Counter(w.row for w in windows)
        chats, texts, matrix, names = [], [], [], []
        for i, (row, group) in enumerate(zip(rows, groups, strict=True)):
            votes = [by_chat[i] for by_chat in members.values()]
            for c, x in zip(group, features(row, group, votes, counts[i]), strict=True):
                if not names:
                    names = list(x)
                chats.append(i)
                texts.append(c.text)
                matrix.append(list(x.values()))
        table = Table(np.asarray(chats, dtype=int), texts, names,
                      np.asarray(matrix, dtype=np.float32).reshape(len(chats), len(names)), len(rows))
        return cls({seed: first(g) for seed, g in members.items()}, groups, table)


def make_ranker(seed):
    return CatBoostRanker(loss_function="QuerySoftMax", iterations=160, learning_rate=.07,
                          depth=4, l2_leaf_reg=4., random_seed=seed, thread_count=4,
                          allow_writing_files=False, verbose=False)


def choices(table, scores):
    """Чистый CatBoost и вариант со штрафом за смену цифр выбранной суммы."""
    if not np.isfinite(scores).all():
        raise ValueError("Неконечный балл ранжирования")
    plain = table.best(scores, initial=-np.inf)[1]
    if not table.texts:
        return plain, plain.copy()
    gap = table.matrix[:, table.names.index("to_top")]
    same = table.matrix[:, table.names.index("same_digits_as_top")] > 0
    numeric = table.matrix[:, table.names.index("digits")] > 0
    # При замене «12» на «12 тыс.» доверяем ранжированию. Если меняются цифры
    # или нет цифр, требуем, чтобы преимущество CatBoost перекрыло отставание QA.
    adjusted = scores - np.where(same & numeric, 0., gap)
    return plain, table.best(adjusted, initial=-np.inf)[1]


def fit(rows, table):
    """Отложенные оценки по чатам. Внутри запроса только варианты одного диалога."""
    y = table.labels(rows)
    covered = np.bincount(table.chat, weights=y, minlength=len(rows))
    count = np.bincount(table.chat, minlength=len(rows))
    # При отсутствии эталона список не сообщает, какую строку предпочесть.
    eligible = (covered == 1) & (count >= 2)
    if np.any(covered > 1):
        raise ValueError("В списке есть одинаковые ответы")
    models = []
    oof = np.full(len(y), np.nan)
    for i, (train, valid) in enumerate(folds(rows)):
        learn = np.isin(table.chat, train[eligible[train]])
        score = np.isin(table.chat, valid)
        model = make_ranker(SEED + i)
        model.fit(table.matrix[learn], y[learn], group_id=table.chat[learn])
        if score.any():
            oof[score] = model.predict(table.matrix[score], thread_count=4)
        models.append(model)
    if not np.isfinite(oof).all():
        raise ValueError("Не все фрагменты получили оценки вне фолда")
    return models, choices(table, oof), int(eligible.sum())


def rank(table, models):
    if not table.texts:
        return choices(table, np.empty(0))
    scores = np.mean([m.predict(table.matrix, thread_count=4) for m in models], axis=0)
    return choices(table, scores)
