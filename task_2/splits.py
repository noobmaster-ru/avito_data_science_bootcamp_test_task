"""Общая очистка и разбиение train для классических моделей и QA."""

from sklearn.model_selection import StratifiedKFold

from baseline import NONE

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


def folds(rows):
    strata = [r["vertical"] + str(r["target"] != NONE) for r in rows]
    cv = StratifiedKFold(FOLDS, shuffle=True, random_state=SEED)
    for train_idx, valid_idx in cv.split(rows, strata):
        yield train_idx, valid_idx
