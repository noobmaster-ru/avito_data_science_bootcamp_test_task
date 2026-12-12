"""Независимая проверка ответа v2 и парное сравнение с v1 на val.csv."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from baseline import NONE, ROOT, VERTICALS, buyer_texts, exact_f1, read_rows
from features import extract
from train import paired_interval


def align(rows, path):
    """Проверяем формат Stepik и восстанавливаем порядок строк исходного файла."""
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.reader(file, strict=True)
        if next(reader, None) != ["chat_id", "target_price"]:
            raise ValueError(f"{path.name} — неверный заголовок")
        answers = {}
        for chat_id, text in reader:
            if not chat_id or chat_id in answers or not text or text.strip() != text:
                raise ValueError(f"{path.name} — пустое поле, внешние пробелы или дубликат")
            answers[chat_id] = text
    if len(answers) != len(rows) or set(answers) != {r["chat_id"] for r in rows}:
        raise ValueError(f"{path.name} — набор chat_id отличается от исходного")
    result = []
    for row in rows:
        a = answers[row["chat_id"]]
        if a != NONE and not any(a in t for t in buyer_texts(row["payload"])):
            raise ValueError(f"{path.name} — ответ не найден в репликах покупателя")
        result.append(a)
    return result


def check_final_dot(rows, answers):
    """Диагностика на val. Сами предсказания остаются без изменений."""
    changed = fixed = regressed = 0
    for row, answer in zip(rows, answers, strict=True):
        if answer == NONE:
            continue
        extended = answer + "."
        if any(extended in text for text in buyer_texts(row["payload"])):
            changed += 1
            fixed += int(row["target"] == extended)
            regressed += int(row["target"] == answer)
    return dict(changed=changed, fixed=fixed, regressed=regressed)


def compare(rows, first, second):
    scores = {}
    for v in VERTICALS:
        group = [(r["target"], a, b) for r, a, b in zip(rows, first, second, strict=True)
                 if r["vertical"] == v]
        scores[v] = {
            "v1": exact_f1([(t, a) for t, a, _ in group]),
            "v2": exact_f1([(t, b) for t, _, b in group]),
            "fixed": sum(a != t == b for t, a, b in group),
            "regressed": sum(a == t != b for t, a, b in group),
            "both_wrong": sum(a != t and b != t for t, a, b in group),
        }
    scores["macro"] = {k: mean(scores[v][k] for v in VERTICALS) for k in ("v1", "v2")}
    scores["delta"] = scores["macro"]["v2"] - scores["macro"]["v1"]
    scores["ci95"] = paired_interval(rows, first, second).tolist()
    # Учитываем только чаты с эталонной ценой. В каждом срезе считаем точные совпадения.
    slices = {k: {"rows": 0, "v1": 0, "v2": 0} for k in
              ("absent_from_buyer", "missed_by_extractor", "one_candidate", "multiple_candidates")}
    for row, a, b in zip(rows, first, second, strict=True):
        target = row["target"]
        if target == NONE:
            continue
        texts = {s.text for s in extract(json.loads(row["payload"]))}
        if not any(target in text for text in buyer_texts(row["payload"])):
            group = "absent_from_buyer"
        elif target not in texts:
            group = "missed_by_extractor"
        elif len(texts) == 1:
            group = "one_candidate"
        else:
            group = "multiple_candidates"
        slices[group]["rows"] += 1
        slices[group]["v1"] += int(a == target)
        slices[group]["v2"] += int(b == target)
    scores["positive_slices"] = slices
    scores["append_dot_v2"] = check_final_dot(rows, second)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=ROOT / "submissions/v1/validation.csv")
    parser.add_argument("--v2", type=Path, default=ROOT / "submissions/v2")
    args = parser.parse_args()
    val = list(read_rows(ROOT / "data/val.csv"))
    test = list(read_rows(ROOT / "data/test.csv"))
    scores = compare(val, align(val, args.v1), align(val, args.v2 / "validation.csv"))
    answers = align(test, args.v2 / "answer.csv")
    scores["test"] = dict(rows=len(answers), predicted=sum(a != NONE for a in answers))
    logged = json.loads((args.v2 / "metrics.json").read_text(encoding="utf-8"))
    if (scores["test"] != logged["test"] or scores["macro"]["v2"] != logged["val"]["macro_f1"]
            or any(scores[v]["v2"] != logged["val"][v]["f1"] for v in VERTICALS)):
        raise ValueError("CSV и metrics.json относятся к разным результатам")
    print(json.dumps(scores, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
