"""Соединить бинарный классификатор с одной фиксированной ценой QA на каждый чат."""

import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from baseline import NONE, ROOT, VERTICALS, buyer_texts, save_answer
from compare_qa import align, check_final_dot
from presence.prepare import FOLDER, partitions, row_digest
from presence.train import digest
from qa.cache_logits import add_options, load
from qa.engine import decide as qa_decide, metrics
from qa.rerank import calibrate, changes, compare
from qa.run import save_json
from qa.spans import decode
from splits import folds
from train import decide


def raw_qa(windows, logits, size):
    """Дословно повторяем выбор v2 до порога. Ветка классификации границы не меняет."""
    best = [(-np.inf, NONE)] * size
    for window, pair in zip(windows, logits, strict=True):
        candidate = decode(window, *pair)
        if candidate[0] > best[window.row][0]:
            best[window.row] = candidate
    return best


def read_scores(folder, parts, select_only):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    order = row_digest(parts)
    sizes = list(map(len, parts))
    if order != run["order"] or sizes != run["sizes"]:
        raise ValueError("Иные диалоги или порядок в файле классификатора")
    if select_only and (folder / "heads.npz").exists():
        path = folder / "heads.npz"
        if digest(path) != run["model_sha256"]:
            raise ValueError("Сохранённые головы классификатора не совпадают с запуском")
        with np.load(path, allow_pickle=False) as archive:
            scores = archive["scores"]
        expected = sizes[1]
    else:
        with np.load(folder / "scores.npz", allow_pickle=False) as archive:
            if str(archive["order"]) != order or str(archive["model_sha256"]) != run["model_sha256"]:
                raise ValueError("Логиты получены на другой модели или в другом порядке")
            scores = archive["scores"]
        expected = sum(sizes[1:])
    if scores.shape != (expected,) or not np.isfinite(scores).all():
        raise ValueError("Неполный или повреждённый файл логитов")
    held, val, test = np.split(scores.astype(float), np.cumsum(sizes[1:3]))
    return run, {"holdout": held, "val": val, "test": test}


def features(logits, raw):
    margin = np.array([s for s, _ in raw])
    return np.column_stack((logits, margin)).clip(-12., 12.)


def stacked(rows, x, texts):
    """Вероятность точного совпадения по отрыву QA с логитом классификатора или без него."""
    y = np.array([t == r["target"] != NONE for t, r in zip(texts, rows, strict=True)])
    oof = np.full(len(rows), np.nan)
    for train, valid in folds(rows):
        model = LogisticRegression(C=1., max_iter=500).fit(x[train], y[train])
        oof[valid] = model.predict_proba(x[valid])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("Не все строки участвовали в кросс-валидации")
    model = LogisticRegression(C=1., max_iter=500).fit(x, y)
    return oof, dict(weights=model.coef_[0].tolist(), bias=float(model.intercept_[0]))


def select(rows, logits, raw):
    texts = [a for _, a in raw]
    x = features(logits, raw)
    settings = {}
    for variant, columns in (("classifier", None), ("stack", x), ("qa_only", x[:, 1:])):
        if columns is None:
            scores, params = expit(logits), {}
        else:
            scores, params = stacked(rows, columns, texts)
        scores = np.where(np.array(texts) == NONE, -1., scores)
        cutoffs = calibrate(rows, scores, texts)
        predictions = decide(rows, scores, texts, cutoffs)
        settings[variant] = dict(cutoffs=cutoffs, holdout=metrics(rows, predictions), **params)
    return settings


def apply(rows, logits, raw, settings):
    texts = [a for _, a in raw]
    x = features(logits, raw)
    output = {"classifier": decide(rows, expit(logits), texts, settings["classifier"]["cutoffs"])}
    for variant, columns in (("stack", x), ("qa_only", x[:, 1:])):
        params = settings[variant]
        probability = expit(columns @ params["weights"] + params["bias"])
        output[variant] = decide(rows, probability, texts, params["cutoffs"])
    return output


def presence_metrics(rows, predictions, logits=None):
    """Диагностика наличия цены. Положительный ответ с ошибкой в сумме здесь засчитывается."""
    result = {}
    for v in VERTICALS:
        indices = [i for i, r in enumerate(rows) if r["vertical"] == v]
        gold = np.array([rows[i]["target"] != NONE for i in indices], dtype=bool)
        pred = np.array([predictions[i] != NONE for i in indices], dtype=bool)
        tp, fp, fn = int((gold & pred).sum()), int((~gold & pred).sum()), int((gold & ~pred).sum())
        result[v] = dict(tp=tp, fp=fp, fn=fn, f1=2 * tp / max(1, 2 * tp + fp + fn))
        if logits is not None and gold.any():
            result[v]["ap"] = float(average_precision_score(gold, logits[indices]))
    result["macro_f1"] = mean(result[v]["f1"] for v in VERTICALS)
    if all("ap" in result[v] for v in VERTICALS):
        result["macro_ap"] = mean(result[v]["ap"] for v in VERTICALS)
    return result


def diagnostics(rows, raw):
    """Ограничение выбранного экстрактора при идеальной классификации, только для анализа."""
    oracle = [text if row["target"] != NONE else NONE
              for row, (_, text) in zip(rows, raw, strict=True)]
    return dict(perfect_presence=metrics(rows, oracle),
                top1_exact=sum(a == r["target"] != NONE for a, r in zip(oracle, rows, strict=True)))


def error_analysis(rows, windows, answers):
    """Срезы только на val. В отчёт попадают агрегаты без текста или идентификаторов."""
    counts = np.bincount([w.row for w in windows], minlength=len(rows))
    slices = {key: dict(rows=0, **dict.fromkeys(answers, 0))
              for key in ("one_or_fewer", "multiple", "can_copy", "absent")}
    wrong = nested = missing_dot = 0
    for i, row in enumerate(rows):
        target = row["target"]
        if target == NONE:
            continue
        can_copy = any(target in text for text in buyer_texts(row["payload"]))
        for key in ("multiple" if counts[i] > 1 else "one_or_fewer",
                    "can_copy" if can_copy else "absent"):
            slices[key]["rows"] += 1
            for name, pred in answers.items():
                slices[key][name] += int(pred[i] == target)
        text = answers["stack"][i]
        if text != NONE and text != target:
            wrong += 1
            nested += int(target in text or text in target)
            missing_dot += int(text + "." == target)
    return dict(positive_slices=slices, stack_wrong=wrong, stack_nested=nested,
                stack_missing_dot=missing_dot, append_dot=check_final_dot(rows, answers["stack"]))


def evaluate(rows, raw, logits, predictions, reference, v3, windows):
    answer = dict(reference=metrics(rows, reference), presence_v2=presence_metrics(rows, reference),
                  **diagnostics(rows, raw))
    for variant, pred in predictions.items():
        scores = logits if variant == "classifier" else None
        answer[variant] = dict(exact=metrics(rows, pred), presence=presence_metrics(rows, pred, scores),
                               versus_v2=compare(rows, reference, pred),
                               transitions=changes(rows, reference, pred))
        if v3 is not None:
            answer[variant]["versus_v3"] = compare(rows, v3, pred)
    answer["stack"]["versus_qa_only"] = compare(rows, predictions["qa_only"], predictions["stack"])
    answers = dict(v2=reference, **predictions)
    if v3 is not None:
        answers["v3"] = v3
    answer["errors"] = error_analysis(rows, windows, answers)
    return answer


def run(args):
    parts = partitions(args.data)
    run, logits = read_scores(args.scores, parts, args.select_only)
    original = json.loads((args.checkpoint / "run.json").read_text(encoding="utf-8"))
    report = {"run": run, "qa_epoch": original["best_epoch"]}
    requested = parts[1:] if args.predict else parts[1:3]
    cached = load(args, read_only=args.cached_only)
    for (part, rows, windows, pairs), expected in zip(cached, requested, strict=True):
        if rows != expected:
            raise ValueError(f"{part}: порядок QA не совпал с классификатором")
        raw = raw_qa(windows, pairs, len(rows))
        scores = logits[part]
        if part == "holdout":
            settings = select(rows, scores, raw)
            report["settings"] = settings
            for key, entry in settings.items():
                print(key, "holdout", entry["holdout"]["macro_f1"], entry["cutoffs"], flush=True)
            save_json(args.output / "selection.json", report)
            if args.select_only:
                return report
            continue
        predictions = apply(rows, scores, raw, settings)
        filename = "validation.csv" if part == "val" else "answer.csv"
        reference = qa_decide(rows, raw, original["cutoffs"])
        if args.reference:
            saved = align(rows, args.reference / filename)
            report[f"{part}_v2_qa_differences"] = sum(
                a != b for a, b in zip(reference, saved, strict=True))
            reference = saved
        v3 = align(rows, args.v3 / filename) if args.v3 else None
        for variant, pred in predictions.items():
            dest = args.output if variant == "classifier" else args.output / variant
            path = dest / filename
            save_answer(rows, pred, path)
            if align(rows, path) != pred:
                raise ValueError("Различия после чтения CSV")
        if part == "val":
            report[part] = evaluate(rows, raw, scores, predictions, reference, v3, windows)
            for key in predictions:
                print(key, "validation Macro-F1", report[part][key]["exact"]["macro_f1"], flush=True)
        else:
            report[part] = {}
            for variant, pred in predictions.items():
                changed = sum(a != b for a, b in zip(pred, reference, strict=True))
                entry = dict(rows=len(pred), prices=sum(a != NONE for a in pred), changed_v2=changed)
                if v3 is not None:
                    entry["changed_v3"] = sum(a != b for a, b in zip(pred, v3, strict=True))
                report[part][variant] = entry
    save_json(args.output / "metrics.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--scores", type=Path, default=FOLDER / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "submissions/v4")
    parser.add_argument("--reference", type=Path, help="Каталог с сохранёнными ответами v2")
    parser.add_argument("--v3", type=Path, help="Каталог с ответами v3 для сравнения")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    run(parser.parse_args())
