"""v3. CatBoost ранжирует пять ответов замороженной ruRoBERTa, затем решает, вернуть ли цену."""

import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from catboost import CatBoostClassifier

from baseline import NONE, ROOT, VERTICALS, read_rows, save_answer
from compare_qa import align
from qa.cache_logits import add_options, load
from qa.candidates import TOP_K, candidate_features, top_k
from qa.engine import decide as decide_qa, metrics
from qa.run import save_json
from splits import FOLDS, SEED, clean_train, folds
from train import Dataset, decide, paired_interval, score_candidates

OUTPUT = ROOT / "submissions/v3"
TYPES = ("qa_context", "qa_context_v1")


def classical_support(data, predict, *, select_only=False):
    """Модели из v1 учим только на обучающей части первого разбиения v2."""
    val = list(read_rows(data / "val.csv"))
    train = clean_train(read_rows(data / "train.csv"), val)
    fit_idx, hold_idx = next(folds(train))
    fit = [train[i] for i in fit_idx]
    other = {"holdout": [train[i] for i in hold_idx]}
    if not select_only:
        other["val"] = val
    if predict:
        other["test"] = list(read_rows(data / "test.csv"))
    # Ни одна метка вне fit не нужна для получения оценок.
    inputs = [dict(vertical=r["vertical"], payload=r["payload"])
              for rows in other.values() for r in rows]
    dataset = Dataset.build(fit + inputs)
    mask = dataset.chat < len(fit)
    tree, linear = score_candidates(dataset, mask, ~mask, SEED)
    by_row = [{} for _ in inputs]
    for index, pt, pl in zip(np.flatnonzero(~mask), tree, linear, strict=True):
        group = by_row[dataset.chat[index] - len(fit)]
        text = dataset.spans[index]
        # При повторе строки берём лучшую оценку каждого классификатора.
        a, b = group.get(text, (0., 0.))
        group[text] = (max(a, pt), max(b, pl))
    result = {}
    start = 0
    for part, rows in other.items():
        result[part] = by_row[start:start + len(rows)]
        start += len(rows)
    return result


@dataclass
class Table:
    chat: np.ndarray
    texts: list
    names: list
    matrix: np.ndarray
    size: int

    @classmethod
    def build(cls, rows, groups, windows, support):
        counts = Counter(w.row for w in windows)
        chats, texts, vectors, names = [], [], [], []
        for i, (row, group, prior) in enumerate(zip(rows, groups, support, strict=True)):
            feats = candidate_features(row, group, counts[i], prior)
            for candidate, features in zip(group, feats, strict=True):
                if not names:
                    names = list(features)
                chats.append(i)
                texts.append(candidate.text)
                vectors.append(list(features.values()))
        return cls(np.asarray(chats, dtype=int), texts, names,
                   np.asarray(vectors, dtype=np.float32).reshape(len(chats), len(names)), len(rows))

    def columns(self, kind):
        if kind not in TYPES:
            raise ValueError(f"Неизвестный вариант {kind}")
        return [n for n in self.names if kind == "qa_context_v1" or not n.startswith("v1_")]

    def inputs(self, kind):
        names = set(self.columns(kind))
        return self.matrix[:, [n in names for n in self.names]]

    def labels(self, rows):
        return np.asarray([t == rows[i]["target"] for i, t in zip(self.chat, self.texts, strict=True)],
                          dtype=np.uint8)

    def best(self, probabilities, *, initial=-1.):
        # В v3 оценки лежат в [0, 1]. У ранжирующей модели v5 они могут быть ниже −1.
        scores = np.full(self.size, initial, dtype=float)
        answers = [NONE] * self.size
        for i, text, p in zip(self.chat, self.texts, probabilities, strict=True):
            if p > scores[i]:
                scores[i], answers[i] = p, text
        return scores, answers


def calibrate(rows, scores, answers):
    """Точный F1 на OOF. Сглаживание по пяти соседним порогам снижает влияние одной строки."""
    grid = np.arange(6, 95, 2) / 100
    cutoffs = {}
    for v in VERTICALS:
        indices = [i for i, r in enumerate(rows) if r["vertical"] == v]
        gold = np.array([rows[i]["target"] for i in indices])
        exact = (np.array([answers[i] for i in indices]) == gold) & (gold != NONE)
        predicted = scores[indices, None] >= grid
        c = (predicted & exact[:, None]).sum(axis=0)
        f1 = 2 * c / np.maximum(1, predicted.sum(axis=0) + (gold != NONE).sum())
        smooth = np.convolve(f1, np.ones(5) / 5, mode="valid")
        candidates = grid[2:-2]
        best = min(np.flatnonzero(np.isclose(smooth, smooth.max(), rtol=0, atol=1e-12)),
                   key=lambda j: abs(candidates[j] - .44))
        cutoffs[v] = float(candidates[best])
    return cutoffs


@dataclass
class Reranker:
    kind: str
    models: list
    cutoffs: dict

    @classmethod
    def restore(cls, folder, selection):
        kind = selection["selected"]
        models = []
        for i in range(FOLDS):
            model = CatBoostClassifier()
            model.load_model(str(folder / f"rerank_{i}.cbm"))
            models.append(model)
        return cls(kind, models, selection["variants"][kind]["cutoffs"])

    def top(self, table):
        """Лучший кандидат до применения порога наличия цены."""
        if not len(table.chat):
            return table.best([])
        x = table.inputs(self.kind)
        p = np.mean([model.predict_proba(x, thread_count=4)[:, 1] for model in self.models], axis=0)
        return table.best(p)


def fit_variant(rows, table, kind):
    """Сначала делим диалоги, затем по индексам отбираем их кандидатов."""
    x = table.inputs(kind)
    y = table.labels(rows)
    oof = np.full(len(y), np.nan)
    models = []
    for fold, (train, valid) in enumerate(folds(rows)):
        fit = np.isin(table.chat, train)
        score = np.isin(table.chat, valid)
        model = CatBoostClassifier(
            iterations=240, depth=5, learning_rate=.055, l2_leaf_reg=5,
            random_seed=SEED + fold, thread_count=4, verbose=False, allow_writing_files=False,
        )
        model.fit(x[fit], y[fit])
        oof[score] = model.predict_proba(x[score], thread_count=4)[:, 1]
        models.append(model)
    if not np.isfinite(oof).all():
        raise ValueError("Не для всех кандидатов получены OOF-оценки")
    scores, answers = table.best(oof)
    limits = calibrate(rows, scores, answers)
    pred = decide(rows, scores, answers, limits)
    return Reranker(kind, models, limits), pred


def select(rows, table, qa_answers):
    """При равном Macro-F1 предпочитаем вариант без оценок классических моделей."""
    variants = {}
    summary = {}
    for kind in TYPES:
        ranker, pred = fit_variant(rows, table, kind)
        oof = metrics(rows, pred)
        variants[kind] = ranker
        summary[kind] = {
            "cutoffs": ranker.cutoffs, "oof": oof,
            "changes": changes(rows, qa_answers, pred),
            "confirmed_oof": metrics(rows, confirmed(qa_answers, pred)),
        }
        print(f"{kind}: OOF={oof['macro_f1']:.6f}, thresholds={ranker.cutoffs}", flush=True)
    best = max(TYPES, key=lambda k: summary[k]["oof"]["macro_f1"])
    print("Selected on train:", best, flush=True)
    return variants[best], summary


def confirmed(qa_answers, reranked):
    """Дополнительная проверка. Меняем только суммы, сохраняя решение v2 о наличии цены."""
    return [b if a != NONE and b != NONE else a
            for a, b in zip(qa_answers, reranked, strict=True)]


def compare(rows, ref, predictions):
    delta = metrics(rows, predictions)["macro_f1"] - metrics(rows, ref)["macro_f1"]
    gold = [r["target"] for r in rows]
    return {
        "reference": metrics(rows, ref), "delta": delta,
        "ci95": paired_interval(rows, ref, predictions).tolist(),
        "changed": sum(x != y for x, y in zip(ref, predictions, strict=True)),
        "fixed": sum(x != t == y for x, t, y in zip(ref, gold, predictions, strict=True)),
        "regressed": sum(x == t != y for x, t, y in zip(ref, gold, predictions, strict=True)),
        "both_wrong": sum(x != t != y for x, t, y in zip(ref, gold, predictions, strict=True)),
    }


def changes(rows, before, after):
    """Отделяем изменение решения о наличии цены от замены одной суммы другой."""
    categories = ("add_price", "drop_price", "replace_price")
    out = {k: {"total": 0, "fixed": 0, "regressed": 0} for k in categories}
    for r, old, new in zip(rows, before, after, strict=True):
        if old == new:
            continue
        key = "add_price" if old == NONE else "drop_price" if new == NONE else "replace_price"
        out[key]["total"] += 1
        out[key]["fixed"] += int(new == r["target"])
        out[key]["regressed"] += int(old == r["target"])
    return out


def qa_answers(rows, groups, limits):
    raw = [(g[0].score, g[0].text) if g else (-np.inf, NONE) for g in groups]
    return decide_qa(rows, raw, limits)


def price_ranking(rows, groups, ranked):
    """На положительных строках отделяем перестановку кандидатов от действия порога."""
    pairs = [(bool(g) and g[0].text == r["target"], answer == r["target"])
             for r, g, answer in zip(rows, groups, ranked, strict=True) if r["target"] != NONE]
    return {"correct_before": sum(a for a, _ in pairs), "correct_after": sum(b for _, b in pairs),
            "promoted": sum(b and not a for a, b in pairs),
            "demoted": sum(a and not b for a, b in pairs)}


def diagnose(rows, groups, top1):
    by_rank = Counter(j for r, group in zip(rows, groups, strict=True)
                      for j, c in enumerate(group, start=1) if c.text == r["target"])
    return {
        "n_candidates": sum(map(len, groups)),
        "exact_by_rank": [by_rank[j] for j in range(1, TOP_K + 1)],
        "within_top5": sum(by_rank.values()),
        "gold_prices": sum(r["target"] != NONE for r in rows),
        "qa_top1": metrics(rows, top1),
    }


def run(args):
    original = json.loads((args.checkpoint / "run.json").read_text(encoding="utf-8"))
    if args.evaluate_only:
        report = json.loads((args.model_dir / "selection.json").read_text(encoding="utf-8"))
        if report["k"] != TOP_K or report["base_epoch"] != original["best_epoch"]:
            raise ValueError("Параметры v2 и сохранённой v3 отличаются")
        ranker = Reranker.restore(args.model_dir, report)
    else:
        report = {"k": TOP_K, "seed": SEED, "base_epoch": original["best_epoch"]}
    report.update(device=args.device, batch=args.batch)
    support = None
    if not args.evaluate_only or ranker.kind == "qa_context_v1":
        print("Scoring v1 features on unseen chats", flush=True)
        support = classical_support(args.data, args.predict, select_only=args.select_only)
    for part, rows, windows, logits in load(args, read_only=args.cached_only):
        groups = top_k(windows, logits, len(rows))
        prior = support[part] if support is not None else [{} for _ in rows]
        table = Table.build(rows, groups, windows, prior)
        first = qa_answers(rows, groups, original["cutoffs"])
        if part == "holdout":
            report["holdout"] = diagnose(rows, groups, first)
            ranker, report["variants"] = select(rows, table, first)
            report["selected"] = ranker.kind
            report["features"] = table.columns(ranker.kind)
            if args.select_only:
                return report
            if args.model_dir:
                args.model_dir.mkdir(exist_ok=True, parents=True)
                for i, model in enumerate(ranker.models):
                    model.save_model(str(args.model_dir / f"rerank_{i}.cbm"))
                save_json(args.model_dir / "selection.json", report)
            continue
        if table.names and table.columns(ranker.kind) != report["features"]:
            raise ValueError("Состав или порядок признаков отличается от обучающей выборки")
        scores, ranked = ranker.top(table)
        answers = decide(rows, scores, ranked, ranker.cutoffs)
        restricted = confirmed(first, answers)
        name = "validation.csv" if part == "val" else "answer.csv"
        save_answer(rows, answers, args.output / name)
        save_answer(rows, restricted, args.output / "confirmed" / name)
        if part == "val":
            report["coverage"] = diagnose(rows, groups, first)
            report["price_ranking"] = price_ranking(rows, groups, ranked)
            report["val"] = metrics(rows, answers)
            ref = align(rows, args.reference) if args.reference else first
            report["baseline"] = "saved_v2" if args.reference else "local_top1"
            report["baseline_differences"] = sum(x != y for x, y in zip(ref, first, strict=True))
            report["comparison"] = compare(rows, ref, answers)
            report["changes"] = changes(rows, ref, answers)
            report["confirmed"] = {"val": metrics(rows, restricted),
                                   "comparison": compare(rows, ref, restricted),
                                   "changes_vs_local": changes(rows, first, restricted)}
            print("Validation:", json.dumps(report["val"], indent=2), flush=True)
            print("Confirmed:", report["confirmed"]["val"]["macro_f1"])
            print("Delta:", report["comparison"]["delta"], "95% CI:", report["comparison"]["ci95"])
        elif part == "test":
            report["confirmed"]["test"] = {"rows": len(rows),
                                            "predicted": sum(a != NONE for a in restricted)}
            report["test"] = {"rows": len(rows), "predicted": sum(a != NONE for a in answers)}
        save_json(args.output / "metrics.json", report)
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models/qa_v3")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--reference", type=Path, help="Сохранённый validation.csv модели v2")
    parser.add_argument("--select-only", action="store_true", help="Только подбор на train")
    parser.add_argument("--evaluate-only", action="store_true", help="Загрузить пять сохранённых CatBoost")
    parser.add_argument("--cached-only", action="store_true", help="Запретить пересчёт логитов")
    args = parser.parse_args(argv)
    if args.select_only and (args.predict or args.evaluate_only):
        parser.error("--select-only исключает --predict и --evaluate-only")
    return args


if __name__ == "__main__":
    run(arguments())
