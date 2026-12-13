"""Ансамбль QA и ранжирование цен. Протокол выбирается на отложенной части train."""

import argparse
import json
from pathlib import Path

import numpy as np
from catboost import CatBoostRanker
from scipy.special import expit

from baseline import NONE, ROOT, save_answer
from compare_qa import align
from ensemble.artifacts import Inputs, read_qa
from ensemble.prepare import FOLDER
from ensemble.ranking import K, Candidates, first, fit, rank
from ensemble.train import digest
from presence.evaluate import features, read_scores, stacked
from presence.prepare import FOLDER as PRESENCE, partitions, row_digest
from qa.cache_logits import add_options, load, model_digest
from qa.engine import metrics
from qa.rerank import calibrate, changes, compare, price_ranking
from qa.run import save_json
from splits import FOLDS, SEED
from train import decide


def learn_gate(rows, classifier, raw):
    """Как в v4, вероятность совпадения первого фрагмента на пяти фолдах."""
    texts = [t for _, t in raw]
    oof, parameters = stacked(rows, features(classifier, raw), texts)
    oof[np.asarray(texts) == NONE] = -1.
    cutoffs = calibrate(rows, oof, texts)
    return dict(cutoffs=cutoffs, **parameters), decide(rows, oof, texts, cutoffs)


def apply_gate(rows, classifier, raw, params):
    x = features(classifier, raw)
    p = expit(x @ params["weights"] + params["bias"])
    return decide(rows, p, [t for _, t in raw], params["cutoffs"])


def replace(gate, texts):
    """Фиксируем решение NONE. Если цена разрешена, можно поменять только её текст."""
    result = []
    for decision, text in zip(gate, texts, strict=True):
        if decision != NONE and text == NONE:
            raise ValueError("У принятого диалога нет кандидатов")
        result.append(text if decision != NONE else NONE)
    return result


def variants(data, ranked, fixed, refit):
    plain, adjusted = ranked
    predictions = {
        "v4": fixed,
        "mean_fixed": replace(fixed, [t for _, t in first(data.groups)]),
        "plain_fixed": replace(fixed, plain),
        "rank_fixed": replace(fixed, adjusted),
        "mean_refit": refit,
        "rank_refit": replace(refit, adjusted),
    }
    for seed, raw in data.members.items():
        if seed != SEED:
            predictions[f"seed_{seed}"] = replace(fixed, [t for _, t in raw])
    return predictions


def coverage(rows, data, ranked):
    position = [0] * K
    total = disagreement = any_hit = unanimous_wrong = 0
    member_hits = {str(s): 0 for s in data.members}
    for i, (row, group) in enumerate(zip(rows, data.groups, strict=True)):
        gold = row["target"]
        if gold == NONE:
            continue
        total += 1
        tops = {raw[i][1] for raw in data.members.values()}
        disagreement += int(len(tops) > 1)
        any_hit += int(gold in tops)
        unanimous_wrong += int(len(tops) == 1 and gold not in tops)
        for seed, raw in data.members.items():
            member_hits[str(seed)] += int(gold == raw[i][1])
        for j, candidate in enumerate(group):
            position[j] += int(candidate.text == gold)
    plain, adjusted = ranked
    return dict(positive=total, individual_exact=member_hits, disagree=disagreement,
                any_top_exact=any_hit, unanimous_wrong=unanimous_wrong,
                mean_exact_by_rank=position, within_k=sum(position),
                plain=price_ranking(rows, data.groups, plain),
                rank=price_ranking(rows, data.groups, adjusted))


def select(rows, data, classifier):
    fixed_config, fixed = learn_gate(rows, classifier, data.members[SEED])
    refit_config, refit = learn_gate(rows, classifier, first(data.groups))
    models, ranked, n = fit(rows, data.table)
    answers = variants(data, ranked, fixed, refit)
    results = {k: metrics(rows, a) for k, a in answers.items()}
    # Обе ветви v5 ранжируют фрагменты. При равенстве сохраняем решение v4 о наличии цены.
    selected = max(("rank_fixed", "rank_refit"), key=lambda k: results[k]["macro_f1"])
    return models, dict(fixed=fixed_config, refit=refit_config, selected=selected, oof=results,
                        features=data.table.names, train_queries=n, coverage=coverage(rows, data, ranked))


def infer(rows, data, classifier, config, models):
    if data.table.names and data.table.names != config["features"]:
        raise ValueError("Изменился порядок признаков ранжирования")
    ranked = rank(data.table, models)
    fixed = apply_gate(rows, classifier, data.members[SEED], config["fixed"])
    refit = apply_gate(rows, classifier, first(data.groups), config["refit"])
    return variants(data, ranked, fixed, refit), ranked


def errors(rows, before, after):
    wrong = nested = dot = fixed_nested = new_nested = 0
    for row, a, b in zip(rows, before, after, strict=True):
        gold = row["target"]
        if gold == NONE:
            continue
        if b not in (NONE, gold):
            wrong += 1
            if b in gold or gold in b:
                nested += 1
                new_nested += int(a == gold)
            dot += int(b + "." == gold or gold + "." == b)
        if b == gold and a not in (NONE, gold) and (a in gold or gold in a):
            fixed_nested += 1
    return dict(wrong=wrong, nested=nested, dot=dot, fixed_nested=fixed_nested,
                new_nested=new_nested)


def oracle(rows, groups, answers):
    """Предел качества выбора текста в top-k при неизменных решениях о NONE."""
    best = []
    for row, candidates, answer in zip(rows, groups, answers, strict=True):
        gold = row["target"]
        if gold != NONE and answer != NONE and any(c.text == gold for c in candidates):
            best.append(gold)
        else:
            best.append(answer)
    return metrics(rows, best)


def validate(rows, data, pred, ranked):
    diagnostics = {}
    for key, base in (("mean_fixed", "v4"), ("rank_fixed", "v4"), ("plain_fixed", "mean_fixed"),
                      ("mean_refit", "v4"), ("rank_refit", "v4"),
                      ("rank_fixed", "mean_fixed"), ("rank_refit", "mean_refit")):
        a, b = pred[base], pred[key]
        diagnostics[f"{key}_vs_{base}"] = dict(**compare(rows, a, b),
                                               transitions=changes(rows, a, b),
                                               span_errors=errors(rows, a, b))
    return dict(quality={k: metrics(rows, a) for k, a in pred.items()},
                coverage=coverage(rows, data, ranked), comparisons=diagnostics,
                oracle={k: oracle(rows, data.groups, pred[k]) for k in ("mean_fixed", "mean_refit")})


def load_data(args):
    parts = partitions(args.data)
    order = row_digest(parts)
    path = args.folder / "avito_v5_inputs.npz"
    inputs = Inputs(path, order)
    binary, clf = read_scores(args.scores, parts, False)
    v2 = json.loads((args.checkpoint / "run.json").read_text())
    if v2["seed"] != SEED or v2["length"] != inputs.width or v2["train_windows"] != inputs.sizes[0]:
        raise ValueError("Для v5 нужна базовая QA с теми же окнами")
    metadata = dict(order=order, k=K, v2=model_digest(args.checkpoint), inputs=digest(path),
                    presence=binary["model_sha256"], seeds=[SEED, *args.seeds])
    extra = {}
    for seed in args.seeds:
        run, extra[seed] = read_qa(args.folder / f"seed_{seed}", seed, order, inputs.sizes,
                                   inputs.width, inputs_sha256=metadata["inputs"])
        if "encoder_sha256" in run and run["encoder_sha256"] != metadata["v2"]:
            raise ValueError("Голова QA обучалась на другом энкодере v2")
        metadata[f"training_{seed}"] = run.get("training", "full")
        metadata[f"seed_{seed}"] = run["model_sha256"]
    hashes = [metadata["v2"]] + [metadata[f"seed_{s}"] for s in args.seeds]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Одна и та же модель повторяется в ансамбле")
    return parts, inputs, metadata, extra, clf


def run(args):
    parts, inputs, metadata, extra, clf = load_data(args)
    folder = args.output / "models"
    selection = args.output / "selection.json"
    if args.evaluate_only:
        cfg = json.loads(selection.read_text(encoding="utf-8"))
        if cfg["metadata"] != metadata:
            raise ValueError("Модели или набор диалогов отличаются от выбранных на train")
        models = [CatBoostRanker().load_model(str(folder / f"rank_{i}.cbm")) for i in range(FOLDS)]
    report = {}
    for part, rows, windows, logits in load(args, read_only=args.cached_only):
        if rows != parts[("train", "holdout", "val", "test").index(part)]:
            raise ValueError("Порядок диалогов QA и классификатора различается")
        inputs.check(part, windows)
        members = {SEED: logits}
        members.update({s: values[part] for s, values in extra.items()})
        print(part, "seeds", list(members), "windows", len(windows), flush=True)
        data = Candidates.build(rows, windows, members)
        if part == "holdout":
            models, cfg = select(rows, data, clf[part])
            cfg["metadata"] = metadata
            folder.mkdir(parents=True, exist_ok=True)
            for i, model in enumerate(models):
                model.save_model(str(folder / f"rank_{i}.cbm"))
            save_json(selection, cfg)
            print("OOF", {k: round(v["macro_f1"], 6) for k, v in cfg["oof"].items()})
            print("Selected", cfg["selected"], flush=True)
            if args.select_only:
                return cfg
            continue
        predictions, ranked = infer(rows, data, clf[part], cfg, models)
        name = "validation.csv" if part == "val" else "answer.csv"
        if args.reference and align(rows, args.reference / name) != predictions["v4"]:
            raise ValueError("Локальная v4 не совпала с сохранённой v4 + QA")
        for key, answers in predictions.items():
            dest = args.output if key == cfg["selected"] else args.output / key
            path = dest / name
            save_answer(rows, answers, path)
            if align(rows, path) != answers:
                raise ValueError(f"{path} отличается от рассчитанных ответов")
        report["selected"] = cfg["selected"]
        if part == "val":
            report[part] = validate(rows, data, predictions, ranked)
            print("Validation", {k: round(v["macro_f1"], 6)
                                 for k, v in report[part]["quality"].items()}, flush=True)
        else:
            report[part] = {k: dict(rows=len(rows), prices=sum(t != NONE for t in a),
                                    changed_vs_v4=sum(t != r for t, r in zip(a, predictions["v4"],
                                                                             strict=True)))
                            for k, a in predictions.items()}
        save_json(args.output / "metrics.json", report)
    return report


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--scores", type=Path, default=PRESENCE / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "submissions/v5")
    parser.add_argument("--reference", type=Path, help="Сохранённые ответы v4 с учётом QA")
    parser.add_argument("--seeds", type=int, nargs="*", default=[17, 73],
                        help="Дополнительные QA. Для контроля с одной моделью оставьте список пустым")
    parser.add_argument("--cached-only", action="store_true")
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    args = parser.parse_args(argv)
    if SEED in args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("Дополнительные seed должны отличаться от 42 и друг от друга")
    if args.select_only and (args.predict or args.evaluate_only):
        parser.error("--select-only нельзя совмещать с оценкой или предсказанием")
    return args


if __name__ == "__main__":
    run(arguments())
