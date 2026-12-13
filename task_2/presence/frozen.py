"""Контроль на CPU. Обучаем отдельную линейную голову поверх CLS замороженной v2."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from presence.prepare import FOLDER, INPUTS, partitions, row_digest
from presence.train import digest, macro_ap, pool, read_inputs
from qa.cache_logits import V2
from qa.run import save_json
from splits import folds

# После стандартизации признаков регуляризация задаётся как 1 / C.
STRENGTHS = (.001, .01, .1)


def fit(features, chats, labels, indices, c):
    """Минимизируем BCE от максимума логитов. Нормализацию считаем только на train фолда."""
    keep = np.isin(chats, indices)
    unique, owners = np.unique(chats[keep], return_inverse=True)
    y = torch.from_numpy(labels[unique]).float()
    owners = torch.from_numpy(owners).long()
    x = torch.from_numpy(features[keep]).float()
    scale, mean = torch.std_mean(x, dim=0, correction=0)
    scale = scale.clamp(min=1e-4)
    x = (x - mean) / scale
    w = torch.zeros(x.size(1), requires_grad=True)
    b = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=60, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        score = pool(x.mv(w) + b, owners, len(y))
        loss = binary_cross_entropy_with_logits(score, y, reduction="sum") + w.square().sum() / (2 * c)
        loss.backward()
        return loss

    optimizer.step(closure)
    weight = w.detach() / scale
    bias = b.detach() - mean @ weight
    return weight.numpy(), float(bias)


def predict(features, chats, count, heads):
    """Сначала агрегируем окна по чату, потом усредняем оценки пяти голов."""
    logits = features.astype(np.float32) @ np.stack([w for w, _ in heads]).T
    logits += np.array([b for _, b in heads], dtype=np.float32)
    result = np.full((count, len(heads)), -np.inf, dtype=np.float32)
    np.maximum.at(result, chats, logits)
    result[np.isneginf(result)] = -100.
    return result.mean(axis=1)


def fit_heads(rows, data, features, chats):
    n, h = data["sizes"][:2]
    labels = data["labels"][n:n + h]
    scores = {}
    best = None
    for c in STRENGTHS:
        held = np.full(h, np.nan, dtype=np.float32)
        heads = []
        for fit_ids, val_ids in folds(rows):
            head = fit(features, chats, labels, fit_ids, c)
            heads.append(head)
            held[val_ids] = predict(features, chats, h, [head])[val_ids]
        if not np.isfinite(held).all():
            raise ValueError("Пропущенные или неконечные оценки при кросс-валидации")
        ap = macro_ap(data, held)
        scores[str(c)] = ap
        print(f"C={c} · OOF macro AP={ap:.6f}", flush=True)
        if best is None or ap > best[0]:
            best = ap, c, held, heads
    return best[1:], scores


def features_for(folder, name, identity):
    with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
        if str(archive["identity"]) != identity:
            raise ValueError("Входной файл или веса QA изменились")
        return archive["features"], archive["chats"]


def run(args):
    torch.set_num_threads(2)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    data = read_inputs(args.inputs)
    parts = partitions(args.data)
    if row_digest(parts) != str(data["order"]):
        raise ValueError("Нарушен порядок данных")
    identity = digest(args.checkpoint / "model.safetensors") + digest(args.inputs)
    path = folder / "heads.npz"
    if not args.predict_only:
        x, chats = features_for(args.cache, "holdout", identity)
        (c, held, heads), scores = fit_heads(parts[1], data, x, chats)
        np.savez(path, weights=np.stack([w for w, _ in heads]), bias=[b for _, b in heads],
                 scores=held, identity=identity)
        run = dict(model="ruRoBERTa-large frozen CLS", order=str(data["order"]),
                   sizes=data["sizes"].tolist(), inputs_sha256=digest(args.inputs),
                   model_sha256=digest(path), oof_macro_ap=scores, selected_c=c)
        save_json(folder / "run.json", run)
    if args.select_only:
        return
    with np.load(path, allow_pickle=False) as archive:
        if str(archive["identity"]) != identity:
            raise ValueError("Сохранённые головы обучены на другом наборе")
        heads = list(zip(archive["weights"], archive["bias"], strict=True))
        output = [archive["scores"]]
    for part, rows in zip(("val", "test"), parts[2:], strict=True):
        x, chats = features_for(args.cache, part, identity)
        output.append(predict(x, chats, len(rows), heads))
    np.savez_compressed(folder / "scores.npz", scores=np.concatenate(output),
                        order=data["order"], model_sha256=digest(path))


if __name__ == "__main__":
    from baseline import ROOT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--cache", type=Path, default=FOLDER / "cls")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--output", type=Path, default=FOLDER / "frozen")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--select-only", action="store_true")
    mode.add_argument("--predict-only", action="store_true")
    run(parser.parse_args())
