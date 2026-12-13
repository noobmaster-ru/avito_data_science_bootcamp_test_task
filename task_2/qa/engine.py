"""Полное дообучение RoBERTa, выбор фрагмента и калибровка на уровне диалога."""

import math
import random
from statistics import mean

import numpy as np
import torch
from torch.nn.functional import log_softmax

from baseline import NONE, VERTICALS, exact_f1
from qa.spans import decode
from splits import SEED


def batches(windows, batch_size, epoch=None, *, seed=SEED):
    order = list(windows)
    rng = random.Random(seed + (epoch or 0))
    if epoch is not None:
        rng.shuffle(order)
    order.sort(key=lambda w: len(w.ids))
    chunks = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if epoch is not None:
        rng.shuffle(chunks)
    return chunks


def forward(model, batch, device, precision):
    width = math.ceil(max(len(w.ids) for w in batch) / 8) * 8
    pad = model.config.pad_token_id
    ids, mask = [], []
    for w in batch:
        tail = width - len(w.ids)
        ids.append(w.ids + [pad] * tail)
        mask.append([1] * len(w.ids) + [0] * tail)
    with torch.autocast(device.type, dtype=precision, enabled=precision is not None):
        out = model(input_ids=torch.tensor(ids, device=device),
                    attention_mask=torch.tensor(mask, device=device))
    return out.start_logits.float(), out.end_logits.float()


def span_loss(start, end, batch):
    """Суммируем вероятности корректных пар. Два вхождения не образуют третье."""
    allowed = []
    labels = []
    for b, w in enumerate(batch):
        allowed.append([True] + [p is not None for p in w.offsets[1:]]
                       + [False] * (start.shape[1] - len(w.ids)))
        labels.extend((b, i, j) for i, j in w.gold)
    blocked = ~torch.tensor(allowed, device=start.device)
    left = log_softmax(start.masked_fill(blocked, -torch.inf), dim=-1)
    right = log_softmax(end.masked_fill(blocked, -torch.inf), dim=-1)
    row, i, j = torch.tensor(labels, device=start.device).T
    log_probs = left[row, i] + right[row, j]
    if len(labels) == len(batch):
        return -log_probs.mean() / 2
    pieces = log_probs.split([len(w.gold) for w in batch])
    return -torch.stack([p.logsumexp(0) for p in pieces]).mean() / 2


def train_epoch(model, windows, epoch, batch_size, accumulation, optimizer, scheduler,
                scaler, device, precision, *, seed=SEED):
    model.train()
    chunks = batches(windows, batch_size, epoch, seed=seed)
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device=device)
    for k, batch in enumerate(chunks):
        start, end = forward(model, batch, device, precision)
        loss = span_loss(start, end, batch)
        total += loss.detach() * len(batch)
        if k % accumulation == 0:
            samples = sum(map(len, chunks[k:k + accumulation]))
        scaler.scale(loss * (len(batch) / samples)).backward()
        if (k + 1) % accumulation == 0 or k + 1 == len(chunks):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if scaler.get_scale() >= scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if (k + 1) % 250 == 0:
            print(f"epoch {epoch} · {k+1}/{len(chunks)} batches", flush=True)
    avg = total.item() / len(windows)
    if not math.isfinite(avg):
        raise FloatingPointError("Неконечное значение функции потерь")
    return avg


@torch.inference_mode()
def predict(model, windows, n_rows, batch_size, device, precision):
    model.eval()
    best = [(-math.inf, NONE)] * n_rows
    for batch in batches(windows, batch_size):
        start, end = forward(model, batch, device, precision)
        start, end = start.cpu().numpy(), end.cpu().numpy()
        if not (np.isfinite(start).all() and np.isfinite(end).all()):
            raise FloatingPointError("Неконечные логиты при оценке")
        for w, left, right in zip(batch, start, end, strict=True):
            pair = decode(w, left, right)
            if pair[0] > best[w.row][0]:
                best[w.row] = pair
    return best


def calibrate(rows, best):
    cutoffs = {}
    for v in VERTICALS:
        items = [(r["target"], s, a) for r, (s, a) in zip(rows, best, strict=True)
                 if r["vertical"] == v]

        def quality(t):
            pairs = [(g, a if s >= t else NONE) for g, s, a in items]
            return exact_f1(pairs), -abs(t)

        cutoffs[v] = max((i / 2 for i in range(-24, 25)), key=quality)
    return cutoffs


def decide(rows, best, cutoffs):
    return [text if score >= cutoffs[row["vertical"]] else NONE
            for row, (score, text) in zip(rows, best, strict=True)]


def metrics(rows, predictions):
    result = {}
    for v in VERTICALS:
        pairs = [(r["target"], a) for r, a in zip(rows, predictions, strict=True)
                 if r["vertical"] == v]
        result[v] = {
            "rows": len(pairs),
            "exact": sum(g == a != NONE for g, a in pairs),
            "extra": sum(g == NONE != a for g, a in pairs),
            "missed": sum(g != NONE == a for g, a in pairs),
            "wrong": sum(g != a and NONE not in (g, a) for g, a in pairs),
            "f1": exact_f1(pairs),
        }
    result["macro_f1"] = mean(result[v]["f1"] for v in VERTICALS)
    return result
