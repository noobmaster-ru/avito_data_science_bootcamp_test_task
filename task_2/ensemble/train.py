"""Дообучить ещё одну ruRoBERTa QA с фиксированной длительностью обучения v2."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import (RobertaForQuestionAnswering, get_linear_schedule_with_warmup,
                          set_seed)

from presence.train import MODEL, REVISION, base_model, digest
from qa.engine import batches, forward, train_epoch
from qa.spans import Window

EPOCHS = 3
LR = 1e-5
ACCUMULATE = 4
BATCH = 8


def read_inputs(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    sizes = data["sizes"]
    n, h, v, t = map(int, sizes)
    ids, lengths, buyer = data["ids"], data["lengths"], data["buyer"]
    if (min(n, h, v, t) <= 0 or len(ids) != sizes.sum() or len(ids) != len(lengths)
            or buyer.shape != (n, ids.shape[1]) or buyer.dtype != bool
            or lengths.min() < 1 or lengths.max() > ids.shape[1]):
        raise ValueError("Нарушена структура окон")
    pairs = [[] for _ in range(n)]
    for i, a, b in data["gold"].tolist():
        if not (0 <= i < n and 0 <= a <= b < lengths[i] and
                ((a == b == 0) or (a > 0 and buyer[i, a] and buyer[i, b]))):
            raise ValueError("Некорректная разметка границ")
        pairs[i].append((a, b))
    if not all(pairs):
        raise ValueError("Пропущена разметка окна")
    # Для функции потерь важна только допустимость позиции. Декодируем локально.
    windows = []
    for i, length in enumerate(lengths):
        offsets = [True if ok else None for ok in buyer[i, :length]] if i < n else []
        windows.append(Window(i, ids[i, :length].tolist(), offsets, [],
                              tuple(pairs[i]) if i < n else ()))
    return windows[:n], windows[n:], sizes.tolist(), str(data["order"]), ids.shape[1]


def fit(model, training, seed, device, precision, epochs=EPOCHS):
    model.requires_grad_(True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01,
                                  fused=device.type == "cuda")
    steps = epochs * math.ceil(len(training) / (BATCH * ACCUMULATE))
    scheduler = get_linear_schedule_with_warmup(optimizer, round(.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=precision == torch.float16)
    history = []
    for epoch in range(1, epochs + 1):
        begin = time.monotonic()
        loss = train_epoch(model, training, epoch, BATCH, ACCUMULATE, optimizer, scheduler,
                           scaler, device, precision, seed=seed)
        seconds = round(time.monotonic() - begin, 1)
        history.append(dict(epoch=epoch, loss=loss, seconds=seconds))
        print(f"seed={seed} epoch={epoch} loss={loss:.5f} seconds={seconds}", flush=True)
    return history


@torch.inference_mode()
def predict(model, windows, width, device, precision):
    model.eval()
    positions = {id(w): i for i, w in enumerate(windows)}
    result = np.zeros((len(windows), 2, width), dtype=np.float32)
    for batch in batches(windows, BATCH):
        start, end = forward(model, batch, device, precision)
        scores = torch.stack([start, end], dim=1).cpu().numpy()
        for w, pair in zip(batch, scores, strict=True):
            result[positions[id(w)], :, :len(w.ids)] = pair[:, :len(w.ids)]
    if not np.isfinite(result).all():
        raise FloatingPointError("Неконечные логиты QA")
    return result


def run(inputs, folder, seed, predict_only=False):
    training, windows, sizes, order, width = read_inputs(inputs)
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    precision = None
    if device.type == "cuda":
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        precision = torch.bfloat16 if native else torch.float16
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"seed={seed} device={device} precision={precision} windows={sizes}", flush=True)
    folder.mkdir(exist_ok=True, parents=True)
    metadata = folder / "run.json"
    weights = folder / "model/model.safetensors"
    if not predict_only:
        model = RobertaForQuestionAnswering.from_pretrained(
            base_model(), local_files_only=True, use_safetensors=False).to(device)
        history = fit(model, training, seed, device, precision)
        model.save_pretrained(folder / "model", safe_serialization=True)
        record = dict(model=MODEL, revision=REVISION, seed=seed, sizes=sizes, order=order,
                      inputs_sha256=digest(inputs), model_sha256=digest(weights),
                      trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                      gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
                      torch=str(torch.__version__), transformers=transformers.__version__,
                      precision=str(precision), lr=LR, epochs=EPOCHS, history=history,
                      batch=BATCH, accumulate=ACCUMULATE)
        metadata.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        del model
    record = json.loads(metadata.read_text())
    if (record["order"] != order or record["sizes"] != sizes or record["seed"] != seed
            or record["model_sha256"] != digest(weights)):
        raise ValueError("Порядок окон, seed или веса отличаются от запуска")
    model = RobertaForQuestionAnswering.from_pretrained(folder / "model", local_files_only=True,
                                                        use_safetensors=True).to(device)
    logits = predict(model, windows, width, device, precision)
    np.savez_compressed(folder / "logits.npz", logits=logits, seed=seed, order=order,
                        model_sha256=record["model_sha256"])
    print(f"V5 READY seed={seed} windows={len(windows)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("models/qa_v5/avito_v5_inputs.npz"))
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("models/qa_v5"))
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    run(args.inputs, args.output / f"seed_{args.seed}", args.seed, args.predict_only)
