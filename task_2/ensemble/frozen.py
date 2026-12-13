"""Контроль на CPU. Две независимые головы QA на фиксированных признаках v2."""

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import RobertaModel

from baseline import ROOT
from ensemble.prepare import INPUTS
from ensemble.train import EPOCHS, REVISION, digest, read_inputs
from qa.cache_logits import V2
from qa.engine import batches, span_loss
from qa.spans import Window

LAYER = 20
BATCH = 32
LR = 1e-3
FOLDER = ROOT / "models/qa_v5_frozen"


def positions(w):
    # Для обучения достаточно CLS и токенов покупателя. В остальных выборках
    # храним все позиции, поскольку маска продавца применяется при декодировании.
    if not w.offsets:
        return np.arange(len(w.ids))
    return np.array([0] + [i for i, p in enumerate(w.offsets) if i and p is not None])


@torch.inference_mode()
def extract(windows, checkpoint, folder, identity, batch_size=8):
    target = folder / f"hidden-{LAYER}-{identity}.npy"
    if target.is_file():
        return np.load(target, mmap_mode="r")
    model = RobertaModel.from_pretrained(checkpoint, local_files_only=True,
                                         add_pooling_layer=False, use_safetensors=True).eval()
    if len(model.encoder.layer) < LAYER:
        raise ValueError("Нет нужного слоя в базовой модели")
    model.encoder.layer = model.encoder.layer[:LAYER]
    pos = [positions(w) for w in windows]
    ptr = np.cumsum([0] + list(map(len, pos)))
    pending = target.with_suffix(".partial.npy")
    cursor = target.with_suffix(".cursor")
    start = int(cursor.read_text()) if cursor.exists() and pending.exists() else 0
    shape = (ptr[-1], model.config.hidden_size)
    data = np.lib.format.open_memmap(pending, "r+" if start else "w+", dtype=np.float16, shape=shape)
    if data.shape != shape:
        raise ValueError("Размер кэша не совпал")
    begin = time.monotonic()
    order = sorted(range(len(windows)), key=lambda i: len(windows[i].ids))
    pad = model.config.pad_token_id
    for step in range(start, len(order), batch_size):
        rows = order[step:step + batch_size]
        ids = [windows[i].ids for i in rows]
        width = (len(ids[-1]) + 7) // 8 * 8
        tokens = torch.tensor([a + [pad] * (width-len(a)) for a in ids])
        mask = torch.arange(width)[None, :] < torch.tensor(list(map(len, ids)))[:, None]
        out = model(input_ids=tokens, attention_mask=mask).last_hidden_state
        for i, features in zip(rows, out, strict=True):
            data[ptr[i]:ptr[i+1]] = features[pos[i]].numpy()
        stop = step + len(rows)
        if stop % (batch_size * 100) == 0 or stop == len(order):
            data.flush()
            tmp = cursor.with_suffix(".next")
            tmp.write_text(str(stop))
            tmp.replace(cursor)
            print(f"layer {LAYER} · {stop}/{len(order)} · {time.monotonic()-begin:.1f} s", flush=True)
    del data
    pending.replace(target)
    cursor.unlink(missing_ok=True)
    return np.load(target, mmap_mode="r")


def compact(w):
    """Маска и целевые границы после удаления недоступных позиций."""
    keep = positions(w)
    index = {i: j for j, i in enumerate(keep)}
    return Window(w.row, keep.tolist(), [None] + [True] * (len(keep) - 1), [],
                  tuple((index[a], index[b]) for a, b in w.gold))


def new_head(dim):
    return nn.Sequential(nn.LayerNorm(dim), nn.Dropout(.15), nn.Linear(dim, 64),
                         nn.GELU(), nn.Linear(64, 2))


def train_head(training, output, sizes, order, width, matrix, seed, base, inputs, folder):
    torch.manual_seed(seed)
    data = list(map(compact, training))
    splits = np.cumsum([0] + [len(w.ids) for w in data + output])
    if splits[-1] != len(matrix):
        raise ValueError("Разное число токенов в окнах и кэше")
    dim = matrix.shape[1]
    head = new_head(dim)
    optimizer = torch.optim.AdamW(head.parameters(), lr=LR)
    history = []
    for epoch in range(1, EPOCHS + 1):
        start = time.monotonic()
        total = 0.
        for batch in batches(data, BATCH, epoch, seed=seed):
            x = [torch.tensor(matrix[splits[w.row]:splits[w.row+1]], dtype=torch.float)
                 for w in batch]
            logits = head(nn.utils.rnn.pad_sequence(x, batch_first=True))
            loss = span_loss(logits[:, :, 0], logits[:, :, 1], batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.item() * len(batch)
        history.append(dict(epoch=epoch, loss=total/len(data),
                            seconds=round(time.monotonic()-start, 1)))
        print("frozen", seed, history[-1], flush=True)

    dest = folder / f"seed_{seed}"
    weights = dest / "model/model.safetensors"
    weights.parent.mkdir(exist_ok=True, parents=True)
    save_file(head.state_dict(), weights)
    record = dict(seed=seed, sizes=sizes, order=order, revision=REVISION, epochs=EPOCHS,
                  training="frozen_v2_head", layer=LAYER, encoder_sha256=base,
                  model_sha256=digest(weights), history=history, lr=LR, batch=BATCH,
                  trainable=sum(p.numel() for p in head.parameters()), inputs_sha256=inputs)
    (dest / "run.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    replica = new_head(dim)
    replica.load_state_dict(load_file(weights))
    scores = predict_head(replica, matrix, splits[len(training):], width)
    np.savez_compressed(dest / "logits.npz", logits=scores, seed=seed, order=order,
                        model_sha256=record["model_sha256"])


@torch.inference_mode()
def predict_head(head, matrix, ptr, width):
    head.eval()
    result = np.zeros((len(ptr)-1, 2, width), dtype=np.float32)
    for start in range(0, len(result), BATCH):
        end = min(start + BATCH, len(result))
        x = torch.tensor(matrix[ptr[start]:ptr[end]], dtype=torch.float)
        batch = head(x).numpy()
        for i in range(start, end):
            left, right = ptr[i:i+2] - ptr[start]
            result[i, :, :right-left] = batch[left:right].T
    if not np.isfinite(result).all():
        raise ValueError("Неконечные логиты QA")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--output", type=Path, default=FOLDER)
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(exist_ok=True, parents=True)
    training, output, sizes, order, width = read_inputs(args.inputs)
    base = digest(args.checkpoint / "model.safetensors")
    inputs = digest(args.inputs)
    local = args.output / INPUTS.name
    if not local.exists():
        shutil.copyfile(args.inputs, local)
    if digest(local) != inputs:
        raise ValueError("Данные отличаются от сохранённых в каталоге эксперимента")
    matrix = extract(training + output, args.checkpoint, args.output, base + inputs)
    print("Frozen features", matrix.shape, flush=True)
    if not args.extract_only:
        for seed in (17, 73):
            train_head(training, output, sizes, order, width, matrix, seed, base, inputs, args.output)


if __name__ == "__main__":
    main()
