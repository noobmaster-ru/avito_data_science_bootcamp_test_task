"""Полное дообучение классификатора. Автономный модуль для Colab и локального GPU."""

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from sklearn.metrics import average_precision_score
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.checkpoint import checkpoint
from transformers import (RobertaForSequenceClassification, get_linear_schedule_with_warmup,
                          set_seed)

MODEL = "ai-forever/ruRoberta-large"
REVISION = "5192d064ca6ac67c14c40e017ce41612e010f05f"
SHA256 = "291a66f96b85b5bde71c438b32833ec54884bf1d87b216950bbec30b9dcf407d"
SEED = 42


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def base_model():
    for name in ("config.json", "pytorch_model.bin"):
        path = Path(hf_hub_download(MODEL, name, revision=REVISION))
    if digest(path) != SHA256:
        raise ValueError("Контрольная сумма исходных весов не совпала")
    return path.parent


def read_inputs(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    n, h, v, t = data["sizes"]
    chats = data["chats"]
    lengths = data["lengths"]
    if (min(n, h, v, t) <= 0 or data["labels"].shape != (n + h,)
            or data["vertical"].shape != (h,) or not np.isin(data["labels"], [0, 1]).all()
            or np.any(chats[1:] < chats[:-1]) or chats.min() < 0 or chats.max() >= n + h + v + t
            or len(chats) != len(lengths) or len(chats) != len(data["ids"])
            or lengths.min() < 1 or lengths.max() > data["ids"].shape[1]):
        raise ValueError("Некорректный пакет данных")
    counts = np.bincount(chats, minlength=n + h + v + t)
    if np.any((counts[:n + h] == 0) & (data["labels"] > 0)):
        raise ValueError("У положительного примера нет реплик покупателя")
    data["ptr"] = np.r_[0, counts.cumsum()]
    return data


def groups(data, batch, epoch):
    """Все окна одного диалога входят в одну группу даже при превышении лимита."""
    ptr = data["ptr"]
    lengths = data["lengths"]
    rows = [i for i in range(data["sizes"][0]) if ptr[i + 1] > ptr[i]]
    rng = random.Random(SEED + epoch)
    rng.shuffle(rows)
    rows.sort(key=lambda i: (ptr[i + 1] - ptr[i], lengths[ptr[i]]))
    result, current, size = [], [], 0
    for i in rows:
        number = ptr[i + 1] - ptr[i]
        if current and size + number > batch:
            result.append(current)
            current, size = [], 0
        current.append(i)
        size += number
    if current:
        result.append(current)
    rng.shuffle(result)
    return result


def forward(model, data, indices, device, dtype, batch):
    width = math.ceil(data["lengths"][indices].max() / 8) * 8
    tokens = torch.as_tensor(data["ids"][indices, :width], device=device, dtype=torch.long)
    lengths = torch.as_tensor(data["lengths"][indices], device=device)
    mask = torch.arange(tokens.shape[1], device=device)[None, :] < lengths[:, None]

    def run(ids, attention):
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            return model(input_ids=ids, attention_mask=attention).logits[:, 0].float()

    if len(indices) <= batch:
        return run(tokens, mask)
    # Особо длинный диалог. Сохраняем градиент победившего окна без обрезки чата.
    return torch.cat([checkpoint(run, x, m, use_reentrant=False)
                      for x, m in zip(tokens.split(batch), mask.split(batch), strict=True)])


def pool(logits, owners, size):
    return logits.new_full((size,), -torch.inf).scatter_reduce(0, owners, logits, "amax")


def dialogue_loss(model, data, rows, device, dtype, batch):
    ptr = data["ptr"]
    indices = [w for i in rows for w in range(ptr[i], ptr[i + 1])]
    scores = forward(model, data, indices, device, dtype, batch)
    if len(indices) > len(rows):
        counts = ptr[np.asarray(rows) + 1] - ptr[rows]
        owners = torch.as_tensor(np.repeat(np.arange(len(rows)), counts), device=device)
        scores = pool(scores, owners, len(rows))
    labels = torch.as_tensor(data["labels"][rows], dtype=torch.float32, device=device)
    return binary_cross_entropy_with_logits(scores, labels, reduction="sum")


@torch.inference_mode()
def predict(model, data, first, last, device, dtype, batch):
    model.eval()
    a, b = data["ptr"][[first, last]]
    order = np.argsort(data["lengths"][a:b], kind="stable") + a
    scores = np.full(last - first, -np.inf, dtype=np.float32)
    for start in range(0, len(order), batch):
        indices = order[start:start + batch]
        values = forward(model, data, indices, device, dtype, batch).cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError("Неконечный логит классификатора")
        np.maximum.at(scores, data["chats"][indices] - first, values)
    # Диалоги без доступных реплик классифицируются как NONE без запуска модели.
    scores[np.isneginf(scores)] = -100.
    return scores


def macro_ap(data, logits):
    n, h = data["sizes"][:2]
    labels = data["labels"][n:n + h]
    scores = []
    for v in range(4):
        mask = data["vertical"] == v
        scores.append(average_precision_score(labels[mask], logits[mask]))
    return float(np.mean(scores))


def fit(model, data, folder, device, dtype, args):
    n, h, _, _ = map(int, data["sizes"])
    model.requires_grad_(True)
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01,
                                  fused=device.type == "cuda")
    schedule = [groups(data, args.batch, e) for e in range(1, args.epochs + 1)]
    steps = sum(math.ceil(len(g) / args.accumulate) for g in schedule)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(.06 * steps), steps)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    run = dict(model=MODEL, revision=REVISION, seed=SEED, torch=str(torch.__version__),
               transformers=transformers.__version__, trainable=parameters, precision=str(dtype),
               gpu=torch.cuda.get_device_name() if device.type == "cuda" else None,
               sizes=data["sizes"].tolist(), batch=args.batch, accumulate=args.accumulate,
               lr=args.lr, history=[], order=str(data["order"]), inputs_sha256=digest(args.inputs),
               train_chats=sum(map(len, schedule[0])), train_windows=int(data["ptr"][n]))
    print(f"Trainable: {parameters:,} · chats={run['train_chats']} · windows={run['train_windows']}")
    best = -1.
    for epoch, batches in enumerate(schedule, 1):
        model.train()
        begin = time.monotonic()
        total = torch.zeros((), device=device)
        for k, rows in enumerate(batches):
            if k % args.accumulate == 0:
                samples = sum(map(len, batches[k:k + args.accumulate]))
                optimizer.zero_grad(set_to_none=True)
            loss = dialogue_loss(model, data, rows, device, dtype, args.batch)
            total += loss.detach()
            scaler.scale(loss / samples).backward()
            if (k + 1) % args.accumulate == 0 or k + 1 == len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    scheduler.step()
            if (k + 1) % 250 == 0:
                print(f"epoch {epoch} · {k+1}/{len(batches)} · {time.monotonic()-begin:.0f} s",
                      flush=True)
        loss = total.item() / run["train_chats"]
        if not math.isfinite(loss):
            raise FloatingPointError("Неконечная ошибка обучения")
        held = predict(model, data, n, n + h, device, dtype, args.batch)
        ap = macro_ap(data, held)
        seconds = round(time.monotonic() - begin, 1)
        run["history"].append(dict(epoch=epoch, loss=loss, holdout_macro_ap=ap, seconds=seconds))
        print(f"epoch={epoch} loss={loss:.5f} holdout_macro_AP={ap:.6f} seconds={seconds}", flush=True)
        if ap > best:
            best = ap
            model.save_pretrained(folder / "model", safe_serialization=True)
            run.update(best_epoch=epoch, model_sha256=digest(folder / "model/model.safetensors"))
        (folder / "run.json").write_text(json.dumps(run, indent=2, allow_nan=False) + "\n")
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=Path("avito_v4_inputs.npz"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--predict-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch, args.accumulate, args.lr) <= 0:
        parser.error("Параметры обучения должны быть положительными")
    data = read_inputs(args.inputs)
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = None
    if device.type == "cuda":
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        dtype = torch.bfloat16 if native else torch.float16
    print(f"device={device} precision={dtype}", flush=True)
    folder = args.output
    folder.mkdir(exist_ok=True, parents=True)
    if not args.predict_only:
        model = RobertaForSequenceClassification.from_pretrained(
            base_model(), local_files_only=True, use_safetensors=False, num_labels=1,
            problem_type="multi_label_classification",
        ).to(device)
        fit(model, data, folder, device, dtype, args)
        del model
    run = json.loads((folder / "run.json").read_text())
    if (str(data["order"]) != run["order"]
            or digest(folder / "model/model.safetensors") != run["model_sha256"]):
        raise ValueError("Данные или веса не совпадают с запуском")
    model = RobertaForSequenceClassification.from_pretrained(
        folder / "model", local_files_only=True, use_safetensors=True,
    ).to(device)
    n = int(data["sizes"][0])
    scores = predict(model, data, n, int(data["sizes"].sum()), device, dtype, args.batch)
    np.savez_compressed(folder / "scores.npz", scores=scores, order=run["order"],
                        model_sha256=run["model_sha256"])
    print(f"V4 READY · epoch={run['best_epoch']} · scores={len(scores)}", flush=True)


if __name__ == "__main__":
    main()
