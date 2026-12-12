"""Логиты замороженной v2. В кэше нет текстов, идентификаторов и целевых ответов."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaForQuestionAnswering, RobertaTokenizerFast

from baseline import ROOT, read_rows
from qa.engine import batches, forward
from qa.spans import DialogEncoder
from splits import SEED, clean_train, folds

V2 = ROOT / "models/qa_v2"
CACHE = ROOT / "models/qa_v3/cache"


def partitions(data, run, predict, *, skip_holdout=False):
    """Тот же holdout, на котором v2 выбирала эпоху, без строк обучения энкодера."""
    val = list(read_rows(data / "val.csv"))
    if not skip_holdout:
        train = clean_train(read_rows(data / "train.csv"), val)
        fit, hold = next(folds(train))
        if (run["seed"], run["train_rows"], run["holdout_rows"]) != (SEED, len(fit), len(hold)):
            raise ValueError("Разбиение train не совпадает с параметрами v2")
        yield "holdout", [train[i] for i in hold]
    yield "val", val
    if predict:
        yield "test", list(read_rows(data / "test.csv"))


def model_digest(checkpoint):
    with (checkpoint / "model.safetensors").open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cache_key(model_hash, windows, device, batch):
    h = hashlib.sha256(f"{model_hash}/{device}/{batch}/fp32".encode())
    for w in windows:
        h.update(np.asarray([w.row, len(w.ids), *w.ids], dtype="<i4").tobytes())
    return h.hexdigest()


@torch.inference_mode()
def infer(model, windows, device, batch, length, part):
    logits = np.zeros((len(windows), 2, length), dtype=np.float32)
    positions = {id(w): i for i, w in enumerate(windows)}
    start = time.monotonic()
    groups = batches(windows, batch)
    for step, group in enumerate(groups, 1):
        left, right = forward(model, group, device, None)
        out = torch.stack((left, right), dim=1).cpu().numpy()
        if not np.isfinite(out).all():
            raise ValueError("Неконечные логиты")
        for w, pair in zip(group, out, strict=True):
            logits[positions[id(w)], :, :len(w.ids)] = pair[:, :len(w.ids)]
        if step % 40 == 0 or step == len(groups):
            print(f"{part} · {step}/{len(groups)} batches · {time.monotonic()-start:.1f} s",
                  flush=True)
    return logits


def cached_splits(data, checkpoint, folder, predict, batch, device, *, read_only=False,
                  skip_holdout=False):
    run = json.loads((checkpoint / "run.json").read_text(encoding="utf-8"))
    digest = model_digest(checkpoint)
    tokenizer = RobertaTokenizerFast.from_pretrained(checkpoint, trim_offsets=False,
                                                    local_files_only=True)
    encoder = DialogEncoder(tokenizer, run["length"])
    model = None
    for part, rows in partitions(data, run, predict, skip_holdout=skip_holdout):
        windows, _ = encoder.prepare(rows)
        key = cache_key(digest, windows, device, batch)
        path = folder / f"{part}-{key}.npy"
        if not path.exists():
            if read_only:
                raise FileNotFoundError(f"Нет логитов {part}, запустите python -m qa.cache_logits")
            folder.mkdir(parents=True, exist_ok=True)
            if model is None:
                model = RobertaForQuestionAnswering.from_pretrained(
                    checkpoint, local_files_only=True, use_safetensors=True,
                ).to(device).eval()
            print(f"{part} · {len(rows)} chats · {len(windows)} windows · {device}", flush=True)
            logits = infer(model, windows, device, batch, run["length"], part)
            tmp = path.with_suffix(".partial.npy")
            np.save(tmp, logits, allow_pickle=False)
            tmp.replace(path)
        logits = np.load(path, mmap_mode="r", allow_pickle=False)
        if logits.shape != (len(windows), 2, run["length"]):
            raise ValueError(f"Неверная форма кэша {part}")
        yield part, rows, windows, logits


def add_options(parser):
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], default="cpu")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--predict", action="store_true")


def load(args, *, read_only=False):
    if args.batch < 1:
        raise ValueError("Размер батча должен быть положительным")
    if args.device == "cpu":
        torch.set_num_threads(4)
    return cached_splits(args.data, args.checkpoint, args.cache, args.predict,
                         args.batch, torch.device(args.device), read_only=read_only,
                         skip_holdout=getattr(args, "evaluate_only", False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    for split, rows, windows, logits in load(parser.parse_args()):
        print(f"{split} ready · {len(rows)} chats · {logits.shape}", flush=True)
