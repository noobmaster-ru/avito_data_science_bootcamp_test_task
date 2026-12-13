"""Подготовить приватный пакет для Colab. По токенам можно восстановить переписку."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from transformers import RobertaTokenizerFast

from baseline import NONE, ROOT, VERTICALS, read_rows
from qa.cache_logits import V2
from qa.spans import DialogEncoder
from splits import clean_train, folds

FOLDER = ROOT / "models/presence_v4"
INPUTS = FOLDER / "avito_v4_inputs.npz"


def partitions(data):
    val = list(read_rows(data / "val.csv"))
    train = clean_train(read_rows(data / "train.csv"), val)
    fit, hold = next(folds(train))
    return ([train[i] for i in fit], [train[i] for i in hold],
            val, list(read_rows(data / "test.csv")))


def row_digest(parts):
    """Проверка порядка при слиянии. Внешние метки не входят в хеш."""
    h = hashlib.sha256()
    for part in parts:
        h.update(len(part).to_bytes(8, "little"))
        for r in part:
            for field in ("chat_id", "vertical", "payload"):
                h.update(r[field].encode("utf-8") + b"\0")
    return h.hexdigest()


def encode(parts, encoder):
    fit, hold, val, test = parts
    labels = [r["target"] != NONE for r in fit + hold]
    vert = [VERTICALS.index(r["vertical"]) for r in hold]
    ids, lengths, chats = [], [], []
    for i, row in enumerate(fit + hold + val + test):
        for w in encoder.windows(row, i):
            ids.append(w.ids + [encoder.tokenizer.pad_token_id] * (encoder.max_length - len(w.ids)))
            lengths.append(len(w.ids))
            chats.append(i)
    return dict(ids=np.asarray(ids, dtype=np.int32), lengths=np.asarray(lengths, dtype=np.int32),
                chats=np.asarray(chats, dtype=np.int32), sizes=np.array(list(map(len, parts))),
                labels=np.asarray(labels, dtype=np.uint8), vertical=np.asarray(vert, dtype=np.uint8),
                order=row_digest(parts))


def prepare(data, checkpoint, output):
    tokenizer = RobertaTokenizerFast.from_pretrained(checkpoint, trim_offsets=False,
                                                    local_files_only=True)
    arrays = encode(partitions(data), DialogEncoder(tokenizer, 256))
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **arrays)
    print("fit, holdout, val, test:", arrays["sizes"], "windows:", len(arrays["chats"]))
    print(output, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--output", type=Path, default=INPUTS)
    args = parser.parse_args()
    prepare(args.data, args.checkpoint, args.output)
