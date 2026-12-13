"""Приватный набор окон для двух новых QA. Токены обратимы, хранить вне Git."""

import argparse
from pathlib import Path

import numpy as np
from transformers import RobertaTokenizerFast

from baseline import ROOT
from presence.prepare import partitions, row_digest
from qa.cache_logits import V2
from qa.spans import DialogEncoder

FOLDER = ROOT / "models/qa_v5"
INPUTS = FOLDER / "avito_v5_inputs.npz"


def encode(parts, encoder):
    ids, lengths, sizes, gold, buyer = [], [], [], [], []
    for split, rows in enumerate(parts):
        windows, _ = encoder.prepare(rows, supervised=split == 0)
        sizes.append(len(windows))
        for i, w in enumerate(windows):
            ids.append(w.ids + [encoder.tokenizer.pad_token_id] * (encoder.max_length - len(w.ids)))
            lengths.append(len(w.ids))
            if split == 0:
                mask = [p is not None for p in w.offsets]
                buyer.append(mask + [False] * (encoder.max_length - len(mask)))
                gold.extend((i, a, b) for a, b in w.gold)
    return dict(ids=np.asarray(ids, dtype=np.int32), lengths=np.asarray(lengths, dtype=np.int32),
                sizes=np.asarray(sizes), buyer=np.asarray(buyer, dtype=bool),
                gold=np.asarray(gold, dtype=np.int32), order=row_digest(parts))


def prepare(data, checkpoint, output):
    tokenizer = RobertaTokenizerFast.from_pretrained(checkpoint, trim_offsets=False,
                                                    local_files_only=True)
    arrays = encode(partitions(data), DialogEncoder(tokenizer, 256))
    output.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(output, **arrays)
    print("Окна fit, holdout, val, test", arrays["sizes"], "пар границ", len(arrays["gold"]))
    print(output.name, output.stat().st_size, "bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--output", type=Path, default=INPUTS)
    args = parser.parse_args()
    prepare(args.data, args.checkpoint, args.output)
