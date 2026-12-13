"""Локальный контроль. Векторы фиксированной ruRoBERTa для отдельной головы классификации."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaModel

from presence.prepare import FOLDER, INPUTS
from presence.train import digest, read_inputs
from qa.cache_logits import V2

LAYERS = (16, 20, 24)


@torch.inference_mode()
def extract(model, data, indices):
    """По одному вектору CLS из трёх слоёв на каждое окно."""
    lengths = torch.from_numpy(data["lengths"][indices])
    width = (int(lengths.max()) + 7) // 8 * 8
    tokens = torch.from_numpy(data["ids"][indices, :width]).long()
    mask = torch.arange(width)[None, :] < lengths[:, None]
    states = model(input_ids=tokens, attention_mask=mask, output_hidden_states=True).hidden_states
    features = torch.cat([states[i][:, 0] for i in LAYERS], dim=1)
    if not torch.isfinite(features).all():
        raise FloatingPointError("Неконечные значения CLS")
    return features.numpy().astype(np.float16)


def cache(args):
    torch.set_num_threads(args.threads)
    data = read_inputs(args.inputs)
    model = RobertaModel.from_pretrained(args.checkpoint, add_pooling_layer=False,
                                         local_files_only=True, use_safetensors=True).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    identity = digest(args.checkpoint / "model.safetensors") + digest(args.inputs)
    starts = np.cumsum(data["sizes"])
    for part, left, right in zip(("holdout", "val", "test"), starts[:-1], starts[1:], strict=True):
        target = args.output / f"{part}.npz"
        if target.exists():
            with np.load(target, allow_pickle=False) as z:
                if str(z["identity"]) == identity:
                    print(part, "ready")
                    continue
        a, b = data["ptr"][[left, right]]
        order = np.argsort(data["lengths"][a:b], kind="stable") + a
        features = np.empty((b - a, len(LAYERS) * model.config.hidden_size), dtype=np.float16)
        begin = time.monotonic()
        for start in range(0, len(order), args.batch):
            indices = order[start:start + args.batch]
            features[indices - a] = extract(model, data, indices)
            if start % (args.batch * 50) == 0:
                print(f"{part}: {start}/{len(order)} · {time.monotonic() - begin:.1f} s", flush=True)
        tmp = target.with_suffix(".partial.npz")
        np.savez(tmp, features=features, identity=identity, order=data["order"],
                 chats=data["chats"][a:b] - left)
        tmp.replace(target)
        print(part, "ready", features.shape, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("--checkpoint", type=Path, default=V2)
    parser.add_argument("--output", type=Path, default=FOLDER / "cls")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    cache(parser.parse_args())
