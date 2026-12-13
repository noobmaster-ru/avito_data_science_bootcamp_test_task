"""Проверка логитов и привязка всех экстракторов к одним и тем же окнам."""

import json
from pathlib import Path

import numpy as np

from ensemble.train import EPOCHS, REVISION, digest


def read_qa(folder, seed, order, sizes, width, verify_weights=True, *, inputs_sha256=None):
    run = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    if (run["seed"] != seed or run["order"] != order or run["sizes"] != list(sizes)
            or run["epochs"] != EPOCHS or run["revision"] != REVISION):
        raise ValueError(f"Данные, версия модели или seed не совпадают для {folder}")
    if inputs_sha256 is not None and run.get("inputs_sha256") != inputs_sha256:
        raise ValueError("Логиты получены на другом входном файле")
    weights = folder / "model/model.safetensors"
    if verify_weights and weights.is_file() and digest(weights) != run["model_sha256"]:
        raise ValueError("Весам не соответствует контрольная сумма запуска")
    with np.load(folder / "logits.npz", allow_pickle=False) as archive:
        if (str(archive["order"]) != order or int(archive["seed"]) != seed
                or str(archive["model_sha256"]) != run["model_sha256"]):
            raise ValueError("Метаданные логитов не совпадают с run.json")
        logits = archive["logits"]
    if (logits.shape != (sum(sizes[1:]), 2, width) or logits.dtype != np.float32
            or not np.isfinite(logits).all()):
        raise ValueError("Неполный или повреждённый массив логитов")
    held, val, test = np.split(logits, np.cumsum(sizes[1:3]))
    return run, dict(holdout=held, val=val, test=test)


class Inputs:
    """Сверяем идентификаторы диалогов и побайтно токены каждого окна перед усреднением."""

    def __init__(self, path: Path, order: str):
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["order"]) != order:
                raise ValueError("Набор диалогов изменился с момента подготовки данных")
            self.sizes = archive["sizes"].tolist()
            self.ids = archive["ids"]
            self.lengths = archive["lengths"]
        if sum(self.sizes) != len(self.ids) or len(self.lengths) != len(self.ids):
            raise ValueError("Число окон отличается от подготовленного")
        self.width = self.ids.shape[1]

    def check(self, part, windows):
        index = ("train", "holdout", "val", "test").index(part)
        if len(windows) != self.sizes[index]:
            raise ValueError(f"Разное число окон в {part}")
        for i, win in enumerate(windows, start=sum(self.sizes[:index])):
            if (len(win.ids) != self.lengths[i] or
                    not np.array_equal(win.ids, self.ids[i, :len(win.ids)])):
                raise ValueError(f"Порядок или токенизация окон в {part} отличаются")
