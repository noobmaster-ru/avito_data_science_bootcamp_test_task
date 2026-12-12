"""Токены диалога, точная привязка к исходным строкам и декодирование ответа."""

import json
from dataclasses import dataclass

import numpy as np

from baseline import NONE

CATEGORIES = {"Goods": "Товары", "Transport": "Транспорт",
              "Realty": "Недвижимость", "Services": "Услуги"}
MAX_SPAN = 20
OVERLAP = 64
QUESTION = "Какую максимальную цену готов заплатить покупатель?"


@dataclass(slots=True)
class Window:
    row: int
    ids: list
    # Для допустимых токенов храним номер реплики и символьные границы.
    offsets: list
    texts: list
    gold: tuple = ()


def gold_pairs(offsets, texts, target):
    """Все пары границ, которые дословно воспроизводят целевой фрагмент."""
    if target == NONE:
        return ((0, 0),)
    pairs = []
    for i, loc in enumerate(offsets):
        if loc is None:
            continue
        turn, a, _ = loc
        text = texts[turn]
        b = a + len(target)
        if not text.startswith(target, a):
            continue
        # «12» само по себе и «12» внутри «1200» — разные случаи.
        if (a and text[a - 1].isdigit() and target[0].isdigit()) or (
            b < len(text) and text[b].isdigit() and target[-1].isdigit()
        ):
            continue
        for j in range(i, min(i + MAX_SPAN, len(offsets))):
            if offsets[j] is not None and offsets[j][0] == turn and offsets[j][2] == b:
                pairs.append((i, j))
    return tuple(pairs)


class DialogEncoder:
    def __init__(self, tokenizer, max_length=256, overlap=OVERLAP):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.overlap = overlap
        cls, sep = tokenizer.cls_token_id, tokenizer.sep_token_id
        self.end = sep
        self.prefix = {
            v: [cls, *tokenizer.encode(f"{category}. {QUESTION}", add_special_tokens=False), sep, sep]
            for v, category in CATEGORIES.items()
        }
        self.roles = {
            side: tokenizer.encode(role, add_special_tokens=False)
            for side, role in [(False, "Покупатель:"), (True, "Продавец:")]
        }
        if not MAX_SPAN <= overlap < max_length - max(map(len, self.prefix.values())) - 1:
            raise ValueError("Неподходящий размер окна или перекрытия")

    def windows(self, row, index):
        messages = json.loads(row["payload"])
        if not messages:
            return
        texts = [m["text"] for m in messages]
        enc = self.tokenizer(texts, add_special_tokens=False, return_offsets_mapping=True,
                             verbose=False)
        ids, offsets = [], []
        for turn, message in enumerate(messages):
            side = message["side"]
            role = self.roles[side]
            ids.extend(role)
            offsets.extend([None] * len(role))
            text = texts[turn]
            for token, (a, b) in zip(enc["input_ids"][turn], enc["offset_mapping"][turn], strict=True):
                ids.append(token)
                while a < b and text[a].isspace():
                    a += 1
                while b > a and text[b - 1].isspace():
                    b -= 1
                offsets.append((turn, a, b) if side is False and a < b else None)
            ids.append(self.end)
            offsets.append(None)

        prefix = self.prefix[row["vertical"]]
        room = self.max_length - len(prefix) - 1
        for pos in range(0, len(ids), room - self.overlap):
            part = offsets[pos:pos + room]
            if any(part):
                yield Window(index, prefix + ids[pos:pos + room] + [self.end],
                             [None] * len(prefix) + part + [None], texts)
            if pos + room >= len(ids):
                break

    def prepare(self, rows, *, supervised=False):
        result = []
        skipped = 0
        for index, row in enumerate(rows):
            windows = list(self.windows(row, index))
            if supervised:
                positive = row["target"] != NONE
                for w in windows:
                    w.gold = gold_pairs(w.offsets, w.texts, row["target"])
                if positive and not any(w.gold for w in windows):
                    skipped += 1
                    continue
                for w in windows:
                    if not w.gold:
                        w.gold = ((0, 0),)
            result.extend(windows)
        return result, skipped


def decode(window, start, end):
    """Лучший допустимый фрагмент и отрыв его логита от ответа NONE."""
    n = len(window.ids)
    turn = np.fromiter((p[0] if p else -1 for p in window.offsets), dtype=np.int32, count=n)
    # Строка i описывает интервалы [i, i], ..., [i, i + MAX_SPAN - 1].
    last = np.arange(n)[:, None] + np.arange(MAX_SPAN)[None, :]
    safe = np.minimum(last, n - 1)
    valid = (last < n) & (turn[:, None] >= 0) & (turn[:, None] == turn[safe])
    scores = np.where(valid, start[:n, None] + end[safe], -np.inf)
    i, width = divmod(int(scores.argmax()), MAX_SPAN)
    if not np.isfinite(scores[i, width]):
        return float("-inf"), NONE
    msg, a, _ = window.offsets[i]
    b = window.offsets[i + width][2]
    return float(scores[i, width] - start[0] - end[0]), window.texts[msg][a:b]
