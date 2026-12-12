"""Пять разных подстрок покупателя с максимальным отрывом от пустого ответа."""

import json
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from baseline import NONE, PRICE, VERTICALS, amount
from features import (BUDGET, BUY, COST, DIGITS, EXTRA, MONEY, NEGATIVE, OFFER,
                      RANGE, SELL, UNITS, WORDS, ordered_spans)
from qa.spans import MAX_SPAN

TOP_K = 5


@dataclass(frozen=True)
class Candidate:
    text: str
    turn: int
    start: int
    end: int
    width: int
    score: float
    left: float
    right: float
    empty_left: float
    empty_right: float


def window_top(window, logits, k):
    """Повторные упоминания одной цены не занимают несколько мест в списке."""
    n = len(window.ids)
    left, right = logits[:, :n]
    if not np.isfinite(logits[:, :n]).all():
        raise ValueError("Неконечные логиты в кэше")
    turn = np.array([p[0] if p else -1 for p in window.offsets])
    # Для каждой пары обе границы должны находиться в одной реплике покупателя.
    end = np.arange(n)[:, None] + np.arange(MAX_SPAN)
    start, width = np.nonzero((turn[:, None] >= 0) & (end < n) &
                              (turn[:, None] == turn[end.clip(max=n - 1)]))
    scores = left[start] + right[start + width]
    seen = set()
    for pos in np.argsort(-scores, kind="stable"):
        i = int(start[pos])
        j = i + int(width[pos])
        message, a, _ = window.offsets[i]
        b = window.offsets[j][2]
        text = window.texts[message][a:b]
        if text in seen or not text or text == NONE:
            continue
        seen.add(text)
        yield Candidate(text, message, a, b, j - i + 1,
                        float(scores[pos] - left[0] - right[0]),
                        float(left[i]), float(right[j]), float(left[0]), float(right[0]))
        if len(seen) == k:
            break


def top_k(windows, logits, size, k=TOP_K):
    """Берём лучшее вхождение каждой строки по всем окнам, включая перекрытия."""
    if k < 1:
        raise ValueError("k должно быть положительным")
    best = [{} for _ in range(size)]
    for w, pair in zip(windows, logits, strict=True):
        group = best[w.row]
        for c in window_top(w, pair, k):
            if c.text not in group or c.score > group[c.text].score:
                group[c.text] = c
    return [sorted(group.values(), key=lambda c: -c.score)[:k] for group in best]


def candidate_features(row, candidates, n_windows, support):
    """Признаки одного чата. В признаки не входят метка, chat_id или пороги v2."""
    if not candidates:
        return
    messages = json.loads(row["payload"])
    spans = ordered_spans(messages)
    counts = Counter(s.text for s in spans)
    maximum = max((s.value for s in spans), default=0)
    top = candidates[0]
    gap = top.score - candidates[1].score if len(candidates) > 1 else 40.0
    best_tree = max((pair[0] for pair in support.values()), default=0.)
    best_lr = max((pair[1] for pair in support.values()), default=0.)
    for rank, c in enumerate(candidates):
        i = c.turn
        full = messages[i]["text"]
        before = full[:c.start].lower()[-55:]
        after = full[c.end:].lower()[:55]
        previous = messages[i - 1]["text"].lower()[-80:] if i else ""
        following = messages[i + 1]["text"].lower()[:80] if i + 1 < len(messages) else ""
        token = c.text
        number = PRICE.fullmatch(token)
        value = float(amount(number)) if number else 0
        digits = "".join(DIGITS.findall(token))
        feats = {
            "rank": rank, "margin": c.score, "top_margin": top.score,
            "to_top": top.score - c.score, "gap": gap,
            "start": c.left, "end": c.right, "cls": c.empty_left + c.empty_right,
            "start_diff": c.left - c.empty_left, "end_diff": c.right - c.empty_right,
            "span_tokens": c.width, "windows": n_windows,
            "messages": len(messages), "turn": i, "from_end": len(messages) - i - 1,
            "offset": c.start, "remaining": len(full) - c.end, "chars": len(token),
            "digits": len(digits), "zeros": len(digits) - len(digits.rstrip("0")),
            "number": bool(number), "words": bool(WORDS.fullmatch(token)),
            "currency": bool(number and number["currency"]),
            "scale": bool(number and number["scale"]), "log_value": math.log1p(value),
            "max_value": value > 0 and value == maximum,
            "same_digits_as_top": digits == "".join(DIGITS.findall(top.text)),
            "subspan": rank > 0 and token in top.text,
            "superspan": rank > 0 and top.text in token,
            "partial": bool((before[-1:].isdigit() and token[:1].isdigit()) or
                            (after[:1].isdigit() and token[-1:].isdigit())),
            "ends_dot": token.endswith("."), "next_dot": after.startswith("."),
            "standalone": token == full.strip(" ?!.,\n"),
            "regex_hits": counts[token], "n_regex": len(counts),
            "question": "?" in full, "unit": bool(UNITS.match(after)),
            "range_end": bool(RANGE.search(before)),
            "seller_echo": any(m["side"] and token in m["text"] for m in messages),
        }
        for v in VERTICALS:
            feats[v] = v == row["vertical"]
        for name, pattern in (("buy", BUY), ("sell", SELL), ("offer", OFFER), ("budget", BUDGET),
                              ("cost", COST), ("extra", EXTRA), ("money", MONEY), ("neg", NEGATIVE)):
            feats[f"{name}_here"] = bool(pattern.search(before + " " + after))
            feats[f"{name}_near"] = bool(pattern.search(previous + " " + following))
        tree, lr = support.get(token, (0., 0.))
        feats.update(v1_tree=tree, v1_lr=lr, v1_best_tree=best_tree, v1_best_lr=best_lr,
                     v1_tree_diff=best_tree - tree, v1_lr_diff=best_lr - lr)
        yield feats
