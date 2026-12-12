"""Кандидаты из исходных реплик и признаки для выбора одной цены на диалог."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass

from baseline import EXTRA_CHARGE, NON_PRICE_UNIT, PRICE, VERTICALS, amount


# «два миллиона», «шесть сотен», «лям», «пятьсот тысяч рублей».
NUMBER_WORD = (
    r"один|одна|одну|два|две|три|четыре|пять|шесть|семь|восемь|девять|десять|"
    r"одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|"
    r"семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|"
    r"шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|"
    r"пятьсот|шестьсот|семьсот|восемьсот|девятьсот|сотен|сотни|сотку|полтора|"
    r"тысяч[аиу]?|тыщ[аиу]?|миллион(?:а|ов)?|полмиллиона|лям(?:а|ов)?|полтинник"
)
WORDS = re.compile(
    rf"\b(?:{NUMBER_WORD})\b(?: +(?:{NUMBER_WORD})\b){{0,4}}(?: +руб(?:лей|ля|ль)?\b)?",
    re.I,
)
MILLIONS = re.compile(r"(?:\d+ *|(?:один )?)(?:миллион(?:а|ов)?|млн|лям) +\d{1,3}\b"
                      r"(?: *(?:тысяч[аи]?|тыс|т)\b)?", re.I)
MONEY = re.compile(r"руб|₽|тыс|млн|лям|миллион|доллар|евро|налич|бюджет")
BUY = re.compile(r"\b(?:заб[ие]р|куп[ил]|покуп|возьм|взят|приед|беру|бер[её]м|самовывоз)")
SELL = re.compile(r"\b(?:отда|отд[аеё]|продад|прода[еёш]|уступ|сдад|сда[её]|отпуст)")
OFFER = re.compile(r"\b(?:готов|соглас|предл[оа]|дава|договор|рассмотр|устро|интересн|пойд[её]т|сможе)")
BUDGET = re.compile(r"\b(?:макс|бюджет|потолок|рассчит|располага|на руках|больше нет|в пределах|есть всего)")
COST = re.compile(r"\b(?:сколько|поч[её]м|стоим|стои[тл]|цен[ауые]|прайс|расч[её]т|посчит)")
EXTRA = re.compile(r"\b(?:доплат|обмен|достав|скид|скин|сбро|рассрочк|ипотек|залог|аванс|предоплат)")
NEGATIVE = re.compile(r"\b(?:нет|не |мал[оа]|дорого|дешев|извин|отказ|торг|ниже|миним|уступ|край|последн)")
UNITS = re.compile(
    r"^\s*(?:[:/]\s*\d|%|[хx*×]\s*\d|(?:м[²2]?|см|мм|км|кг|кв|мин|л|шт|г|ч|т|вт|квт)\b|"
    r"дн[яе]|день|час|суток|год|лет|метр|этаж|штук|чел|комнат|машин|тонн|пассажир|размер|сот[ок])"
)
BEFORE_NUMBER = re.compile(r"\b(?:в|с|после|к|от|около|на|по)\s*$")
RANGE = re.compile(r"\d\s*(?:[–—-]|до)\s*$")
DIGITS = re.compile(r"\d+")
SPACE = re.compile(r"\s+")


@dataclass(frozen=True)
class Span:
    index: int
    start: int
    end: int
    text: str
    value: float
    scale: str
    currency: bool


def extract(messages):
    """Границы хранятся относительно оригинала. Продавец даёт только контекст."""
    for i, msg in enumerate(messages):
        if msg["side"]:
            continue
        text = msg["text"]
        used = []
        for m in PRICE.finditer(text):
            used.append(m.span())
            yield Span(i, *m.span(), m[0], float(amount(m)), (m["scale"] or "").lower(), bool(m["currency"]))
        for m in WORDS.finditer(text):
            if not any(a < m.end() and b > m.start() for a, b in used):
                yield Span(i, *m.span(), m[0], 0, "word", "руб" in m[0].lower())
        for m in MILLIONS.finditer(text):
            yield Span(i, *m.span(), m[0], 0, "compound", False)


def clean(text):
    return SPACE.sub(" ", DIGITS.sub("0", text.lower().replace("ё", "е"))).strip()


def ordered_spans(messages):
    """Общий порядок кандидатов для табличных моделей и энкодера."""
    return sorted(extract(messages), key=lambda s: (s.index, s.start))


def features(row):
    """По одному примеру на вхождение кандидата, включая повторные предложения."""
    messages = json.loads(row["payload"])
    spans = ordered_spans(messages)
    if not spans:
        return
    texts = [m["text"] for m in messages]
    sides = [m["side"] for m in messages]
    counts = Counter(s.text for s in spans)
    by_message = Counter(s.index for s in spans)
    maximum = max(s.value for s in spans)
    for pos, span in enumerate(spans):
        i = span.index
        text = texts[i]
        before, after = text[:span.start].lower(), text[span.end:].lower()
        left, right = before[-55:], after[:55]
        prev = texts[i - 1][-100:].lower() if i else ""
        following = texts[i + 1][:100].lower() if i + 1 < len(texts) else ""
        digits = "".join(DIGITS.findall(span.text))
        num = span.value
        feats = {
            "log_value": math.log1p(num), "digits": len(digits),
            "zeros": len(digits) - len(digits.rstrip("0")),
            "starts_zero": digits.startswith("0"), "scale": bool(span.scale),
            "currency": span.currency, "words": span.scale == "word",
            "compound": span.scale == "compound", "meter": span.scale == "м",
            "million": span.scale.startswith(("м", "л")),
            "comma": "," in span.text, "dot": "." in span.text,
            "space": bool(SPACE.search(span.text)), "len_span": len(span.text),
            "max": num == maximum, "first": pos == 0, "last": pos == len(spans) - 1,
            "position": pos, "n_spans": len(spans), "repeats": counts[span.text],
            "n_in_msg": by_message[i], "n_messages": len(messages), "index": i,
            "from_end": len(messages) - i - 1, "n_before": span.start, "n_after": len(after),
            "len_msg": len(text), "standalone": text.strip(" ?!.,\n") == span.text,
            "prev_seller": i > 0 and sides[i - 1],
            "next_seller": i + 1 < len(sides) and sides[i + 1],
            "seller_before": any(sides[j] and span.text in texts[j] for j in range(i)),
            "seller_after": any(sides[j] and span.text in texts[j] for j in range(i + 1, len(texts))),
            "question": "?" in text, "question_after": right.lstrip().startswith("?"),
            "range_end": bool(RANGE.search(left)),
            "range_start": bool(re.match(r"\s*(?:[-–—]|до)\s*\d", right)),
            "za": bool(re.search(r"\bза\s*$", left)), "do": bool(re.search(r"\bдо\s*$", left)),
            "preposition": bool(BEFORE_NUMBER.search(left)),
            "extra_before": bool(EXTRA_CHARGE.search(left)),
            "unit": bool(UNITS.match(right) or NON_PRICE_UNIT.match(right)),
            "digit_before": bool(DIGITS.search(left)), "digit_after": bool(DIGITS.search(right)),
            "letter_before": left[-1:].isalpha(), "letter_after": right[:1].isalpha(),
            "prev_digit": bool(DIGITS.search(prev)), "next_digit": bool(DIGITS.search(following)),
        }
        for v in VERTICALS:
            feats[v] = row["vertical"] == v
        for key, pattern in (("buy", BUY), ("sell", SELL), ("offer", OFFER), ("budget", BUDGET),
                             ("cost", COST), ("extra", EXTRA), ("money", MONEY), ("neg", NEGATIVE)):
            for part, fragment in (("left", left), ("right", right), ("prev", prev), ("next", following)):
                feats[f"{key}_{part}"] = bool(pattern.search(fragment))
        context = f"{clean(prev[-45:])} | {clean(left)} @ {clean(right)} | {clean(following[:45])}"
        yield span, list(feats.values()), context
