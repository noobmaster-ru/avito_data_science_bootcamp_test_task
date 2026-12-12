"""Сравнение трёх простых правил и сборка локального ответа для Stepik."""

import argparse
import csv
import json
import re
from decimal import Decimal
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
VERTICALS = ("Goods", "Transport", "Realty", "Services")
NONE = "NONE"

# Пробелы внутри суммы бывают обычными, неразрывными и узкими неразрывными.
PRICE = re.compile(
    r"(?P<number>\d+(?:[ .,\u00a0\u202f]\d{3})*(?:[.,]\d{1,2})?)"
    r"(?:[ \u00a0\u202f]*(?P<scale>миллион(?:а|ов)?|млн|мил|лям(?:а|ов)?|мл|м|"
    r"тысяч[аиу]?|тыс|тыщ[аиу]?|к|k|т)(?=р\b|\W|$))?"
    r"(?:[ \u00a0\u202f]*(?P<currency>₽|\$|руб(?:лей|ля|ль)?\b|р\b|\.\s?р\b\.?))?",
    re.IGNORECASE,
)
OFFER = re.compile(
    r"\b(заб[еи]р|купл|покуп|возьм|взя[лт]|можно|можете|предлаг|готов|отда|отд[аеё]|"
    r"уступ|продад|прода[еёш]|бюджет|рассчитыва|соглас|предлож|максимум|потолок|"
    r"рассмотр|устроит|пойд[её]т|дороже|вариант|налич|торг|за\b|до\b)",
    re.IGNORECASE,
)
EXTRA_CHARGE = re.compile(
    r"\b(доплат\w*|скидк\w*|сбро\w*|скин\w*|доставк\w*)\s*(?:в|на|за)?\s*$", re.IGNORECASE
)
NON_PRICE_UNIT = re.compile(
    r"\s*(?:%|[:/]\d|(?:см|мм|м2|км|шт|кг|год[ау]?|лет|дней|час\w*|чел\w*|кв|этаж\w*)\b)",
    re.IGNORECASE,
)


def amount(match):
    """Числовое значение только для сравнения. В CSV идёт исходный фрагмент."""
    number = re.sub(r"\s|[.,](?=\d{3}(?:\D|$))", "", match["number"])
    scale = (match["scale"] or "").lower()
    multiplier = 1
    if scale:
        multiplier = 1_000_000 if scale.startswith(("м", "л")) else 1_000
    return Decimal(number.replace(",", ".")) * multiplier


def looks_like_offer(match):
    text = match.string
    left, right = text[:match.start()], text[match.end():]
    if EXTRA_CHARGE.search(left) or NON_PRICE_UNIT.match(right):
        return False
    if match["currency"] or match["scale"] or text.strip(" .!?") == match[0]:
        return True
    return bool(OFFER.search(left[-40:] + " " + right[:40]))


def buyer_texts(payload):
    return [msg["text"] for msg in json.loads(payload) if msg["side"] is False]


def candidates(texts):
    return [match for text in texts for match in PRICE.finditer(text)]


def highest(matches):
    best = max(matches, key=amount, default=None)
    return NONE if best is None else best[0]


def predict(matches):
    return highest(match for match in matches if looks_like_offer(match))


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        yield from csv.DictReader(file)


def exact_f1(pairs):
    predicted = sum(pred != NONE for _, pred in pairs)
    targets = sum(gold != NONE for gold, _ in pairs)
    correct = sum(pred == gold != NONE for gold, pred in pairs)
    return 2 * correct / (predicted + targets) if predicted + targets else 0.0


def evaluate(rows):
    scores = {rule: {v: [] for v in VERTICALS} for rule in ("digits", "price", "context")}
    covered = total = 0
    for row in rows:
        texts = buyer_texts(row["payload"])
        matches = candidates(texts)
        target, vertical = row["target"], row["vertical"]
        if target != NONE:
            total += 1
            covered += any(m[0] == target for m in matches)
        digits = (s for text in texts for s in re.findall(r"\d+", text))
        scores["digits"][vertical].append((target, max(digits, key=int, default=NONE)))
        scores["price"][vertical].append((target, highest(matches)))
        scores["context"][vertical].append((target, predict(matches)))

    print(f"Точный ответ среди кандидатов: {covered}/{total}")
    print("rule", *VERTICALS, "Macro-F1", sep="\t")
    for rule, groups in scores.items():
        values = [exact_f1(groups[v]) for v in VERTICALS]
        print(rule, *(f"{value:.4f}" for value in [*values, mean(values)]), sep="\t")


def save_answer(rows, predictions, path):
    """Проверяем формат, источник фрагментов и запись с нулями и запятыми."""
    answers = {}
    for row, value in zip(rows, predictions, strict=True):
        chat_id = row["chat_id"]
        if not chat_id or chat_id in answers:
            raise ValueError("В тесте есть пустой или повторяющийся chat_id")
        if not value or (value != NONE and not any(value in text for text in buyer_texts(row["payload"]))):
            raise ValueError("Ответ должен дословно встречаться у покупателя или равняться NONE")
        answers[chat_id] = value

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(answers.items())
    saved = [(r["chat_id"], r["target_price"]) for r in read_rows(path)]
    if saved != list(answers.items()) or any(not value for _, value in saved):
        raise ValueError("Ошибка проверки записанного CSV")
    print(f"{path} — {len(saved)} строк")


def write_answer(rows, path):
    rows = list(rows)
    predictions = (predict(candidates(buyer_texts(row["payload"]))) for row in rows)
    save_answer(rows, predictions, path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="собрать ответ для test.csv")
    args = parser.parse_args()
    if args.predict:
        write_answer(read_rows(ROOT / "data/test.csv"), ROOT / "submissions/baseline/answer.csv")
    else:
        evaluate(read_rows(ROOT / "data/val.csv"))
