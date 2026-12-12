import json
import tempfile
import unittest
from pathlib import Path

from baseline import buyer_texts, candidates, exact_f1, predict, read_rows, write_answer


def payload(*messages):
    return json.dumps([{"side": side, "text": text} for side, text in messages])


class BaselineTests(unittest.TestCase):
    def test_seller_price_does_not_count(self):
        chat = payload((False, "Торг возможен?"), (True, "За 14 тысяч отдам"), (False, "Дорого"))
        self.assertEqual(predict(candidates(buyer_texts(chat))), "NONE")

    def test_exact_price(self):
        for texts, expected in [
            (["За 12 тысяч заберу", "Ну максимум 13 тысяч."], "13 тысяч"),
            (["Дам 12,5К", "Или 12 000 рублей"], "12,5К"),
            (["Бюджет от 15 до 19 тысяч"], "19 тысяч"),
            (["Отдадите за 10\u00a0000\u00a0₽?"], "10\u00a0000\u00a0₽"),
            (["Скидка 1 000 ₽?", "Доставка 300 рублей", "Доплата 5000"], "NONE"),
            (["Сколько за 20 кг?"], "NONE"),
        ]:
            with self.subTest(texts=texts):
                self.assertEqual(predict(candidates(texts)), expected)

    def test_exact_f1_from_task(self):
        pairs = [
            ("13 тысяч", "13 тысяч"), ("NONE", "1 лям"), ("8.5к", "8к"),
            ("шесть сотен", "NONE"), ("NONE", "NONE"),
        ]
        self.assertAlmostEqual(exact_f1(pairs), 1 / 3)

    def test_round_trip(self):
        row = {"chat_id": "007", "payload": payload((False, "За 12,5к заберу"))}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            write_answer([row], path)
            self.assertEqual(list(read_rows(path)), [{"chat_id": "007", "target_price": "12,5к"}])
            with self.assertRaises(ValueError):
                write_answer([row, row], path)
