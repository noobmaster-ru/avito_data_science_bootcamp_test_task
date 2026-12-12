import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baseline import NONE, VERTICALS, save_answer
from compare_qa import align, check_final_dot, compare
from features import extract
from train import Dataset, clean_train, decide, evaluate, folds, paired_interval, thresholds


def row(chat_id, buyer, target=NONE, seller="", vertical="Goods"):
    messages = [{"side": False, "text": buyer}]
    if seller:
        messages.append({"side": True, "text": seller})
    return dict(chat_id=chat_id, vertical=vertical, payload=json.dumps(messages), target=target)


class TrainTests(unittest.TestCase):
    def test_duplicates_conflicts_and_overlap(self):
        rows = [row("01", "за 13?", "13"), row("01", "за 13?", "13"),
                row("02", "до 20"), row("03", "до 20", "20"), row("04", "нет")]
        self.assertEqual(clean_train(rows, [row("05", "нет")]), rows[:1])

    def test_spans_copy_buyer_text(self):
        chat = row("01", "От 12,5к до 15\u00a0000 ₽, потом шесть сотен", seller="За 17 отдам")
        messages = json.loads(chat["payload"])
        spans = list(extract(messages))
        self.assertEqual([s.text for s in spans], ["12,5к", "15\u00a0000 ₽", "шесть сотен"])
        for s in spans:
            self.assertEqual(messages[s.index]["text"][s.start:s.end], s.text)

    def test_no_candidate_and_two_proposals(self):
        data = Dataset.build([row("01", "дорого", seller="За 14 тысяч отдам"),
                              row("02", "За 12 тысяч? Максимум 13 тысяч.", "13 тысяч")])
        self.assertEqual(data.y.tolist(), [0, 1])
        scores, strings = data.top([0.3, 0.8])
        self.assertEqual(decide(data.rows, scores, strings, {"Goods": 0.5}), [NONE, "13 тысяч"])

    def test_folds_do_not_split_dialogue(self):
        rows = [row(str(i), f"за {i} или {i+2}") for i in range(10)]
        data = Dataset.build(rows)
        seen = np.zeros(len(data.chat))
        for fit, hold in folds(rows):
            self.assertFalse(set(fit) & set(hold))
            seen[np.isin(data.chat, hold)] += 1
        self.assertTrue(np.all(seen == 1))

    def test_threshold_rejects_highly_ranked_wrong_amount(self):
        rows = [row("1", "12 или 13", "13"), row("2", "14", "14"), row("3", "15")]
        scores = np.array([0.6, 0.9, 0.3])
        strings = ["12", "14", "15"]
        limits = thresholds(rows, scores, strings)
        self.assertEqual(set(limits), set(VERTICALS))
        self.assertEqual(decide(rows, scores, strings, limits), [NONE, "14", NONE])

    def test_validation_cannot_set_thresholds(self):
        data = Dataset.build([row("01", "10"), row("02", "20")])
        with self.assertRaises(ValueError):
            evaluate(data, 1, 2, {}, calibration=[1])

    def test_paired_bootstrap(self):
        rows = [row(str(i), "до 12", "12", vertical=v) for i, v in enumerate(VERTICALS)]
        actual = paired_interval(rows, [NONE] * 4, ["12"] * 4, repeats=10)
        np.testing.assert_array_equal(actual, [1.0, 1.0])

    def test_invalid_predictions(self):
        rows = [row("001", "торг?", seller="за 14")]
        with tempfile.TemporaryDirectory() as folder:
            for answers in (["14"], [""], [], [NONE, NONE]):
                with self.subTest(answers=answers), self.assertRaises(ValueError):
                    save_answer(rows, answers, Path(folder) / "answer.csv")

    def test_dot_diagnostic_only_uses_buyer_and_keeps_original_answers(self):
        rows = [row("01", "за 12 руб.", "12 руб."), row("02", "до 10.", "10"),
                row("03", "за 11?", "11", seller="11."), row("04", "NONE.")]
        answers = ["12 руб", "10", "11", NONE]
        self.assertEqual(check_final_dot(rows, answers), dict(changed=2, fixed=1, regressed=1))
        self.assertEqual(answers, ["12 руб", "10", "11", NONE])

    def test_comparison_handles_csv_order_and_wrong_amount(self):
        rows = [row("000", "12,5к или 11", "12,5к"), row("001", "Скидка 10")]
        rows.extend(row(str(i), "11", "11", vertical=v) for i, v in enumerate(VERTICALS[1:]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answer.csv"
            save_answer(rows[::-1], ["11", "11", "11", NONE, "12,5к"], path)
            actual = align(rows, path)
            self.assertEqual(actual, ["12,5к", NONE, "11", "11", "11"])
            scores = compare(rows, ["11", "10", "11", "11", "11"], actual)
            self.assertEqual(scores["Goods"]["fixed"], 2)
            self.assertEqual(scores["macro"], {"v1": 0.75, "v2": 1.0})
            for bad in ['000,11\n000,11', '000,', '000,21', '000,11\n001,123\n2,11\n1,11\n0,11']:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    path.write_text("chat_id,target_price\n" + bad, encoding="utf-8")
                    align(rows, path)
