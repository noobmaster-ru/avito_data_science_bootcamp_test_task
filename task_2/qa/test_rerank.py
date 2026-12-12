"""Синтетические проверки v3. Без данных задания, доступа к сети и весов."""

import importlib.util
import json
import unittest
from unittest.mock import patch

import numpy as np

from baseline import NONE, VERTICALS

AVAILABLE = all(importlib.util.find_spec(m) for m in
                ("torch", "tokenizers", "transformers", "catboost", "sklearn"))
if AVAILABLE:
    from qa.cache_logits import cache_key
    from qa.candidates import Candidate, candidate_features, top_k
    from qa.rerank import (Table, calibrate, confirmed, diagnose, fit_variant, price_ranking,
                           qa_answers)
    from qa.spans import Window, decode
    from train import decide


def example(text, target=NONE, vertical="Goods"):
    return {"vertical": vertical, "target": target,
            "payload": json.dumps([{"side": False, "text": text}])}


def window(text, row=0):
    return Window(row, list(range(len(text) + 1)),
                  [None] + [(0, i, i + 1) for i in range(len(text))], [text])


@unittest.skipUnless(AVAILABLE, "Нужны зависимости из requirements-rerank.txt")
class RerankTests(unittest.TestCase):
    def test_strict_substrings_and_ties(self):
        w = Window(0, list(range(8)),
                   [None, (0, 0, 2), (0, 2, 4), (0, 4, 5), None, None, (2, 0, 2), None],
                   ["12,5к?", "500", "18"])
        logits = np.array([[[0, 8, 3, 1, 100, 100, 1, 100],
                            [1, 0, 0, 5, 100, 100, 8, 100]]], dtype=np.float32)
        top, empty = top_k([w], logits, 2)
        self.assertEqual(len(top), 5)
        self.assertEqual((top[0].score, top[0].text), decode(w, *logits[0]))
        self.assertEqual(top[0].text, "12,5к")
        self.assertFalse(empty)
        self.assertTrue(all(c.turn != 1 and c.text == w.texts[c.turn][c.start:c.end] for c in top))
        self.assertEqual(top_k([w], np.zeros_like(logits), 1)[0][0].text, "12")

    def test_unique_across_windows_and_cls_normalization(self):
        windows = [window("77"), window("7"), window("34", row=2)]
        logits = np.array([[[5, 9, 6], [5, 9, 6]], [[0, 6, 0], [1, 6, 0]],
                           [[0, 1, 0], [0, 0, 1]]], dtype=np.float32)
        groups = top_k(windows, logits, 3)
        self.assertEqual([(c.text, c.score) for c in groups[0]], [("7", 11), ("77", 5)])
        self.assertFalse(groups[1])
        self.assertEqual(groups[2][0].text, "34")

    def test_qa_top1_equivalence_and_length_limit(self):
        w = window("После 15\u00a0000 хочу предложить 12,5к")
        rng = np.random.default_rng(42)
        for _ in range(10):
            a = rng.normal(size=(1, 2, len(w.ids))).astype(np.float32)
            selected = top_k([w], a, 1)[0]
            self.assertEqual(decode(w, *a[0]), (selected[0].score, selected[0].text))
            self.assertTrue(all(c.width <= 20 for c in selected))
        a[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            top_k([w], a, 1)

    def test_labels_do_not_change_features(self):
        r = example("до 12,5к", "12,5к")
        c = Candidate("12,5к", 0, 3, 8, 3, 1., 3., 2., 2., 2.)
        first = list(candidate_features(r, [c], 1, {}))
        r["target"] = NONE
        r["chat_id"] = "999"
        self.assertEqual(first, list(candidate_features(r, [c], 1, {})))
        del r["target"]
        self.assertEqual(first, list(candidate_features(r, [c], 1, {})))
        self.assertAlmostEqual(first[0]["log_value"], np.log1p(12500))
        self.assertTrue(first[0]["scale"])

    def test_all_negative_and_uncovered(self):
        rows = [example("12"), example("12 или 13", "13"), example("нет")]
        c = Candidate("12", 0, 0, 2, 1, 1., 2., 1., 1., 1.)
        groups = [[c], [c], []]
        t = Table.build(rows, groups, [], [{}, {}, {}])
        np.testing.assert_array_equal(t.labels(rows), [0, 0])
        self.assertEqual(t.best([.5, .2])[1], ["12", "12", NONE])
        first = qa_answers(rows, groups, {"Goods": 1})
        stats = diagnose(rows, groups, first)
        self.assertEqual(first, ["12", "12", NONE])
        self.assertEqual(stats["within_top5"], 0)

    def test_rank_changes_ignore_rejections(self):
        rows = [example("а б", t) for t in ("а", "б", NONE)]
        a = Candidate("а", 0, 0, 1, 1, 1., 2., 1., 1., 1.)
        b = Candidate("б", 0, 2, 3, 1, 0., 1., 1., 1., 1.)
        groups = [[a, b]] * 3
        self.assertEqual(price_ranking(rows, groups, ["б", "б", "а"]),
                         dict(correct_before=1, correct_after=1, promoted=1, demoted=1))

    def test_confirmed_changes_only_prices(self):
        old = [NONE, NONE, "12", "13", "14"]
        new = [NONE, "10", NONE, "13", "14 тыс."]
        self.assertEqual(confirmed(old, new), [NONE, NONE, "12", "13", "14 тыс."])
        with self.assertRaises(ValueError):
            confirmed(old, new[:-1])

    def test_oof_groups_all_candidates(self):
        rows = [example("2 3", "3" if i % 2 else NONE, v)
                for v in VERTICALS for i in range(10)]
        x = np.repeat(np.arange(len(rows)), 2)
        table = Table(x, ["2", "3"] * len(rows), ["chat", "v1_test"],
                      np.stack([x, x], axis=1), len(rows))
        counts = np.zeros(len(rows), dtype=int)

        class CheckSplit:
            def __init__(self, **kwargs):
                pass

            def fit(self, inputs, y):
                self.seen = set(inputs[:, 0])

            def predict_proba(self, inputs, **kwargs):
                if self.seen.intersection(inputs[:, 0]):
                    raise AssertionError("Один чат попал в обучение и оценку")
                np.add.at(counts, inputs[:, 0], 1)
                return np.full((len(inputs), 2), .5)

        with patch("qa.rerank.CatBoostClassifier", CheckSplit):
            fit_variant(rows, table, "qa_context")
        self.assertTrue(np.all(counts == 2))
        self.assertEqual(table.inputs("qa_context").shape[1], 1)
        self.assertEqual(table.inputs("qa_context_v1").shape[1], 2)

    def test_vertical_calibration_rejects_wrong_price(self):
        rows = [example("10", "10", v) for v in VERTICALS for _ in range(2)]
        scores = np.array([.80, .55, .50, .20, .71, .31, .45, .03])
        answers = ["10", "11"] * 4
        thresholds = calibrate(rows, scores, answers)
        self.assertEqual(decide(rows, scores, answers, thresholds), ["10", NONE] * 4)

    def test_cache_invalidates_for_weights_and_tokens(self):
        w = window("7")
        key = cache_key("a", [w], "cpu", 8)
        self.assertNotEqual(key, cache_key("b", [w], "cpu", 8))
        self.assertNotEqual(key, cache_key("a", [w], "cpu", 4))
        w.ids[1] += 1
        self.assertNotEqual(key, cache_key("a", [w], "cpu", 8))
