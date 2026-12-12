"""Тесты на синтетических диалогах. Модель и словарь собираются без сети."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from baseline import NONE, VERTICALS

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "tokenizers", "transformers"))
if AVAILABLE:
    import torch
    from tokenizers import ByteLevelBPETokenizer
    from transformers import RobertaConfig, RobertaForQuestionAnswering, RobertaTokenizerFast

    from qa.engine import calibrate, decide, forward, metrics, predict, span_loss
    from qa.spans import DialogEncoder, decode


def row(*messages, target=NONE, vertical="Goods"):
    return {"vertical": vertical, "target": target,
            "payload": json.dumps([{"side": side, "text": text} for side, text in messages])}


@unittest.skipUnless(AVAILABLE, "Для QA нужны зависимости из requirements-qa.txt")
class QATests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        bpe = ByteLevelBPETokenizer()
        bpe.train_from_iterator(
            ["Товары. Какую максимальную цену готов заплатить покупатель? "
             "Покупатель: За 12,5к? Продавец: 13 тысяч. Услуги. Транспорт. Недвижимость."] * 8,
            vocab_size=400, special_tokens=["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
        )
        with tempfile.TemporaryDirectory() as folder:
            bpe.save_model(folder)
            cls.tokenizer = RobertaTokenizerFast.from_pretrained(folder, trim_offsets=False)
        cls.encoder = DialogEncoder(cls.tokenizer, 128, overlap=32)

    def test_round_trip(self):
        for price in ["12,5к", "13 тысяч", "15\u00a0000 ₽", "1,5 МЛН", "шесть сотен"]:
            with self.subTest(price=price):
                item = row((True, price), (False, f"За {price}?"), target=price)
                windows, skipped = self.encoder.prepare([item], supervised=True)
                self.assertEqual(skipped, 0)
                w = windows[0]
                i, j = w.gold[0]
                self.assertEqual(w.offsets[i][0], 1)
                left = np.zeros(len(w.ids))
                right = np.zeros_like(left)
                left[i], right[j] = 4, 5
                left[0], right[0] = 1, 2
                self.assertEqual(decode(w, left, right), (6.0, price))

    def test_single_turn_only(self):
        windows, _ = self.encoder.prepare([row((False, "1"), (True, "9"), (False, "2"))])
        w = windows[0]
        self.assertEqual({p[0] for p in w.offsets if p}, {0, 2})
        left = np.full(len(w.ids), 100.0)
        right = np.full_like(left, 100)
        for k, p in enumerate(w.offsets):
            if p is not None:
                left[k], right[k] = (6, 3) if p[0] == 0 else (1, 7)
        self.assertEqual(decode(w, left, right)[1], "1")

    def test_ambiguous_occurrences_and_partial_number(self):
        w, skipped = self.encoder.prepare([
            row((False, "12 12 1200"), (True, "12"), target="12")], supervised=True)
        self.assertEqual(skipped, 0)
        self.assertEqual(len(w[0].gold), 2)
        self.assertEqual({w[0].offsets[i][1] for i, _ in w[0].gold}, {0, 3})

    def test_no_answer_outside_buyer(self):
        items = [row((True, "500")), row((False, "Торг?"), (True, "500"), target="500")]
        self.assertEqual(self.encoder.prepare(items, supervised=True), ([], 1))
        self.assertEqual(decide(items, [(-np.inf, NONE)] * 2, {"Goods": -10}), [NONE, NONE])

    def test_tail_and_missing_targets(self):
        price = "12,5к"
        item = row((False, "да " * 120 + f"За {price}?"), target=price)
        windows, skipped = self.encoder.prepare([item], supervised=True)
        self.assertEqual(skipped, 0)
        self.assertGreater(len(windows), 1)
        self.assertEqual(windows[0].gold, ((0, 0),))
        self.assertNotEqual(windows[-1].gold, ((0, 0),))
        self.assertLessEqual(max(len(w.ids) for w in windows), 128)
        # На инференсе смещение цели и само поле target не нужны.
        del item["target"]
        self.assertEqual([w.ids for w in self.encoder.prepare([item])[0]], [w.ids for w in windows])

    def test_full_update_and_reload(self):
        torch.manual_seed(42)
        model = RobertaForQuestionAnswering(RobertaConfig(
            vocab_size=len(self.tokenizer), num_hidden_layers=1, hidden_size=24,
            intermediate_size=48, num_attention_heads=4, max_position_embeddings=130))
        rows = [row((False, "12 12"), target="12"), row((False, "Торг?")), row((True, "1500"))]
        batch, _ = self.encoder.prepare(rows, supervised=True)
        device = torch.device("cpu")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scores = forward(model, batch, device, None)
        loss = span_loss(*scores, batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for param in (model.roberta.embeddings.word_embeddings.weight, model.qa_outputs.weight):
            self.assertGreater(param.grad.abs().sum().item(), 0)
        opt.step()
        first = predict(model, batch, len(rows), 2, device, None)
        with tempfile.TemporaryDirectory() as folder:
            model.save_pretrained(folder)
            loaded = RobertaForQuestionAnswering.from_pretrained(Path(folder))
            self.assertEqual(first, predict(loaded, batch, len(rows), 2, device, None))
        self.assertEqual(first[-1], (-np.inf, NONE))

    def test_exact_f1_and_calibration(self):
        rows = [row(target=t, vertical=v) for v in VERTICALS for t in ("10", "20", NONE, NONE)]
        raw = [(2, "10"), (1, "25"), (-1, "30"), (-np.inf, NONE)] * 4
        limits = calibrate(rows, raw)
        self.assertEqual(decide(rows, raw, limits), ["10", NONE, NONE, NONE] * 4)
        result = metrics(rows, [text for _, text in raw])
        self.assertEqual(result["macro_f1"], 2 / 5)
        self.assertEqual(result["Goods"]["wrong"], 1)
        self.assertEqual(result["Goods"]["extra"], 1)
