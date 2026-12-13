"""Синтетические проверки v4 без чатов, весов и сетевых запросов."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from baseline import NONE, VERTICALS

AVAILABLE = all(importlib.util.find_spec(m) for m in
                ("torch", "tokenizers", "transformers", "catboost", "sklearn"))
if AVAILABLE:
    import torch
    from transformers import RobertaConfig, RobertaForSequenceClassification

    from presence import frozen
    from presence.evaluate import apply, error_analysis, presence_metrics, raw_qa, read_scores, select
    from presence.prepare import encode, row_digest
    from presence.train import dialogue_loss, fit, groups, pool, predict, read_inputs
    from qa.engine import metrics
    from qa.spans import Window


def sample(i):
    return dict(chat_id=f"{i:04d}", target="12,5к" if i % 2 else NONE, payload="[]",
                vertical=VERTICALS[(i // 2) % 4])


class DummyEncoder:
    tokenizer = SimpleNamespace(pad_token_id=1)
    max_length = 8

    def windows(self, row, i):
        if i == 0:
            return
        for j in range(5 if i == 1 else 1):
            yield Window(i, [0, 3 + j, 9 + i % 2, 2], [], [])


@unittest.skipUnless(AVAILABLE, "Нужны зависимости из requirements-rerank.txt")
class PresenceTests(unittest.TestCase):
    def setUp(self):
        self.parts = [[sample(i) for i in range(a, b)]
                      for a, b in ((0, 16), (16, 32), (32, 40), (40, 48))]
        self.inputs = encode(self.parts, DummyEncoder())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.path = self.folder / "inputs.npz"
        np.savez(self.path, **self.inputs)
        self.data = read_inputs(self.path)

    def test_external_labels_are_unused(self):
        changed = [[dict(r) for r in part] for part in self.parts]
        for rows in changed[2:]:
            for row in rows:
                del row["target"]
        other = encode(changed, DummyEncoder())
        for key in self.inputs:
            np.testing.assert_array_equal(other[key], self.inputs[key])
        self.assertEqual(len(other["labels"]), 32)
        self.assertNotIn("payload", other)
        self.assertNotIn("chat_id", other)

    def test_group_integrity_and_max_gradient(self):
        batches = groups(self.data, 2, 1)
        self.assertIn([1], batches)
        self.assertEqual(sorted(i for batch in batches for i in batch), list(range(1, 16)))
        x = torch.tensor([1., 3., 2.], requires_grad=True)
        s = pool(x, torch.tensor([0, 0, 1]), 2)
        s.sum().backward()
        self.assertEqual(s.tolist(), [3., 2.])
        self.assertEqual(x.grad.tolist(), [0., 1., 1.])

    def test_train_save_and_predict(self):
        torch.manual_seed(42)
        model = RobertaForSequenceClassification(RobertaConfig(
            vocab_size=32, num_labels=1, hidden_size=8, num_hidden_layers=1,
            num_attention_heads=1, intermediate_size=12, max_position_embeddings=32))
        device = torch.device("cpu")
        loss = dialogue_loss(model, self.data, [1], device, None, 2)
        loss.backward()
        self.assertTrue(torch.isfinite(model.classifier.out_proj.weight.grad).all())
        args = SimpleNamespace(lr=1e-4, inputs=self.path, batch=2, accumulate=3, epochs=1)
        run = fit(model, self.data, self.folder, device, None, args)
        self.assertEqual(run["train_chats"], 15)
        loaded = RobertaForSequenceClassification.from_pretrained(
            self.folder / "model", local_files_only=True)
        scores = predict(loaded, self.data, 0, 16, device, None, 2)
        self.assertEqual(scores[0], -100.)
        self.assertTrue(np.isfinite(scores).all())
        np.testing.assert_allclose(scores, predict(model, self.data, 0, 16, device, None, 2))

    def test_order_and_finite_checks(self):
        order = row_digest(self.parts)
        run = dict(order=order, sizes=list(map(len, self.parts)), model_sha256="hash")
        (self.folder / "run.json").write_text(json.dumps(run))
        for value in (0., np.nan):
            np.savez(self.folder / "scores.npz", scores=np.full(32, value), order=order,
                     model_sha256="hash")
            if np.isfinite(value):
                _, scores = read_scores(self.folder, self.parts, False)
                self.assertEqual(scores["val"].shape, (8,))
                self.parts[2].reverse()
                with self.assertRaises(ValueError):
                    read_scores(self.folder, self.parts, False)
                self.parts[2].reverse()
            else:
                with self.assertRaises(ValueError):
                    read_scores(self.folder, self.parts, False)

    def test_gate_cannot_edit_or_invent_span(self):
        w = Window(0, [0, 1, 2, 3], [None, (0, 3, 5), (0, 5, 8), None], ["За 12,5к?"])
        raw = raw_qa([w], np.array([[[9., 4., 1., 0.], [9., 1., 4., 0.]]]), 2)
        self.assertEqual(raw, [(-10., "12,5к"), (-np.inf, NONE)])
        settings = {"classifier": {"cutoffs": {"Goods": .5}},
                    "qa_only": {"weights": [1.], "bias": 0., "cutoffs": {"Goods": .5}},
                    "stack": {"weights": [1., 0.], "bias": 0., "cutoffs": {"Goods": .5}}}
        for score, text in ((2., "12,5к"), (-2., NONE)):
            outputs = apply([sample(0), sample(1)], np.array([score, 3.]), raw, settings)
            self.assertEqual(outputs["classifier"], [text, NONE])
            self.assertEqual(outputs["stack"], [text, NONE])
            self.assertEqual(outputs["qa_only"], [NONE, NONE])

    def test_binary_and_exact_metrics_differ(self):
        rows = [sample(i) for i in range(8)]
        answers = ["12" if r["target"] != NONE else NONE for r in rows]
        self.assertEqual(presence_metrics(rows, answers)["macro_f1"], 1.)
        self.assertEqual(metrics(rows, answers)["macro_f1"], 0.)

    def test_error_slices_and_ambiguous_dot(self):
        payload = json.dumps([{"side": False, "text": "12 тыс."}, {"side": True, "text": "15"}])
        rows = [dict(sample(i), target=t, payload=payload)
                for i, t in enumerate(("12 тыс.", "12 тыс", "15", NONE))]
        windows = [SimpleNamespace(row=i) for i in [0, 0, 1, 2, 3]]
        result = error_analysis(rows, windows, {"stack": ["12 тыс", "12 тыс", NONE, "12"]})
        self.assertEqual(result["positive_slices"]["multiple"], {"rows": 1, "stack": 0})
        self.assertEqual(result["positive_slices"]["can_copy"], {"rows": 2, "stack": 1})
        self.assertEqual(result["stack_wrong"], 1)
        self.assertEqual(result["stack_nested"], 1)
        self.assertEqual(result["stack_missing_dot"], 1)
        self.assertEqual(result["append_dot"], {"changed": 2, "fixed": 1, "regressed": 1})

    def test_train_only_calibration(self):
        rows = [sample(i) for i in range(80)]
        logits = np.array([5. if r["target"] != NONE else -5. for r in rows])
        raw = [(s, "12,5к") for s in logits]
        settings = select(rows, logits, raw)
        for answers in apply(rows, logits, raw, settings).values():
            self.assertEqual(metrics(rows, answers)["macro_f1"], 1.)
        self.assertEqual(select(rows, -logits, raw)["qa_only"], settings["qa_only"])

    def test_head_trained_only_on_selected_chats(self):
        x = np.arange(16, dtype=np.float32).reshape(8, 2)
        chats = np.repeat(np.arange(4), 2)
        labels = np.array([0, 0, 1, 1])
        a = frozen.fit(x, chats, labels, [0, 1, 2], .1)
        x[-2:] = 9999.
        labels[3] = 0
        b = frozen.fit(x, chats, labels, [0, 1, 2], .1)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertEqual(a[1], b[1])
        self.assertEqual(frozen.predict(x, chats, 5, [a])[4], -100.)

    def test_notebook_matches_script(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "Avito_ruRoBERTa_v4.ipynb").read_text())["cells"]
        code = ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]
        embedded, = [c for c in code if c.startswith("%%writefile")]
        self.assertEqual(embedded.split("\n", 1)[1].strip(),
                         (root / "presence/train.py").read_text().strip())
        self.assertTrue(all(not c.get("outputs") for c in cells))
