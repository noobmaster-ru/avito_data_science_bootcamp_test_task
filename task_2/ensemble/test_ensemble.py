"""Синтетические проверки, не требующие реальных диалогов, весов и доступа к сети."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from baseline import NONE, VERTICALS

AVAILABLE = all(importlib.util.find_spec(m) for m in
                ("torch", "tokenizers", "transformers", "catboost", "sklearn"))
if AVAILABLE:
    import torch
    from transformers import RobertaConfig, RobertaForQuestionAnswering

    from ensemble.artifacts import Inputs, read_qa
    from ensemble.evaluate import apply_gate, learn_gate, oracle, replace
    from ensemble.frozen import compact, positions, train_head
    from ensemble.prepare import encode
    from ensemble.ranking import Candidates, choices, first, fit
    from ensemble.train import EPOCHS, REVISION, fit as train_qa, predict, read_inputs
    from qa.engine import metrics
    from qa.engine import batches, span_loss
    from qa.rerank import Table
    from qa.spans import Window
    from splits import SEED


def row(i=0, text="12,5к или 20?", target="12,5к"):
    return dict(chat_id=f"{i:05d}", vertical=VERTICALS[(i // 2) % 4], target=target,
                payload=json.dumps([dict(side=False, text=text), dict(side=True, text="30")]))


def sample(i):
    return Window(i, [0, 3, 4, 5, 6, 2], [None, (0, 0, 2), (0, 2, 5), (0, 10, 12), None, None],
                  ["12,5к или 20?", "30"], ((1, 2), (3, 3)))


class Encoder:
    max_length = 8

    class tokenizer:
        pad_token_id = 1

    def prepare(self, rows, *, supervised=False):
        if not supervised:
            assert all("target" not in r for r in rows)
        return [sample(i) for i in range(len(rows))], 0


@unittest.skipUnless(AVAILABLE, "Требуются зависимости из requirements-rerank.txt")
class EnsembleTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        rows = [row(i) for i in range(6)]
        for r in rows[3:]:
            del r["target"]
        self.arrays = encode([rows[:3], rows[3:4], rows[4:5], rows[5:]], Encoder())
        self.path = self.folder / "inputs.npz"
        np.savez(self.path, **self.arrays)

    def test_roundtrip_matches_original_loss_no_external_labels(self):
        training, output, sizes, order, width = read_inputs(self.path)
        self.assertEqual((len(training), len(output), sizes, width), (3, 3, [3, 1, 1, 1], 8))
        self.assertTrue(all(not w.gold for w in output))
        self.assertEqual(self.arrays["gold"].shape, (6, 3))
        self.assertNotIn("payload", self.arrays)
        self.assertNotIn("chat_id", self.arrays)
        x, y = torch.rand(3, 8), torch.rand(3, 8)
        original = [sample(i) for i in range(3)]
        self.assertEqual(span_loss(x, y, training), span_loss(x, y, original))
        inputs = Inputs(self.path, order)
        inputs.check("test", [sample(0)])
        bad = sample(0)
        bad.ids[2] += 1
        with self.assertRaises(ValueError):
            inputs.check("test", [bad])
        with self.assertRaises(ValueError):
            Inputs(self.path, "mismatch")
        self.arrays["gold"][0] = [3, 1, 1]
        np.savez(self.path, **self.arrays)
        with self.assertRaises(ValueError):
            read_inputs(self.path)

    def test_seed_controls_training_not_inference(self):
        windows = [sample(i) for i in range(40)]

        def sequence(seed, epoch):
            return [w.row for b in batches(windows, 8, epoch, seed=seed) for w in b]

        self.assertNotEqual(sequence(17, 1), sequence(73, 1))
        self.assertEqual(sequence(17, 1), sequence(17, 1))
        self.assertEqual(sequence(17, None), sequence(73, None))
        self.assertEqual(batches(windows, 8, 2), batches(windows, 8, 2, seed=SEED))

    def test_tiny_qa_train_and_reload(self):
        torch.manual_seed(17)
        model = RobertaForQuestionAnswering(RobertaConfig(
            vocab_size=32, hidden_size=8, num_hidden_layers=1,
            num_attention_heads=1, intermediate_size=12, max_position_embeddings=32))
        device = torch.device("cpu")
        training, output, _, _, width = read_inputs(self.path)
        record = train_qa(model, training, 17, device, None, epochs=1)
        self.assertTrue(np.isfinite(record[0]["loss"]))
        model.save_pretrained(self.folder / "model", safe_serialization=True)
        other = RobertaForQuestionAnswering.from_pretrained(self.folder / "model",
                                                            local_files_only=True)
        scores = predict(other, output, width, device, None)
        np.testing.assert_array_equal(scores, predict(model, output, width, device, None))
        self.assertEqual(scores.shape, (3, 2, width))

    def test_mismatched_logits_rejected(self):
        expected = [3, 1, 1, 1]
        metadata = dict(order="ordered", sizes=expected, seed=17, epochs=EPOCHS,
                        model_sha256="hash", revision=REVISION)
        (self.folder / "run.json").write_text(json.dumps(metadata))
        x = np.zeros((3, 2, 8), np.float32)

        def save(seed=17, order="ordered", model="hash"):
            np.savez(self.folder / "logits.npz", logits=x, seed=seed, order=order, model_sha256=model)

        def read():
            return read_qa(self.folder, 17, "ordered", expected, 8)

        save()
        self.assertEqual(read()[1]["val"].shape, (1, 2, 8))
        with self.assertRaisesRegex(ValueError, "входном файле"):
            read_qa(self.folder, 17, "ordered", expected, 8, inputs_sha256="changed")
        for kw in (dict(seed=42), dict(model="stale"), dict(order="wrong")):
            save(**kw)
            with self.assertRaises(ValueError):
                read()
        x[0, 1, 2] = np.nan
        save()
        with self.assertRaises(ValueError):
            read()

    def test_compressed_cpu_targets_preserve_loss(self):
        w = sample(0)
        w.offsets[2] = None
        w.gold = ((0, 0), (1, 3))
        keep = positions(w)
        a, b = torch.rand(2, 1, len(w.ids))
        c = compact(w)
        self.assertEqual(c.gold, ((0, 0), (1, 2)))
        self.assertAlmostEqual(span_loss(a, b, [w]).item(),
                               span_loss(a[:, keep], b[:, keep], [c]).item(), places=6)

    def test_frozen_heads_write_independent_loadable_logits(self):
        training, output, sizes, order, width = read_inputs(self.path)
        n = sum(len(positions(w)) for w in training + output)
        matrix = np.random.default_rng(42).standard_normal((n, 8)).astype(np.float16)
        scores = []
        for seed in (17, 73):
            train_head(training, output, sizes, order, width, matrix, seed, "base", "inputs",
                       self.folder)
            run, splits = read_qa(self.folder / f"seed_{seed}", seed, order, sizes, width,
                                  inputs_sha256="inputs")
            self.assertEqual(run["training"], "frozen_v2_head")
            scores.append(splits["test"])
        self.assertFalse(np.array_equal(*scores))

    def test_average_before_decode_and_no_seller_or_label(self):
        windows = [sample(0)]
        a = np.array([[[0, 7, 0, 1, 50, 0], [0, 0, 7, 1, 50, 0]]], np.float32)
        b = np.array([[[0, 1, 0, 4, 50, 0], [0, 0, 1, 4, 50, 0]]], np.float32)
        rows = [row(), row(1, text="", target=NONE)]
        data = Candidates.build(rows, windows, {42: a, 17: b, 73: a})
        self.assertEqual(data.members[17][0][1], "20")
        self.assertEqual(first(data.groups)[0][1], "12,5к")
        self.assertFalse(data.groups[1])
        self.assertNotIn("30", data.table.texts)
        self.assertEqual(data.table.matrix[0, data.table.names.index("votes")], 2.)
        for r in rows:
            del r["target"]
            del r["chat_id"]
        other = Candidates.build(rows, windows, {42: a, 17: b, 73: a})
        np.testing.assert_array_equal(data.table.matrix, other.table.matrix)
        with self.assertRaises(ValueError):
            Candidates.build(rows, windows, {42: a, 17: b[:, :, :-1]})

    def test_penalty_and_empty_chat(self):
        table = Table(np.array([0, 0, 0]), ["12", "12 тыс.", "15"],
                      ["to_top", "same_digits_as_top", "digits"],
                      np.array([[0, 1, 2], [3, 1, 2], [4, 0, 2]]), 2)
        plain, adjusted = choices(table, np.array([-6., -4., -3.]))
        self.assertEqual(plain, ["15", NONE])
        self.assertEqual(adjusted, ["12 тыс.", NONE])
        self.assertEqual(choices(table, np.array([0., 1., 6.]))[1], ["15", NONE])
        self.assertEqual(replace([NONE, "8"], ["5", "12"]), [NONE, "12"])
        with self.assertRaises(ValueError):
            replace(["7"], [NONE])

    def test_oracle_only_changes_accepted_answers_with_gold_in_list(self):
        from types import SimpleNamespace

        rows = [row(i, target=t) for i, t in enumerate(["12", NONE, "12", "30"])]
        groups = [[SimpleNamespace(text=t) for t in ("20", "12")] for _ in rows]
        result = oracle(rows, groups, ["20", "20", NONE, "20"])
        self.assertEqual(result, metrics(rows, ["12", "20", NONE, "20"]))

    def test_folds_keep_whole_dialogues_together(self):
        rows = [row(i, target="12" if i % 2 else NONE) for i in range(80)]
        chat = np.repeat(np.arange(len(rows)), 2)
        table = Table(chat, ["12", "12 тыс."] * len(rows), ["to_top", "same_digits_as_top", "digits"],
                      np.column_stack((chat, np.ones_like(chat), np.full_like(chat, 2))), len(rows))

        class Check:
            def fit(self, x, y, group_id):
                self.seen = set(group_id)
                assert all(i % 2 for i in self.seen)
                np.testing.assert_array_equal(group_id, x[:, 0])

            def predict(self, x, **kwargs):
                assert self.seen.isdisjoint(x[:, 0])
                return np.zeros(len(x))

        with patch("ensemble.ranking.make_ranker", side_effect=lambda seed: Check()):
            models, (_, answers), n = fit(rows, table)
        self.assertEqual((len(models), n), (5, 40))
        self.assertEqual(answers, ["12"] * len(rows))

    def test_calibration_without_external_targets(self):
        rows = [row(i, target="12" if i % 2 else NONE) for i in range(80)]
        scores = np.asarray([3. if i % 2 else -3. for i in range(len(rows))])
        raw = [(s, "12") for s in scores]
        params, oof = learn_gate(rows, scores, raw)
        self.assertEqual(oof, [r.pop("target") for r in rows])
        self.assertEqual(apply_gate(rows, scores, raw, params), oof)

    def test_notebook_in_sync(self):
        root = Path(__file__).resolve().parents[1]
        cells = json.loads((root / "Avito_ruRoBERTa_v5.ipynb").read_text())["cells"]
        self.assertTrue(all(not c.get("outputs") and c.get("execution_count") is None for c in cells))
        sources = ["".join(c["source"]) for c in cells]
        paths = []
        for source in sources:
            if source.startswith("%%writefile "):
                command, body = source.split("\n", 1)
                path = command.split()[1]
                self.assertEqual(body.strip(), (root / path).read_text().strip())
                paths.append(path)
        self.assertIn("ensemble/train.py", paths)
        self.assertIn("qa/engine.py", paths)
        self.assertTrue({"fit_seed(17)", "fit_seed(73)"}.issubset(sources))
