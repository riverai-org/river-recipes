"""The recipe end to end on the toy backend: real gradients, real AdamW steps, and a census of what trained."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from helpers import fixture_records, toy_recipe

from phishing_detection_recipe import config
from phishing_detection_recipe.__main__ import main
from phishing_detection_recipe.backends import LocalToyBackend
from phishing_detection_recipe.dev import compare, read_dev
from phishing_detection_recipe.prompt import code_ids
from phishing_detection_recipe.schema import LABELS
from phishing_detection_recipe.toy import ToyModel
from phishing_detection_recipe.train import Run, decision_rows, records_for, steps_for


class ToyRunTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.train_records, self.dev_records, self.manifest = fixture_records(self.root / "records")

    def run_toy(self, recipe, name="run"):
        run = Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / name)
        return run.train(LocalToyBackend(recipe))

    def test_lora_trains_only_adapters_and_leaves_the_base_bit_identical(self):
        summary = self.run_toy(toy_recipe(steps=3))
        census = summary["census"]
        kinds = census["by_kind"]
        self.assertEqual(census["trainable_parameters"], kinds["lora_adapter"]["trainable"])
        self.assertLess(census["trainable_fraction"], 0.5)
        for kind in ("attention", "mlp_expert", "embedding", "output_head", "norm", "router"):
            self.assertEqual((kinds[kind]["trainable"], kinds[kind]["changed"]), (0, 0), kind)
        self.assertEqual(kinds["lora_adapter"]["changed"], kinds["lora_adapter"]["trainable"])
        self.assertEqual((census["frozen_tensors_changed"], census["trainable_tensors_unchanged"]), ([], []))

    def test_a_fresh_adapter_is_a_no_op(self):
        backend = LocalToyBackend(toy_recipe(steps=1))
        reference = ToyModel(backend.tokenizer.vocab_size, seed=backend.model_seed)  # the same base, no adapter
        ids = backend.torch.arange(20)
        self.assertTrue(backend.torch.allclose(reference(ids), backend.model(ids), atol=1e-6))

    def test_training_descends_the_loss_on_fixed_rows(self):
        rate = 5e-3
        recipe = toy_recipe(learning_rate=rate)
        backend = LocalToyBackend(recipe)
        rows, stats = decision_rows(
            self.train_records[:8], tokenizer=backend.tokenizer, code_ids=code_ids(backend.tokenizer), recipe=recipe
        )
        self.assertEqual((stats["pages"], stats["skipped_too_long"]), (8, 0))
        results = []
        for _ in range(25):
            results.append(backend.forward_backward(rows))
            self.assertGreater(backend.optim_step(lr=rate), 0.0)
        self.assertLess(results[-1].loss, 0.6 * results[0].loss)
        self.assertGreater(results[-1].metrics["option_mass"], results[0].metrics["option_mass"])

    def test_a_row_ends_with_the_gold_code_and_weighs_one_page_of_the_step(self):
        recipe = toy_recipe()
        backend = LocalToyBackend(recipe)
        codes = code_ids(backend.tokenizer)
        rows, stats = decision_rows(self.train_records[:8], tokenizer=backend.tokenizer, code_ids=codes, recipe=recipe)
        self.assertEqual(stats["tokens"], sum(len(row["input_ids"]) for row in rows))
        for row, record in zip(rows, self.train_records[:8], strict=True):
            self.assertEqual(row["input_ids"][-1], codes[LABELS.index(record.label)])
            self.assertEqual(float(row["loss_data"]["denominator"].sum()), 8.0)
            self.assertEqual(float(row["loss_data"]["weight"].sum()), 1.0)

    def test_a_page_over_the_limit_is_skipped_and_counted_never_cut(self):
        recipe = toy_recipe()
        recipe = dataclasses.replace(recipe, training=dataclasses.replace(recipe.training, max_tokens=10))
        backend = LocalToyBackend(recipe)
        rows, stats = decision_rows(
            self.train_records[:8], tokenizer=backend.tokenizer, code_ids=code_ids(backend.tokenizer), recipe=recipe
        )
        self.assertEqual((rows, stats["pages"], stats["skipped_too_long"]), ([], 0, 8))
        run = Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "none")
        with self.assertRaisesRegex(RuntimeError, "none of the batch's pages can be trained"):
            run.train(backend)

    def test_the_order_of_pages_is_fixed_by_the_data_seed_and_the_last_step_wraps(self):
        recipe = toy_recipe()
        first = Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "a").train_records
        again = Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "b").train_records
        self.assertEqual(first, again)
        self.assertNotEqual([record.id for record in first], [record.id for record in self.train_records])
        other = dataclasses.replace(recipe, training=dataclasses.replace(recipe.training, data_seed=7))
        self.assertNotEqual(
            first, Run(other, self.train_records, self.dev_records, self.manifest, self.root / "c").train_records
        )
        full = dataclasses.replace(recipe, training=dataclasses.replace(recipe.training, max_steps=0, batch_size=16))
        self.assertEqual(steps_for(36, full), 3)
        wrapped = records_for(first, 2, 16)
        self.assertEqual(wrapped, first[32:] + first[:12])
        with self.assertRaises(ValueError):
            records_for(first[:4], 0, 16)

    def test_the_dev_read_reports_each_class_and_does_not_train(self):
        recipe = toy_recipe()
        backend = LocalToyBackend(recipe)
        codes = code_ids(backend.tokenizer)
        result = read_dev(backend, self.dev_records, codes, max_tokens=8192, rows_per_call=2)
        overall = result["overall"]
        self.assertEqual(overall["n"], len(self.dev_records))
        self.assertEqual(set(result["by_class"]), set(LABELS))
        self.assertEqual(sum(entry["n"] for entry in result["by_class"].values()), overall["n"])
        self.assertAlmostEqual(
            overall["balanced_accuracy"], sum(entry["accuracy"] for entry in result["by_class"].values()) / 2
        )
        self.assertEqual(overall["skipped_too_long"], 0)
        trainable = [name for name, parameter in backend.model.named_parameters() if parameter.requires_grad]
        self.assertEqual(backend.census()["trainable_tensors_unchanged"], trainable)
        again = read_dev(backend, self.dev_records, codes, max_tokens=8192, rows_per_call=64)
        self.assertAlmostEqual(again["overall"]["nll"], overall["nll"], places=5)  # the call size changes nothing

    def test_a_finished_run_compares_the_first_dev_read_with_the_last(self):
        summary = self.run_toy(toy_recipe(steps=2, learning_rate=5e-3))
        self.assertEqual(sorted(summary["evaluations"]), ["0", "2"])
        self.assertEqual((summary["optimizer_steps"], summary["pages"], summary["skipped_too_long"]), (2, 16, 0))
        comparison = summary["comparison"]
        self.assertEqual(set(comparison["by_class"]), set(LABELS))
        self.assertEqual(comparison["overall"]["n"], 8)
        first = json.loads((self.root / "run" / "eval" / "step-000000" / "summary.json").read_text())
        last = json.loads((self.root / "run" / "eval" / "step-000002" / "summary.json").read_text())
        self.assertEqual(compare(first, last)["overall"]["decision_nll"], comparison["overall"]["decision_nll"])
        changed = {**last, "evaluated": {**last["evaluated"], "max_tokens": 1}}
        with self.assertRaisesRegex(ValueError, "max_tokens"):
            compare(first, changed)

    def test_a_run_directory_refuses_other_records_or_another_recipe(self):
        recipe = toy_recipe(steps=1)
        self.run_toy(recipe)
        other = dataclasses.replace(recipe, training=dataclasses.replace(recipe.training, learning_rate=3e-3))
        with self.assertRaisesRegex(RuntimeError, "different recipe"):
            self.run_toy(other)
        manifest = json.loads(json.dumps(self.manifest))
        manifest["files"]["train.jsonl.gz"]["sha256"] = "0" * 64
        run = Run(recipe, self.train_records, self.dev_records, manifest, self.root / "run")
        with self.assertRaisesRegex(RuntimeError, "different records"):
            run.train(LocalToyBackend(recipe))

    def test_smoke_trains_and_evaluates_on_generated_pages(self):
        out = self.root / "smoke"
        self.assertEqual(main(["smoke", "--recipe", "qwen3.8-27b", "--steps", "2", "--out", str(out)]), 0)
        self.assertTrue((out / "run" / "training-complete.json").is_file())
        results = json.loads((out / "run" / "evaluation" / "results.json").read_text())
        self.assertEqual(results["pages"], {"benign": 12, "phish": 6})
        self.assertTrue(json.loads((out / "fixture-records" / "manifest.json").read_text())["fixture"])

    def test_plan_prints_the_resolved_recipe(self):
        self.assertEqual(config.load("qwen3.8-27b").as_dict()["training"]["batch_size"], 16)
        self.assertEqual(main(["plan", "--recipe", "qwen3.8-27b"]), 0)


if __name__ == "__main__":
    unittest.main()
