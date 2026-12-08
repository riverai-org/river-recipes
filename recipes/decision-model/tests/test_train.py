"""The recipe end to end on the toy backend: real gradients, real AdamW steps, and a census of what trained."""

import dataclasses
import json
import math
import re
import shlex
import tempfile
import unittest
from pathlib import Path

from helpers import fixture_mix, toy_recipe

from decision_model_recipe import config
from decision_model_recipe.__main__ import build_parser, main
from decision_model_recipe.backends import LocalToyBackend
from decision_model_recipe.evaluate import evaluate
from decision_model_recipe.prompt import option_codes
from decision_model_recipe.toy import ToyModel
from decision_model_recipe.train import Run, decision_groups, records_for, steps_for


def sorted_trainable(backend):
    """Every trainable tensor's name, in the order the census lists them."""
    return [name for name, parameter in backend.model.named_parameters() if parameter.requires_grad]


class ToyRunTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.train_records, self.dev_records, self.manifest = fixture_mix(self.root / "mix")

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

    def test_a_fresh_adapter_is_a_no_op_and_its_first_step_moves_only_b(self):
        recipe = toy_recipe(steps=1)
        backend = LocalToyBackend(recipe)
        reference = ToyModel(backend.tokenizer.vocab_size, seed=backend.model_seed)  # the same base, no adapter
        ids = backend.torch.arange(20)
        self.assertTrue(backend.torch.allclose(reference(ids), backend.model(ids), atol=1e-6))
        Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "one").train(backend)
        unchanged = backend.census()["trainable_tensors_unchanged"]
        self.assertTrue(
            unchanged and all(name.endswith("lora_a") for name in unchanged)
        )  # B is zero, so A has no gradient yet

    def test_lora_targets_follow_the_recipe(self):
        def trainable(**lora):
            recipe = toy_recipe()
            backend = LocalToyBackend(dataclasses.replace(recipe, lora=dataclasses.replace(recipe.lora, **lora)))
            return {name for name, parameter in backend.model.named_parameters() if parameter.requires_grad}

        self.assertTrue(all("attn_" in name for name in trainable(train_mlp=False)))
        self.assertTrue(all("expert_" in name for name in trainable(train_attn=False)))
        self.assertTrue(any(name.startswith("head.") for name in trainable(train_unembed=True)))
        self.assertFalse(any(name.startswith("head.") for name in trainable()))
        small, large = (
            LocalToyBackend(toy_recipe(lora=dataclasses.replace(toy_recipe().lora, rank=rank))).census()[
                "trainable_parameters"
            ]
            for rank in (4, 8)
        )
        self.assertEqual(large, 2 * small)

    def test_training_descends_the_loss_on_fixed_rows(self):
        rate = 5e-3
        recipe = toy_recipe(learning_rate=rate)
        backend = LocalToyBackend(recipe)
        codes, code_ids = option_codes(backend.tokenizer)
        groups, _ = decision_groups(
            self.train_records[:8], 0, tokenizer=backend.tokenizer, codes=codes, code_ids=code_ids, recipe=recipe
        )
        results = []
        for _ in range(25):
            results.append(backend.forward_backward(groups))
            self.assertGreater(backend.optim_step(lr=rate), 0.0)
        self.assertLess(results[-1].loss, 0.6 * results[0].loss)
        self.assertTrue(all(result.rows == 8 for result in results))
        self.assertGreater(results[-1].metrics["option_mass"], results[0].metrics["option_mass"])
        self.assertGreaterEqual(results[-1].metrics["accuracy"], results[0].metrics["accuracy"])

    def test_the_evaluation_matches_the_loss_without_smoothing_and_does_not_train(self):
        recipe = toy_recipe()
        backend = LocalToyBackend(recipe)
        codes, code_ids = option_codes(backend.tokenizer)
        result = evaluate(backend, self.dev_records, codes, code_ids, max_tokens=8192, rows_per_call=3, seed=0)
        overall = result["overall"]
        self.assertEqual(overall["n"], len(self.dev_records))
        self.assertEqual(sum(entry["n"] for entry in result["by_source"].values()), overall["n"])
        self.assertTrue(0.0 <= overall["accuracy"] <= 1.0 and overall["nll"] > 0.0)
        self.assertAlmostEqual(overall["gold_probability"], math.exp(-overall["nll"]), delta=0.2)
        self.assertEqual((overall["skipped_too_long"], overall["skipped_unlabelled"]), (0, 0))
        # The chance level is the mean of one over the option count, and skill is accuracy rescaled against it.
        chance = sum(1 / len(r.questions["q"].option_keys()) for r in self.dev_records) / len(self.dev_records)
        self.assertAlmostEqual(overall["chance"], chance)
        self.assertAlmostEqual(overall["skill"], max(0.0, (overall["accuracy"] - chance) / (1 - chance)))
        self.assertEqual(backend.census()["trainable_tensors_unchanged"], sorted_trainable(backend))
        again = evaluate(backend, self.dev_records, codes, code_ids, max_tokens=8192, rows_per_call=64, seed=0)
        self.assertAlmostEqual(again["overall"]["nll"], overall["nll"], places=5)  # the call size changes nothing

    def test_an_evaluation_keeps_every_calls_sums_in_a_fixed_order(self):
        backend = LocalToyBackend(toy_recipe())
        codes, code_ids = option_codes(backend.tokenizer)
        first, second = (
            evaluate(backend, self.dev_records, codes, code_ids, max_tokens=8192, rows_per_call=2, seed=0)
            for _ in range(2)
        )
        self.assertEqual(first, second)
        for entry in first["by_source"].values():
            self.assertEqual(sum(call["n"] for call in entry["calls"]), entry["n"])
            self.assertTrue(all(call["n"] <= 2 for call in entry["calls"]))
            self.assertAlmostEqual(sum(call["accuracy"] for call in entry["calls"]) / entry["n"], entry["accuracy"])

    def test_a_finished_run_compares_the_untrained_model_with_the_trained_one(self):
        recipe = toy_recipe(steps=3, learning_rate=5e-3)
        recipe = dataclasses.replace(recipe, evaluation=dataclasses.replace(recipe.evaluation, rows_per_call=1))
        summary = self.run_toy(recipe)
        overall = summary["comparison"]["overall"]
        self.assertEqual(overall["n"], 8)
        for metric, name in (("accuracy", "accuracy"), ("decision_nll", "nll")):
            entry = overall[metric]
            self.assertAlmostEqual(entry["before"], summary["evaluations"]["0"][name])
            self.assertAlmostEqual(entry["after"], summary["evaluations"]["3"][name])
            self.assertAlmostEqual(entry["change"], entry["after"] - entry["before"])
        self.assertNotEqual(overall["decision_nll"]["change"], 0.0)
        self.assertEqual(set(summary["comparison"]["by_source"]), {"smoke-fixture"})

    def test_run_directory_records_plan_steps_evaluations_and_resumes(self):
        recipe = toy_recipe(steps=2)
        run = Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "run")
        summary = run.train(LocalToyBackend(recipe))
        plan = json.loads((run.run_dir / "plan.json").read_text())
        self.assertEqual(plan["identity"]["recipe"]["lora"]["rank"], 32)
        self.assertTrue(plan["identity"]["mix"]["fixture"])
        self.assertNotIn("save_steps", plan["identity"]["recipe"]["training"])
        self.assertEqual(len(plan["environment"]["package"]["sha256"]), 64)
        self.assertEqual(json.loads((run.run_dir / "state.json").read_text())["next_step"], 2)
        for step in (0, 2):
            evaluation = json.loads((run.run_dir / "eval" / f"step-{step:06d}" / "summary.json").read_text())
            self.assertEqual(evaluation["overall"]["n"], 8)
        self.assertEqual(sorted(summary["evaluations"]), ["0", "2"])
        self.assertEqual(json.loads((run.run_dir / "training-complete.json").read_text()), summary)
        Run(recipe, self.train_records, self.dev_records, self.manifest, self.root / "run").train(
            LocalToyBackend(recipe)
        )  # nothing left to do
        self.assertEqual(len((run.run_dir / "steps.jsonl").read_text().splitlines()), 2)
        other = toy_recipe(steps=2, learning_rate=1e-3)
        with self.assertRaisesRegex(RuntimeError, "different recipe"):
            Run(other, self.train_records, self.dev_records, self.manifest, self.root / "run").train(
                LocalToyBackend(other)
            )

    def test_a_non_finite_loss_stops_the_run_before_it_saves(self):
        recipe = toy_recipe(steps=2, learning_rate=1e30)
        run = Run(recipe, self.train_records, [], self.manifest, self.root / "diverged")
        with self.assertRaises(RuntimeError):
            run.train(LocalToyBackend(recipe))
        self.assertFalse((run.run_dir / "state.json").exists())

    def test_a_batch_with_nothing_to_train_is_an_error_not_a_finished_run(self):
        recipe = toy_recipe(steps=2)
        recipe = dataclasses.replace(
            recipe, training=dataclasses.replace(recipe.training, max_tokens=16)
        )  # every prompt is longer
        run = Run(recipe, self.train_records, [], self.manifest, self.root / "too-long")
        with self.assertRaisesRegex(RuntimeError, "none of the batch's questions can be trained"):
            run.train(LocalToyBackend(recipe))
        self.assertFalse((run.run_dir / "training-complete.json").exists())
        self.assertFalse((run.run_dir / "state.json").exists())

    def test_a_finished_run_counts_what_it_trained_and_what_it_skipped(self):
        recipe = toy_recipe(steps=2)
        recipe = dataclasses.replace(
            recipe, training=dataclasses.replace(recipe.training, max_tokens=420)
        )  # the longest prompts are skipped
        summary = Run(recipe, self.train_records, [], self.manifest, self.root / "partial").train(
            LocalToyBackend(recipe)
        )
        self.assertEqual(summary["optimizer_steps"], 2)
        self.assertGreater(summary["skipped_too_long"], 0)
        self.assertEqual(summary["questions"] + summary["skipped_too_long"], 16)

    def test_fewer_records_than_one_batch_is_refused(self):
        recipe = toy_recipe()
        with self.assertRaisesRegex(ValueError, "fewer than one batch"):
            Run(recipe, self.train_records[:3], [], self.manifest, self.root / "tiny")
        with self.assertRaisesRegex(ValueError, "cannot fill a batch"):
            records_for(self.train_records[:3], 0, 8)


class BatchTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.train_records, _, self.manifest = fixture_mix(self.root / "mix")
        self.recipe = toy_recipe()
        self.backend = LocalToyBackend(self.recipe)
        self.codes, self.code_ids = option_codes(self.backend.tokenizer)

    def groups(self, records, step=0, recipe=None):
        return decision_groups(
            records,
            step,
            tokenizer=self.backend.tokenizer,
            codes=self.codes,
            code_ids=self.code_ids,
            recipe=recipe or self.recipe,
        )

    def test_rows_are_grouped_by_width_and_share_the_step_denominator(self):
        groups, stats = self.groups(self.train_records[:16])
        self.assertEqual([width for width, _ in groups], [8, 16])
        rows = [row for _, group in groups for row in group]
        self.assertEqual((len(rows), stats["questions"]), (16, 16))
        for row in rows:
            data = row["loss_data"]
            self.assertEqual(float(data["denominator"].sum()), 16.0)
            self.assertEqual(float(data["weight"].sum()), 1.0)
            options = int(data["candidate_mask"][-2].sum())
            self.assertIn(row["input_ids"][-1], data["candidates"][-2][:options].tolist())
            self.assertTrue((data["gold"] == row["input_ids"][-1]).all())  # the answer token is the gold code

    def test_long_questions_are_skipped_and_counted(self):
        tight = dataclasses.replace(self.recipe, training=dataclasses.replace(self.recipe.training, max_tokens=420))
        _, stats = self.groups(self.train_records[:16], recipe=tight)
        self.assertGreater(stats["skipped_too_long"], 0)
        self.assertEqual(stats["questions"] + stats["skipped_too_long"], 16)

    def test_order_wraps_and_steps_follow_epochs_or_max_steps(self):
        self.assertEqual(
            [r.id for r in records_for(self.train_records[:10], 1, 8)],
            [r.id for r in self.train_records[8:10] + self.train_records[:6]],
        )
        self.assertTrue(
            all(
                len(records_for(self.train_records[: 8 + extra], step, 8)) == 8
                for extra in range(9)
                for step in range(5)
            )
        )
        full = dataclasses.replace(
            self.recipe, training=dataclasses.replace(self.recipe.training, max_steps=0, num_train_epochs=2)
        )
        self.assertEqual((steps_for(20, full), steps_for(20, self.recipe)), (6, 2))


class CommandLineTest(unittest.TestCase):
    def test_smoke_runs_every_preset_and_plan_prints_one(self):
        for preset in ("qwen3.6-35b-a3b", "qwen3.8-27b"):
            with self.subTest(preset=preset):
                self.assertEqual(main(["smoke", "--recipe", preset, "--steps", "2"]), 0)
        self.assertEqual(main(["plan", "--recipe", "qwen3.8-27b"]), 0)

    def test_every_command_the_readme_and_the_guide_show_is_one_the_parser_accepts(self):
        root = Path(__file__).resolve().parents[1]
        for name, at_least in (("README.md", 7), ("GUIDE.md", 8)):
            text = (root / name).read_text(encoding="utf-8")
            commands = [
                line.split("python -m decision_model_recipe", 1)[1].split(" #")[0]
                for block in re.findall(r"```bash\n(.*?)\n```", text, re.DOTALL)
                for line in block.replace("\\\n", " ").splitlines()
                if "python -m decision_model_recipe" in line
            ]
            self.assertGreaterEqual(len(commands), at_least, name)
            for command in commands:
                with self.subTest(document=name, command=command):
                    arguments = build_parser().parse_args(shlex.split(command))
                    if hasattr(arguments, "overrides"):
                        config.load(arguments.recipe, arguments.overrides)  # the preset and every --set are real


if __name__ == "__main__":
    unittest.main()
