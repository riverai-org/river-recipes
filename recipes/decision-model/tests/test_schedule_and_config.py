import dataclasses
import tempfile
import unittest
from pathlib import Path

from decision_model_recipe import config
from decision_model_recipe.schedule import lr_at


class ScheduleTest(unittest.TestCase):
    def test_warmup_reaches_peak_then_cosine_decays_to_the_floor(self):
        rate = lambda step: lr_at(step, total_steps=100, peak=1.0, warmup_steps=10, min_lr_ratio=0.1)
        self.assertAlmostEqual(rate(0), 0.1)
        self.assertAlmostEqual(rate(9), 1.0)
        self.assertAlmostEqual(rate(10), 1.0)
        self.assertAlmostEqual(rate(55), 0.55)
        self.assertAlmostEqual(rate(100), 0.1)
        self.assertTrue(all(rate(step) >= rate(step + 1) for step in range(10, 100)))

    def test_constant_schedule_and_unknown_schedule(self):
        self.assertEqual(
            lr_at(50, total_steps=100, peak=2.0, warmup_steps=10, min_lr_ratio=0.1, schedule="constant"), 2.0
        )
        with self.assertRaises(ValueError):
            lr_at(0, total_steps=1, peak=1.0, warmup_steps=0, min_lr_ratio=0.1, schedule="linear")


class ConfigTest(unittest.TestCase):
    def test_every_preset_loads_a_lora_recipe_with_a_pinned_tokenizer(self):
        self.assertEqual(config.presets(), ["qwen3.6-35b-a3b", "qwen3.8-27b"])
        for name in config.presets():
            with self.subTest(preset=name):
                resolved = config.load(name).as_dict()
                self.assertEqual(resolved["lora"]["rank"], 32)
                self.assertTrue(resolved["model"]["name"].endswith("-FP8"))
                self.assertTrue(resolved["model"]["tokenizer_revision"])

    def test_the_presets_differ_only_in_the_model(self):
        first, second = (config.load(name) for name in config.presets())
        self.assertNotEqual(first.model, second.model)
        self.assertEqual(dataclasses.replace(first, model=second.model), second)

    def test_overrides(self):
        recipe = config.load("qwen3.8-27b", ["training.batch_size=32", "lora.rank=8"])
        self.assertEqual((recipe.training.batch_size, recipe.lora.rank), (32, 8))
        with self.assertRaises(ValueError):
            config.load("qwen3.8-27b", ["training.batchsize=32"])
        with self.assertRaises(ValueError):
            config.load("qwen3.8-27b", ["training.batch_size=true"])

    def test_the_objective_normalises_over_the_vocabulary_unless_a_recipe_asks_for_the_options(self):
        for preset in config.presets():
            self.assertEqual(config.load(preset).objective.normalise_over, "vocabulary")
        recipe = config.load("qwen3.8-27b", ["objective.normalise_over='options'"])
        self.assertEqual(recipe.objective.normalise_over, "options")
        with self.assertRaisesRegex(ValueError, "normalise_over"):
            config.load("qwen3.8-27b", ["objective.normalise_over='choices'"])

    def test_an_unknown_section_or_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown section"):
            config.load("qwen3.6-35b-a3b", ["extras.enabled=true"])
        with self.assertRaisesRegex(ValueError, "unknown key"):
            config.load("qwen3.6-35b-a3b", ["model.flavour='plain'"])

    def test_invalid_values_are_rejected(self):
        for override in (
            "training.learning_rate=0",
            "objective.label_smoothing=1.0",
            "objective.unknown_setting=0.3",  # not a setting of this recipe
            "lora.rank=0",
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                config.load("qwen3.6-35b-a3b", [override.replace("'", "")])

    def test_a_recipe_file_is_loaded_by_path(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "mine.toml"
            path.write_text('[model]\nname = "example/model"\n[training]\nlearning_rate = 1e-6\n')
            self.assertEqual(config.load(path).training.learning_rate, 1e-6)
        with self.assertRaises(FileNotFoundError):
            config.load("no-such-preset")


if __name__ == "__main__":
    unittest.main()
