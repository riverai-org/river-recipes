import tempfile
import unittest
from pathlib import Path

from phishing_detection_recipe import config
from phishing_detection_recipe.schedule import lr_at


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
    def test_the_preset_is_a_lora_recipe_with_a_pinned_tokenizer(self):
        self.assertEqual(config.presets(), ["qwen3.8-27b"])
        resolved = config.load("qwen3.8-27b").as_dict()
        self.assertEqual(resolved["lora"]["rank"], 32)
        self.assertEqual(resolved["model"]["name"], "Qwen/Qwen3.8-27B-FP8")
        self.assertTrue(resolved["model"]["tokenizer_revision"])

    def test_the_settings_the_protocol_fixes_are_the_defaults(self):
        recipe = config.load("qwen3.8-27b")
        t, o = recipe.training, recipe.objective
        self.assertEqual((t.seed, t.data_seed, t.batch_size, t.num_train_epochs, t.max_tokens), (42, 42, 16, 1, 8192))
        self.assertEqual((t.learning_rate, t.warmup_steps, t.min_lr_ratio, t.max_grad_norm), (1e-4, 30, 0.1, 1.0))
        self.assertEqual((o.normalise_over, o.label_smoothing), ("vocabulary", 0.0))
        self.assertEqual(
            config.quotas(recipe),
            {
                "train": {"benign": 6400, "phish": 3200},
                "dev": {"benign": 600, "phish": 300},
                "threshold": {"benign": 2000, "phish": 1000},
                "test": {"benign": 6000, "phish": 3000},
            },
        )

    def test_overrides(self):
        recipe = config.load("qwen3.8-27b", ["training.batch_size=32", "lora.rank=8", "data.train_phish=10"])
        self.assertEqual((recipe.training.batch_size, recipe.lora.rank, recipe.data.train_phish), (32, 8, 10))
        with self.assertRaises(ValueError):
            config.load("qwen3.8-27b", ["training.batchsize=32"])
        with self.assertRaises(ValueError):
            config.load("qwen3.8-27b", ["training.batch_size=true"])

    def test_an_unknown_section_or_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown section"):
            config.load("qwen3.8-27b", ["extras.enabled=true"])
        with self.assertRaisesRegex(ValueError, "unknown key"):
            config.load("qwen3.8-27b", ["model.flavour='plain'"])

    def test_invalid_values_are_rejected(self):
        for override in (
            "training.learning_rate=0",
            "objective.label_smoothing=1.0",
            "objective.normalise_over='choices'",
            "lora.rank=0",
            "evaluation.score_rows_per_call=15",  # a score call holds at most fourteen pages
            "evaluation.score_rows_per_call=0",
            "training.rows_per_call=0",
            "data.test_benign=-1",
        ):
            with self.subTest(override=override), self.assertRaises(ValueError):
                config.load("qwen3.8-27b", [override])

    def test_a_recipe_file_is_loaded_by_path(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "mine.toml"
            path.write_text('[model]\nname = "example/model"\n[training]\nlearning_rate = 1e-6\n')
            self.assertEqual(config.load(path).training.learning_rate, 1e-6)
        with self.assertRaises(FileNotFoundError):
            config.load("no-such-preset")

    def test_the_api_key_is_only_sent_over_https_or_to_loopback(self):
        self.assertEqual(
            config.endpoint_arguments("https://api.river.ai"),
            {"endpoint": "api.river.ai", "port": 443, "use_ssl": True},
        )
        self.assertEqual(
            config.endpoint_arguments("http://localhost:8080"),
            {"endpoint": "localhost", "port": 8080, "use_ssl": False},
        )
        for url in ("http://api.river.ai", "http://198.51.100.7:8080", "api.river.ai", "ftp://api.river.ai"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                config.endpoint_arguments(url)


if __name__ == "__main__":
    unittest.main()
