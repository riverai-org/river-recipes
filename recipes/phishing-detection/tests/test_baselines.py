"""The two baselines that use no model, on generated records."""

import unittest

import numpy as np

from phishing_detection_recipe import metrics
from phishing_detection_recipe.baselines import Baselines, direction, has_no_text, token_counts
from phishing_detection_recipe.page import extract
from phishing_detection_recipe.schema import BENIGN, PHISH, Record
from phishing_detection_recipe.toy import ToyTokenizer


def record(index: int, label: str, words: int) -> Record:
    """A generated record whose text is ``words`` words long; none at all gives a page without text."""
    html = f"<html><body><p>{'pear ' * words}</p><script>draw()</script></body></html>"
    state = extract(f"https://site-{index}.example.com/", html).state()
    return Record(id=f"r{index:04d}", label=label, state=state, source="generated")


def records(start: int, benign_words, phish_words) -> list[Record]:
    made = [record(start + n, BENIGN, words) for n, words in enumerate(benign_words)]
    return made + [record(start + 500 + n, PHISH, words) for n, words in enumerate(phish_words)]


class BaselinesTest(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ToyTokenizer()
        self.train = records(0, range(40, 80), range(20))  # phishing pages are the short ones
        self.threshold = records(1000, range(30, 130), range(10))
        self.test = records(2000, [20, 35, 50, 90, 0, 5], [0, 0, 3, 10, 60])
        self.baselines = Baselines(self.tokenizer, self.train, self.threshold)
        self.model = {BENIGN: np.linspace(-3, -0.5, 6), PHISH: np.linspace(0, 3, 5)}  # a model that ranks perfectly
        self.model_cuts = dict.fromkeys(metrics.TARGETS, 0.0)

    def test_the_direction_of_the_length_score_comes_from_the_training_records_only(self):
        self.assertEqual(self.baselines.direction["sign"], -1)
        self.assertEqual(self.baselines.direction["meaning"], "a shorter record is more likely phishing")
        medians = self.baselines.direction["train_median_tokens"]
        self.assertLess(medians[PHISH], medians[BENIGN])
        swapped = [
            Record(id=r.id, label=PHISH if r.label == BENIGN else BENIGN, state=r.state, source=r.source)
            for r in self.train
        ]
        self.assertEqual(direction(swapped, token_counts(self.tokenizer, swapped))["sign"], 1)
        # Test records play no part: the same training records give the same direction and thresholds.
        again = Baselines(self.tokenizer, self.train, self.threshold)
        self.assertEqual((again.direction, again.cuts), (self.baselines.direction, self.baselines.cuts))

    def test_the_length_score_is_the_signed_token_count_with_thresholds_from_benign_threshold_pages(self):
        counts = token_counts(self.tokenizer, self.threshold)
        benign = np.array([-counts[r.id] for r in self.threshold if r.label == BENIGN], dtype=float)
        for target in metrics.TARGETS:
            self.assertEqual(self.baselines.cuts[target], metrics.threshold(benign, target))
        report = self.baselines.report(self.test, self.model, self.model_cuts)["length"]
        test_counts = token_counts(self.tokenizer, self.test)
        test_benign = np.array([-test_counts[r.id] for r in self.test if r.label == BENIGN], dtype=float)
        test_phish = np.array([-test_counts[r.id] for r in self.test if r.label == PHISH], dtype=float)
        self.assertAlmostEqual(report["auc"]["value"], metrics.auc(test_benign, test_phish))
        for target, entry in report["targets"].items():
            cut = self.baselines.cuts[float(target)]
            self.assertEqual(entry["caught"]["pages"], int((test_phish > cut).sum()))
            self.assertEqual(entry["false_alarms"]["pages"], int((test_benign > cut).sum()))
        self.assertGreater(report["targets"]["0.05"]["false_alarms"]["pages"], 0)  # short benign pages are flagged

    def test_a_page_without_text_is_flagged_and_nothing_is_fitted(self):
        self.assertTrue(has_no_text(record(1, PHISH, 0)))
        self.assertFalse(has_no_text(record(2, PHISH, 1)))
        report = self.baselines.report(self.test, self.model, self.model_cuts)["no_text"]
        self.assertEqual((report["caught"]["pages"], report["caught"]["value"]), (2, 2 / 5))
        self.assertEqual((report["false_alarms"]["pages"], report["false_alarms"]["value"]), (1, 1 / 6))

    def test_the_models_margin_is_its_number_minus_the_length_baselines_on_the_same_pages(self):
        report = self.baselines.report(self.test, self.model, self.model_cuts)
        margin, length = report["model_minus_length"], report["length"]
        self.assertAlmostEqual(margin["auc"]["value"], 1.0 - length["auc"]["value"])
        self.assertAlmostEqual(
            margin["caught@0.01"]["value"], 4 / 5 - length["targets"]["0.01"]["caught"]["value"]
        )  # the model flags scores above zero: four of the five phishing pages
        low, high = margin["auc"]["interval_95"]
        self.assertLessEqual(low, margin["auc"]["value"])
        self.assertGreaterEqual(high, margin["auc"]["value"])


if __name__ == "__main__":
    unittest.main()
