"""The reported numbers against brute-force definitions."""

import itertools
import math
import unittest

import numpy as np

from phishing_detection_recipe import metrics


def brute_auc(benign, phish):
    pairs = list(itertools.product(phish, benign))
    return sum(1.0 if p > b else 0.5 if p == b else 0.0 for p, b in pairs) / len(pairs)


class AucTest(unittest.TestCase):
    def test_the_area_is_the_share_of_pairs_ranked_right_with_ties_counting_half(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            benign = np.round(rng.normal(0, 1, 37), 1)  # rounding makes ties
            phish = np.round(rng.normal(1, 1, 23), 1)
            self.assertAlmostEqual(metrics.auc(benign, phish), brute_auc(benign, phish), places=12)
        self.assertEqual(metrics.auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])), 1.0)
        self.assertEqual(metrics.auc(np.array([1.0, 1.0]), np.array([1.0])), 0.5)

    def test_a_page_without_a_usable_score_ranks_below_every_other(self):
        scores = metrics.usable([0.5, None, float("nan"), float("inf"), -3.0])
        self.assertEqual(scores.tolist(), [0.5, -math.inf, -math.inf, -math.inf, -3.0])
        self.assertEqual(metrics.auc(np.array([-10.0]), metrics.usable([None])), 0.0)

    def test_both_classes_are_needed(self):
        with self.assertRaises(ValueError):
            metrics.auc(np.array([]), np.array([1.0]))


class ThresholdTest(unittest.TestCase):
    def test_the_threshold_is_the_lowest_score_that_keeps_false_alarms_within_the_target(self):
        rng = np.random.default_rng(2)
        for _ in range(50):
            benign = np.round(rng.normal(0, 1, 200), 1)
            for target in (0.01, 0.02, 0.05, 0.5):
                cut = metrics.threshold(benign, target)
                allowed = math.floor(target * len(benign) + 1e-9)
                self.assertLessEqual(int((benign > cut).sum()), allowed)
                self.assertIn(cut, benign)
                lower = benign[benign < cut]
                if len(lower):  # the next lower observed score would flag too many
                    self.assertGreater(int((benign > lower.max()).sum()), allowed)

    def test_a_target_of_one_percent_of_two_thousand_allows_twenty_pages(self):
        benign = np.arange(2000, dtype=float)
        cut = metrics.threshold(benign, 0.01)
        self.assertEqual((cut, int((benign > cut).sum())), (1979.0, 20))

    def test_scores_tied_with_the_threshold_are_not_flagged(self):
        benign = np.array([0.0] * 95 + [5.0] * 5)
        cut = metrics.threshold(benign, 0.02)  # two pages allowed, five tie at the top
        self.assertEqual((cut, metrics.flagged(benign, cut)), (5.0, 0.0))

    def test_too_few_pages_for_a_target_allow_no_false_alarm(self):
        benign = np.array([1.0, 2.0, 3.0])
        self.assertEqual(metrics.threshold(benign, 0.01), 3.0)
        with self.assertRaises(ValueError):
            metrics.threshold(np.array([]), 0.01)


class PrecisionTest(unittest.TestCase):
    def test_precision_weighs_the_two_rates_by_the_base_rate(self):
        # Of 100,000 pages at a 0.1% base rate, 100 are phishing: 90 caught, and 1% of 99,900 benign pages flagged.
        self.assertAlmostEqual(metrics.precision(0.9, 0.01, 0.001), 90 / (90 + 999))
        self.assertEqual(metrics.precision(0.5, 0.0, 0.01), 1.0)
        self.assertIsNone(metrics.precision(0.0, 0.0, 0.01))

    def test_a_low_base_rate_makes_most_flags_false_even_for_a_good_detector(self):
        self.assertLess(metrics.precision(0.95, 0.01, 0.0005), 0.05)


class MeasureTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3)
        self.benign, self.phish = rng.normal(0, 1, 400), rng.normal(2, 1, 200)
        self.cuts = {target: metrics.threshold(rng.normal(0, 1, 300), target) for target in metrics.TARGETS}

    def test_every_number_is_reported_with_its_cost_and_an_interval(self):
        report = metrics.measure(self.benign, self.phish, self.cuts)
        self.assertEqual(report["pages"], {"benign": 400, "phish": 200})
        self.assertAlmostEqual(report["auc"]["value"], brute_auc(self.benign, self.phish), places=12)
        self.assertEqual(list(report["targets"]), [str(target) for target in metrics.TARGETS])
        for target, entry in report["targets"].items():
            cut = self.cuts[float(target)]
            self.assertEqual(entry["threshold"], cut)
            self.assertEqual(entry["caught"]["pages"], int((self.phish > cut).sum()))
            self.assertEqual(entry["false_alarms"]["pages"], int((self.benign > cut).sum()))
            self.assertAlmostEqual(entry["false_alarms"]["value"], entry["false_alarms"]["pages"] / 400)
            self.assertEqual(list(entry["precision_at_base_rate"]), [str(rate) for rate in metrics.BASE_RATES])
            for name in ("caught", "false_alarms"):
                low, high = entry[name]["interval_95"]
                self.assertLessEqual(low, entry[name]["value"])
                self.assertGreaterEqual(high, entry[name]["value"])
        low, high = report["auc"]["interval_95"]
        self.assertTrue(low < report["auc"]["value"] < high)

    def test_the_bootstrap_is_fixed_by_its_seed(self):
        first, second = (metrics.measure(self.benign, self.phish, self.cuts) for _ in range(2))
        self.assertEqual(first, second)

    def test_a_precision_undefined_in_some_resamples_has_no_interval(self):
        cuts = {0.01: 100.0}  # nothing is flagged
        entry = metrics.measure(self.benign, self.phish, cuts)["targets"]["0.01"]["precision_at_base_rate"]["0.01"]
        self.assertEqual((entry["value"], entry["interval_95"]), (None, None))

    def test_a_difference_resamples_the_same_pages_for_both_models(self):
        same = metrics.difference((self.benign, self.benign), (self.phish, self.phish), (self.cuts, self.cuts))
        for entry in same.values():
            self.assertEqual((entry["value"], entry["interval_95"]), (0.0, [0.0, 0.0]))
        better = metrics.difference((self.benign, self.benign), (self.phish, self.phish + 1.0), (self.cuts, self.cuts))
        self.assertGreater(better["auc"]["interval_95"][0], 0.0)
        self.assertEqual(better["false_alarms@0.01"]["value"], 0.0)
        self.assertGreater(better["caught@0.01"]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
