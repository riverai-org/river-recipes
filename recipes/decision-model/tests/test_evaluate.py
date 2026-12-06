"""The comparison of two evaluations: the change in each metric and its paired interval."""

import math
import unittest

from decision_model_recipe.evaluate import compare, summarise, t_975
from decision_model_recipe.loss import METRICS


def source(correct_per_call, *, size=4):
    """One source whose calls of ``size`` questions each got the given numbers right; the other metrics are flat."""
    flat = {metric: float(size) for metric in METRICS if metric != "accuracy"}
    return {"calls": [{"n": size, "accuracy": float(correct), **flat} for correct in correct_per_call]}


def evaluation(**sources):
    return {"by_source": {name: source(calls) for name, calls in sources.items()}}


class CompareTest(unittest.TestCase):
    def test_the_change_is_the_difference_of_the_two_values(self):
        result = compare(evaluation(a=[1, 2, 3, 2, 1, 3]), evaluation(a=[2, 3, 4, 3, 2, 4]))["overall"]
        self.assertEqual(result["n"], 24)
        accuracy = result["accuracy"]
        self.assertAlmostEqual(accuracy["before"], 12 / 24)
        self.assertAlmostEqual(accuracy["after"], 18 / 24)
        self.assertAlmostEqual(accuracy["change"], 0.25)
        self.assertEqual(result["decision_nll"]["change"], 0.0)
        self.assertEqual(set(result) - {"n"}, set(METRICS))

    def test_a_change_that_every_call_shares_has_no_spread(self):
        # Each call gained exactly one answer, so the paired interval collapses onto the change.
        accuracy = compare(evaluation(a=[1, 2, 3, 2, 1, 3]), evaluation(a=[2, 3, 4, 3, 2, 4]))["overall"]["accuracy"]
        self.assertEqual(accuracy["interval_95"], [0.25, 0.25])

    def test_the_interval_is_the_t_interval_of_the_per_call_changes(self):
        before, after = [2, 2, 2, 2, 2, 2, 2, 2], [3, 1, 4, 2, 3, 2, 4, 1]
        accuracy = compare(evaluation(a=before), evaluation(a=after))["overall"]["accuracy"]
        changes = [b - a for a, b in zip(before, after, strict=True)]
        mean = sum(changes) / 8
        deviation = math.sqrt(sum((change - mean) ** 2 for change in changes) / 7)
        half = 2.3646 * deviation * math.sqrt(8) / 32  # t(0.975, 7 degrees) times the standard error of the total
        self.assertAlmostEqual(accuracy["change"], sum(changes) / 32)
        self.assertAlmostEqual(accuracy["interval_95"][0], accuracy["change"] - half, places=3)
        self.assertAlmostEqual(accuracy["interval_95"][1], accuracy["change"] + half, places=3)
        self.assertTrue(accuracy["interval_95"][0] < 0 < accuracy["interval_95"][1])  # this run shows no change

    def test_sources_that_move_by_different_amounts_do_not_widen_the_overall_interval(self):
        # One source gains two answers in every call and the other none. Within each source nothing varies, so the
        # change is known exactly; pooling the twelve calls would have read the gap between sources as noise.
        result = compare(evaluation(a=[1] * 6, b=[4] * 6), evaluation(a=[3] * 6, b=[4] * 6))
        self.assertAlmostEqual(result["by_source"]["a"]["accuracy"]["change"], 0.5)
        self.assertAlmostEqual(result["by_source"]["b"]["accuracy"]["change"], 0.0)
        self.assertEqual(result["overall"]["n"], 48)
        self.assertEqual(result["overall"]["accuracy"]["interval_95"], [0.25, 0.25])

    def test_the_overall_variance_is_the_sum_of_the_sources_variances(self):
        noisy, steady = [3, 1, 4, 2, 3, 2, 4, 1], [3] * 8
        alone = compare(evaluation(a=[2] * 8), evaluation(a=noisy))["overall"]["accuracy"]
        both = compare(evaluation(a=[2] * 8, b=[2] * 8), evaluation(a=noisy, b=steady))["overall"]["accuracy"]
        # The steady source adds questions but no variance: the same spread of the total over twice the questions.
        self.assertAlmostEqual(
            both["interval_95"][1] - both["interval_95"][0], (alone["interval_95"][1] - alone["interval_95"][0]) / 2
        )

    def test_no_interval_without_matching_calls_or_with_too_few(self):
        too_few = compare(evaluation(a=[1, 2, 3]), evaluation(a=[2, 3, 4]))
        self.assertIsNone(too_few["overall"]["accuracy"]["interval_95"])
        # The same 32 questions in calls of four and in calls of eight: the totals compare, the calls do not pair.
        regrouped = compare(evaluation(a=[1] * 8), {"by_source": {"a": source([2] * 4, size=8)}})
        self.assertEqual(regrouped["overall"]["accuracy"]["change"], 0.0)
        self.assertIsNone(regrouped["overall"]["accuracy"]["interval_95"])

    def test_evaluations_of_different_questions_are_not_compared(self):
        for before, after in (
            (evaluation(a=[1] * 8), evaluation(a=[1] * 7)),  # fewer questions
            (evaluation(a=[1] * 8), {"by_source": {"a": source([1] * 8, size=5)}}),
            ({"by_source": {}}, evaluation(a=[1] * 8)),  # another set of sources
            (evaluation(a=[1] * 8, b=[1] * 8), evaluation(a=[1] * 8)),
        ):
            with self.assertRaisesRegex(ValueError, "same questions"):
                compare(before, after)
        first, second = evaluation(a=[1] * 8), evaluation(a=[2] * 8)
        first["evaluated"], second["evaluated"] = (
            {"dev_sha256": "a", "data_seed": 1},
            {"dev_sha256": "a", "data_seed": 2},
        )
        with self.assertRaisesRegex(ValueError, "data_seed differ"):
            compare(first, second)

    def test_a_short_last_call_does_not_count_as_spread(self):
        def uneven(rate):
            flat = {metric: 0.0 for metric in METRICS if metric != "accuracy"}
            return {"by_source": {"a": {"calls": [{"n": n, "accuracy": rate * n, **flat} for n in [16] * 6 + [4]]}}}

        change = compare(uneven(0.5), uneven(0.75))["overall"]["accuracy"]
        self.assertAlmostEqual(change["change"], 0.25)
        self.assertAlmostEqual(change["interval_95"][0], 0.25)
        self.assertAlmostEqual(change["interval_95"][1], 0.25)

    def test_the_t_quantile_matches_the_tables(self):
        for degrees, expected in ((5, 2.5706), (7, 2.3646), (24, 2.0639), (149, 1.9760)):
            self.assertAlmostEqual(t_975(degrees), expected, delta=0.005)

    def test_skill_rescales_accuracy_against_chance(self):
        sums = {"accuracy": 6.0, "top_token_floor": 5.0, "decision_nll": 8.0, "gold_probability": 5.0, "option_mass": 9.5}  # fmt: skip
        summary = summarise(sums, 10, chance_sum=2.0)
        self.assertAlmostEqual(summary["skill"], (0.6 - 0.2) / 0.8)
        self.assertEqual(summary["top_token_floor"], 0.5)
        self.assertEqual(summarise(sums, 0, chance_sum=0.0), {"n": 0})


if __name__ == "__main__":
    unittest.main()
