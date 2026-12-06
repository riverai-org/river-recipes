import math
import unittest

import numpy as np
import torch

from decision_model_recipe.loss import (
    COLUMNS,
    MASS_FLOOR,
    MAX_WIDTH,
    METRICS,
    OFFSET,
    decision_loss,
    decision_objective,
    decision_row,
    inputs_schema,
    width_for,
)

# These tensors are tiny. One thread is faster than a pool, and a pool sized for the host's cores stalls in a
# container that is allowed only a few of them.
torch.set_num_threads(1)


def tensors(row):
    return {name: torch.as_tensor(column) for name, column in row["loss_data"].items()}


class DecisionLossTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.logits = torch.randn(5, 40, dtype=torch.float64)
        self.option_ids = [7, 11, 23]
        self.logp = self.logits[3].log_softmax(-1)[self.option_ids]
        self.q = (self.logp - self.logp.logsumexp(0)).tolist()  # log of the distribution over the three options

    def row(self, gold_index, *, width=8, denominator=1.0):
        return decision_row(
            [1, 2, 3, 4, self.option_ids[gold_index]],
            self.option_ids,
            gold_index,
            width=width,
            weight=1.0,
            denominator=denominator,
        )

    def test_the_loss_is_the_vocabulary_cross_entropy_of_the_gold_code(self):
        loss = decision_loss(self.logits, tensors(self.row(1)))[0]
        reference = torch.nn.functional.cross_entropy(self.logits[3:4], torch.tensor([self.option_ids[1]]))
        self.assertAlmostEqual(float(loss), float(reference), places=5)
        self.assertAlmostEqual(float(loss), -float(self.logp[1]), places=5)

    def test_the_metrics_describe_the_choice_among_the_options(self):
        loss, metrics = decision_loss(self.logits, tensors(self.row(1)))
        mass = float(self.logp.exp().sum())
        self.assertAlmostEqual(float(metrics["decision_nll"]), -self.q[1], places=5)
        self.assertAlmostEqual(float(metrics["gold_probability"]), math.exp(self.q[1]), places=5)
        self.assertAlmostEqual(float(metrics["option_mass"]), mass, places=5)
        # The loss is the choice among the options plus the cost of the probability left off the options.
        self.assertAlmostEqual(float(loss), float(metrics["decision_nll"]) - math.log(mass), places=5)

    def test_label_smoothing_spreads_over_the_options_and_leaves_the_metrics_alone(self):
        unsmoothed = decision_loss(self.logits, tensors(self.row(2)))[1]
        loss, metrics = decision_loss(self.logits, tensors(self.row(2)), label_smoothing=0.1)
        target = [0.1 / 3, 0.1 / 3, 0.9 + 0.1 / 3]
        self.assertAlmostEqual(
            float(loss), -sum(t * float(logp) for t, logp in zip(target, self.logp, strict=True)), places=5
        )
        for name in metrics:
            self.assertAlmostEqual(float(metrics[name]), float(unsmoothed[name]), places=6, msg=name)

    def test_a_single_option_is_never_smoothed(self):
        row = decision_row([1, 2, 3, 4, 7], [7], 0, width=4, weight=1.0, denominator=1.0)
        loss, metrics = decision_loss(self.logits, tensors(row), label_smoothing=0.1)
        self.assertAlmostEqual(float(loss), -float(self.logp[0]), places=5)
        self.assertAlmostEqual(float(metrics["decision_nll"]), 0.0, places=4)
        self.assertEqual(float(metrics["accuracy"]), 1.0)

    def test_training_moves_probability_onto_the_option_codes(self):
        # Renormalising over the options first would leave the off-option logits without any gradient, and with it
        # the share of probability the model gives to answering with something else.
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)), label_smoothing=0.1)[0].backward()
        off_options = [index for index in range(40) if index not in self.option_ids]
        self.assertTrue(bool((logits.grad[3, off_options] > 0).all()))  # descent lowers every other token
        self.assertLess(float(logits.grad[3, self.option_ids[1]]), 0.0)  # and raises the gold code

    def test_the_options_objective_is_the_cross_entropy_among_the_options(self):
        loss, metrics = decision_loss(self.logits, tensors(self.row(1)), normalise_over="options")
        self.assertAlmostEqual(float(loss), -self.q[1], places=5)
        self.assertAlmostEqual(float(loss), float(metrics["decision_nll"]), places=5)
        smoothed = decision_loss(self.logits, tensors(self.row(2)), label_smoothing=0.1, normalise_over="options")[0]
        target = [0.1 / 3, 0.1 / 3, 0.9 + 0.1 / 3]
        self.assertAlmostEqual(float(smoothed), -sum(t * q for t, q in zip(target, self.q, strict=True)), places=5)

    def test_the_two_objectives_differ_by_the_cost_of_the_probability_off_the_options(self):
        mass = float(self.logp.exp().sum())
        for label_smoothing in (0.0, 0.1):
            row = tensors(self.row(1))
            vocabulary, metrics = decision_loss(self.logits, row, label_smoothing=label_smoothing)
            options, same = decision_loss(self.logits, row, label_smoothing=label_smoothing, normalise_over="options")
            self.assertAlmostEqual(float(vocabulary) - float(options), -math.log(mass), places=5)
            for name in metrics:
                self.assertEqual(float(metrics[name]), float(same[name]), name)

    def test_the_options_objective_leaves_every_other_token_without_gradient(self):
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)), label_smoothing=0.1, normalise_over="options")[0].backward()
        off_options = [index for index in range(40) if index not in self.option_ids]
        self.assertLess(float(logits.grad[3, off_options].abs().max()), 1e-7)
        self.assertLess(float(logits.grad[3, self.option_ids[1]]), 0.0)

    def test_the_top_token_floor_needs_the_gold_code_to_beat_everything_off_the_options(self):
        best = int(np.argmax(self.q))
        # On random logits the three options hold little of the probability, so nothing is certain.
        _, metrics = decision_loss(self.logits, tensors(self.row(best)))
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (1.0, 0.0))
        # Raised until it holds more than everything else together, the gold code is the top token.
        confident = self.logits.clone()
        confident[3, self.option_ids[best]] += 12.0
        _, metrics = decision_loss(confident, tensors(self.row(best)))
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (1.0, 1.0))
        self.assertEqual(int(confident[3].argmax()), self.option_ids[best])
        # A token that is not an option and leads the vocabulary keeps the floor at zero.
        confident[3, 0] += 20.0
        _, metrics = decision_loss(confident, tensors(self.row(best)))
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (1.0, 0.0))

    def test_a_token_off_the_options_that_ties_or_narrowly_beats_the_gold_code_is_not_counted(self):
        # An exact tie: the gold code and one other token share all the probability.
        tied = torch.full((5, 40), -100.0)
        tied[3, self.option_ids[0]] = tied[3, 0] = 0.0
        _, metrics = decision_loss(tied, tensors(self.row(0)))
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (1.0, 0.0))
        # 151 options with the gold one just ahead, and one other token just ahead of it: the option mass is the
        # logarithm of a float32 sum and overshoots by more than the gap.
        option_ids = list(range(10, 161))
        close = torch.full((5, 400), -100.0)
        close[3, option_ids] = 0.0
        close[3, option_ids[0]] = 0.001
        close[3, 0] = 0.00183
        row = decision_row([1, 2, 3, 4, option_ids[0]], option_ids, 0, width=152, weight=1.0, denominator=1.0)
        _, metrics = decision_loss(close, tensors(row))
        self.assertEqual(int(close[3].argmax()), 0)
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (1.0, 0.0))

    def test_the_top_token_floor_holds_against_many_options_and_narrow_margins(self):
        generator = torch.Generator().manual_seed(11)
        for options in (2, 26, 77, 151, 255):
            option_ids = list(range(10, 10 + options))
            row = tensors(
                decision_row([1, 2, 3, 4, option_ids[0]], option_ids, 0, width=256, weight=1.0, denominator=1.0)
            )
            for _ in range(50):
                logits = torch.full((5, 400), -100.0)
                logits[3, option_ids] = 0.01 * torch.rand(options, generator=generator)
                logits[3, option_ids[0]] = 0.02
                logits[3, 0] = 0.02 + 0.004 * (torch.rand((), generator=generator) - 0.5)
                _, metrics = decision_loss(logits, row)
                truth = float(int(logits[3].double().argmax()) == option_ids[0])
                self.assertLessEqual(float(metrics["top_token_floor"]), truth, options)

    def test_the_top_token_floor_never_exceeds_the_true_top_token_accuracy_or_the_accuracy(self):
        generator = torch.Generator().manual_seed(3)
        counted = certain = 0
        for _ in range(300):
            logits = torch.randn(5, 40, generator=generator, dtype=torch.float64)
            logits[3, self.option_ids] += 6.0 * torch.rand(3, generator=generator, dtype=torch.float64)
            gold_index = int(torch.randint(3, (1,), generator=generator))
            _, metrics = decision_loss(logits, tensors(self.row(gold_index)))
            floor = float(metrics["top_token_floor"])
            self.assertIn(floor, (0.0, 1.0))
            self.assertLessEqual(floor, float(metrics["accuracy"]))
            self.assertLessEqual(floor, float(int(logits[3].argmax()) == self.option_ids[gold_index]))
            counted += int(logits[3].argmax()) == self.option_ids[gold_index]
            certain += floor
        self.assertGreater(certain, 0.5 * counted)  # and it is not an empty bound

    def test_accuracy_is_not_an_upper_bound_on_the_top_token_read(self):
        # The gold code leads another option by less than the margin, and nothing else has any probability. A greedy
        # one-token read is right; accuracy counts the question as wrong, and so does the floor.
        near = torch.full((5, 40), -100.0)
        near[3, self.option_ids[0]] = 0.0
        near[3, self.option_ids[1]] = -0.00005
        _, metrics = decision_loss(near, tensors(self.row(0)))
        self.assertEqual(int(near[3].argmax()), self.option_ids[0])
        self.assertEqual((float(metrics["accuracy"]), float(metrics["top_token_floor"])), (0.0, 0.0))

    def test_accuracy_is_one_only_when_the_gold_option_leads(self):
        best = int(np.argmax(self.q))
        for gold_index in range(3):
            with self.subTest(gold_index=gold_index):
                _, metrics = decision_loss(self.logits, tensors(self.row(gold_index)))
                self.assertEqual(float(metrics["accuracy"]), float(gold_index == best))

    def test_a_tie_counts_as_wrong(self):
        tied = self.logits.clone()
        tied[3, 11] = tied[3, 7]
        tied[3, 23] = tied[3, 7] - 5.0
        for gold_index in (0, 1):
            _, metrics = decision_loss(tied, tensors(self.row(gold_index)))
            self.assertEqual(float(metrics["accuracy"]), 0.0)

    def test_summed_rows_are_the_mean_over_questions(self):
        rows = [self.row(0, denominator=2.0), self.row(2, denominator=2.0)]
        results = [decision_loss(self.logits, tensors(row)) for row in rows]
        self.assertAlmostEqual(
            sum(float(loss) for loss, _ in results), -float(self.logp[0] + self.logp[2]) / 2, places=5
        )
        best = int(np.argmax(self.q))
        self.assertAlmostEqual(
            sum(float(metrics["accuracy"]) for _, metrics in results), ((best == 0) + (best == 2)) / 2, places=6
        )

    def test_padding_and_width_do_not_change_the_loss_or_the_metrics(self):
        narrow = decision_loss(self.logits, tensors(self.row(1, width=8)), label_smoothing=0.1)
        wide = decision_loss(self.logits, tensors(self.row(1, width=16)), label_smoothing=0.1)
        self.assertAlmostEqual(float(narrow[0]), float(wide[0]), places=6)
        for name, value in narrow[1].items():
            self.assertAlmostEqual(float(value), float(wide[1][name]), places=6, msg=name)

    def test_only_the_answer_position_carries_loss(self):
        row = self.row(1)["loss_data"]
        for name in ("weight", "denominator"):
            self.assertEqual(np.flatnonzero(row[name]).tolist(), [3], name)
        self.assertEqual(np.flatnonzero(row["candidate_mask"].sum(axis=1)).tolist(), [3])
        changed = self.logits.clone()
        changed[[0, 1, 2, 4]] += 5.0 * torch.randn(4, 40, dtype=torch.float64)
        self.assertAlmostEqual(float(decision_loss(changed, tensors(self.row(1)))[0]), -float(self.logp[1]), places=5)

    def test_gradient_reaches_the_logits_of_the_answer_position_only(self):
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)), label_smoothing=0.1)[0].backward()
        self.assertGreater(float(logits.grad[3].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[[0, 1, 2, 4]].abs().sum()), 0.0)

    def test_columns_are_compact(self):
        row = self.row(1, width=16)["loss_data"]
        self.assertEqual(tuple(row), COLUMNS)
        self.assertEqual({name: str(column.dtype) for name, column in row.items()}, {
            "candidates": "int32", "gold": "int32", "candidate_mask": "float32", "weight": "float32", "denominator": "float32",
        })  # fmt: skip
        self.assertEqual(inputs_schema(16)["candidates"], {"dtype": "int32", "shape": ("T", 16)})
        self.assertEqual(sum(column.nbytes for column in row.values()), 5 * (16 * 12 + 8))

    def test_widths_and_row_validation(self):
        self.assertEqual(
            [width_for(n) for n in (1, 2, 8, 9, 60, 77, 151, 255, 256)], [8, 8, 8, 16, 64, 80, 152, 256, 256]
        )
        for options in (0, MAX_WIDTH + 1):
            with self.assertRaises(ValueError):
                width_for(options)
        for arguments in (([1, 2], [5, 6, 7, 8, 9], 0), ([1, 2], [5, 6], 2), ([1], [5], 0)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                decision_row(*arguments, width=4, weight=1.0, denominator=1.0)


class NumericalSafetyTest(unittest.TestCase):
    """Two ways the loss could stop being finite or exact, and the guards against them."""

    def test_a_position_where_every_option_is_impossible_cannot_poison_the_loss(self):
        # An unclamped log of an underflowed option mass is -inf, and a zero weight times -inf is NaN. One such
        # position anywhere in a prompt would make the whole step's loss and every gradient NaN.
        row = decision_row([1, 2, 3, 4, 5, 300], [300, 301], 0, width=4, weight=1.0, denominator=1.0)
        logits = 0.1 * torch.randn(6, 600)
        logits[0, 5] = 200.0  # position 0 is certain of a token that is not an option; its weight is zero
        logits.requires_grad_(True)
        underflowed = (logits.detach()[0].log_softmax(-1)[[300, 301]] + OFFSET).exp().sum()
        self.assertEqual(float(underflowed), 0.0)
        self.assertTrue(math.isnan(float(0.0 * underflowed.log())))
        loss, metrics = decision_loss(logits, tensors(row), label_smoothing=0.1)
        loss.backward()
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertTrue(all(math.isfinite(float(value.detach())) for value in metrics.values()))

    def test_an_underflowed_option_mass_at_the_answer_position_is_finite_too(self):
        row = decision_row([1, 2, 3, 4, 5, 300], [300, 301], 0, width=4, weight=1.0, denominator=1.0)
        logits = 0.1 * torch.randn(6, 600)
        logits[4, 5] = 200.0  # the answer position itself
        logits.requires_grad_(True)
        loss, _ = decision_loss(logits, tensors(row))
        loss.backward()
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertLess(math.log(MASS_FLOOR) - OFFSET, -140.0)  # the floor is far below any trained position

    def test_the_vocabulary_is_normalised_in_float32_whatever_the_logits_dtype(self):
        # Logits can arrive in bfloat16. Normalising 248,320 of them in bfloat16 moves this loss by more than 0.002
        # nats; normalised in float32 it stays within 0.0005 of a float64 reference.
        torch.manual_seed(0)
        logits = (3.0 * torch.randn(8, 248_320)).bfloat16()
        ids = [1000, 2000, 3000, 4000, 5000]
        row = tensors(decision_row([10, 11, 12, 13, 14, 15, 16, 3000], ids, 2, width=16, weight=1.0, denominator=1.0))
        loss, _ = decision_loss(logits, row, label_smoothing=0.1)
        self.assertEqual(loss.dtype, torch.float32)

        def reference(normalised):
            logp = normalised[6][ids].double()
            return float(-(0.9 * logp[2] + 0.1 * logp.mean()))

        exact = reference(logits.double().log_softmax(-1))
        in_bfloat16 = reference(logits.log_softmax(-1))
        self.assertLess(abs(float(loss) - exact), 5e-4)
        self.assertGreater(abs(in_bfloat16 - exact), 2e-3)


class DecisionObjectiveTest(unittest.TestCase):
    """``decision_objective`` returns a River ``CustomLoss`` whose declared inputs are the columns a row carries."""

    def test_every_width_is_a_custom_loss_that_declares_the_columns_a_row_carries(self):
        from river_client import CustomLoss

        logits = torch.randn(5, 400)
        for label_smoothing, normalise_over in ((0.0, "vocabulary"), (0.1, "vocabulary"), (0.1, "options")):
            for width in (8, 80, 152, 256):
                with self.subTest(label_smoothing=label_smoothing, normalise_over=normalise_over, width=width):
                    objective = decision_objective(
                        width, label_smoothing=label_smoothing, normalise_over=normalise_over
                    )
                    self.assertIsInstance(objective, CustomLoss)
                    row = decision_row([1, 2, 3, 4, 10], [10, 11, 12], 0, width=width, weight=1.0, denominator=1.0)
                    self.assertEqual(sorted(objective.inputs), sorted(COLUMNS))
                    for name, declared in objective.inputs.items():
                        column = row["loss_data"][name]
                        if isinstance(declared, str):
                            self.assertEqual((column.dtype.name, column.shape), (declared, (5,)))
                        else:
                            self.assertEqual(column.dtype.name, declared["dtype"])
                            self.assertEqual((tuple(declared["shape"]), column.shape), (("T", width), (5, width)))
                    loss, metrics = objective.objective(logits, tensors(row))
                    self.assertEqual(loss.dtype, torch.float32)
                    self.assertEqual(tuple(metrics), METRICS)

    def test_an_unknown_objective_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown objective"):
            decision_objective(8, normalise_over="choices")


if __name__ == "__main__":
    unittest.main()
