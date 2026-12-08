import math
import unittest

import numpy as np
import torch

from phishing_detection_recipe.loss import (
    COLUMNS,
    MASS_FLOOR,
    METRICS,
    OFFSET,
    SCORE_SLOTS,
    SLOTS,
    WIDTH,
    decision_loss,
    decision_objective,
    decision_row,
    inputs_schema,
    score_loss,
    score_objective,
    score_row,
    score_schema,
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
        self.option_ids = [7, 11]
        self.logp = self.logits[3].log_softmax(-1)[self.option_ids]
        self.q = (self.logp - self.logp.logsumexp(0)).tolist()  # log of the distribution over the two options

    def row(self, gold_index, *, width=WIDTH, denominator=1.0):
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

    def test_the_metrics_describe_the_choice_between_the_options(self):
        loss, metrics = decision_loss(self.logits, tensors(self.row(1)))
        mass = float(self.logp.exp().sum())
        self.assertAlmostEqual(float(metrics["decision_nll"]), -self.q[1], places=5)
        self.assertAlmostEqual(float(metrics["gold_probability"]), math.exp(self.q[1]), places=5)
        self.assertAlmostEqual(float(metrics["option_mass"]), mass, places=5)
        # The loss is the choice between the options plus the cost of the probability left off the options.
        self.assertAlmostEqual(float(loss), float(metrics["decision_nll"]) - math.log(mass), places=5)

    def test_label_smoothing_spreads_over_the_options_and_leaves_the_metrics_alone(self):
        unsmoothed = decision_loss(self.logits, tensors(self.row(1)))[1]
        loss, metrics = decision_loss(self.logits, tensors(self.row(1)), label_smoothing=0.1)
        target = [0.05, 0.95]
        self.assertAlmostEqual(
            float(loss), -sum(t * float(logp) for t, logp in zip(target, self.logp, strict=True)), places=5
        )
        for name in metrics:
            self.assertAlmostEqual(float(metrics[name]), float(unsmoothed[name]), places=6, msg=name)

    def test_training_moves_probability_onto_the_option_codes(self):
        # Renormalising over the options first would leave the off-option logits without any gradient, and with it
        # the share of probability the model gives to answering with something else.
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)))[0].backward()
        off_options = [index for index in range(40) if index not in self.option_ids]
        self.assertTrue(bool((logits.grad[3, off_options] > 0).all()))  # descent lowers every other token
        self.assertLess(float(logits.grad[3, self.option_ids[1]]), 0.0)  # and raises the gold code

    def test_the_options_objective_is_the_cross_entropy_between_the_options(self):
        loss, metrics = decision_loss(self.logits, tensors(self.row(1)), normalise_over="options")
        self.assertAlmostEqual(float(loss), -self.q[1], places=5)
        self.assertAlmostEqual(float(loss), float(metrics["decision_nll"]), places=5)
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)), normalise_over="options")[0].backward()
        off_options = [index for index in range(40) if index not in self.option_ids]
        self.assertLess(float(logits.grad[3, off_options].abs().max()), 1e-7)

    def test_the_two_objectives_differ_by_the_cost_of_the_probability_off_the_options(self):
        mass = float(self.logp.exp().sum())
        for label_smoothing in (0.0, 0.1):
            row = tensors(self.row(1))
            vocabulary, metrics = decision_loss(self.logits, row, label_smoothing=label_smoothing)
            options, same = decision_loss(self.logits, row, label_smoothing=label_smoothing, normalise_over="options")
            self.assertAlmostEqual(float(vocabulary) - float(options), -math.log(mass), places=5)
            for name in metrics:
                self.assertEqual(float(metrics[name]), float(same[name]), name)

    def test_the_top_token_floor_needs_the_gold_code_to_beat_everything_off_the_options(self):
        best = int(np.argmax(self.q))
        # On random logits the two options hold little of the probability, so nothing is certain.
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

    def test_the_top_token_floor_never_exceeds_the_true_top_token_accuracy_or_the_accuracy(self):
        generator = torch.Generator().manual_seed(3)
        counted = certain = 0
        for _ in range(300):
            logits = torch.randn(5, 40, generator=generator, dtype=torch.float64)
            logits[3, self.option_ids] += 6.0 * torch.rand(2, generator=generator, dtype=torch.float64)
            gold_index = int(torch.randint(2, (1,), generator=generator))
            _, metrics = decision_loss(logits, tensors(self.row(gold_index)))
            floor = float(metrics["top_token_floor"])
            self.assertIn(floor, (0.0, 1.0))
            self.assertLessEqual(floor, float(metrics["accuracy"]))
            self.assertLessEqual(floor, float(int(logits[3].argmax()) == self.option_ids[gold_index]))
            counted += int(logits[3].argmax()) == self.option_ids[gold_index]
            certain += floor
        self.assertGreater(certain, 0.5 * counted)  # and it is not an empty bound

    def test_accuracy_is_one_only_when_the_gold_option_leads_and_a_tie_counts_as_wrong(self):
        best = int(np.argmax(self.q))
        for gold_index in range(2):
            _, metrics = decision_loss(self.logits, tensors(self.row(gold_index)))
            self.assertEqual(float(metrics["accuracy"]), float(gold_index == best))
        tied = self.logits.clone()
        tied[3, 11] = tied[3, 7]
        for gold_index in range(2):
            _, metrics = decision_loss(tied, tensors(self.row(gold_index)))
            self.assertEqual(float(metrics["accuracy"]), 0.0)

    def test_summed_rows_are_the_mean_over_pages(self):
        rows = [self.row(0, denominator=2.0), self.row(1, denominator=2.0)]
        results = [decision_loss(self.logits, tensors(row)) for row in rows]
        self.assertAlmostEqual(
            sum(float(loss) for loss, _ in results), -float(self.logp[0] + self.logp[1]) / 2, places=5
        )
        self.assertAlmostEqual(sum(float(metrics["accuracy"]) for _, metrics in results), 0.5, places=6)

    def test_padding_and_width_do_not_change_the_loss_or_the_metrics(self):
        narrow = decision_loss(self.logits, tensors(self.row(1, width=2)), label_smoothing=0.1)
        wide = decision_loss(self.logits, tensors(self.row(1, width=16)), label_smoothing=0.1)
        self.assertAlmostEqual(float(narrow[0]), float(wide[0]), places=6)
        for name, value in narrow[1].items():
            self.assertAlmostEqual(float(value), float(wide[1][name]), places=6, msg=name)

    def test_only_the_answer_position_carries_loss_and_gradient(self):
        row = self.row(1)["loss_data"]
        for name in ("weight", "denominator"):
            self.assertEqual(np.flatnonzero(row[name]).tolist(), [3], name)
        self.assertEqual(np.flatnonzero(row["candidate_mask"].sum(axis=1)).tolist(), [3])
        logits = self.logits.clone().requires_grad_(True)
        decision_loss(logits, tensors(self.row(1)))[0].backward()
        self.assertGreater(float(logits.grad[3].abs().sum()), 0.0)
        self.assertEqual(float(logits.grad[[0, 1, 2, 4]].abs().sum()), 0.0)

    def test_columns_and_row_validation(self):
        row = self.row(1)["loss_data"]
        self.assertEqual(tuple(row), COLUMNS)
        self.assertEqual(inputs_schema()["candidates"], {"dtype": "int32", "shape": ("T", WIDTH)})
        for arguments in (([1, 2], [5, 6, 7, 8, 9], 0), ([1, 2], [5, 6], 2), ([1], [5], 0)):
            with self.subTest(arguments=arguments), self.assertRaises(ValueError):
                decision_row(*arguments, width=4, weight=1.0, denominator=1.0)


class NumericalSafetyTest(unittest.TestCase):
    """Two ways the loss could stop being finite or exact, and the guards against them."""

    def test_a_position_where_every_option_is_impossible_cannot_poison_the_loss(self):
        # An unclamped log of an underflowed option mass is -inf, and a zero weight times -inf is NaN. One such
        # position anywhere in a prompt would make the whole step's loss and every gradient NaN.
        row = decision_row([1, 2, 3, 4, 5, 300], [300, 301], 0, weight=1.0, denominator=1.0)
        logits = 0.1 * torch.randn(6, 600)
        logits[0, 5] = 200.0  # position 0 is certain of a token that is not an option; its weight is zero
        logits.requires_grad_(True)
        underflowed = (logits.detach()[0].log_softmax(-1)[[300, 301]] + OFFSET).exp().sum()
        self.assertEqual(float(underflowed), 0.0)
        loss, metrics = decision_loss(logits, tensors(row), label_smoothing=0.1)
        loss.backward()
        self.assertTrue(math.isfinite(float(loss.detach())))
        self.assertTrue(bool(torch.isfinite(logits.grad).all()))
        self.assertTrue(all(math.isfinite(float(value.detach())) for value in metrics.values()))
        self.assertLess(math.log(MASS_FLOOR) - OFFSET, -140.0)  # the floor is far below any trained position

    def test_the_vocabulary_is_normalised_in_float32_whatever_the_logits_dtype(self):
        # Logits can arrive in bfloat16. Normalising 248,320 of them in bfloat16 moves this loss by more than 0.002
        # nats; normalised in float32 it stays within 0.0005 of a float64 reference.
        torch.manual_seed(0)
        logits = (3.0 * torch.randn(8, 248_320)).bfloat16()
        ids = [1000, 2000]
        row = tensors(decision_row([10, 11, 12, 13, 14, 15, 16, 2000], ids, 1, weight=1.0, denominator=1.0))
        loss, _ = decision_loss(logits, row)
        self.assertEqual(loss.dtype, torch.float32)
        exact = -float(logits.double().log_softmax(-1)[6][ids[1]])
        in_bfloat16 = -float(logits.log_softmax(-1)[6][ids[1]])
        self.assertLess(abs(float(loss) - exact), 5e-4)
        self.assertGreater(abs(in_bfloat16 - exact), 2e-3)


class ScoreLossTest(unittest.TestCase):
    """The score graph: one number per row of a call, read out of sums over the call."""

    def setUp(self):
        torch.manual_seed(1)
        self.option_ids = [7, 11]  # benign, phishing

    def call(self, prompts, logits):
        """What River returns for a call: every metric summed over the rows."""
        sums = dict.fromkeys(SLOTS, 0.0)
        total = 0.0
        for slot, (prompt, row_logits) in enumerate(zip(prompts, logits, strict=True)):
            loss, metrics = score_loss(row_logits, tensors(score_row(prompt, self.option_ids, 1, slot)))
            total += float(loss)
            for name in SLOTS:
                sums[name] += float(metrics[name])
        return total, sums

    def test_each_row_of_a_call_reads_back_its_own_score(self):
        prompts = [list(range(1, 3 + n)) for n in range(SCORE_SLOTS)]  # rows of different lengths
        logits = [torch.randn(len(prompt), 40, dtype=torch.float64) for prompt in prompts]
        total, sums = self.call(prompts, logits)
        expected = []
        for row_logits in logits:
            logp = row_logits[-1].log_softmax(-1)
            expected.append(float(logp[11] - logp[7]))
        for slot, value in enumerate(expected):
            self.assertAlmostEqual(sums[SLOTS[slot]], value, places=5)
        self.assertAlmostEqual(total, sum(expected), places=4)

    def test_a_score_is_the_difference_of_the_two_logits_at_the_last_position_only(self):
        prompt = [1, 2, 3, 4]
        logits = torch.randn(4, 40, dtype=torch.float64)
        _, sums = self.call([prompt], [logits])
        self.assertAlmostEqual(sums["slot_00"], float(logits[3, 11] - logits[3, 7]), places=5)
        changed = logits.clone()
        changed[:3] += 5.0 * torch.randn(3, 40, dtype=torch.float64)  # other positions
        changed[3, [0, 1, 2]] += 3.0  # other tokens at the answer position
        self.assertAlmostEqual(self.call([prompt], [changed])[1]["slot_00"], sums["slot_00"], places=5)

    def test_a_score_row_holds_the_prompt_and_nothing_about_the_answer(self):
        row = score_row([1, 2, 3], self.option_ids, 1, 4)
        self.assertEqual(row["input_ids"], [1, 2, 3])
        self.assertEqual(sorted(row["loss_data"]), sorted(score_schema()))
        self.assertEqual(len(row["loss_data"]), 16)  # the most columns River accepts for one graph
        self.assertEqual(row["loss_data"]["sign"][2, :2].tolist(), [-1.0, 1.0])
        self.assertEqual(float(np.abs(row["loss_data"]["sign"]).sum()), 2.0)
        owned = [name for name in SLOTS if row["loss_data"][name].any()]
        self.assertEqual((owned, row["loss_data"]["slot_04"].tolist()), (["slot_04"], [0.0, 0.0, 1.0]))

    def test_a_call_holds_at_most_fourteen_rows(self):
        self.assertEqual((SCORE_SLOTS, len(SLOTS)), (14, 14))
        with self.assertRaises(ValueError):
            score_row([1, 2], self.option_ids, 1, SCORE_SLOTS)
        with self.assertRaises(ValueError):
            score_row([], self.option_ids, 1, 0)

    def test_the_score_is_finite_in_float32_for_bfloat16_logits(self):
        logits = (3.0 * torch.randn(6, 248_320)).bfloat16()
        metrics = score_loss(logits, tensors(score_row([1, 2, 3, 4, 5, 6], [1000, 2000], 1, 0)))[1]
        self.assertEqual(metrics["slot_00"].dtype, torch.float32)
        exact = logits.double()[5]
        self.assertAlmostEqual(float(metrics["slot_00"]), float(exact[2000] - exact[1000]), places=3)


class ObjectiveTest(unittest.TestCase):
    """Both graphs are River ``CustomLoss`` objects whose declared inputs are the columns a row carries."""

    def check(self, objective, row, names):
        from river_client import CustomLoss

        self.assertIsInstance(objective, CustomLoss)
        self.assertEqual(sorted(objective.inputs), sorted(names))
        length = len(row["input_ids"])
        for name, declared in objective.inputs.items():
            column = row["loss_data"][name]
            if isinstance(declared, str):
                self.assertEqual((column.dtype.name, column.shape), (declared, (length,)))
            else:
                self.assertEqual(column.dtype.name, declared["dtype"])
                self.assertEqual((tuple(declared["shape"]), column.shape), (("T", WIDTH), (length, WIDTH)))

    def test_the_decision_objective(self):
        row = decision_row([1, 2, 3, 4, 10], [10, 11], 0, weight=1.0, denominator=1.0)
        for label_smoothing, normalise_over in ((0.0, "vocabulary"), (0.1, "vocabulary"), (0.0, "options")):
            objective = decision_objective(label_smoothing=label_smoothing, normalise_over=normalise_over)
            self.check(objective, row, COLUMNS)
            loss, metrics = objective.objective(torch.randn(5, 400), tensors(row))
            self.assertEqual((loss.dtype, tuple(metrics)), (torch.float32, METRICS))
        with self.assertRaisesRegex(ValueError, "unknown objective"):
            decision_objective(normalise_over="choices")

    def test_the_score_objective(self):
        row = score_row([1, 2, 3, 4], [10, 11], 1, 0)
        objective = score_objective()
        self.check(objective, row, score_schema())
        _, metrics = objective.objective(torch.randn(4, 400), tensors(row))
        self.assertEqual(tuple(metrics), SLOTS)

    def test_river_captures_both_graphs(self):
        # The client turns each objective into the graph River runs. This needs no network and no key.
        try:
            from river_client._loss_capture import capture_loss_graph
        except ImportError:
            self.skipTest("this river-client has no local graph capture")
        for objective in (decision_objective(), decision_objective(normalise_over="options"), score_objective()):
            self.assertGreater(len(capture_loss_graph(objective.objective, objective.inputs)), 0)


if __name__ == "__main__":
    unittest.main()
