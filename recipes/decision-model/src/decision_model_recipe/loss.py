"""The decision loss: cross-entropy of the answer code, with label smoothing over the question's options.

A decision is one token: the code of the chosen option, generated after the prompt. For the one position ``t`` of a
row whose logits predict that token, with ``p`` the model's distribution over the whole vocabulary:

    target = 1 - eps on the gold option's code, eps / K on each of the K options' codes
    loss   = sum_t weight_t * -(sum_k target_k * log p_k) / sum_t denominator_t

That is the ``vocabulary`` objective, the default, for a model that is read by generating one token: it has to put
its probability on the option codes. The ``options`` objective is the same cross-entropy with ``p`` renormalised
over the question's option codes first. It trains the choice among the options and nothing else, for a model that
is read by comparing the option codes' logits and ignoring every other token; how much probability the model gives
to answering with something that is not an option is then left free. The two losses differ by exactly
``-log(option mass)``.

The metrics describe the decision the way it is read. With ``q`` the distribution renormalised over the option
codes: ``decision_nll`` is ``-log q_gold``; ``accuracy`` counts a question as correct when the gold option leads
every other option by ``MARGIN`` nats (a tie counts as wrong: logits arrive rounded to the model's logits dtype, so
exact ties happen); ``gold_probability`` is ``q_gold``; and ``option_mass`` is the total probability on the option
codes, the share of the vocabulary's probability that is a valid answer at all.

``top_token_floor`` describes the other way to read the model, generating one token and taking it as the answer. It
counts a question when the gold code is certain to be the most likely token of the whole vocabulary: it leads the
options, and its probability is larger than all the probability that lies off the options, so no other token can
beat it. A maximum over the vocabulary is not an operator a River loss graph has, so this is a conservative lower
bound on the share of questions a greedy one-token read answers correctly. It comes close to ``accuracy`` as the
option mass approaches one. ``accuracy`` is not an upper bound on that read: a gold option that leads by less than
``MARGIN`` counts as wrong and can still be the most likely token. The gold code has to win by ``MARGIN`` of
probability: a tie is not a win, and the option mass, the logarithm of a float32 sum, is only good to a few
millionths.

``decision_loss`` is written once and used three times: River captures it as a ``CustomLoss`` graph and runs it on
the training workers; a forward-only pass with the same graph, without smoothing, is the evaluation; and the local
toy backend calls the same function on its own logits. It therefore keeps to the operators River's capture
supports: a vocabulary log-softmax, gathers with declared ``[T, K]`` integer columns, elementwise arithmetic,
clamps, ``exp``, ``log`` and sums over the candidate axis. That is why the option mass is a masked sum of
exponentials rather than a ``logsumexp``, and why the gold code's log-probability comes from a second gather rather
than a broadcast.

Two details keep the values finite and exact:

- The log-softmax is computed in float32 whatever the model's logits dtype. Normalising a 248,000-entry vocabulary
  in bfloat16 moves the loss by hundredths of a nat.
- The option mass is clamped before its logarithm. A position where every option code is very unlikely would
  otherwise give ``log(0)``, and a zero weight does not rescue that: ``0 * inf`` is NaN, in the metrics and in
  every gradient that passes through them. The candidate mask is also set only at the answer position, so no other
  position reaches the clamp.

River reduces a custom loss within each example and sums the examples. Every training row therefore carries the
step's total question weight as its ``denominator``, so the summed losses of a step, over every row of every
candidate width, are the mean over its questions. The metrics follow the same rule.

Questions with different numbers of options share a graph by padding the candidate columns and masking the
padding. Widths are multiples of ``WIDTH_STEP``: that bounds the number of graphs, and of forward-backward calls
per step, while a 151-option question pads to 152 columns rather than 256. Every row carries its columns at every
token, so the padding is most of what a step uploads.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# Keeps exp(log-probability + OFFSET) inside float32 for small candidate probabilities; it cancels in the logarithm.
OFFSET = 80.0
# The floor of the shifted option mass: about exp(-149) of probability, far below anything a trained position has.
MASS_FLOOR = 1e-30
MARGIN = 1e-4
WIDTH_STEP = 8
MAX_WIDTH = 256
COLUMNS = ("candidates", "gold", "candidate_mask", "weight", "denominator")
METRICS = ("decision_nll", "accuracy", "top_token_floor", "gold_probability", "option_mass")


def width_for(options: int) -> int:
    """The padded candidate width a question with ``options`` options trains under."""
    if not 1 <= options <= MAX_WIDTH:
        raise ValueError(f"{options} options do not fit the {MAX_WIDTH} candidate columns")
    return -(-options // WIDTH_STEP) * WIDTH_STEP


def inputs_schema(width: int) -> dict[str, Any]:
    matrix = {"shape": ("T", width)}
    return {
        "candidates": {"dtype": "int32", **matrix},
        "gold": {"dtype": "int32", **matrix},
        "candidate_mask": {"dtype": "float32", **matrix},
        "weight": "float32",
        "denominator": "float32",
    }


OBJECTIVES = ("vocabulary", "options")


def decision_loss(logits, inputs, *, label_smoothing: float = 0.0, normalise_over: str = "vocabulary"):
    """The loss of one example and its metrics, as a torch function of ``[T, V]`` logits and the declared columns."""
    import torch
    import torch.nn.functional as F

    normalised = F.log_softmax(logits, dim=-1, dtype=torch.float32)
    logp = normalised.gather(-1, inputs["candidates"].long())
    gold = normalised.gather(-1, inputs["gold"].long())  # the gold code's log-probability, in every column
    mask = inputs["candidate_mask"]
    log_mass = ((logp + OFFSET).exp() * mask).sum(dim=-1).clamp_min(MASS_FLOOR).log() - OFFSET
    options = mask.sum(dim=-1).clamp_min(1.0)
    gold_logp = (gold * mask).sum(dim=-1) / options
    mean_logp = (logp * mask).sum(dim=-1) / options
    nll = log_mass - gold_logp
    cross_entropy = -((1.0 - label_smoothing) * gold_logp + label_smoothing * mean_logp)
    if normalise_over == "options":
        # The targets sum to one, so renormalising every option's log-probability adds log_mass once. That holds
        # wherever the mass is above MASS_FLOOR, which is everywhere a model puts any probability on its options.
        cross_entropy = cross_entropy + log_mass
    # The gold option's own column contributes exactly MARGIN; anything left over is another option within MARGIN
    # of the gold one, or ahead of it.
    lead = ((logp - gold + MARGIN).clamp_min(0.0) * mask).sum(dim=-1) - MARGIN
    wrong = (lead * 1e9).clamp(0.0, 1.0)
    # Every token off the options has at most the probability the options leave over.
    beaten = ((log_mass.exp() + gold_logp.exp() - (1.0 + MARGIN)) * -1e9).clamp(0.0, 1.0)
    top = (wrong - 1.0) * (beaten - 1.0)  # one only when neither holds; written without a scalar-minus-tensor
    weight = inputs["weight"]
    total = inputs["denominator"].sum()
    loss = (cross_entropy * weight).sum() / total
    metrics = {
        "decision_nll": (nll * weight).sum() / total,
        "accuracy": (weight - wrong * weight).sum() / total,
        "top_token_floor": (top * weight).sum() / total,
        # Clamped at one: a position outside the mask has no option mass, and its ratio would overflow.
        "gold_probability": ((gold_logp - log_mass).clamp_max(0.0).exp() * weight).sum() / total,
        "option_mass": (log_mass.exp() * weight).sum() / total,
    }
    return loss, metrics


def decision_objective(width: int, *, label_smoothing: float = 0.0, normalise_over: str = "vocabulary"):
    """The loss over ``width`` candidate columns as a River ``CustomLoss``; pass it through ``model.prepare_loss``."""
    from river_client import CustomLoss

    if normalise_over not in OBJECTIVES:
        raise ValueError(f"unknown objective {normalise_over!r}; one of {OBJECTIVES}")

    def objective(logits, inputs):
        return decision_loss(logits, inputs, label_smoothing=label_smoothing, normalise_over=normalise_over)

    return CustomLoss(objective, inputs=inputs_schema(width))


def decision_row(
    input_ids: list[int], option_ids: list[int], gold_index: int, *, width: int, weight: float, denominator: float
) -> dict[str, Any]:
    """One row: the prompt and its answer token, with the loss columns set where the answer is predicted.

    ``input_ids`` ends with the answer code, so the position that predicts it is the second to last; every other
    position has zero weight, zero denominator and an empty candidate mask, and contributes nothing. Unused
    candidate slots repeat the first option id, which keeps them valid vocabulary ids, and are masked.
    """
    length, options = len(input_ids), len(option_ids)
    if length < 2:
        raise ValueError("a row needs a prompt and an answer token")
    if not 1 <= options <= width:
        raise ValueError(f"{options} options do not fit {width} candidate columns")
    if not 0 <= gold_index < options:
        raise ValueError(f"gold index {gold_index} is not one of the {options} options")
    position = length - 2
    candidates = np.full((length, width), option_ids[0], dtype=np.int32)
    candidates[:, :options] = option_ids
    candidate_mask = np.zeros((length, width), dtype=np.float32)
    candidate_mask[position, :options] = 1.0
    weights = np.zeros(length, dtype=np.float32)
    weights[position] = weight
    denominators = np.zeros(length, dtype=np.float32)
    denominators[position] = denominator
    return {
        "input_ids": list(input_ids),
        "loss_data": {
            "candidates": candidates,
            "gold": np.full((length, width), option_ids[gold_index], dtype=np.int32),
            "candidate_mask": candidate_mask,
            "weight": weights,
            "denominator": denominators,
        },
    }
