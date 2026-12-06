"""The evaluation: one forward pass per question, read through the same loss graph that trains it.

A question becomes one decision row, exactly as in training but without label smoothing, and the backend returns
the loss graph's metrics summed over the rows of a call: the negative log-likelihood of the gold option, whether
the gold option led, its probability and the option mass. ``evaluate`` sends each source's rows in calls of
``rows_per_call`` questions, in a fixed order, keeps every call's sums, and divides by the number of questions.

Per source and overall it reports ``accuracy``, ``top_token_floor``, ``nll``, ``gold_probability``, ``option_mass``,
``chance`` (the mean of one over the number of options) and ``skill``, the accuracy rescaled so that chance is 0
and a perfect score is 1. ``accuracy`` is the read that compares the option codes; ``top_token_floor`` is a floor on
the read that generates one token (see loss.py). ``balanced_skill`` is the mean of the per-source skills, so a source with many records does not dominate it.

``compare`` sets two evaluations of the same records side by side, the untrained model's and the trained one's, and
puts a 95% interval on the change in each metric. The interval is paired: both evaluations made the same calls, so
each call's change is one observation, and the spread of those changes within a source gives the interval. An
interval that contains zero means the run did not show a change.

River returns a custom loss's metrics as sums over a call, not per row, so there are no per-question predictions
and no calibration curve here. Reading every option's probability would take one forward row per option, about 60
times the cost on this mix.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist
from typing import Any

from decision_model_recipe.backends import Groups
from decision_model_recipe.loss import METRICS, decision_row, width_for
from decision_model_recipe.prompt import prompt_ids, render_question
from decision_model_recipe.schema import Record


def evaluation_rows(
    tokenizer, records: list[Record], codes: list[str], code_ids: list[int], *, max_tokens: int, seed: int
) -> tuple[dict[str, list[tuple[int, dict[str, Any], int]]], dict[str, int]]:
    """Per source, every labelled question that fits as ``(width, row, options)``; and what was left out."""
    by_source: dict[str, list[tuple[int, dict[str, Any], int]]] = defaultdict(list)
    skipped = {"skipped_unlabelled": 0, "skipped_too_long": 0}
    for record in records:
        for key, question in record.questions.items():
            rendered = render_question(record, key, question, codes, seed=seed)
            if rendered.gold_index is None:
                skipped["skipped_unlabelled"] += 1
                continue
            ids = prompt_ids(tokenizer, rendered.prompt_text)
            if len(ids) + 1 > max_tokens:
                skipped["skipped_too_long"] += 1
                continue
            options = len(rendered.keys)
            width = width_for(options)
            row = decision_row(
                [*ids, code_ids[rendered.gold_index]],
                code_ids[:options],
                rendered.gold_index,
                width=width,
                weight=1.0,
                denominator=1.0,  # each row reports its own values, so a call's metrics are sums over questions
            )
            by_source[record.source].append((width, row, options))
    return by_source, skipped


def grouped(rows: list[tuple[int, dict[str, Any], int]], rows_per_call: int) -> Groups:
    """Rows of one width per group, at most ``rows_per_call`` rows each."""
    groups: Groups = []
    for width in sorted({width for width, _, _ in rows}):
        same = [row for row_width, row, _ in rows if row_width == width]
        groups.extend((width, same[start : start + rows_per_call]) for start in range(0, len(same), rows_per_call))
    return groups


def summarise(sums: dict[str, float], questions: int, chance_sum: float) -> dict[str, float | int]:
    if not questions:
        return {"n": 0}
    accuracy, chance = sums["accuracy"] / questions, chance_sum / questions
    return {
        "n": questions,
        "accuracy": accuracy,
        "skill": max(0.0, (accuracy - chance) / (1.0 - chance)) if chance < 1 else 0.0,
        "top_token_floor": sums["top_token_floor"] / questions,
        "nll": sums["decision_nll"] / questions,
        "gold_probability": sums["gold_probability"] / questions,
        "option_mass": sums["option_mass"] / questions,
        "chance": chance,
    }


def evaluate(
    backend,
    records: list[Record],
    codes: list[str],
    code_ids: list[int],
    *,
    max_tokens: int,
    rows_per_call: int = 16,
    seed: int = 0,
) -> dict[str, Any]:
    by_source, skipped = evaluation_rows(backend.tokenizer, records, codes, code_ids, max_tokens=max_tokens, seed=seed)
    totals, questions, chances = dict.fromkeys(METRICS, 0.0), 0, 0.0
    sources: dict[str, dict[str, Any]] = {}
    for name in sorted(by_source):
        rows = by_source[name]
        calls = []
        for group in grouped(rows, rows_per_call):
            measured = backend.forward([group])
            calls.append({"n": measured.rows, **measured.metrics})
        sums = {metric: sum(call[metric] for call in calls) for metric in METRICS}
        chance_sum = sum(1.0 / options for _, _, options in rows)
        sources[name] = {**summarise(sums, len(rows), chance_sum), "calls": calls}
        for metric in METRICS:
            totals[metric] += sums[metric]
        questions += len(rows)
        chances += chance_sum
    overall = summarise(totals, questions, chances)
    overall["balanced_skill"] = sum(entry["skill"] for entry in sources.values()) / len(sources) if sources else 0.0
    return {"overall": {**overall, **skipped}, "by_source": sources}


def t_975(degrees: float) -> float:
    """The 97.5th percentile of Student's t, by the Cornish-Fisher expansion; within 0.005 from five degrees up."""
    z = NormalDist().inv_cdf(0.975)
    return (
        z
        + (z**3 + z) / (4 * degrees)
        + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * degrees**2)
        + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * degrees**3)
    )


def _change(pairs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]]) -> dict[str, Any]:
    """Each metric before and after over the same calls, its change, and the change's paired 95% interval.

    ``pairs`` holds one ``(before, after)`` pair of call lists per source. A source's calls are independent draws of
    its questions, so the variance of its total change is estimated from the spread of its per-call changes; the
    sources' variances add, and the interval is a t interval with Welch-Satterthwaite degrees of freedom. Sources
    are kept apart because they move by different amounts: pooling their calls would count that as noise. A call's
    change is measured against what the source's mean change predicts for a call of its size, so a short last call
    does not count as spread.
    """
    questions = sum(call["n"] for before, _ in pairs for call in before)
    if questions != sum(call["n"] for _, after in pairs for call in after):
        raise ValueError("the two evaluations did not read the same questions")
    paired = all(
        len(before) == len(after) >= 6 and all(a["n"] == b["n"] for a, b in zip(before, after, strict=True))
        for before, after in pairs
    )
    result: dict[str, Any] = {"n": questions}
    for metric in METRICS:
        total_before = sum(call[metric] for before, _ in pairs for call in before)
        total_after = sum(call[metric] for _, after in pairs for call in after)
        entry = {
            "before": total_before / questions,
            "after": total_after / questions,
            "change": (total_after - total_before) / questions,
            "interval_95": None,
        }
        if paired:
            variances = []  # of each source's total change, with its degrees of freedom
            for before, after in pairs:
                changes = [b[metric] - a[metric] for a, b in zip(before, after, strict=True)]
                rate = sum(changes) / sum(call["n"] for call in before)
                residuals = [change - call["n"] * rate for change, call in zip(changes, before, strict=True)]
                spread = sum(residual**2 for residual in residuals) / (len(changes) - 1)
                variances.append((len(changes) * spread, len(changes) - 1))
            variance = sum(value for value, _ in variances)
            half = 0.0
            if variance > 0:
                degrees = variance**2 / sum(value**2 / freedom for value, freedom in variances)
                half = t_975(degrees) * math.sqrt(variance) / questions
            entry["interval_95"] = [entry["change"] - half, entry["change"] + half]
        result[metric] = entry
    return result


def describe(comparison: dict[str, Any]) -> list[str]:
    """One line per source and one for all of them: each read's accuracy before and after, and the change."""

    def change(entry: dict[str, Any]) -> str:
        interval = entry["interval_95"]
        spread = "" if interval is None else f" [{interval[0]:+.3f}, {interval[1]:+.3f}]"
        return f"{entry['before']:.3f} -> {entry['after']:.3f} ({entry['change']:+.3f}{spread})"

    return [
        f"dev {name:<10} n {row['n']:>5}  accuracy {change(row['accuracy'])}  "
        f"top token at least {change(row['top_token_floor'])}  nll {change(row['decision_nll'])}  "
        f"option mass {row['option_mass']['before']:.3f} -> {row['option_mass']['after']:.3f}"
        for name, row in [*comparison["by_source"].items(), ("all", comparison["overall"])]
    ]


def evaluation_identity(recipe, **records: Any) -> dict[str, Any]:
    """What fixes which questions an evaluation reads, how they are rendered, and how they fall into calls.

    ``records`` names the records: ``dev_sha256`` and ``dev_limit`` for a mix's dev file, ``records_sha256`` and
    ``source`` for a file of your own.
    """
    return {
        **records,
        "rows_per_call": recipe.evaluation.rows_per_call,
        "data_seed": recipe.training.data_seed,
        "max_tokens": recipe.training.max_tokens,
        "tokenizer": [recipe.model.tokenizer or recipe.model.name, recipe.model.tokenizer_revision],
    }


def differences(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """The names of what differs between two evaluation identities; empty when the two can be compared."""
    return sorted(key for key in {*before, *after} if before.get(key) != after.get(key))


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Two evaluations of the same questions, side by side: per source and overall."""
    differing = differences(before.get("evaluated", {}), after.get("evaluated", {}))
    if differing or set(before["by_source"]) != set(after["by_source"]):
        raise ValueError(
            "the two evaluations did not read the same questions the same way"
            + (f": {', '.join(differing)} differ" if differing else "")
        )
    pairs = {name: (before["by_source"][name]["calls"], after["by_source"][name]["calls"]) for name in before["by_source"]}  # fmt: skip
    sources = {name: _change([pair]) for name, pair in sorted(pairs.items())}
    return {"overall": _change(list(pairs.values())) if pairs else None, "by_source": sources}
