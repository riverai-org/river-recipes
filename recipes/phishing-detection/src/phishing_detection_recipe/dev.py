"""The dev read: one forward pass per dev page, through the same loss graph that trains it.

A dev page becomes one decision row, exactly as in training but without label smoothing, and the backend returns
the loss graph's metrics summed over the rows of a call: the negative log-likelihood of the gold answer, whether
the gold answer led, its probability and the option mass. ``read_dev`` sends each class's rows in calls of
``rows_per_call`` pages, in a fixed order, keeps every call's sums, and divides by the number of pages.

Per class and overall it reports ``accuracy``, ``top_token_floor``, ``nll``, ``gold_probability`` and
``option_mass``. The accuracy of the benign class is the share of benign pages answered "benign", and that of the
phishing class the share of phishing pages answered "phishing", both at the answer the model prefers, with no
threshold. ``balanced_accuracy`` is the mean of the two.

``compare`` sets two reads of the same pages side by side, the untrained model's and the trained one's, and puts a
95% interval on the change in each metric. The interval is paired: both reads made the same calls, so each call's
change is one observation, and the spread of those changes within a class gives the interval.

This read shows whether a run is learning. It chooses nothing, and it is not the result: the dev pages come from
the same files as the training pages. ``evaluate`` measures the adapter, on other pages and with a score per page.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Any

from phishing_detection_recipe.backends import Rows
from phishing_detection_recipe.loss import METRICS, decision_row
from phishing_detection_recipe.prompt import prompt_ids
from phishing_detection_recipe.schema import LABELS, Record


def dev_rows(
    tokenizer, records: list[Record], code_ids: list[int], *, max_tokens: int
) -> tuple[dict[str, Rows], dict[str, int]]:
    """Per class, every page that fits as one row; and how many were left out."""
    by_class: dict[str, Rows] = {label: [] for label in LABELS}
    skipped = {"skipped_too_long": 0}
    for record in records:
        ids = prompt_ids(tokenizer, record.state)
        if len(ids) + 1 > max_tokens:
            skipped["skipped_too_long"] += 1
            continue
        gold = LABELS.index(record.label)
        # Each row reports its own values, so a call's metrics are sums over its pages.
        by_class[record.label].append(decision_row([*ids, code_ids[gold]], code_ids, gold, weight=1.0, denominator=1.0))
    return {label: rows for label, rows in by_class.items() if rows}, skipped


def summarise(sums: dict[str, float], pages: int) -> dict[str, float | int]:
    if not pages:
        return {"n": 0}
    return {
        "n": pages,
        "accuracy": sums["accuracy"] / pages,
        "top_token_floor": sums["top_token_floor"] / pages,
        "nll": sums["decision_nll"] / pages,
        "gold_probability": sums["gold_probability"] / pages,
        "option_mass": sums["option_mass"] / pages,
    }


def read_dev(
    backend, records: list[Record], code_ids: list[int], *, max_tokens: int, rows_per_call: int = 16
) -> dict[str, Any]:
    by_class, skipped = dev_rows(backend.tokenizer, records, code_ids, max_tokens=max_tokens)
    totals, pages = dict.fromkeys(METRICS, 0.0), 0
    classes: dict[str, dict[str, Any]] = {}
    for label, rows in by_class.items():
        calls = []
        for start in range(0, len(rows), rows_per_call):
            measured = backend.forward(rows[start : start + rows_per_call])
            calls.append({"n": measured.rows, **measured.metrics})
        sums = {metric: sum(call[metric] for call in calls) for metric in METRICS}
        classes[label] = {**summarise(sums, len(rows)), "calls": calls}
        for metric in METRICS:
            totals[metric] += sums[metric]
        pages += len(rows)
    overall = summarise(totals, pages)
    overall["balanced_accuracy"] = (
        sum(entry["accuracy"] for entry in classes.values()) / len(classes) if classes else 0.0
    )
    return {"overall": {**overall, **skipped}, "by_class": classes}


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

    ``pairs`` holds one ``(before, after)`` pair of call lists per class. A class's calls are independent draws of
    its pages, so the variance of its total change is estimated from the spread of its per-call changes; the
    classes' variances add, and the interval is a t interval with Welch-Satterthwaite degrees of freedom. The
    classes are kept apart because they move by different amounts: pooling their calls would count that as noise.
    A call's change is measured against what the class's mean change predicts for a call of its size, so a short
    last call does not count as spread.
    """
    pages = sum(call["n"] for before, _ in pairs for call in before)
    if pages != sum(call["n"] for _, after in pairs for call in after):
        raise ValueError("the two reads did not read the same pages")
    paired = all(
        len(before) == len(after) >= 6 and all(a["n"] == b["n"] for a, b in zip(before, after, strict=True))
        for before, after in pairs
    )
    result: dict[str, Any] = {"n": pages}
    for metric in METRICS:
        total_before = sum(call[metric] for before, _ in pairs for call in before)
        total_after = sum(call[metric] for _, after in pairs for call in after)
        entry = {
            "before": total_before / pages,
            "after": total_after / pages,
            "change": (total_after - total_before) / pages,
            "interval_95": None,
        }
        if paired:
            variances = []  # of each class's total change, with its degrees of freedom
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
                half = t_975(degrees) * math.sqrt(variance) / pages
            entry["interval_95"] = [entry["change"] - half, entry["change"] + half]
        result[metric] = entry
    return result


def describe(comparison: dict[str, Any]) -> list[str]:
    """One line per class and one for both: the accuracy before and after, and the change."""

    def change(entry: dict[str, Any]) -> str:
        interval = entry["interval_95"]
        spread = "" if interval is None else f" [{interval[0]:+.3f}, {interval[1]:+.3f}]"
        return f"{entry['before']:.3f} -> {entry['after']:.3f} ({entry['change']:+.3f}{spread})"

    return [
        f"dev {name:<7} n {row['n']:>5}  accuracy {change(row['accuracy'])}  "
        f"top token at least {change(row['top_token_floor'])}  nll {change(row['decision_nll'])}  "
        f"option mass {row['option_mass']['before']:.3f} -> {row['option_mass']['after']:.3f}"
        for name, row in [*comparison["by_class"].items(), ("all", comparison["overall"])]
    ]


def dev_identity(recipe, **records: Any) -> dict[str, Any]:
    """What fixes which pages a dev read holds, how they are rendered, and how they fall into calls."""
    return {
        **records,
        "rows_per_call": recipe.evaluation.rows_per_call,
        "max_tokens": recipe.training.max_tokens,
        "tokenizer": [recipe.model.tokenizer or recipe.model.name, recipe.model.tokenizer_revision],
    }


def differences(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """The names of what differs between two identities; empty when the two can be compared."""
    return sorted(key for key in {*before, *after} if before.get(key) != after.get(key))


def compare(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Two reads of the same pages, side by side: per class and overall."""
    differing = differences(before.get("evaluated", {}), after.get("evaluated", {}))
    if differing or set(before["by_class"]) != set(after["by_class"]):
        raise ValueError(
            "the two reads did not read the same pages the same way"
            + (f": {', '.join(differing)} differ" if differing else "")
        )
    pairs = {name: (before["by_class"][name]["calls"], after["by_class"][name]["calls"]) for name in before["by_class"]}
    classes = {name: _change([pair]) for name, pair in sorted(pairs.items())}
    return {"overall": _change(list(pairs.values())) if pairs else None, "by_class": classes}
