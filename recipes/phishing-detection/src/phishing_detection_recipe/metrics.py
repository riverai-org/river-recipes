"""What ``evaluate`` reports, as functions of scores. Nothing here calls a model.

A page's score is the log-probability of the phishing answer minus that of the benign answer; higher means more
likely phishing. From the scores of benign and phishing pages:

- ``auc`` is the area under the ROC curve: the probability that a phishing page scores above a benign one, with a
  tie counting half.
- ``threshold`` sets a cut for a false-alarm target on benign pages that are not test pages: the lowest observed
  score such that the benign pages above it are no more than the target share. A page is flagged when its score is
  strictly above the cut, so pages that tie with the cut are not flagged.
- At a cut, ``caught`` is the share of phishing test pages flagged, and ``false_alarms`` the share of benign test
  pages flagged: the rate realised on the test pages, which is not the target.
- ``precision`` is the share of flagged pages that are phishing when a share ``base_rate`` of all pages is
  phishing: ``base_rate * caught / (base_rate * caught + (1 - base_rate) * false_alarms)``. A test sample has its
  own mix of classes; this puts the two rates measured on it at the mix a detector would meet.

Intervals are 95% percentile intervals of a bootstrap that resamples the benign and the phishing test pages
separately, ``RESAMPLES`` times from a fixed seed. The cuts are held fixed, so the intervals do not include the
uncertainty of the cuts themselves. Pages that share a site or a phishing kit are not independent, so the
intervals are too narrow by an unknown amount.

The targets, the base rates, the number of resamples and the seed are constants of the recipe, not settings.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

TARGETS = (0.01, 0.02, 0.05)  # false-alarm targets
BASE_RATES = (0.0005, 0.001, 0.005, 0.01, 0.05)  # the base rates of the PhreshPhish benchmarks
RESAMPLES = 2000
BOOTSTRAP_SEED = 42


def usable(scores) -> np.ndarray:
    """Scores as float64, with anything that is not a finite number ranked below every other page."""
    values = np.asarray([math.nan if score is None else score for score in scores], dtype=np.float64)
    return np.where(np.isfinite(values), values, -np.inf)


def auc(benign: np.ndarray, phish: np.ndarray) -> float:
    if not len(benign) or not len(phish):
        raise ValueError("the area under the curve needs pages of both classes")
    ordered = np.sort(benign)
    below = np.searchsorted(ordered, phish, side="left")
    not_above = np.searchsorted(ordered, phish, side="right")
    return float((below + 0.5 * (not_above - below)).mean() / len(benign))


def threshold(benign: np.ndarray, target: float) -> float:
    """The lowest observed benign score that leaves at most ``target`` of the benign pages strictly above it."""
    if not len(benign):
        raise ValueError("a threshold needs benign pages")
    allowed = math.floor(target * len(benign) + 1e-9)  # pages that may be flagged
    return float(np.sort(benign)[::-1][min(allowed, len(benign) - 1)])


def flagged(scores: np.ndarray, cut: float) -> float:
    return float((scores > cut).mean())


def precision(caught: float, false_alarms: float, base_rate: float) -> float | None:
    hits, alarms = base_rate * caught, (1.0 - base_rate) * false_alarms
    return hits / (hits + alarms) if hits + alarms > 0 else None


def _interval(values: list[float | None]) -> list[float] | None:
    known = [value for value in values if value is not None]
    if len(known) < len(values):  # undefined in some resamples: no interval is better than a partial one
        return None
    low, high = np.percentile(known, [2.5, 97.5])
    return [float(low), float(high)]


def _resamples(benign: int, phish: int):
    """The same resampled page positions for every caller that passes the same counts."""
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    for _ in range(RESAMPLES):
        yield generator.integers(0, benign, benign), generator.integers(0, phish, phish)


def _point(benign: np.ndarray, phish: np.ndarray, cuts: dict[float, float]) -> dict[str, Any]:
    point: dict[str, Any] = {"auc": auc(benign, phish)}
    for target, cut in cuts.items():
        caught, alarms = flagged(phish, cut), flagged(benign, cut)
        point[f"caught@{target}"] = caught
        point[f"false_alarms@{target}"] = alarms
        for rate in BASE_RATES:
            point[f"precision@{target}@{rate}"] = precision(caught, alarms, rate)
    return point


def measure(benign: np.ndarray, phish: np.ndarray, cuts: dict[float, float]) -> dict[str, Any]:
    """The report for one model: every number with its 95% interval."""
    point = _point(benign, phish, cuts)
    draws = [_point(benign[b], phish[p], cuts) for b, p in _resamples(len(benign), len(phish))]

    def entry(name: str) -> dict[str, Any]:
        return {"value": point[name], "interval_95": _interval([draw[name] for draw in draws])}

    return {
        "pages": {"benign": len(benign), "phish": len(phish)},
        "auc": entry("auc"),
        "targets": {
            str(target): {
                "threshold": cut,
                "caught": {**entry(f"caught@{target}"), "pages": int((phish > cut).sum())},
                "false_alarms": {**entry(f"false_alarms@{target}"), "pages": int((benign > cut).sum())},
                "precision_at_base_rate": {str(rate): entry(f"precision@{target}@{rate}") for rate in BASE_RATES},
            }
            for target, cut in cuts.items()
        },
    }


def difference(
    benign: tuple[np.ndarray, np.ndarray],
    phish: tuple[np.ndarray, np.ndarray],
    cuts: tuple[dict[float, float], dict[float, float]],
) -> dict[str, Any]:
    """The second model minus the first on the same pages, each at its own cuts, with paired 95% intervals.

    Each pair of arrays holds the two models' scores of the same pages in the same order, so one resample draws
    the same pages for both.
    """
    names = ["auc", *(f"{kind}@{target}" for target in cuts[0] for kind in ("caught", "false_alarms"))]

    def gap(b: Any, p: Any) -> dict[str, float]:
        first = _point(benign[0][b], phish[0][p], cuts[0])
        second = _point(benign[1][b], phish[1][p], cuts[1])
        return {name: second[name] - first[name] for name in names}

    everything = slice(None)
    point = gap(everything, everything)
    draws = [gap(b, p) for b, p in _resamples(len(benign[0]), len(phish[0]))]
    return {name: {"value": point[name], "interval_95": _interval([draw[name] for draw in draws])} for name in names}
