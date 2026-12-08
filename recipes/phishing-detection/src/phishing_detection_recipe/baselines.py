"""Two baselines that use no model, measured on the same test pages as the models.

In PhreshPhish a phishing page is usually much shorter than a benign one, and many phishing pages have no text
at all outside scripts and hidden elements. A detector can lean on both. These baselines show how far each goes
alone, so that a model's numbers are read against them:

- **Length alone.** A page's score is its record's token count, prompt and answer, signed so that a higher score
  means more likely phishing. The sign is fixed from the training records only: if the median phishing record
  there is shorter than the median benign one, shorter means phishing. The thresholds come from the benign
  threshold pages by the same rule as a model's.
- **No text.** A page is flagged when its record has no text. There is nothing to fit and no threshold.

Neither looks at a test page before it is scored, and neither is fitted on one. ``evaluate`` reports them beside
every model, with the model's margin over the length baseline on the same pages.
"""

from __future__ import annotations

import statistics
from typing import Any

import numpy as np

from phishing_detection_recipe import metrics
from phishing_detection_recipe.page import NO_TEXT_STATE
from phishing_detection_recipe.prompt import prompt_ids
from phishing_detection_recipe.schema import BENIGN, LABELS, PHISH, Record


def token_counts(tokenizer, records: list[Record]) -> dict[str, int]:
    """Each record's length in tokens, prompt and answer, as ``build-records`` counts it."""
    return {record.id: len(prompt_ids(tokenizer, record.state)) + 1 for record in records}


def has_no_text(record: Record) -> bool:
    """Whether the page had no text outside scripts and hidden elements."""
    return record.state.endswith(NO_TEXT_STATE)


def direction(train: list[Record], counts: dict[str, int]) -> dict[str, Any]:
    """The sign of the length score, from the training records: -1 when phishing records are the shorter ones."""
    medians = {
        label: statistics.median(counts[record.id] for record in train if record.label == label) for label in LABELS
    }
    sign = -1 if medians[PHISH] < medians[BENIGN] else 1
    return {
        "sign": sign,
        "meaning": "a shorter record is more likely phishing"
        if sign < 0
        else "a longer record is more likely phishing",
        "train_median_tokens": medians,
    }


def _by_class(records: list[Record], value) -> dict[str, np.ndarray]:
    return {
        label: np.asarray([value(record) for record in records if record.label == label], dtype=np.float64)
        for label in LABELS
    }


class Baselines:
    """The two baselines, fixed on the training and threshold records; ``report`` measures them on test records."""

    def __init__(self, tokenizer, train: list[Record], threshold: list[Record]) -> None:
        self.tokenizer = tokenizer
        self.direction = direction(train, token_counts(tokenizer, train))
        counts = token_counts(tokenizer, threshold)
        benign = self._length(threshold, counts)[BENIGN]
        self.cuts = {target: metrics.threshold(benign, target) for target in metrics.TARGETS}

    def _length(self, records: list[Record], counts: dict[str, int]) -> dict[str, np.ndarray]:
        return _by_class(records, lambda record: self.direction["sign"] * counts[record.id])

    def report(
        self, test: list[Record], model: dict[str, np.ndarray], model_cuts: dict[float, float]
    ) -> dict[str, Any]:
        """Both baselines on ``test``, and the model's scores of the same records minus the length baseline."""
        length = self._length(test, token_counts(self.tokenizer, test))
        flags = _by_class(test, lambda record: 1.0 if has_no_text(record) else 0.0)
        flagged = metrics.measure(flags[BENIGN], flags[PHISH], {0.5: 0.5})["targets"]["0.5"]
        return {
            "length": {**self.direction, **metrics.measure(length[BENIGN], length[PHISH], self.cuts)},
            "no_text": {"caught": flagged["caught"], "false_alarms": flagged["false_alarms"]},
            "model_minus_length": metrics.difference(
                (length[BENIGN], model[BENIGN]), (length[PHISH], model[PHISH]), (self.cuts, model_cuts)
            ),
        }
