"""One record, and the JSON Lines files that hold them.

A record is one page reduced to the text the model reads (``state``, built by ``page.py``) with its label. Every
record asks the same yes/no question, so the question is not stored. ``fixture`` marks a record this package
generated for smoke tests, which a real run refuses to train on.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

BENIGN, PHISH = "benign", "phish"
LABELS = (BENIGN, PHISH)  # the order of the two answers in the prompt: A is benign, B is phishing


@dataclass(frozen=True)
class Record:
    id: str
    label: str
    state: str
    source: str
    fixture: bool = False

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"{self.id}: unknown label {self.label!r}; one of {LABELS}")

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Record:
        return cls(
            id=payload["id"],
            label=payload["label"],
            state=payload["state"],
            source=payload["source"],
            fixture=bool(payload.get("fixture", False)),
        )


def lines(records: Iterable[Record]) -> Iterator[str]:
    for record in records:
        yield json.dumps(record.to_json(), ensure_ascii=False, sort_keys=True) + "\n"


def read_jsonl(path: Path) -> Iterator[Record]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield Record.from_json(json.loads(line))
