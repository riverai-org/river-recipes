"""One typed-decision record, and the JSONL files that hold them.

A record is one request: a shared ``state`` plus one or more typed questions. There are three question kinds:

- ``choice``: named options, each with an optional description (``criteria`` maps option key to description or None);
- ``noul``: yes or no (``criteria`` is None, or a mapping with ``"false"`` and ``"true"`` descriptions);
- ``score``: ordered levels (``criteria`` is the list of level descriptions; the option keys are ``"0"``, ``"1"``, ...).

``expected`` holds the gold answer per question key. ``source`` and ``license`` carry provenance into the mix manifest,
``meta["group"]`` names records that are one item in several forms and must not be split between train and dev, and
``fixture`` marks a record this package generated for smoke tests, which a real run refuses to train on.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

KINDS = ("choice", "noul", "score")
NOUL_KEYS = ("false", "true")
NOUL_FALLBACKS = {"false": "No / false", "true": "Yes / true"}
MAX_OPTIONS = 255
MAX_STATE_CHARS = 12_000


@dataclass
class Question:
    kind: str
    instructions: str
    criteria: Any = None

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown question kind {self.kind!r}; one of {KINDS}")

    def option_keys(self) -> list[str]:
        if self.kind == "choice":
            return list(self.criteria)
        if self.kind == "score":
            return [str(level) for level in range(len(self.criteria))]
        return list(NOUL_KEYS)

    def descriptions(self) -> list[str]:
        """The text shown after each option code, in the order of ``option_keys``."""
        if self.kind == "choice":
            return [key if value is None else f"{key}: {as_text(value)}" for key, value in self.criteria.items()]
        if self.kind == "score":
            return [as_text(level) for level in self.criteria]
        described = self.criteria if isinstance(self.criteria, dict) else {}
        return [as_text(described.get(key) or NOUL_FALLBACKS[key]) for key in NOUL_KEYS]


@dataclass
class Record:
    id: str
    source: str
    area: str
    state: Any
    questions: dict[str, Question]
    expected: dict[str, Any]
    license: str = ""
    fixture: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["questions"] = {key: asdict(question) for key, question in self.questions.items()}
        return payload

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> Record:
        return cls(
            id=payload["id"],
            source=payload["source"],
            area=payload.get("area", "other"),
            state=payload["state"],
            questions={key: Question(**question) for key, question in payload["questions"].items()},
            expected=payload["expected"],
            license=payload.get("license", ""),
            fixture=bool(payload.get("fixture", False)),
            meta=payload.get("meta", {}),
        )


def choice(options: dict[str, Any], instructions: str) -> Question:
    return Question(kind="choice", instructions=instructions, criteria=dict(options))


def noul(instructions: str, criteria: dict[str, str] | None = None) -> Question:
    return Question(kind="noul", instructions=instructions, criteria=criteria)


def score(levels: list[str], instructions: str) -> Question:
    return Question(kind="score", instructions=instructions, criteria=list(levels))


def as_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def clip_state(state: Any, limit: int = MAX_STATE_CHARS) -> Any:
    return state[:limit] if isinstance(state, str) and len(state) > limit else state


_WHITESPACE = re.compile(r"\s+")
_PUNCTUATION = re.compile(r"[^\w\s]")


def normalize_text(text: str) -> str:
    return _WHITESPACE.sub(" ", _PUNCTUATION.sub(" ", text.lower())).strip()


def content_hash(*parts: str) -> str:
    joined = "\x1f".join(normalize_text(part) for part in parts)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:24]


def record_hash(record: Record) -> str:
    """Identity of a record's content (state, instructions and options), for deduplication."""
    questions = "|".join(q.instructions + " " + " ".join(q.descriptions()) for q in record.questions.values())
    return content_hash(as_text(record.state), questions)


def read_jsonl(path: Path) -> Iterator[Record]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield Record.from_json(json.loads(line))
