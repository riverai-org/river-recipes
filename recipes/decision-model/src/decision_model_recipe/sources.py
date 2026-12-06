"""The source allowlist: which public datasets a mix may draw on, and how each row becomes a typed decision.

``sources.lock.json`` is the allowlist. It pins every file by URL and SHA-256 and records the publisher's own licence
terms for it; DATA_LICENSES.md explains each entry and lists what was left out and why. Every source on it is under
an attribution-only licence (CC BY or MIT), and ``notices`` renders the attributions that must travel with a mix.

Adding a source means adding both a lock entry and an adapter here; ``registry`` fails if either is missing, so a
dataset cannot be trained on without a recorded licence review.

Only training rows are emitted. Where a publisher ships training and evaluation rows in one file (CLINC150's JSON,
MASSIVE's archive), that file is downloaded and parsed whole and the evaluation rows are skipped; otherwise only the
training file is downloaded.

MASSIVE's archive holds 52 locales and the mix trains on twelve. ``massive_rows(trained=False)`` reads the training
rows of the others, from which ``build-mix`` draws a file of questions in languages no run of the mix trains on.
"""

from __future__ import annotations

import csv
import io
import json
import random
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from importlib import resources
from pathlib import Path
from typing import Any

from decision_model_recipe.schema import Record, choice, clip_state, noul

Row = dict[str, Any]


@dataclass(frozen=True)
class PinnedFile:
    path: str
    url: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class Source:
    name: str
    license: str
    title: str
    attribution: str
    files: tuple[PinnedFile, ...]
    area: str
    cap: int
    rows: Callable[[Path], Iterator[Row]]  # raw training rows from the source's directory of verified files
    adapt: Callable[[Row, int], Record | None]
    prime: Callable[[list[Row]], Any] | None = None  # builds adapter state from every row, before the cap


def load_lock() -> dict[str, Any]:
    return json.loads(
        resources.files("decision_model_recipe").joinpath("sources.lock.json").read_text(encoding="utf-8")
    )


# --- row readers ---------------------------------------------------------------------------------------------------


def _banking77_rows(directory: Path) -> Iterator[Row]:
    with (directory / "train.csv").open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle)


def _clinc150_rows(directory: Path) -> Iterator[Row]:
    data = json.loads((directory / "data_full.json").read_text(encoding="utf-8"))
    for key in ("train", "oos_train"):
        for text, intent in data[key]:
            yield {"text": text, "intent": intent}


def _gsm8k_rows(directory: Path) -> Iterator[Row]:
    with (directory / "train.jsonl").open(encoding="utf-8") as handle:
        yield from (json.loads(line) for line in handle if line.strip())


MASSIVE_LOCALES = (
    "ar-SA",
    "de-DE",
    "en-US",
    "es-ES",
    "fr-FR",
    "hi-IN",
    "it-IT",
    "ja-JP",
    "ko-KR",
    "pt-PT",
    "ru-RU",
    "zh-CN",
)


def _massive_rows(directory: Path) -> Iterator[Row]:
    yield from massive_rows(directory, trained=True)


def massive_rows(directory: Path, *, trained: bool) -> Iterator[Row]:
    """MASSIVE's training rows: of the twelve locales the mix trains on, or of every other locale in the archive."""
    with tarfile.open(directory / "amazon-massive-dataset-1.1.tar.gz", "r:gz") as archive:
        if trained:
            locales = list(MASSIVE_LOCALES)
        else:
            names = (Path(member.name) for member in archive.getmembers() if member.name.startswith("1.1/data/"))
            locales = sorted(
                name.stem for name in names if name.suffix == ".jsonl" and name.stem not in MASSIVE_LOCALES
            )
        for locale in locales:
            member = archive.extractfile(f"1.1/data/{locale}.jsonl")
            if member is None:
                raise RuntimeError(f"the MASSIVE archive has no data for {locale}")
            for line in io.TextIOWrapper(member, encoding="utf-8"):
                row = json.loads(line)
                if row.get("partition") == "train":
                    yield row


def _hans_rows(directory: Path) -> Iterator[Row]:
    with (directory / "heuristics_train_set.txt").open(encoding="utf-8", newline="") as handle:
        yield from csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)


# --- adapters ------------------------------------------------------------------------------------------------------


def _record(
    source: Source | str,
    row_id: Any,
    *,
    area: str,
    license_text: str,
    state: Any,
    question,
    gold: Any,
    meta: dict | None = None,
) -> Record:
    name = source if isinstance(source, str) else source.name
    return Record(
        id=f"{name}:{row_id}",
        source=name,
        area=area,
        state=clip_state(state),
        questions={"q": question},
        expected={"q": gold},
        license=license_text,
        meta=meta or {},
    )


def _multiple_choice(
    name: str, row_id: Any, *, license_text: str, problem: str, instructions: str, options: list[str], gold_index: int
) -> Record | None:
    """A multiple-choice item: the problem is the state, and each option is its own text, shown as ``A: <text>``."""
    options = [str(option).strip() for option in options]
    if (
        not 2 <= len(options) <= 26
        or not 0 <= gold_index < len(options)
        or len(set(options)) != len(options)
        or not all(options)
    ):
        return None
    return _record(
        name,
        row_id,
        area="knowledge",
        license_text=license_text,
        state=problem.strip(),
        question=choice(dict.fromkeys(options), instructions),
        gold=options[gold_index],
    )


class LabelSet:
    """An intent classifier's adapter: the utterance is the state, and every label of the source is an option,
    named but not described."""

    def __init__(
        self,
        name: str,
        license_text: str,
        *,
        label: str,
        text: str,
        instructions: str,
        row_id: Callable[[Row, int], Any] | None = None,
        meta: Callable[[Row], dict] | None = None,
    ):
        self.name, self.license_text, self.label, self.text = name, license_text, label, text
        self.instructions, self.row_id, self.meta = instructions, row_id, meta
        self.labels: list[str] = []

    def prime(self, rows: list[Row]) -> None:
        self.labels = sorted({str(row[self.label]) for row in rows})

    def __call__(self, row: Row, index: int) -> Record | None:
        text = str(row[self.text]).strip()
        if not text or str(row[self.label]) not in self.labels:
            return None
        return _record(
            self.name,
            self.row_id(row, index) if self.row_id else index,
            area="retrieval",
            license_text=self.license_text,
            state=text,
            question=choice(dict.fromkeys(self.labels), self.instructions),
            gold=str(row[self.label]),
            meta=self.meta(row) if self.meta else None,
        )


class Gsm8kChoice:
    """GSM8K as five-way multiple choice: the gold final answer and four other problems' final answers.

    A distractor is the answer of a problem drawn uniformly from the training set, so a number is offered as a wrong
    option as often as it is a right answer somewhere. Drawing from the set of distinct answers instead would favour
    rare, large numbers, and "pick the smallest option" would then beat chance by a wide margin.
    """

    def __init__(self) -> None:
        self.answers: list[str] = []

    def prime(self, rows: list[Row]) -> None:
        self.answers = [answer for row in rows if (answer := final_answer(row.get("answer", ""))) is not None]

    def __call__(self, row: Row, index: int) -> Record | None:
        answer = final_answer(row.get("answer", ""))
        if answer is None:
            return None
        rng = random.Random(f"gsm8k:{index}:{answer}")
        distractors: list[str] = []
        for _ in range(200):
            candidate = rng.choice(self.answers)
            if candidate != answer and candidate not in distractors:
                distractors.append(candidate)
            if len(distractors) == 4:
                break
        if len(distractors) < 4:
            return None
        options = [answer, *distractors]
        rng.shuffle(options)
        return _multiple_choice(
            "gsm8k",
            index,
            license_text="MIT",
            problem=str(row["question"]),
            instructions="Which option is the answer to this problem?",
            options=options,
            gold_index=options.index(answer),
        )


def final_answer(solution: str) -> str | None:
    """The number after ``####`` in a GSM8K solution, in one spelling: ``1,000.50`` and ``1000.5`` are the same."""
    if "####" not in solution:
        return None
    text = solution.split("####")[-1].strip().replace(",", "")
    try:
        value = Decimal(text)
    except InvalidOperation:
        return text or None
    return "0" if value == 0 else format(value.normalize(), "f")


def _hans(row: Row, index: int) -> Record | None:
    premise, hypothesis, label = row.get("sentence1"), row.get("sentence2"), row.get("gold_label")
    if not premise or not hypothesis or label not in ("entailment", "non-entailment"):
        return None
    return _record(
        "hans",
        row.get("pairID", index),
        area="language",
        license_text="MIT",
        state=f"Premise: {premise}\nHypothesis: {hypothesis}",
        question=noul("Does the premise entail the hypothesis?"),
        gold=label == "entailment",
        meta={"heuristic": row.get("heuristic")},
    )


def _adapters() -> dict[str, dict[str, Any]]:
    banking77 = LabelSet(
        "banking77",
        "CC-BY-4.0",
        label="category",
        text="text",
        instructions="Which banking intent does this customer request express?",
    )
    clinc150 = LabelSet(
        "clinc150",
        "CC-BY-3.0",
        label="intent",
        text="text",
        instructions="Which intent does this utterance express? Choose 'oos' if it is out of scope.",
    )
    massive = LabelSet(
        "massive",
        "CC-BY-4.0",
        label="intent",
        text="utt",
        instructions="Which intent does this voice-assistant utterance express?",
        row_id=lambda row, index: f"{row['locale']}-{row.get('id', index)}",
        # One utterance id is the same request in every locale: the split keeps a group on one side.
        meta=lambda row: {"locale": row["locale"], "group": f"massive:{row.get('id')}"},
    )
    gsm8k = Gsm8kChoice()
    return {
        "banking77": {
            "area": "retrieval",
            "cap": 5_000,
            "rows": _banking77_rows,
            "adapt": banking77,
            "prime": banking77.prime,
        },
        "clinc150": {
            "area": "retrieval",
            "cap": 6_000,
            "rows": _clinc150_rows,
            "adapt": clinc150,
            "prime": clinc150.prime,
        },
        "gsm8k": {"area": "knowledge", "cap": 3_000, "rows": _gsm8k_rows, "adapt": gsm8k, "prime": gsm8k.prime},
        "massive": {"area": "retrieval", "cap": 6_000, "rows": _massive_rows, "adapt": massive, "prime": massive.prime},
        "hans": {"area": "language", "cap": 2_000, "rows": _hans_rows, "adapt": _hans},
    }


def registry() -> list[Source]:
    """Every allowlisted source, in lock order."""
    adapters = _adapters()
    entries = load_lock()["sources"]
    unpaired = {entry["name"] for entry in entries} ^ set(adapters)
    if unpaired:
        raise RuntimeError(f"sources without both a lock entry and an adapter: {sorted(unpaired)}")
    return [
        Source(
            name=entry["name"],
            license=entry["license"],
            title=entry["title"],
            attribution=entry["attribution"],
            files=tuple(PinnedFile(**file) for file in entry["files"]),
            **adapters[entry["name"]],
        )
        for entry in entries
    ]
