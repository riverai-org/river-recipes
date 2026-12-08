"""PhreshPhish as a source of pages: the pinned files, and how pages are read from them.

``sources.lock.json`` pins the dataset's repository to one commit and every file this recipe reads to a size and
a SHA-256, and records the publisher's own licence terms. DATA_LICENSES.md explains the entry.

The recipe reads three kinds of file:

- some shards of the publisher's train split (``data/train-*.parquet``): the pool that the training, dev and
  threshold pages are selected from;
- the publisher's two full benchmark lists (``benchmark/benign.txt`` and ``benchmark/phish.txt``): the record ids
  of the test pages its benchmarks are made of. The test pages are selected from these lists;
- every shard of the publisher's test split (``data/test-*.parquet``), in which the selected test pages are found.

A page is selected by its record id and its class and by nothing else. The page itself, its URL and its HTML, is
read only after the selection is fixed.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

from phishing_detection_recipe.schema import BENIGN, LABELS, PHISH

COLUMNS = ("sha256", "url", "html", "label")
BATCH_ROWS = 64


@dataclass(frozen=True)
class PinnedFile:
    path: str
    url: str
    sha256: str
    bytes: int
    role: str  # "train", "test", "benchmark-benign" or "benchmark-phish"


@dataclass(frozen=True)
class RawPage:
    id: str
    url: Any
    html: Any
    label: str


def load_lock() -> dict[str, Any]:
    return json.loads(
        resources.files("phishing_detection_recipe").joinpath("sources.lock.json").read_text(encoding="utf-8")
    )


def pinned_files(lock: dict[str, Any] | None = None) -> list[PinnedFile]:
    return [PinnedFile(**entry) for entry in (lock or load_lock())["files"]]


def read_id_list(path: Path) -> list[str]:
    """The record ids of one benchmark list: one per line."""
    ids = path.read_text(encoding="utf-8").split()
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path.name} names a record more than once")
    return ids


def _batches(path: Path, columns: tuple[str, ...]):
    import pyarrow.parquet as pq

    shard = pq.ParquetFile(path)
    missing = sorted(set(columns) - set(shard.schema_arrow.names))
    if missing:
        raise ValueError(f"{path.name} has no column {', '.join(missing)}")
    # Single-threaded and in small batches: a shard holds thousands of pages and some are megabytes long.
    yield from shard.iter_batches(batch_size=BATCH_ROWS, columns=list(columns), use_threads=False)


class PhreshPhishSource:
    """The verified files under ``raw``, laid out as in the dataset's repository."""

    name = "phreshphish"
    fixture = False

    def __init__(self, raw: Path, lock: dict[str, Any] | None = None) -> None:
        self.raw = raw
        self.lock = lock or load_lock()
        self.files = pinned_files(self.lock)

    def _paths(self, role: str) -> list[Path]:
        return [self.raw / pin.path for pin in self.files if pin.role == role]

    def describe(self) -> dict[str, Any]:
        dataset = self.lock["dataset"]
        return {
            "name": self.name,
            "repository": dataset["repository"],
            "commit": dataset["commit"],
            "license": dataset["license"],
            "condition": dataset["condition"],
            "train_shards": [pin.path for pin in self.files if pin.role == "train"],
            "train_shards_rule": self.lock["train_shards_rule"],
        }

    def candidates(self) -> dict[str, dict[str, list[str]]]:
        """The record ids each split's pages are selected from, per class."""
        train: dict[str, list[str]] = {label: [] for label in LABELS}
        for path in self._paths("train"):
            for batch in _batches(path, ("sha256", "label")):
                for record_id, label in zip(
                    batch.column("sha256").to_pylist(), batch.column("label").to_pylist(), strict=True
                ):
                    if label not in train:
                        raise ValueError(f"{path.name}: record {record_id} has the label {label!r}")
                    train[label].append(record_id)
        test = {
            BENIGN: [i for path in self._paths("benchmark-benign") for i in read_id_list(path)],
            PHISH: [i for path in self._paths("benchmark-phish") for i in read_id_list(path)],
        }
        expected = self.lock["benchmark_lists"]
        found = {label: len(ids) for label, ids in test.items()}
        if found != expected or set(test[BENIGN]) & set(test[PHISH]):
            raise ValueError(f"the benchmark lists hold {found}, not the disjoint {expected} the lock records")
        return {"train": train, "test": test}

    def pages(self, split: str, wanted: dict[str, str], forbidden: frozenset[str] = frozenset()) -> Iterator[RawPage]:
        """The pages of ``split`` whose id is in ``wanted`` (id to expected class), in file order.

        A wanted page whose label is not the expected class is an error, and so is any page of this split whose id
        is in ``forbidden``: that is how a page of the test split is kept out of the other sets.
        """
        for path in self._paths(split):
            for batch in _batches(path, COLUMNS):
                ids = batch.column("sha256").to_pylist()
                clash = forbidden.intersection(ids)
                if clash:
                    raise ValueError(f"{path.name} holds {len(clash)} record(s) that another set selected")
                for index, record_id in enumerate(ids):
                    if record_id not in wanted:
                        continue
                    label = batch.column("label")[index].as_py()
                    if label != wanted[record_id]:
                        raise ValueError(
                            f"{path.name}: record {record_id} is labelled {label!r}, but was selected as "
                            f"{wanted[record_id]!r}"
                        )
                    yield RawPage(
                        id=record_id,
                        url=batch.column("url")[index].as_py(),
                        html=batch.column("html")[index].as_py(),
                        label=label,
                    )
