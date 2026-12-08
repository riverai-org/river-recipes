"""``build-records``: select pages, reduce each to a record, and write the four record sets.

The sets, and what each is for:

- ``train``: the pages the adapter is trained on;
- ``dev``: read during training to show whether the run is learning; chooses nothing;
- ``threshold``: the pages the decision thresholds are set on;
- ``test``: read once, after the adapter and the thresholds are fixed.

``train``, ``dev`` and ``threshold`` are disjoint parts of the source's training pool, and ``test`` comes from its
test pool. Selection sees a page's id and class and nothing else. Within a pool and a class the pages are put in
the order of ``selection_key``, the SHA-256 of a fixed salt and the id; the first go to ``threshold``, the next to
``dev`` and the next to ``train``, and ``test`` takes the first of its own pool. The order does not follow the
order of the files or the time a page was collected, and anyone can repeat it.

A selected page is then read and reduced by ``page.extract``. A page is left out, and counted under a reason, when
its URL is not an http(s) address (``url``), when its HTML is missing (``html``), or when its prompt and answer
are longer than ``training.max_tokens`` for the recipe's tokenizer (``too_long``). A page that is left out is not
replaced by another, so a set can be smaller than its quota, and nothing is shortened to fit.

Kit-built phishing pages repeat their text under many addresses. ``content_key`` is the digest of a record without
its address line, and the manifest counts the test records whose key is also the key of a train, dev or threshold
record. ``evaluate`` reports its numbers a second time without those test pages.

``manifest.json`` records the source, the quotas, the selection and every count, per set and class: pages
selected, left out by reason and kept, pages that reached the text limit, pages with no text at all outside
scripts and hidden elements, and the token lengths of the kept records. It also holds the SHA-256 and size of each record file. ``load_set`` refuses a file that does not match it. The digest is of the uncompressed lines, because
compressed bytes vary between zlib builds.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Protocol

from phishing_detection_recipe import __version__
from phishing_detection_recipe.page import TEXT_CHARS, TITLE_CHARS, Excluded, extract
from phishing_detection_recipe.phreshphish import RawPage
from phishing_detection_recipe.prompt import prompt_ids
from phishing_detection_recipe.schema import LABELS, Record, lines, read_jsonl

SETS = ("train", "dev", "threshold", "test")
TRAIN_POOL_ORDER = ("threshold", "dev", "train")  # the order in which the ordered ids of the training pool are dealt
REASONS = ("url", "html", "too_long")
SELECTION_SALT = "phishing-detection-recipe/selection/1"


def selection_key(record_id: str) -> str:
    """Where a page stands in the selection order of its pool and class."""
    return hashlib.sha256(f"{SELECTION_SALT}:{record_id}".encode()).hexdigest()


def content_key(state: str) -> str:
    """A digest of a record without its first line, the address: equal for pages that differ only in address."""
    return hashlib.sha256(state.partition("\n")[2].encode("utf-8")).hexdigest()


def percentile(ordered: list[int], share: float) -> int:
    """The smallest of the ordered values with at least ``share`` of them at or below it."""
    return ordered[max(0, math.ceil(len(ordered) * share) - 1)] if ordered else 0


def token_summary(lengths: list[int]) -> dict[str, int]:
    ordered = sorted(lengths)
    return {"median": percentile(ordered, 0.5), "p95": percentile(ordered, 0.95), "max": ordered[-1] if ordered else 0}


class PageSource(Protocol):
    name: str
    fixture: bool

    def describe(self) -> dict[str, Any]: ...

    def candidates(self) -> dict[str, dict[str, list[str]]]: ...

    def pages(
        self, split: str, wanted: dict[str, str], forbidden: frozenset[str] = frozenset()
    ) -> Iterator[RawPage]: ...


class ListSource:
    """Pages held in memory, each marked as a page of the train or of the test split."""

    def __init__(self, name: str, pages: list[tuple[str, RawPage]], *, fixture: bool, detail: dict[str, Any]) -> None:
        self.name, self.fixture, self._pages, self._detail = name, fixture, pages, detail
        ids = [page.id for _, page in pages]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{name}: two pages share an id")

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, **self._detail}

    def candidates(self) -> dict[str, dict[str, list[str]]]:
        pools: dict[str, dict[str, list[str]]] = {split: {label: [] for label in LABELS} for split in ("train", "test")}
        for split, page in self._pages:
            pools[split][page.label].append(page.id)
        return pools

    def pages(self, split: str, wanted: dict[str, str], forbidden: frozenset[str] = frozenset()) -> Iterator[RawPage]:
        for page_split, page in self._pages:
            if page_split != split:
                continue
            if page.id in forbidden:
                raise ValueError(f"page {page.id} of the {split} split was selected for another set")
            if page.id in wanted:
                yield page


def own_pages(path: Path) -> ListSource:
    """Your own pages from a JSON Lines file: ``url``, ``html``, ``label`` and ``split`` on every line.

    ``label`` is ``"benign"`` or ``"phish"`` and ``split`` is ``"train"`` or ``"test"``. ``id`` is optional; without
    it a page's id is the SHA-256 of its URL and HTML.
    """
    pages = []
    with path.open(encoding="utf-8") as handle:
        for number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            entry = json.loads(line)
            missing = [name for name in ("url", "html", "label", "split") if name not in entry]
            if missing or entry["label"] not in LABELS or entry["split"] not in ("train", "test"):
                raise ValueError(
                    f"{path}:{number}: a page needs url, html, label ('benign' or 'phish') and split ('train' or "
                    "'test')"
                )
            page_id = str(entry.get("id") or hashlib.sha256(f"{entry['url']}\n{entry['html']}".encode()).hexdigest())
            page = RawPage(id=page_id, url=entry["url"], html=entry["html"], label=entry["label"])
            pages.append((entry["split"], page))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return ListSource(f"own:{path.name}", pages, fixture=False, detail={"license": "not reviewed", "sha256": digest})


def select(
    candidates: dict[str, dict[str, list[str]]], quotas: dict[str, dict[str, int]]
) -> dict[str, dict[str, list[str]]]:
    """The ids of every set, per class: the first of each pool in the selection order, dealt in a fixed order."""
    selected: dict[str, dict[str, list[str]]] = {name: {} for name in SETS}
    for label in LABELS:
        pool = sorted(candidates["train"][label], key=selection_key)
        needed = sum(quotas[name][label] for name in TRAIN_POOL_ORDER)
        if len(pool) < needed:
            raise ValueError(
                f"the training pool has {len(pool)} {label} pages and the quotas ask for {needed}; lower "
                f"data.train_{label}, data.dev_{label} or data.threshold_{label}"
            )
        start = 0
        for name in TRAIN_POOL_ORDER:
            selected[name][label] = pool[start : start + quotas[name][label]]
            start += quotas[name][label]
        pool = sorted(candidates["test"][label], key=selection_key)
        if len(pool) < quotas["test"][label]:
            raise ValueError(
                f"the test pool has {len(pool)} {label} pages and the quota asks for {quotas['test'][label]}; lower "
                f"data.test_{label}"
            )
        selected["test"][label] = pool[: quotas["test"][label]]
    train_side = {i for name in TRAIN_POOL_ORDER for ids in selected[name].values() for i in ids}
    test_side = {i for ids in selected["test"].values() for i in ids}
    counted = sum(len(ids) for sets in selected.values() for ids in sets.values())
    if len(train_side | test_side) != counted:
        raise ValueError("a page was selected for two sets")
    return selected


def _write(path: Path, records: list[Record]) -> dict[str, Any]:
    digest, count = hashlib.sha256(), 0
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as handle:
        for line in lines(records):
            encoded = line.encode("utf-8")
            handle.write(encoded)
            digest.update(encoded)
            count += 1
    return {"sha256": digest.hexdigest(), "records": count}


def build_records(
    source: PageSource,
    out: Path,
    *,
    quotas: dict[str, dict[str, int]],
    tokenizer,
    max_tokens: int,
    tokenizer_name: list[str | None] | None = None,
    notices: str | None = None,
    log=lambda message: None,
) -> dict[str, Any]:
    """Write the four record sets and their manifest to ``out``, and return the manifest."""
    selected = select(source.candidates(), quotas)
    owner = {i: (name, label) for name, sets in selected.items() for label, ids in sets.items() for i in ids}
    counts: dict[str, dict[str, dict[str, Any]]] = {
        name: {
            label: {
                "selected": len(selected[name][label]),
                "left_out": dict.fromkeys(REASONS, 0),
                "reached_text_limit": 0,
                "no_text": 0,
            }
            for label in LABELS
        }
        for name in SETS
    }
    records: dict[str, list[Record]] = {name: [] for name in SETS}
    tokens: dict[tuple[str, str], list[int]] = {(name, label): [] for name in SETS for label in LABELS}
    found: set[str] = set()
    train_side = frozenset(i for i, (name, _) in owner.items() if name != "test")
    for split, forbidden in (("train", frozenset()), ("test", train_side)):
        wanted = {i: label for i, (name, label) in owner.items() if (name == "test") == (split == "test")}
        for page in source.pages(split, wanted, forbidden):
            if page.id in found:
                raise ValueError(f"record {page.id} occurs twice in the source")
            found.add(page.id)
            name, label = owner[page.id]
            try:
                reduced = extract(page.url, page.html)
                state = reduced.state()
                length = len(prompt_ids(tokenizer, state)) + 1
                if length > max_tokens:
                    raise Excluded("too_long")
            except Excluded as excluded:
                counts[name][label]["left_out"][excluded.reason] += 1
                continue
            counts[name][label]["reached_text_limit"] += reduced.text_limit_reached
            counts[name][label]["no_text"] += not reduced.text  # kept: a page that draws itself with scripts
            tokens[name, label].append(length)
            records[name].append(
                Record(id=page.id, label=label, state=state, source=source.name, fixture=source.fixture)
            )
            if len(found) % 2000 == 0:
                log(f"{len(found)} of {len(owner)} selected pages read")
    if len(found) != len(owner):
        raise ValueError(f"{len(owner) - len(found)} selected pages were not found in the source")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in SETS:
        records[name].sort(key=lambda record: record.id)
        files[f"{name}.jsonl.gz"] = _write(out / f"{name}.jsonl.gz", records[name])
        for label in LABELS:
            counts[name][label]["records"] = sum(record.label == label for record in records[name])
            counts[name][label]["tokens"] = token_summary(tokens[name, label])
    seen = {content_key(record.state) for name in TRAIN_POOL_ORDER for record in records[name]}
    repeated = {
        label: sum(record.label == label and content_key(record.state) in seen for record in records["test"])
        for label in LABELS
    }
    manifest = {
        "schema": 1,
        "package": __version__,
        "fixture": source.fixture,
        "source": source.describe(),
        "quotas": quotas,
        "selection": {
            "order": "within a pool and a class, by the SHA-256 of the salt, a colon and the record id; from the "
            "training pool the first go to threshold, the next to dev and the next to train; test takes the first "
            "of the test pool",
            "salt": SELECTION_SALT,
        },
        "extraction": {"title_chars": TITLE_CHARS, "text_chars": TEXT_CHARS},
        "length_rule": {
            "max_tokens": max_tokens,
            "tokenizer": tokenizer_name or [getattr(tokenizer, "name_or_path", None), None],
        },
        "sets": counts,
        "tokens": {name: token_summary([n for label in LABELS for n in tokens[name, label]]) for name in SETS},
        "test_records_repeating_a_training_record": {
            "rule": "the record without its address line is identical to that of a train, dev or threshold record",
            **repeated,
        },
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if notices:
        (out / "NOTICES.md").write_text(notices, encoding="utf-8")
    return manifest


def load_manifest(directory: Path) -> dict[str, Any]:
    path = directory / "manifest.json"
    if not path.is_file():
        raise SystemExit(f"{directory} holds no records; run: python -m phishing_detection_recipe build-records")
    return json.loads(path.read_text(encoding="utf-8"))


def load_set(directory: Path, name: str, manifest: dict[str, Any] | None = None) -> list[Record]:
    """The records of one set, after checking the file against the manifest."""
    expected = (manifest or load_manifest(directory))["files"][f"{name}.jsonl.gz"]
    records = list(read_jsonl(directory / f"{name}.jsonl.gz"))
    digest = hashlib.sha256("".join(lines(records)).encode("utf-8")).hexdigest()
    if digest != expected["sha256"] or len(records) != expected["records"]:
        raise RuntimeError(f"{directory / name}.jsonl.gz does not match manifest.json; build the records again")
    return records


def repeated_test_ids(directory: Path, manifest: dict[str, Any]) -> set[str]:
    """The ids of the test records that repeat a train, dev or threshold record, address apart."""
    seen = {content_key(r.state) for name in TRAIN_POOL_ORDER for r in load_set(directory, name, manifest)}
    return {record.id for record in load_set(directory, "test", manifest) if content_key(record.state) in seen}


def check_length_rule(manifest: dict[str, Any], recipe) -> None:
    """Refuse records that were measured against another token limit or tokenizer than the recipe's."""
    rule = manifest["length_rule"]
    wanted = [recipe.model.tokenizer or recipe.model.name, recipe.model.tokenizer_revision]
    if manifest["fixture"]:
        return
    if rule["max_tokens"] != recipe.training.max_tokens or rule["tokenizer"] != wanted:
        raise SystemExit(
            f"the records were built for max_tokens = {rule['max_tokens']} and tokenizer {rule['tokenizer']}, and the "
            f"recipe has {recipe.training.max_tokens} and {wanted}; build them again with this recipe"
        )
