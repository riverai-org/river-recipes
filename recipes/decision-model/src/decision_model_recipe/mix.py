"""``build-mix``: recast the verified source files into one training mix.

For each allowlisted source: check its files against their pins, read the training rows, shuffle them with the
seed and recast each into a ``Record``, dropping duplicates. ``dev_per_source`` records are held out of every
source, ``cap * scale`` of the others go to ``train``, and the rest are not used.
The output directory holds ``train.jsonl.gz``, ``dev.jsonl.gz``, ``manifest.json`` and ``NOTICES.md``, the
attributions that must stay with the records.

The manifest is what a run pins itself to: the seed, the SHA-256 of both record files' contents, and per source the
licence, the pinned input files and the row counts at every stage. Given the same package, seed and scale, a
rebuild writes the same records in the same order, and so the same digests.

The dev slice is held out of train, and so is every record that is the same item as a dev record in another form
(``group_of``). It shows whether a run is learning; it is drawn from the same training files, so it is not a
benchmark.

Beside the mix, ``build-mix`` writes ``massive-held-out-languages.jsonl``: MASSIVE requests in the languages the mix
does not train on, whose utterances appear nowhere in the mix in any language. It is not part of the mix and no run
reads it; ``evaluate --records`` does, to show whether what a run learned carries over to other languages.

``records`` adds files of your own records to the mix, each as a source of its own that is split the same way and
never capped. A file is JSON Lines in the shape of ``schema.Record``; ``own_records`` checks every line, because a
record whose answer is not one of its options would otherwise be skipped silently at training time.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from decision_model_recipe import __version__
from decision_model_recipe.data_setup import verify
from decision_model_recipe.fixtures import LICENSE as FIXTURE_LICENSE
from decision_model_recipe.fixtures import SOURCE as FIXTURE_SOURCE
from decision_model_recipe.fixtures import fixture_records
from decision_model_recipe.notices import render as render_notices
from decision_model_recipe.prompt import gold_position
from decision_model_recipe.schema import (
    KINDS,
    MAX_OPTIONS,
    NOUL_KEYS,
    Record,
    as_text,
    content_hash,
    read_jsonl,
    record_hash,
)
from decision_model_recipe.sources import Source, massive_rows, registry

TRAIN, DEV, MANIFEST, NOTICES = "train.jsonl.gz", "dev.jsonl.gz", "manifest.json", "NOTICES.md"
HELD_OUT_LANGUAGES = "massive-held-out-languages.jsonl"


def pull(source: Source, directory: Path, *, seed: int) -> tuple[list[Record], dict[str, int]]:
    """Every unique record of one source in a seeded order, and the counts behind them."""
    rows = list(source.rows(directory))
    if source.prime is not None:
        source.prime(rows)
    order = list(range(len(rows)))
    random.Random(f"{seed}:{source.name}").shuffle(order)
    records: list[Record] = []
    seen: set[str] = set()
    counts = {"rows": len(rows), "rejected": 0, "duplicates": 0}
    for index in order:
        record = source.adapt(rows[index], index)
        if record is None:
            counts["rejected"] += 1
            continue
        key = record_hash(record)
        if key in seen:
            counts["duplicates"] += 1
            continue
        seen.add(key)
        records.append(record)
    return records, counts


OWN_LICENSE = "your own records; this recipe has not reviewed their terms"


def _checked(payload: Any, default_id: str, source: str) -> Record:
    """One line of your own records as a ``Record``, or a ``ValueError`` that says what is wrong with it.

    Every shape the rest of the package relies on is checked here, where the line number is known: a wrong one
    would otherwise fail later without it, or render options the writer did not mean.
    """
    if not isinstance(payload, dict):
        raise TypeError("a line must be a JSON object")
    state, questions, expected = payload.get("state"), payload.get("questions"), payload.get("expected")
    # id, area, meta and meta.group may be left out or null; anything else has to be of its kind.
    identifier, area = payload.get("id"), payload.get("area")
    meta = {} if payload.get("meta") is None else payload["meta"]
    if state is None or (isinstance(state, str) and not state.strip()):
        raise ValueError("a record needs a state")
    if not isinstance(questions, dict) or not questions:
        raise ValueError("a record needs at least one question, as an object of key to question")
    if not isinstance(expected, dict):
        raise TypeError("expected must be an object of question key to gold answer")
    if not (identifier is None or (isinstance(identifier, (str, int)) and str(identifier).strip())) or isinstance(identifier, bool):  # fmt: skip
        raise ValueError("id must be a string that is not empty, or a whole number")
    if not (area is None or isinstance(area, str)):
        raise TypeError("area must be a string")
    if not isinstance(meta, dict) or not (meta.get("group") is None or isinstance(meta["group"], str)):
        raise TypeError("meta must be an object, and meta.group a string")
    for key, question in questions.items():
        if not isinstance(question, dict):
            raise TypeError(f"question {key!r} must be an object")
        kind, criteria, instructions = question.get("kind"), question.get("criteria"), question.get("instructions")
        if kind not in KINDS:
            raise ValueError(f"question {key!r} has the unknown kind {kind!r}; one of {KINDS}")
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError(f"question {key!r} needs instructions, as a string")
        texts = list(criteria.values()) if isinstance(criteria, dict) else criteria
        if kind == "choice":
            fits = isinstance(criteria, dict) and all(name.strip() for name in criteria)
            fits = fits and all(text is None or isinstance(text, str) for text in texts)
            shape = "an object of option name to a description or null"
        elif kind == "score":
            fits = isinstance(criteria, list) and all(isinstance(text, str) and text.strip() for text in texts)
            shape = "a list of level descriptions, lowest first"
        else:
            fits = criteria is None or (
                isinstance(criteria, dict) and set(criteria) <= set(NOUL_KEYS) and all(t is None or isinstance(t, str) for t in texts)
            )  # fmt: skip
            shape = 'absent, or an object with "false" and "true" descriptions'
        if not fits:
            raise ValueError(f"question {key!r}: the criteria of a {kind} question must be {shape}")
    record = Record.from_json(
        {
            **payload,
            "id": default_id if identifier is None else str(identifier),
            "source": source,
            "area": (area or "").strip() or "other",
            "meta": {name: value for name, value in meta.items() if (name, value) != ("group", None)},
            "fixture": False,
            "license": "",
        }
    )
    for key, question in record.questions.items():
        keys = question.option_keys()
        if not 2 <= len(keys) <= MAX_OPTIONS:
            raise ValueError(f"question {key!r} needs 2 to {MAX_OPTIONS} options, got {len(keys)}")
        if gold_position(question, keys, record.expected.get(key)) is None:
            raise ValueError(
                f"question {key!r} has no gold answer among its options {keys[:6]}: "
                f"expected[{key!r}] is {record.expected.get(key)!r}"
            )
    record_hash(record)  # renders every option, as the mix and the prompt will
    return record


def own_records(path: Path) -> tuple[str, list[Record]]:
    """The records of one of your own files and the source name they go under: the file's name up to its first dot.

    Each line is a JSON object with ``state``, ``questions`` (key to ``{"kind", "instructions", "criteria"}``) and
    ``expected`` (key to the gold answer). ``id``, ``area`` and ``meta`` are optional. Every question must have a
    gold answer that is one of its options.
    """
    name = path.name.split(".")[0].strip()
    if not name:
        raise ValueError(f"{path}: the source is named after the file, so it needs a name before its first dot")
    opener = gzip.open if path.suffix == ".gz" else open
    records: list[Record] = []
    with opener(path, "rt", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                records.append(_checked(json.loads(line), f"{name}:{number}", name))
            except (KeyError, TypeError, AttributeError, ValueError) as error:
                raise ValueError(f"{path}, line {number}: {error}") from error
    if not records:
        raise ValueError(f"{path} holds no records")
    return name, records


def unique(records: list[Record], *, seed: int, name: str) -> tuple[list[Record], dict[str, int]]:
    """``records`` in a seeded order without duplicates, and the counts behind them."""
    order = list(range(len(records)))
    random.Random(f"{seed}:{name}").shuffle(order)
    kept: dict[str, Record] = {}
    for index in order:
        kept.setdefault(record_hash(records[index]), records[index])
    return list(kept.values()), {"rows": len(records), "rejected": 0, "duplicates": len(records) - len(kept)}


def held_out_languages(source: Source, directory: Path, mix: list[Record], *, count: int, seed: int) -> list[dict]:
    """``count`` MASSIVE questions in languages the mix does not train on, as lines for ``evaluate --records``.

    Each is a different utterance, and none of them is an utterance the mix holds in any language, train or dev.
    ``source`` is MASSIVE with its adapter primed, so the questions offer the same intents as the mix's.
    """
    used = {record.meta["group"] for record in mix if record.source == source.name}
    rows = [row for row in massive_rows(directory, trained=False) if f"{source.name}:{row.get('id')}" not in used]
    random.Random(f"{seed}:held-out-languages").shuffle(rows)
    lines: dict[str, dict] = {}
    for row in rows:
        record = None if str(row.get("id")) in lines else source.adapt(row, len(lines))
        if record is None:
            continue
        lines[str(row["id"])] = {
            "id": f"{row['locale']}-{row['id']}",
            "area": record.area,
            "state": record.state,
            "questions": {key: {"kind": q.kind, "instructions": q.instructions, "criteria": q.criteria} for key, q in record.questions.items()},
            "expected": record.expected,
            "meta": {"locale": row["locale"]},
        }  # fmt: skip
        if len(lines) == count:
            break
    return list(lines.values())


def group_of(record: Record) -> str:
    """What must not straddle train and dev: a record's declared group, or else its state.

    A source declares a group when one item appears in several records (one MASSIVE utterance in twelve languages).
    Without one, records with the same state are still the same item asked again.
    """
    return record.meta.get("group") or f"{record.source}:{content_hash(as_text(record.state))}"


def split(
    pulled: dict[str, list[Record]], *, caps: dict[str, int], seed: int, dev_per_source: int
) -> tuple[list[Record], list[Record], dict[str, Counter]]:
    """Hold ``dev_per_source`` records of every source out as dev and shuffle up to its cap of the rest into train.

    Dev records come from distinct groups, so no two are the same item, and every other record of those groups is
    left out of train. That keeps dev questions independent of each other and unseen in training.
    """
    seen: set[str] = set()
    drops: dict[str, Counter] = {name: Counter() for name in pulled}
    rng = random.Random(seed)
    train: list[Record] = []
    dev: list[Record] = []
    for name in sorted(pulled):
        kept = []
        for record in pulled[name]:
            key = record_hash(record)
            if key in seen:
                drops[name]["duplicate_across_sources"] += 1
            else:
                seen.add(key)
                kept.append(record)
        rng.shuffle(kept)
        take = min(dev_per_source, len(kept) // 10)
        groups = [group_of(record) for record in kept]
        held: dict[str, Record] = {}
        for record, group in zip(kept, groups, strict=True):
            if len(held) == take:
                break
            held.setdefault(group, record)
        rest = [record for record, group in zip(kept, groups, strict=True) if group not in held]
        drops[name]["shares_a_group_with_dev"] += len(kept) - len(held) - len(rest)
        drops[name]["beyond_the_cap"] += max(0, len(rest) - caps[name])
        dev.extend(held.values())
        train.extend(rest[: caps[name]])
    rng.shuffle(dev)
    rng.shuffle(train)
    return train, dev, {name: +counter for name, counter in drops.items()}


def write_records(path: Path, records: list[Record]) -> str:
    """Write a gzip JSONL file and return the SHA-256 of its uncompressed lines.

    The digest is of the content, not the archive: compressed bytes can differ between zlib builds.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as handle:
        for record in records:
            line = (json.dumps(record.to_json(), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
            digest.update(line)
            handle.write(line)
    return digest.hexdigest()


def content_sha256(path: Path) -> str:
    with gzip.open(path, "rb") as handle:
        return hashlib.sha256(handle.read()).hexdigest()


def _kinds(records: list[Record]) -> dict[str, int]:
    return dict(sorted(Counter(question.kind for record in records for question in record.questions.values()).items()))


def _write(out: Path, train: list[Record], dev: list[Record], manifest: dict[str, Any]) -> dict[str, Any]:
    manifest["files"] = {
        TRAIN: {"sha256": write_records(out / TRAIN, train), "records": len(train)},
        DEV: {"sha256": write_records(out / DEV, dev), "records": len(dev)},
    }
    manifest["kinds"] = _kinds(train)
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def build_mix(
    data_dir: Path,
    out: Path,
    *,
    seed: int = 42,
    scale: float = 1.0,
    dev_per_source: int = 400,
    records: tuple[Path, ...] = (),
    public: bool = True,
    held_out: int = 800,
    log=print,
) -> dict[str, Any]:
    if held_out < 0:
        raise ValueError("held_out must not be negative")
    sources = registry() if public else []
    if not sources and not records:
        raise ValueError("a mix needs the public sources, files of your own records, or both")
    pulled: dict[str, list[Record]] = {}
    stats: dict[str, dict[str, Any]] = {}
    for path in records:
        name, own = own_records(path)
        if name in pulled or name in {source.name for source in sources}:
            raise ValueError(f"{path}: a source named {name!r} is already in the mix; rename the file")
        pulled[name], counts = unique(own, seed=seed, name=name)
        stats[name] = {
            "license": OWN_LICENSE,
            "attribution": None,
            "area": Counter(record.area for record in own).most_common(1)[0][0],
            "cap": len(own),
            **counts,
            "inputs": [
                {"path": path.name, "url": None, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "bytes": path.stat().st_size}
            ],
        }  # fmt: skip
        log(f"{name:<10} your records  {counts['rows']:>7}  unique {len(pulled[name]):>7}")
    directories: dict[str, Path] = {}
    for source in sources:
        directory = directories[source.name] = verify(data_dir, source)
        cap = max(1, int(source.cap * scale))
        pulled[source.name], counts = pull(source, directory, seed=seed)
        stats[source.name] = {
            "license": source.license,
            "attribution": source.attribution,
            "area": source.area,
            "cap": cap,
            **counts,
            "inputs": [
                {"path": pin.path, "url": pin.url, "sha256": pin.sha256, "bytes": pin.bytes} for pin in source.files
            ],
        }
        log(
            f"{source.name:<10} training rows {counts['rows']:>7}  unique {len(pulled[source.name]):>7}  {source.license}"
        )
    caps = {name: entry["cap"] for name, entry in stats.items()}
    train, dev, drops = split(pulled, caps=caps, seed=seed, dev_per_source=dev_per_source)
    for name, entry in stats.items():
        entry.update(
            dropped=dict(drops[name]),
            train=sum(1 for r in train if r.source == name),
            dev=sum(1 for r in dev if r.source == name),
        )
    manifest = {
        "recipe": __version__,
        "fixture": False,
        "seed": seed,
        "scale": scale,
        "dev_per_source": dev_per_source,
        "sources": stats,
    }
    out.mkdir(parents=True, exist_ok=True)
    for sidecar in (HELD_OUT_LANGUAGES, NOTICES):  # an earlier build into this directory may have left them
        (out / sidecar).unlink(missing_ok=True)
    massive = next((source for source in sources if source.name == "massive"), None)
    lines = (
        held_out_languages(massive, directories[massive.name], train + dev, count=held_out, seed=seed)
        if massive is not None and held_out
        else []
    )
    if lines:
        text = "".join(json.dumps(line, ensure_ascii=False, sort_keys=True) + "\n" for line in lines)
        (out / HELD_OUT_LANGUAGES).write_text(text, encoding="utf-8")
        manifest["held_out_languages"] = {
            "file": HELD_OUT_LANGUAGES,
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "records": len(lines),
            "languages": len({line["meta"]["locale"] for line in lines}),
        }
    if massive is not None and held_out:
        short = "" if len(lines) == held_out else f" of the {held_out} asked for: the mix uses the other utterances"
        log(f"{HELD_OUT_LANGUAGES}: {len(lines)} questions in languages the mix does not train on{short}")
    manifest = _write(out, train, dev, manifest)
    if sources:
        (out / NOTICES).write_text(render_notices([source.name for source in sources]), encoding="utf-8")
    return manifest


def build_fixture_mix(out: Path, *, records: int = 96, seed: int = 0) -> dict[str, Any]:
    """A mix of generated smoke records, flagged so that a real run refuses it."""
    generated = fixture_records(records, seed=seed)
    dev_count = max(4, records // 6)
    dev, train = generated[:dev_count], generated[dev_count:]
    manifest = {
        "recipe": __version__,
        "fixture": True,
        "seed": seed,
        "sources": {FIXTURE_SOURCE: {"license": FIXTURE_LICENSE, "train": len(train), "dev": len(dev), "inputs": []}},
    }
    return _write(out, train, dev, manifest)


def load_manifest(mix: Path) -> dict[str, Any]:
    path = mix / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(
            f"{mix} is not a built mix (no {MANIFEST}); run: python -m decision_model_recipe build-mix"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def load_mix(mix: Path) -> tuple[list[Record], list[Record], dict[str, Any]]:
    """The train and dev records of a built mix, after checking both files against the manifest."""
    manifest = load_manifest(mix)
    for name in (TRAIN, DEV):
        if content_sha256(mix / name) != manifest["files"][name]["sha256"]:
            raise RuntimeError(f"{mix / name} does not match its manifest; rebuild the mix")
    return list(read_jsonl(mix / TRAIN)), list(read_jsonl(mix / DEV)), manifest
