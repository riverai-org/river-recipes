"""``evaluate``: measure the base model, or the adapter a run saved, on pages no step trained on.

The evaluation has a fixed order, and each stage leaves a file the next one needs:

1. ``threshold-scores.jsonl``: a score for every threshold page. These pages come from the training split and are
   in no other set.
2. ``thresholds.json``: the cut for each false-alarm target, set on the benign threshold pages. It is written
   once. If it is already there, it must equal what the scores give, or the evaluation stops.
3. ``test-scores.jsonl``: a score for every test page. The test records are not opened before ``thresholds.json``
   exists, and a page that has a score is never scored again.
4. ``results.json``: the labels joined to the scores, and the numbers ``metrics.py`` defines. They are given
   twice: for the test set as drawn, which is the result, and under ``without_repeats`` for the test pages that do
   not repeat a train, dev or threshold record, address apart. Both readings use the same thresholds. Each
   reading also holds the two baselines of ``baselines.py``, which use no model, and the model's margin over the
   length baseline on the same pages.

A score is read from the prompt alone. The rows of a score call are built from a page's id and its text; the label
is joined only in stages 2 and 4. An interrupted evaluation continues where it stopped: scores are appended call
by call, and ``evaluated.json`` records what is being measured, which a continued evaluation must match.

``compare`` sets two evaluations of the same test pages side by side: the difference in each number, with an
interval that resamples the same pages for both, for the test set as drawn and again without the test pages that
repeat a training page.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from phishing_detection_recipe import metrics
from phishing_detection_recipe.baselines import Baselines
from phishing_detection_recipe.loss import score_row
from phishing_detection_recipe.prompt import code_ids as option_code_ids
from phishing_detection_recipe.prompt import prompt_ids
from phishing_detection_recipe.records import load_manifest, load_set, repeated_test_ids
from phishing_detection_recipe.schema import BENIGN, LABELS, PHISH, Record
from phishing_detection_recipe.train import atomic_json, log


def read_scores(path: Path) -> dict[str, float | None]:
    if not path.is_file():
        return {}
    scores: dict[str, float | None] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            scores[entry["id"]] = entry["score"]
    return scores


def score_pages(
    backend,
    pages: list[tuple[str, str]],
    path: Path,
    *,
    max_tokens: int,
    rows_per_call: int,
) -> dict[str, float | None]:
    """A score for every ``(id, text)`` page, appended to ``path``; pages already in the file are not read again."""
    scores = read_scores(path)
    todo = [(page_id, text) for page_id, text in pages if page_id not in scores]
    if not todo:
        return scores
    tokenizer = backend.tokenizer
    codes = option_code_ids(tokenizer)
    positive = LABELS.index(PHISH)
    path.parent.mkdir(parents=True, exist_ok=True)
    log(f"{path.name}: {len(todo)} of {len(pages)} pages to score")
    with path.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), rows_per_call):
            chunk = todo[start : start + rows_per_call]
            rows = []
            for slot, (page_id, text) in enumerate(chunk):
                ids = prompt_ids(tokenizer, text)
                if len(ids) + 1 > max_tokens:
                    raise RuntimeError(
                        f"record {page_id} is longer than training.max_tokens = {max_tokens}; the records were built "
                        "for another limit or tokenizer. Build them again for this recipe."
                    )
                rows.append(score_row(ids, codes, positive, slot))
            values = backend.scores(rows)
            for (page_id, _), value in zip(chunk, values, strict=True):
                score = float(value) if math.isfinite(value) else None
                scores[page_id] = score
                handle.write(json.dumps({"id": page_id, "score": score}) + "\n")
            handle.flush()
            done = start + len(chunk)
            if done % (rows_per_call * 50) < rows_per_call or done == len(todo):
                log(f"{path.name}: {done}/{len(todo)}")
    return scores


def by_class(records: list[Record], scores: dict[str, float | None]) -> dict[str, Any]:
    """The scores of the benign and of the phishing records, in record order, and how many had no usable score."""
    missing = [record.id for record in records if record.id not in scores]
    if missing:
        raise RuntimeError(f"{len(missing)} records have no score")
    return {
        **{label: metrics.usable([scores[r.id] for r in records if r.label == label]) for label in LABELS},
        "no_score": sum(scores[record.id] is None for record in records),
    }


def fit_thresholds(records: list[Record], scores: dict[str, float | None]) -> dict[str, Any]:
    split = by_class(records, scores)
    benign = split[BENIGN]
    cuts = {target: metrics.threshold(benign, target) for target in metrics.TARGETS}
    return {
        "set_on": {"benign_pages": len(benign), "no_score": split["no_score"]},
        "rule": "the lowest observed benign score with at most the target share of benign pages strictly above it; "
        "a page is flagged when its score is strictly above the threshold",
        "targets": {
            str(target): {"threshold": cut, "benign_pages_above": int((benign > cut).sum())}
            for target, cut in cuts.items()
        },
    }


def cuts_of(thresholds: dict[str, Any]) -> dict[float, float]:
    return {float(target): entry["threshold"] for target, entry in thresholds["targets"].items()}


def identity(recipe, manifest: dict[str, Any], checkpoint: str | None) -> dict[str, Any]:
    """What an evaluation measures, on which records and how; a continued evaluation must match it."""
    return {
        "model": recipe.model.name,
        "checkpoint": checkpoint,
        "records": {name: manifest["files"][f"{name}.jsonl.gz"]["sha256"] for name in ("threshold", "test")},
        "max_tokens": recipe.training.max_tokens,
        "tokenizer": [recipe.model.tokenizer or recipe.model.name, recipe.model.tokenizer_revision],
        "targets": list(metrics.TARGETS),
        "base_rates": list(metrics.BASE_RATES),
        "bootstrap": {"resamples": metrics.RESAMPLES, "seed": metrics.BOOTSTRAP_SEED},
    }


def check_identity(out: Path, measured: dict[str, Any]) -> None:
    """Record what this directory measures, or refuse a directory that measures something else."""
    path = out / "evaluated.json"
    if not path.is_file():
        atomic_json(path, measured)
        return
    saved = json.loads(path.read_text(encoding="utf-8"))
    changed = sorted(key for key in {*saved, *measured} if saved.get(key) != measured.get(key))
    if changed:
        raise RuntimeError(f"{out} holds an evaluation with a different {', '.join(changed)}; use another --out")


def finished(out: Path, measured: dict[str, Any]) -> bool:
    saved, results = out / "evaluated.json", out / "results.json"
    return saved.is_file() and results.is_file() and json.loads(saved.read_text(encoding="utf-8")) == measured


def evaluate(recipe, backend, records_dir: Path, out: Path, *, checkpoint: str | None) -> dict[str, Any]:
    """Run the stages that are not done yet, in order, and return the results."""
    manifest = load_manifest(records_dir)
    check_identity(out, identity(recipe, manifest, checkpoint))
    settings = {
        "max_tokens": recipe.training.max_tokens,
        "rows_per_call": recipe.evaluation.score_rows_per_call,
    }

    threshold_records = load_set(records_dir, "threshold", manifest)
    threshold_scores = score_pages(
        backend, [(r.id, r.state) for r in threshold_records], out / "threshold-scores.jsonl", **settings
    )
    thresholds = fit_thresholds(threshold_records, threshold_scores)
    path = out / "thresholds.json"
    if path.is_file():
        if json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(thresholds)):
            raise RuntimeError(f"{path} does not match the threshold scores beside it; the thresholds are not refitted")
    else:
        atomic_json(path, thresholds)
        log(f"thresholds written to {path}")

    # Only now are the test records opened.
    test_records = load_set(records_dir, "test", manifest)
    test_scores = score_pages(backend, [(r.id, r.state) for r in test_records], out / "test-scores.jsonl", **settings)
    split = by_class(test_records, test_scores)
    # The second reading opens the train, dev and threshold records to find the test pages that repeat one of them.
    repeats = repeated_test_ids(records_dir, manifest)
    fresh_records = [record for record in test_records if record.id not in repeats]
    fresh = by_class(fresh_records, test_scores)
    cuts = cuts_of(thresholds)
    # The baselines are fixed on the training and threshold records and then measured on the same test pages.
    baselines = Baselines(backend.tokenizer, load_set(records_dir, "train", manifest), threshold_records)
    results = {
        "evaluated": identity(recipe, manifest, checkpoint),
        "records": manifest["sets"],
        "thresholds_set_on": thresholds["set_on"],
        "no_score": split["no_score"],
        **metrics.measure(split[BENIGN], split[PHISH], cuts),
        "baselines": baselines.report(test_records, split, cuts),
        "without_repeats": {
            "left_out": manifest["test_records_repeating_a_training_record"],
            **metrics.measure(fresh[BENIGN], fresh[PHISH], cuts),
            "baselines": baselines.report(fresh_records, fresh, cuts),
        },
    }
    atomic_json(out / "results.json", results)
    return results


def compare(records_dir: Path, first: Path, second: Path) -> dict[str, dict[str, Any]]:
    """The evaluation in ``second`` minus the one in ``first`` on the same test pages, for both readings."""
    measured = [json.loads((out / "evaluated.json").read_text(encoding="utf-8")) for out in (first, second)]
    if measured[0]["records"] != measured[1]["records"]:
        raise RuntimeError(f"{first} and {second} did not read the same records; the two cannot be compared")
    manifest = load_manifest(records_dir)
    if identity_records(manifest) != measured[1]["records"]:
        raise RuntimeError(f"the records in {records_dir} are not the ones {second} read")
    records = load_set(records_dir, "test", manifest)
    repeats = repeated_test_ids(records_dir, manifest)
    scores = [read_scores(out / "test-scores.jsonl") for out in (first, second)]
    cuts = [cuts_of(json.loads((out / "thresholds.json").read_text(encoding="utf-8"))) for out in (first, second)]

    def gap(pages: list[Record]) -> dict[str, Any]:
        splits = [by_class(pages, model) for model in scores]
        return metrics.difference(
            (splits[0][BENIGN], splits[1][BENIGN]), (splits[0][PHISH], splits[1][PHISH]), (cuts[0], cuts[1])
        )

    return {
        "as_drawn": gap(records),
        "without_repeats": gap([record for record in records if record.id not in repeats]),
    }


def identity_records(manifest: dict[str, Any]) -> dict[str, str]:
    return {name: manifest["files"][f"{name}.jsonl.gz"]["sha256"] for name in ("threshold", "test")}


def baseline_lines(baselines: dict[str, Any], spread) -> list[str]:
    """What no model at all reaches on the same pages, and how far the model is above the length baseline."""
    length, no_text, margin = baselines["length"], baselines["no_text"], baselines["model_minus_length"]
    lines = [f"length alone ({length['meaning']}): area under the curve {spread(length['auc'])}"]
    for target, entry in length["targets"].items():
        lines.append(
            f"  target {float(target):.0%}: caught {spread(entry['caught'])}; false alarms realised "
            f"{spread(entry['false_alarms'])}"
        )
    lines.append(f"no text alone: caught {spread(no_text['caught'])}; false alarms {spread(no_text['false_alarms'])}")
    lines.append("the model minus length alone, on the same pages:")
    lines += [f"  {name}: {spread(entry, signed=True)}" for name, entry in margin.items()]
    return lines


def describe(results: dict[str, Any], against: dict[str, Any] | None = None) -> list[str]:
    """The results as lines of text: every gain with its cost beside it."""

    def spread(entry: dict[str, Any], signed: bool = False) -> str:
        form = "{:+.4f}" if signed else "{:.4f}"
        interval = entry["interval_95"]
        value = "n/a" if entry["value"] is None else form.format(entry["value"])
        return value if interval is None else f"{value} [{form.format(interval[0])}, {form.format(interval[1])}]"

    pages = results["pages"]
    counted = f"test pages: {pages['benign']} benign, {pages['phish']} phishing"
    lines = [
        f"{counted}; pages without a usable score: {results['no_score']}",
        f"area under the curve {spread(results['auc'])}",
    ]
    for target, entry in results["targets"].items():
        lines.append(
            f"false-alarm target {float(target):.0%}: caught {spread(entry['caught'])} of phishing pages; "
            f"false alarms realised {spread(entry['false_alarms'])} "
            f"({entry['false_alarms']['pages']} of {pages['benign']} benign pages)"
        )
        lines.append(
            "  share of flagged pages that are phishing, by base rate: "
            + ", ".join(
                f"{float(rate):.2%}: " + ("n/a" if value["value"] is None else f"{value['value']:.1%}")
                for rate, value in entry["precision_at_base_rate"].items()
            )
        )
    lines += baseline_lines(results["baselines"], spread)
    fresh = results.get("without_repeats")
    if fresh:
        left_out = fresh["left_out"]
        lines.append(
            f"without the test pages that repeat a train, dev or threshold record, address apart "
            f"({left_out['benign']} benign, {left_out['phish']} phishing): area under the curve {spread(fresh['auc'])}"
        )
        for target, entry in fresh["targets"].items():
            lines.append(
                f"  target {float(target):.0%}: caught {spread(entry['caught'])}; false alarms realised "
                f"{spread(entry['false_alarms'])}"
            )
        lines += ["  " + line for line in baseline_lines(fresh["baselines"], spread)]
    if against:
        lines.append("change against the other evaluation, on the same test pages:")
        lines += [f"  {name}: {spread(entry, signed=True)}" for name, entry in against["as_drawn"].items()]
        lines.append("the same change without the test pages that repeat a training page:")
        lines += [f"  {name}: {spread(entry, signed=True)}" for name, entry in against["without_repeats"].items()]
    return lines
