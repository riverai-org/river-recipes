"""``report``: the results of a run, written by program from the files the run left.

It reads the evaluation of a run's adapter (``results.json`` and ``comparison.json``), the evaluation of the base
model (``results.json``) and the run's ``training-complete.json``, ``plan.json`` and ``steps.jsonl``, and writes
every number PROTOCOL.md asks for: each model beside the two baselines that use no model, with the false alarms
beside every gain, for the test set as drawn and again without the test pages that repeat a training page.

``collect`` gathers those numbers into one document that holds no checkpoint address, no path and no record id, so
it can be saved beside the recipe (``report --save``) and read back (``report --results``). ``render`` writes the
tables, ``readme_block`` the few lines and the chart README.md shows, and ``figures.results_chart`` the chart
itself. No number is typed by hand. ``render`` also returns, for every figure it prints, the file and the place
in it the figure came from, so that a reader can check the tables against the run's own output.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

from phishing_detection_recipe.metrics import BASE_RATES, TARGETS

RESULT_KEYS = ("records", "thresholds_set_on", "no_score", "pages", "auc", "targets", "baselines", "without_repeats")
EVALUATED_KEYS = ("model", "records", "max_tokens", "tokenizer", "targets", "base_rates", "bootstrap")
RUN_KEYS = ("optimizer_steps", "pages", "skipped_too_long", "comparison")
RESULTS_SCHEMA = 1


def _evaluation(path: Path) -> dict[str, Any]:
    """An evaluation's ``results.json`` without the address of the checkpoint it read."""
    results = json.loads(path.read_text(encoding="utf-8"))
    kept = {key: results[key] for key in RESULT_KEYS}
    return {"evaluated": {key: results["evaluated"][key] for key in EVALUATED_KEYS}, **kept}


def collect(run_dir: Path, base_dir: Path) -> dict[str, Any]:
    """Every reported number of a run and its two evaluations, as one document that is safe to share.

    It holds numbers, counts and the digests of the record files. It leaves out what names a place: checkpoint
    addresses, directories and the scores, which are keyed by record id.
    """
    adapter_dir = run_dir / "evaluation"
    adapter, base = _evaluation(adapter_dir / "results.json"), _evaluation(base_dir / "results.json")
    if adapter["evaluated"]["records"] != base["evaluated"]["records"]:
        raise SystemExit(f"{adapter_dir} and {base_dir} did not read the same records")
    comparison = json.loads((adapter_dir / "comparison.json").read_text(encoding="utf-8"))
    run = json.loads((run_dir / "training-complete.json").read_text(encoding="utf-8"))
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))["identity"]
    steps = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    seconds = sorted(step["seconds"] for step in steps)
    return {
        "schema": RESULTS_SCHEMA,
        "adapter": adapter,
        "base": base,
        "comparison": {"second_minus_first": comparison["second_minus_first"]},
        "run": {
            **{key: run[key] for key in RUN_KEYS},
            "seed": plan["recipe"]["training"]["seed"],
            "lora": plan["recipe"]["lora"],
            "record_files": plan["records"]["files"],
            "step_tokens": sum(step["tokens"] for step in steps),
            "step_seconds": sum(seconds),
            "median_step_seconds": seconds[len(seconds) // 2],
        },
    }


def load(path: Path) -> dict[str, Any]:
    """A document ``collect`` wrote, read back."""
    results = json.loads(path.read_text(encoding="utf-8"))
    if results.get("schema") != RESULTS_SCHEMA:
        raise SystemExit(f"{path} is not a results file of this package (schema {results.get('schema')!r})")
    return results


class Figures:
    """Reads values out of collected results and remembers where each printed figure came from."""

    def __init__(self, results: dict[str, Any], files: dict[str, str]) -> None:
        self.data = results
        self.files = files  # the file each part was read from, for the list of sources
        self.sources: list[dict[str, Any]] = []

    def value(self, name: str, *keys: str) -> Any:
        node = self.data[name]
        for key in keys:
            node = node[key]
        return node

    def note(self, text: str, name: str, *keys: str) -> str:
        self.sources.append({"figure": text, "file": self.files[name], "of": name, "path": list(keys)})
        return text

    def count(self, name: str, *keys: str) -> str:
        return self.note(f"{self.value(name, *keys):,}", name, *keys)

    def rate(self, name: str, *keys: str, pages: tuple[str, ...] | None = None) -> str:
        """A share as a percentage with its 95% interval, and with the page count where there is one."""
        entry = self.value(name, *keys)
        if entry["value"] is None:
            return self.note("n/a", name, *keys)
        text = f"{100 * entry['value']:.1f}%"
        inside = []
        if "pages" in entry and pages:
            inside.append(f"{entry['pages']:,} of {self.value(name, *pages):,}")
        if entry["interval_95"] is not None:
            inside.append(f"{100 * entry['interval_95'][0]:.1f} to {100 * entry['interval_95'][1]:.1f}")
        return self.note(text + (f" ({'; '.join(inside)})" if inside else ""), name, *keys)

    def area(self, name: str, *keys: str) -> str:
        entry = self.value(name, *keys)
        low, high = entry["interval_95"]
        return self.note(f"{entry['value']:.4f} ({low:.4f} to {high:.4f})", name, *keys)

    def change(self, name: str, *keys: str, points: bool) -> str:
        """A difference with its paired 95% interval: in percentage points for a share, as it is for an area."""
        entry = self.value(name, *keys)
        scale, form = (100.0, "{:+.1f}") if points else (1.0, "{:+.4f}")
        low, high = entry["interval_95"]
        text = f"{form.format(scale * entry['value'])} ({form.format(scale * low)} to {form.format(scale * high)})"
        return self.note(text, name, *keys)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _reading(figures: Figures, prefix: tuple[str, ...]) -> list[str]:
    """One reading: the two models and the two baselines side by side, then the margins."""
    length = (*prefix, "baselines", "length")
    rows = [
        [
            "Area under the curve",
            figures.area("adapter", *prefix, "auc"),
            figures.area("base", *prefix, "auc"),
            figures.area("adapter", *length, "auc"),
        ]
    ]
    for target in TARGETS:
        at = ("targets", str(target))
        for kind, label, pages in (
            ("caught", "phishing caught", "phish"),
            ("false_alarms", "false alarms realised", "benign"),
        ):
            rows.append(
                [
                    f"Target {target:.0%} false alarms: {label}",
                    figures.rate("adapter", *prefix, *at, kind, pages=(*prefix, "pages", pages)),
                    figures.rate("base", *prefix, *at, kind, pages=(*prefix, "pages", pages)),
                    figures.rate("adapter", *length, *at, kind, pages=(*prefix, "pages", pages)),
                ]
            )
    no_text = (*prefix, "baselines", "no_text")
    lines = _table(["", "Adapter", "Base model", "Length alone"], rows)
    lines += [
        "No text alone flags "
        + figures.rate("adapter", *no_text, "caught", pages=(*prefix, "pages", "phish"))
        + " of the phishing pages and "
        + figures.rate("adapter", *no_text, "false_alarms", pages=(*prefix, "pages", "benign"))
        + " of the benign pages.",
        "",
    ]
    reading = "without_repeats" if prefix else "as_drawn"
    margin = (*prefix, "baselines", "model_minus_length")
    rows = []
    for name, label, points in (
        ("auc", "Area under the curve", False),
        *((f"{kind}@{target}", f"Target {target:.0%}: {label}", True)
          for target in TARGETS
          for kind, label in (("caught", "phishing caught"), ("false_alarms", "false alarms realised"))),
    ):  # fmt: skip
        rows.append(
            [
                label,
                figures.change("comparison", "second_minus_first", reading, name, points=points),
                figures.change("adapter", *margin, name, points=points),
                figures.change("base", *margin, name, points=points),
            ]
        )
    lines += [
        "Differences on the same pages. Areas are differences of areas; the others are percentage points.",
        "",
        *_table(["", "Adapter minus base model", "Adapter minus length alone", "Base model minus length alone"], rows),
    ]
    return lines


def _base_rates(figures: Figures) -> list[str]:
    rows = []
    for model, label in (("adapter", "Adapter"), ("base", "Base model")):
        for target in TARGETS:
            cells = [
                figures.rate(model, "targets", str(target), "precision_at_base_rate", str(rate)) for rate in BASE_RATES
            ]
            rows.append([f"{label}, target {target:.0%}", *cells])
    return _table(["Share of flagged pages that are phishing", *(f"{rate:.2%} phishing" for rate in BASE_RATES)], rows)


def _run(figures: Figures) -> list[str]:
    dev = ("comparison", "by_class")
    training = (
        f"- Training: {figures.count('run', 'optimizer_steps')} optimizer steps over "
        f"{figures.count('run', 'pages')} pages; {figures.count('run', 'skipped_too_long')} skipped as too long. "
        f"The steps hold {figures.value('run', 'step_tokens'):,} tokens and took "
        f"{figures.value('run', 'step_seconds') / 3600:.2f} hours in all, a median of "
        f"{figures.value('run', 'median_step_seconds'):.1f} seconds a step (from `steps.jsonl`)."
    )
    lines = [training]
    for label in ("benign", "phish"):
        entry = figures.value("run", *dev, label, "accuracy")
        text = figures.note(
            f"{100 * entry['before']:.1f}% to {100 * entry['after']:.1f}%", "run", *dev, label, "accuracy"
        )
        lines.append(
            f"- Dev pages, {label}: answered correctly without a threshold, before and after training: {text} of "
            f"{figures.count('run', *dev, label, 'n')}."
        )
    for model, label in (("adapter", "adapter"), ("base", "base model")):
        lines.append(
            f"- Test pages without a usable score, {label}: {figures.count(model, 'no_score')}. Thresholds for the "
            f"{label} were set on {figures.count(model, 'thresholds_set_on', 'benign_pages')} benign threshold pages."
        )
    return [*lines, ""]


RUN_FILES = {
    "adapter": "results.json",
    "base": "results.json",
    "comparison": "comparison.json",
    "run": "training-complete.json",
}


def render(results: dict[str, Any], files: dict[str, str] | None = None) -> tuple[str, list[dict[str, Any]]]:
    """The results as Markdown, and the source of every figure in them."""
    figures = Figures(results, files or RUN_FILES)
    fresh = ("without_repeats",)
    pages = (
        f"Test pages: {figures.count('adapter', 'pages', 'benign')} benign and "
        f"{figures.count('adapter', 'pages', 'phish')} phishing. Brackets hold 95% intervals and, for a share, the "
        "pages it counts."
    )
    unrepeated = (
        f"{figures.count('adapter', *fresh, 'pages', 'benign')} benign and "
        f"{figures.count('adapter', *fresh, 'pages', 'phish')} phishing test pages are not identical, address "
        "apart, to a train, dev or threshold record. The thresholds are the same ones."
    )
    lines = [
        pages,
        "",
        "### The test set as drawn",
        "",
        *_reading(figures, ()),
        "### Without the test pages that repeat a training page",
        "",
        unrepeated,
        "",
        *_reading(figures, fresh),
        "### What a flag is worth at realistic base rates",
        "",
        "Computed from the two rates realised on the test set as drawn.",
        "",
        *_base_rates(figures),
        "### The run",
        "",
        *_run(figures),
    ]
    return "\n".join(lines), figures.sources


def series(results: dict[str, Any]) -> list[dict[str, Any]]:
    """What the chart and the README lines show, for the test set as drawn: one entry per thing measured."""
    adapter, base = results["adapter"], results["base"]
    length = adapter["baselines"]["length"]
    return [
        {"key": "adapter", "name": "Adapter", "auc": adapter["auc"]["value"], "targets": adapter["targets"]},
        {"key": "base", "name": "Base model, untrained", "auc": base["auc"]["value"], "targets": base["targets"]},
        {"key": "length", "name": "Page length alone, no model", "auc": length["auc"]["value"],
         "targets": length["targets"]},
    ]  # fmt: skip


def _share(value: float) -> str:
    return f"{100 * value:.1f}%"


def readme_block(results: dict[str, Any], image: str) -> str:
    """The lines README.md shows under Results: the chart, and the headline numbers and their cost in words."""
    adapter, base, length = series(results)
    first = str(TARGETS[0])
    pages, fresh = results["adapter"]["pages"], results["adapter"]["without_repeats"]
    repeats = sum(pages.values()) - sum(fresh["pages"].values())
    fresh_base = results["base"]["without_repeats"]["targets"][first]["caught"]["value"]
    fresh_length = fresh["baselines"]["length"]["targets"][first]["caught"]["value"]
    rate = BASE_RATES[1]
    precision = adapter["targets"][first]["precision_at_base_rate"][str(rate)]["value"]
    caught = "; ".join(
        f"{entry['name'].lower()} " + ", ".join(_share(entry["targets"][str(t)]["caught"]["value"]) for t in TARGETS)
        for entry in (adapter, base, length)
    )
    alt = (
        f"Bar chart of the phishing pages caught at the {', '.join(f'{t:.0%}' for t in TARGETS[:-1])} and "
        f"{TARGETS[-1]:.0%} false-alarm targets: {caught}."
    )

    def at_first(entry: dict[str, Any]) -> tuple[str, str]:
        target = entry["targets"][first]
        return _share(target["caught"]["value"]), _share(target["false_alarms"]["value"])

    as_drawn = (
        f"On {pages['benign']:,} benign and {pages['phish']:,} phishing test pages, at the {TARGETS[0]:.0%} "
        f"false-alarm target the adapter catches **{at_first(adapter)[0]}** of the phishing pages with "
        f"{at_first(adapter)[1]} false alarms realised. The same model untrained catches {at_first(base)[0]} "
        f"({at_first(base)[1]}), and page length alone, with no model, {at_first(length)[0]} "
        f"({at_first(length)[1]}). Areas under the curve: {adapter['auc']:.4f}, {base['auc']:.4f} and "
        f"{length['auc']:.4f}."
    )
    second = (
        f"Without the {repeats:,} test pages that repeat a training page, the adapter catches "
        f"{_share(fresh['targets'][first]['caught']['value'])} at that target, the untrained model "
        f"{_share(fresh_base)} and page length alone {_share(fresh_length)}. Where {rate:.1%} of pages are "
        f"phishing, {_share(precision)} of the pages the adapter flags at that target are phishing."
    )
    paragraphs = (f"![{alt}]({image})", as_drawn, second)
    return "\n\n".join(
        textwrap.fill(paragraph, 114, break_long_words=False, break_on_hyphens=False) for paragraph in paragraphs
    )
