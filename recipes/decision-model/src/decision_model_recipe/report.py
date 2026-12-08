"""``report``: a run's result as one document, as tables, and as the lines README.md shows.

A reading is two evaluations of the same records, each a file ``evaluate --out`` wrote: an earlier one, usually of
the base model, and a later one, usually of the adapter. ``collect`` compares every reading it is given with
``evaluate.compare`` and keeps each metric before and after, with the change and its interval, per source and
overall. It adds what the run's directory records about training. The document holds no checkpoint address, so it
can be saved beside the recipe (``report --save``) and read back (``report --results``). ``tables`` writes the
numbers as Markdown, ``readme_block`` the lines under README.md's chart, and ``figures.results_chart`` the chart.
No number is typed by hand.
"""

from __future__ import annotations

import json
import statistics
import textwrap
from pathlib import Path
from typing import Any

RESULTS_SCHEMA = 1
DEV, HELD_OUT = "dev", "held_out_languages"  # the two readings README.md shows
READINGS = {DEV: "Dev records", HELD_OUT: "Held-out languages"}
METRIC_NAMES = {
    "accuracy": "Accuracy over the option codes",
    "top_token_floor": "Top-token floor",
    "decision_nll": "Loss over the option codes",
    "gold_probability": "Gold option's probability among the options",
    "option_mass": "Option mass",
}
IDENTITY_KEYS = ("dev_sha256", "dev_limit", "records_sha256", "source", "rows_per_call", "data_seed", "max_tokens")


def _run(run_dir: Path) -> dict[str, Any]:
    """What a run's directory records about its training: no address, no path."""
    plan = json.loads((run_dir / "plan.json").read_text(encoding="utf-8"))
    done = json.loads((run_dir / "training-complete.json").read_text(encoding="utf-8"))
    steps = [json.loads(line) for line in (run_dir / "steps.jsonl").read_text(encoding="utf-8").splitlines() if line]
    recipe = plan["identity"]["recipe"]
    return {
        "optimizer_steps": done["optimizer_steps"],
        "questions": done["questions"],
        "skipped_too_long": done["skipped_too_long"],
        "objective": recipe["objective"]["normalise_over"],
        "lora": done["census"]["lora"],
        "seed": recipe["training"]["seed"],
        "data_seed": recipe["training"]["data_seed"],
        "step_tokens": sum(step["tokens"] for step in steps),
        "step_seconds": round(sum(step["seconds"] for step in steps), 2),
        "median_step_seconds": round(statistics.median(step["seconds"] for step in steps), 2),
        "river_client": plan["environment"]["river_client"],
    }


def collect(
    preset: str,
    readings: dict[str, tuple[Path, Path]],
    *,
    compared: tuple[str, str] = ("base model", "adapter"),
    run_dir: Path | None = None,
) -> dict[str, Any]:
    """Every reading compared, and the run's own record of its training."""
    from decision_model_recipe.evaluate import compare

    results: dict[str, Any] = {"schema": RESULTS_SCHEMA, "preset": preset, "compared": list(compared), "readings": {}}
    for name, (first, second) in readings.items():
        before = json.loads(first.read_text(encoding="utf-8"))
        after = json.loads(second.read_text(encoding="utf-8"))
        if before["model"] != after["model"]:
            raise SystemExit(f"{first} and {second} read different models")
        results["model"] = after["model"]
        identity = after["evaluated"]
        comparison = compare(before, after)
        results["readings"][name] = {
            "evaluated": {key: identity[key] for key in IDENTITY_KEYS if key in identity},
            "overall": comparison["overall"],
            "by_source": comparison["by_source"],
        }
    if run_dir is not None:
        results["run"] = _run(run_dir)
    return results


def load(path: Path) -> dict[str, Any]:
    """A document written with ``report --save``."""
    results = json.loads(path.read_text(encoding="utf-8"))
    if results.get("schema") != RESULTS_SCHEMA or "readings" not in results:
        raise SystemExit(f"{path} is not a results file of this package (schema {results.get('schema')!r})")
    return results


def change(entry: dict[str, Any]) -> str:
    """``0.761 to 0.911 (+0.150, +0.134 to +0.166)``: before, after, the change and its 95% interval."""
    interval = entry["interval_95"]
    spread = "" if interval is None else f", {interval[0]:+.3f} to {interval[1]:+.3f}"
    return f"{entry['before']:.3f} to {entry['after']:.3f} ({entry['change']:+.3f}{spread})"


def reading_title(name: str, reading: dict[str, Any]) -> str:
    return f"{READINGS.get(name, name)}, {reading['overall']['n']:,}"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return [*lines, *("| " + " | ".join(row) + " |" for row in rows), ""]


def _column(results: dict[str, Any]) -> str:
    return f"`{results['preset']}`: {results['compared'][0]}, then {results['compared'][1]}"


def tables(documents: list[dict[str, Any]]) -> str:
    """Every number of the documents as Markdown tables: one column per document."""
    names = list(dict.fromkeys(name for results in documents for name in results["readings"]))
    columns = [_column(results) for results in documents]

    def cell(results: dict[str, Any], name: str, metric: str, source: str | None = None) -> str:
        reading = results["readings"].get(name)
        if reading is None or (source is not None and source not in reading["by_source"]):
            return ""
        return change((reading["by_source"][source] if source else reading["overall"])[metric])

    lines = ["Before, after, and in brackets the change with its 95% interval.", ""]
    for metric, title in METRIC_NAMES.items():
        lines += [f"### {title}", ""]
        rows = []
        for name in names:
            reading = next(results["readings"][name] for results in documents if name in results["readings"])
            rows.append([reading_title(name, reading), *(cell(results, name, metric) for results in documents)])
            sources = list(dict.fromkeys(s for r in documents if name in r["readings"] for s in r["readings"][name]["by_source"]))  # fmt: skip
            if len(sources) > 1:
                rows += [[f"{READINGS.get(name, name)}: {s}", *(cell(r, name, metric, s) for r in documents)] for s in sources]  # fmt: skip
        lines += _table(["Records", *columns], rows)
    runs = [(column, results["run"]) for column, results in zip(columns, documents, strict=True) if "run" in results]
    if runs:
        lines += ["### Training", ""]
        facts = [
            ("Optimizer steps", lambda run: f"{run['optimizer_steps']:,}"),
            ("Questions trained on", lambda run: f"{run['questions']:,}"),
            ("Tokens in the steps", lambda run: f"{run['step_tokens']:,}"),
            ("Hours in the steps", lambda run: f"{run['step_seconds'] / 3600:.2f}"),
            ("Median seconds a step", lambda run: f"{run['median_step_seconds']:.1f}"),
            (
                "Hours from the command's start to its exit",
                lambda run: f"{run['command_hours']:.2f}" if "command_hours" in run else "",
            ),
            ("Objective", lambda run: f"`{run['objective']}`"),
        ]
        lines += _table(["", *(column for column, _ in runs)], [[name, *(show(run) for _, run in runs)] for name, show in facts])  # fmt: skip
    return "\n".join(lines).rstrip() + "\n"


def series(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What the chart and the README lines show: accuracy before and after, per reading and preset."""
    shown = []
    for name in (DEV, HELD_OUT):
        entries = [
            {"preset": results["preset"], **results["readings"][name]["overall"]["accuracy"]}
            for results in documents
            if name in results["readings"]
        ]
        if entries:
            reading = next(results["readings"][name] for results in documents if name in results["readings"])
            shown.append({"key": name, "name": READINGS[name], "n": reading["overall"]["n"], "presets": entries})
    return shown


def _wrap(paragraphs: tuple[str, ...]) -> str:
    return "\n\n".join(textwrap.fill(p, 114, break_long_words=False, break_on_hyphens=False) for p in paragraphs)


def _and(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


def readme_block(documents: list[dict[str, Any]], image: str) -> str:
    """The lines README.md shows under Result: the chart, and its numbers in words with their intervals."""
    shown = series(documents)
    alt = "Bar chart of accuracy before and after training. " + " ".join(
        f"{group['name']}: " + _and([f"{e['preset']} {e['before']:.3f} to {e['after']:.3f}" for e in group["presets"]]) + "."
        for group in shown
    )  # fmt: skip

    def rose(entry: dict[str, Any], bold: bool) -> str:
        after = f"**{entry['after']:.3f}**" if bold else f"{entry['after']:.3f}"
        low, high = entry["interval_95"]
        return f"from {entry['before']:.3f} to {after} on `{entry['preset']}` ({entry['change']:+.3f}, {low:+.3f} to {high:+.3f})"  # fmt: skip

    where = {
        DEV: "On the mix's {n:,} dev records, accuracy over the option codes rose",
        HELD_OUT: "On {n:,} requests in languages the mix does not train on, it rose",
    }
    sentences = [
        f"{where[group['key']].format(n=group['n'])} {_and([rose(e, group['key'] == DEV) for e in group['presets']])}."
        for group in shown
    ]
    numbers = " ".join(sentences) + " In brackets: the change and its 95% interval."
    return _wrap((f"![{alt}]({image})", numbers))


def objective_block(results: dict[str, Any]) -> str:
    """The lines GUIDE.md shows about the two objectives, from a document that compares one run under each."""
    first, second = results["compared"]
    dev, held = results["readings"][DEV]["overall"], results["readings"][HELD_OUT]["overall"]

    def interval(entry: dict[str, Any]) -> str:
        low, high = entry["interval_95"]
        return f"{low:+.3f} to {high:+.3f}"

    def pair(entry: dict[str, Any]) -> str:
        return f"{entry['before']:.3f} under `{first}` and {entry['after']:.3f} under `{second}` ({interval(entry)})"

    mass = dev["option_mass"]

    def both(metric: str) -> str:
        return f"{pair(dev[metric])} on the dev records; {pair(held[metric])} on the held-out languages."

    lines = (
        f"Measured once: one full run of `{results['preset']}` under each objective, read on the same records. In "
        + "brackets, the 95% interval on the difference.",
        f"- Accuracy over the option codes: {both('accuracy')}",
        f"- Top-token floor: {both('top_token_floor')}",
        f"- Loss over the option codes: {both('decision_nll')}",
        f"- Option mass on the dev records: {mass['before']:.3f} under `{first}` and {mass['after']:.3f} under "
        + f"`{second}`, which leaves about {1 - mass['after']:.0%} of the probability off the option codes.",
    )
    return "\n".join(
        textwrap.fill(line, 114, subsequent_indent="  " if line.startswith("- ") else "", break_long_words=False, break_on_hyphens=False)
        for line in lines
    )  # fmt: skip


def timing_line(documents: list[dict[str, Any]]) -> str:
    """One line on how long the runs took, for documents whose ``run`` carries the command's own duration."""
    parts = [
        f"about {results['run']['command_hours']:.1f} hours on `{results['preset']}` "
        f"(a median step of {results['run']['median_step_seconds']:.0f} seconds)"
        for results in documents
    ]
    return f"One run of each preset took {_and(parts)}."
