"""The four pictures README.md shows, drawn as SVG by plain Python.

``pipeline`` draws how a record becomes a decision and ``data_mix`` what the public mix holds, both from the
recipe's own settings and sources. ``results_chart`` draws a run's result from the documents ``report.collect``
wrote: accuracy before and after training on each reading, with the change and its interval under every pair.
``published_chart`` draws the published model beside its base model from ``results/river-decider-v0.json``, a loss
as plainly as a gain. None holds a result typed by hand, and each gives the same bytes for the same input, so the
files in ``assets/`` can be checked against what the code draws.

Each picture carries its own colours for a light and a dark page and a background of its own, so it reads on
either. What a chart shows is also in its ``<title>`` and ``<desc>``.
"""

from __future__ import annotations

import inspect
from typing import Any
from xml.sax.saxutils import escape

from decision_model_recipe import published, report

FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
CHART_TOP, CHART_BOTTOM = 54.0, 214.0  # where a bar of 1.0 ends and where every bar stands
SCALE_LEFT, SCALE_RIGHT = 356.0, 580.0  # 0% and 100% in the published model's chart
STYLE = f"""
  text {{ font-family: {FONT}; fill: #1f2328; }}
  .small {{ font-size: 11px; }} .label {{ font-size: 12px; }} .name {{ font-size: 13px; font-weight: 600; }}
  .muted {{ fill: #59636e; }}
  .value {{ paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round; }}
  .card {{ fill: #ffffff; stroke: #d1d9e0; }} .box {{ fill: #f6f8fa; stroke: #d1d9e0; }}
  .line {{ stroke: #59636e; fill: none; }} .grid {{ stroke: #d1d9e0; }} .head {{ fill: #59636e; }}
  .before {{ fill: #8c959f; }} .after {{ fill: #2f81f7; }}
  .ahead {{ fill: #0969da; }} .behind {{ fill: #cf222e; }} .level {{ fill: #59636e; }}
  .to-ahead {{ stroke: #0969da; }} .to-behind {{ stroke: #cf222e; }} .to-level {{ stroke: #59636e; }}
  .base {{ fill: #ffffff; stroke: #59636e; }}
  @media (prefers-color-scheme: dark) {{
    text {{ fill: #f0f6fc; }} .muted {{ fill: #9198a1; }} .value {{ stroke: #0d1117; }}
    .card {{ fill: #0d1117; stroke: #3d444d; }} .box {{ fill: #151b23; stroke: #3d444d; }}
    .line {{ stroke: #9198a1; }} .grid {{ stroke: #3d444d; }} .head {{ fill: #9198a1; }}
    .ahead {{ fill: #58a6ff; }} .behind {{ fill: #f85149; }} .level {{ fill: #9198a1; }}
    .to-ahead {{ stroke: #58a6ff; }} .to-behind {{ stroke: #f85149; }} .to-level {{ stroke: #9198a1; }}
    .base {{ fill: #0d1117; stroke: #9198a1; }}
  }}
"""


def _n(value: float) -> str:
    """A coordinate, written the same way every time."""
    return f"{value:.1f}".removesuffix(".0")


def _text(x: float, y: float, content: str, css: str, anchor: str = "start") -> str:
    return f'<text x="{_n(x)}" y="{_n(y)}" class="{css}" text-anchor="{anchor}">{escape(content)}</text>'


def _svg(width: int, height: int, title: str, description: str, body: list[str]) -> str:
    opening = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" aria-labelledby="title desc">'
    )
    return "\n".join(
        [
            opening,
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="desc">{escape(description)}</desc>',
            f"<style>{STYLE}</style>",
            f'<rect class="card" x="0.5" y="0.5" width="{width - 1}" height="{height - 1}" rx="8"/>',
            *body,
            "</svg>",
            "",
        ]
    )


def results_chart(documents: list[dict[str, Any]]) -> str:
    """Accuracy before and after training, per reading and preset, with the change and its interval."""
    groups = report.series(documents)
    left, right, top, bottom = 64.0, 560.0, CHART_TOP, CHART_BOTTOM
    bar, gap = 34.0, 4.0
    width = (right - left) / max(len(groups), 1)

    def y(share: float) -> float:
        return bottom - (bottom - top) * share

    body = [_text(left, 26, "Accuracy over the option codes, before and after training", "name")]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line class="grid" x1="{_n(left)}" y1="{_n(y(tick))}" x2="{_n(right)}" y2="{_n(y(tick))}"/>')
        body.append(_text(left - 8, y(tick) + 4, f"{tick:.2f}", "small muted", "end"))
    for index, group in enumerate(groups):
        start = left + width * index
        step = width / len(group["presets"])
        for position, entry in enumerate(group["presets"]):
            centre = start + step * (position + 0.5)
            for offset, key in ((-(bar + gap / 2), "before"), (gap / 2, "after")):
                height = (bottom - top) * entry[key]
                x = centre + offset
                body.append(
                    f'<rect class="{key}" x="{_n(x)}" y="{_n(bottom - height)}" width="{_n(bar)}" height="{_n(height)}"/>'
                )
                body.append(_text(x + bar / 2, bottom - height - 5, f"{entry[key]:.3f}", "small value", "middle"))
            low, high = entry["interval_95"]
            body.append(_text(centre, bottom + 17, entry["preset"], "label", "middle"))
            body.append(_text(centre, bottom + 33, f"{entry['change']:+.3f}", "name", "middle"))
            body.append(_text(centre, bottom + 47, f"({low:+.3f} to {high:+.3f})", "small muted", "middle"))
        body.append(_text(start + width / 2, bottom + 70, f"{group['name']}, {group['n']:,}", "label", "middle"))
    x, row = right + 28, 72.0
    for key, name in (("before", "Base model"), ("after", "With the trained adapter")):
        body.append(f'<rect class="{key}" x="{_n(x)}" y="{_n(row - 11)}" width="12" height="12"/>')
        body.append(_text(x + 20, row, name, "name"))
        row += 26
    for line in ("Under each pair: the change", "and its 95% interval.", "", "One run of each preset."):
        if line:
            body.append(_text(x, row + 6, line, "small muted"))
        row += 15
    spoken = " ".join(
        f"{group['name']}, {group['n']:,} records: "
        + "; ".join(
            f"{e['preset']} {e['before']:.3f} before and {e['after']:.3f} after, a change of {e['change']:+.3f} "
            f"with a 95% interval of {e['interval_95'][0]:+.3f} to {e['interval_95'][1]:+.3f}"
            for e in group["presets"]
        )
        + "."
        for group in groups
    )
    return _svg(800, 300, "Accuracy before and after training", spoken, body)


def published_chart(results: dict[str, Any]) -> str:
    """The published model beside its base model, one row per measure: both scores, and the paired difference."""
    rows = published.series(results)
    top, pitch = 62.0, 30.0
    bottom = top + pitch * len(rows)

    def x(share: float) -> float:
        return SCALE_LEFT + (SCALE_RIGHT - SCALE_LEFT) * share

    body = [_text(14, 26, "river-decider-v0 beside its base model, Qwen3.8-27B", "name")]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        body.append(
            f'<line class="grid" x1="{_n(x(tick))}" y1="{_n(top - 8)}" x2="{_n(x(tick))}" y2="{_n(bottom - 8)}"/>'
        )
        body.append(_text(x(tick), top - 14, f"{tick:.0%}", "small muted", "middle"))
    for name, at in (("model", 656.0), ("base", 712.0)):
        body.append(_text(at, top - 14, name, "small muted", "end"))
    body.append(_text(728, top - 14, "difference, 95% interval", "small muted"))
    for index, row in enumerate(rows):
        middle = top + pitch * index + 7
        result = published.outcome(row["difference"])
        body.append(_text(14, middle + 4, row["dataset"], "name"))
        body.append(_text(142, middle + 4, row["short"], "small muted"))
        base, model = x(row["base"]["value"]), x(row["model"]["value"])
        body.append(
            f'<line class="to-{result}" stroke-width="3" x1="{_n(base)}" y1="{_n(middle)}" x2="{_n(model)}" y2="{_n(middle)}"/>'
        )
        body.append(f'<circle class="base" cx="{_n(base)}" cy="{_n(middle)}" r="4.5"/>')
        body.append(f'<circle class="{result}" cx="{_n(model)}" cy="{_n(middle)}" r="5.5"/>')
        body.append(_text(656, middle + 4, published.percent(row["model"]["value"]), "label", "end"))
        body.append(_text(712, middle + 4, published.percent(row["base"]["value"]), "label muted", "end"))
        body.append(_text(728, middle + 4, published.points(row["difference"]), f"label {result}"))
    key = bottom + 14
    body.append(f'<circle class="base" cx="20" cy="{_n(key - 4)}" r="4.5"/>')
    body.append(_text(32, key, "base model", "small muted"))
    at = 110.0
    for result, said in (
        ("ahead", "model ahead"),
        ("behind", "model behind"),
        ("level", "level: the interval includes zero"),
    ):
        body.append(f'<circle class="{result}" cx="{_n(at)}" cy="{_n(key - 4)}" r="5.5"/>')
        body.append(_text(at + 12, key, said, "small muted"))
        at += 34 + 6.2 * len(said)
    body.append(
        _text(
            14,
            key + 20,
            "A difference is paired on the records both models decided, so it need not equal the gap between the dots.",
            "small muted",
        )
    )
    spoken = "; ".join(
        f"{row['dataset']}, {row['short']}: model {published.percent(row['model']['value'])}, base "
        f"{published.percent(row['base']['value'])}, difference {published.points(row['difference'])}, "
        f"{published.outcome(row['difference'])}"
        for row in rows
    )
    return _svg(
        890, int(bottom + 48), "river-decider-v0 beside its base model on seven public datasets", spoken + ".", body
    )


ASKED = {  # what each public source asks, in a few words
    "banking77": "a customer request: which of 77 banking intents",
    "clinc150": "an utterance: which of 150 intents, or out of scope",
    "massive": "a request in one of twelve languages: which of 60 intents",
    "gsm8k": "a word problem: which of five numbers is the answer",
    "hans": "does the premise entail the hypothesis, yes or no",
}


def short_title(source: Any) -> str:
    """A source's name without the words its lock entry adds in brackets."""
    return source.title.split(" (")[0]


def mix_defaults() -> dict[str, int]:
    """The record counts ``build-mix`` uses unless it is told otherwise."""
    from decision_model_recipe.mix import build_mix

    defaults = inspect.signature(build_mix).parameters
    return {"dev_per_source": defaults["dev_per_source"].default, "held_out": defaults["held_out"].default}


def data_mix(sources: list[Any]) -> str:
    """The public mix: one bar per source, as long as its share of the train records."""
    dev = mix_defaults()["dev_per_source"]
    total, largest = sum(source.cap for source in sources), max(source.cap for source in sources)
    top, pitch, left, full = 48.0, 28.0, 138.0, 150.0
    body = [_text(14, 26, f"The public mix: {total:,} train records from {len(sources)} datasets", "name")]
    for index, source in enumerate(sources):
        middle = top + pitch * index + 9
        length = full * source.cap / largest
        body.append(_text(14, middle + 4, short_title(source), "name"))
        body.append(
            f'<rect class="after" x="{_n(left)}" y="{_n(middle - 7)}" width="{_n(length)}" height="14" rx="2"/>'
        )
        body.append(_text(left + length + 8, middle + 4, f"{source.cap:,}", "label"))
        body.append(_text(340, middle + 4, ASKED.get(source.name, ""), "label muted"))
        body.append(_text(786, middle + 4, source.license, "small muted", "end"))
    bottom = top + pitch * len(sources)
    body.append(
        _text(
            14,
            bottom + 18,
            f"Another {dev} records of every dataset are held out as dev records. Each record is a state and a typed question.",
            "small muted",
        )
    )
    spoken = "; ".join(
        f"{short_title(s)}: {s.cap:,} train records, {ASKED.get(s.name, '')}, {s.license}" for s in sources
    )
    return _svg(
        800,
        int(bottom + 32),
        "The public mix",
        f"{spoken}. Another {dev} records of every dataset are held out as dev.",
        body,
    )


def _box(x: float, y: float, width: float, height: float, name: str, lines: tuple[str, ...]) -> list[str]:
    parts = [f'<rect class="box" x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" rx="6"/>']
    parts.append(_text(x + 12, y + 21, name, "name"))
    parts += [_text(x + 12, y + 39 + 15 * index, line, "label muted") for index, line in enumerate(lines)]
    return parts


def _arrow(points: list[tuple[float, float]]) -> str:
    path = " ".join(f"{'M' if index == 0 else 'L'}{_n(x)} {_n(y)}" for index, (x, y) in enumerate(points))
    return f'<path class="line" d="{path}" marker-end="url(#tip)"/>'


def pipeline(recipe, sources: list[Any]) -> str:
    """How a record becomes a decision: one trunk to the answer token, then training and evaluation."""
    counts = mix_defaults()
    train, dev = sum(source.cap for source in sources), counts["dev_per_source"] * len(sources)
    over = {"vocabulary": "over the whole vocabulary", "options": "over the question's options"}
    width, height, gap, x0 = 200.0, 74.0, 22.0, 12.0
    trunk = [
        ("Sources", (f"{len(sources)} public datasets, every", "file pinned by SHA-256")),
        ("Mix", (f"{train:,} train, {dev:,} dev records", "each a state and a question")),
        ("Prompt", ("State / Question / Options", "codes A, B, C…; order shuffled")),
        ("Readout", ("the one token after the", "prompt, thinking off")),
    ]
    training = [
        ("Loss", ("cross-entropy of that token", over[recipe.objective.normalise_over])),
        (
            "Step",
            (
                f"{recipe.training.batch_size} records, one AdamW step",
                f"rank-{recipe.lora.rank} LoRA, base frozen",
            ),
        ),
    ]
    evaluation = [
        ("Dev records", (f"{dev:,} records held out of", "the files the mix trains on")),
        ("Other languages", (f"{counts['held_out']:,} requests in languages", "the mix does not train on")),
        ("Compare", ("the base model against the", "adapter, with 95% intervals")),
    ]
    rows = ((18.0, None, trunk), (132.0, "Training", training), (230.0, "Evaluation", evaluation))
    tip = (
        '<defs><marker id="tip" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" '
        'orient="auto-start-reverse"><path class="head" d="M0 0 L8 4 L0 8 z"/></marker></defs>'
    )
    body = [tip]
    indent = 104.0  # the two lower rows start to the right of their names
    for top, name, boxes in rows:
        start = x0 if name is None else x0 + indent
        if name:
            body.append(_text(x0, top + height / 2 + 4, name, "name"))
        for index, (title, lines) in enumerate(boxes):
            x = start + index * (width + gap)
            body += _box(x, top, width, height, title, lines)
            if index:
                body.append(_arrow([(x - gap + 2, top + height / 2), (x - 3, top + height / 2)]))
    # From the answer token: down, back to the left, and into the first box of each lower row.
    out_x, rail_x = x0 + 3 * (width + gap) + width / 2, x0 + indent - 14
    turn = rows[0][0] + height + 20
    into_training, into_evaluation = (top + height / 2 for top, _, _ in rows[1:])
    body.append(
        _arrow(
            [
                (out_x, rows[0][0] + height + 2),
                (out_x, turn),
                (rail_x, turn),
                (rail_x, into_evaluation),
                (rail_x + 11, into_evaluation),
            ]
        )
    )
    body.append(_arrow([(rail_x, into_training), (rail_x + 11, into_training)]))
    stages = [title for _, _, boxes in rows for title, _ in boxes]
    description = (
        f"Rows of {len(sources)} public datasets are recast into {train:,} train and {dev:,} dev records, each a "
        "state and a typed question. A question is rendered as a prompt whose options carry single-token codes, and "
        "the answer is the one token after the prompt. Training takes the cross-entropy of that token "
        f"{over[recipe.objective.normalise_over]}, {recipe.training.batch_size} records to an optimizer step, on a "
        f"rank-{recipe.lora.rank} LoRA adapter. Evaluation reads the dev records and {counts['held_out']:,} "
        "requests in languages the mix does not train on, and compares the base model with the adapter. "
        f"Stages: {', '.join(stages)}."
    )
    return _svg(890, 322, "How a record becomes a decision", description, body)
