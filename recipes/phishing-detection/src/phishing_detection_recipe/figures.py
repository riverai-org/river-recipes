"""The two pictures README.md shows, drawn as SVG by plain Python.

``results_chart`` draws a run's result from the document ``report.collect`` wrote: the phishing pages caught at each
false-alarm target by the adapter, by the untrained base model and by the two baselines that use no model, with
the false-alarm rate realised under every bar. ``pipeline`` draws how a page becomes a decision, from the recipe's
own settings. Neither holds a number typed by hand, and both give the same bytes for the same input, so the files
in ``assets/`` can be checked against what the code draws.

Each picture carries its own colours for a light and a dark page and a background of its own, so it reads on
either. The numbers are also in the picture's ``<title>`` and ``<desc>``.
"""

from __future__ import annotations

from typing import Any
from xml.sax.saxutils import escape

from phishing_detection_recipe.metrics import TARGETS
from phishing_detection_recipe.page import TEXT_CHARS
from phishing_detection_recipe.prompt import CODES
from phishing_detection_recipe.report import series

FONT = "-apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
COLOURS = {"adapter": "#2f81f7", "base": "#8c959f", "length": "#d4a72c"}
CHART_TOP, CHART_BOTTOM = 54.0, 234.0  # where a bar of 100% ends and where every bar stands
STYLE = f"""
  text {{ font-family: {FONT}; fill: #1f2328; }}
  .small {{ font-size: 11px; }} .label {{ font-size: 12px; }} .name {{ font-size: 13px; font-weight: 600; }}
  .muted {{ fill: #59636e; }}
  .value {{ paint-order: stroke; stroke: #ffffff; stroke-width: 4px; stroke-linejoin: round; }}
  .card {{ fill: #ffffff; stroke: #d1d9e0; }} .box {{ fill: #f6f8fa; stroke: #d1d9e0; }}
  .line {{ stroke: #59636e; fill: none; }} .grid {{ stroke: #d1d9e0; }} .head {{ fill: #59636e; }}
  @media (prefers-color-scheme: dark) {{
    text {{ fill: #f0f6fc; }} .muted {{ fill: #9198a1; }} .value {{ stroke: #0d1117; }}
    .card {{ fill: #0d1117; stroke: #3d444d; }} .box {{ fill: #151b23; stroke: #3d444d; }}
    .line {{ stroke: #9198a1; }} .grid {{ stroke: #3d444d; }} .head {{ fill: #9198a1; }}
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


def _share(value: float) -> str:
    return f"{100 * value:.1f}%"


def results_chart(results: dict[str, Any]) -> str:
    """Phishing pages caught at each false-alarm target, with the false-alarm rate realised under every bar."""
    entries = series(results)
    no_text = results["adapter"]["baselines"]["no_text"]
    pages = results["adapter"]["pages"]
    left, right, top, bottom = 96.0, 520.0, CHART_TOP, CHART_BOTTOM
    bar, gap = 38.0, 6.0
    group = (right - left) / len(TARGETS)

    def y(share: float) -> float:
        return bottom - (bottom - top) * share

    body = [_text(left, 26, "Phishing pages caught, by false-alarm target", "name")]
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        body.append(f'<line class="grid" x1="{_n(left)}" y1="{_n(y(tick))}" x2="{_n(right)}" y2="{_n(y(tick))}"/>')
        body.append(_text(left - 8, y(tick) + 4, f"{tick:.0%}", "small muted", "end"))
    body.append(_text(left - 8, bottom + 20, "false alarms", "small muted", "end"))
    body.append(_text(left - 8, bottom + 33, "realised", "small muted", "end"))
    level = y(no_text["caught"]["value"])  # drawn before the bars, so that it shows between them
    body.append(
        f'<line class="line" stroke-dasharray="5 4" x1="{_n(left)}" y1="{_n(level)}" x2="{_n(right)}" y2="{_n(level)}"/>'
    )
    for index, target in enumerate(TARGETS):
        centre = left + group * (index + 0.5)
        start = centre - (len(entries) * bar + (len(entries) - 1) * gap) / 2
        for position, entry in enumerate(entries):
            measured = entry["targets"][str(target)]
            x, height = start + position * (bar + gap), (bottom - top) * measured["caught"]["value"]
            body.append(
                f'<rect x="{_n(x)}" y="{_n(bottom - height)}" width="{_n(bar)}" height="{_n(height)}" '
                f'fill="{COLOURS[entry["key"]]}"/>'
            )
            body.append(
                _text(x + bar / 2, bottom - height - 5, _share(measured["caught"]["value"]), "small value", "middle")
            )
            body.append(
                _text(x + bar / 2, bottom + 26, _share(measured["false_alarms"]["value"]), "small muted", "middle")
            )
        body.append(_text(centre, bottom + 52, f"{target:.0%} target", "label", "middle"))
    x, row = right + 28, 72.0
    for entry in entries:
        body.append(f'<rect x="{_n(x)}" y="{_n(row - 11)}" width="12" height="12" fill="{COLOURS[entry["key"]]}"/>')
        body.append(_text(x + 20, row, entry["name"], "name"))
        body.append(_text(x + 20, row + 16, f"area under the curve {entry['auc']:.4f}", "small muted"))
        row += 44
    body.append(
        f'<line class="line" stroke-dasharray="5 4" x1="{_n(x)}" y1="{_n(row - 5)}" x2="{_n(x + 12)}" y2="{_n(row - 5)}"/>'
    )
    body.append(_text(x + 20, row, "No visible text, no model", "name"))
    body.append(
        _text(
            x + 20,
            row + 16,
            f"{_share(no_text['caught']['value'])} caught, {_share(no_text['false_alarms']['value'])} false alarms",
            "small muted",
        )
    )
    body.append(
        _text(
            x,
            bottom + 52,
            f"{pages['benign']:,} benign and {pages['phish']:,} phishing test pages",
            "small muted",
        )
    )
    spoken = "; ".join(
        f"{entry['name']}: "
        + ", ".join(
            f"{_share(entry['targets'][str(t)]['caught']['value'])} caught with "
            f"{_share(entry['targets'][str(t)]['false_alarms']['value'])} false alarms at the {t:.0%} target"
            for t in TARGETS
        )
        + f", area under the curve {entry['auc']:.4f}"
        for entry in entries
    )
    description = (
        f"{spoken}. Flagging every page with no visible text catches {_share(no_text['caught']['value'])} with "
        f"{_share(no_text['false_alarms']['value'])} false alarms."
    )
    return _svg(800, 302, "Phishing pages caught at each false-alarm target", description, body)


def _box(x: float, y: float, width: float, height: float, name: str, lines: tuple[str, ...]) -> list[str]:
    parts = [f'<rect class="box" x="{_n(x)}" y="{_n(y)}" width="{_n(width)}" height="{_n(height)}" rx="6"/>']
    parts.append(_text(x + 12, y + 21, name, "name"))
    parts += [_text(x + 12, y + 39 + 15 * index, line, "label muted") for index, line in enumerate(lines)]
    return parts


def _arrow(points: list[tuple[float, float]]) -> str:
    path = " ".join(f"{'M' if index == 0 else 'L'}{_n(x)} {_n(y)}" for index, (x, y) in enumerate(points))
    return f'<path class="line" d="{path}" marker-end="url(#tip)"/>'


def pipeline(recipe) -> str:
    """How a page becomes a decision: one trunk to the answer token, then training and evaluation."""
    benign, phish = (f"{code} {label}" for code, label in zip(CODES, ("benign", "phishing"), strict=True))
    targets = ", ".join(f"{target:.0%}" for target in TARGETS)
    width, height, gap, x0 = 200.0, 74.0, 22.0, 12.0
    trunk = [
        ("Page", ("a URL and its HTML, as saved", "nothing is run or fetched")),
        ("Fields", ("address, title, four counts,", f"first {TEXT_CHARS:,} characters of text")),
        ("Prompt", ("State / Question / Options", f"{benign} · {phish}")),
        ("Readout", ("the one token after the", "prompt, thinking off")),
    ]
    training = [
        ("Loss", ("cross-entropy of that token", "over the whole vocabulary")),
        (
            "Step",
            (
                f"{recipe.training.batch_size} pages, one AdamW step",
                f"rank-{recipe.lora.rank} LoRA, base frozen",
            ),
        ),
    ]
    evaluation = [
        ("Score", (f"log p({CODES[1]}) − log p({CODES[0]}),", "one number per page")),
        ("Thresholds", ("set on other benign pages", f"for {targets} false alarms")),
        ("Test", ("read once: phishing caught,", "false alarms realised")),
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
        "A page is reduced to fixed fields, with at most the first "
        f"{TEXT_CHARS:,} characters of its text, and rendered as a prompt with two options, {benign} and {phish}. "
        "The answer is the one token after the prompt. Training takes the cross-entropy of that token, "
        f"{recipe.training.batch_size} pages to an optimizer step, on a rank-{recipe.lora.rank} LoRA adapter. "
        "Evaluation reads one score per page, sets thresholds on other benign pages for "
        f"{targets} false alarms, and reads the test pages once. Stages: {', '.join(stages)}."
    )
    return _svg(890, 322, "How a page becomes a decision", description, body)
