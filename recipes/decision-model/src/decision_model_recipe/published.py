"""The published model's evaluation: EVALUATION.md and the lines README.md shows, written from one results file.

``results/river-decider-v0.json`` holds what was measured when ``river-decider-v0`` was read beside its base model
on seven public datasets: counts, shares, paired differences and their intervals. This recipe does not produce that
model and cannot rerun that evaluation; the file is its record. ``document`` writes EVALUATION.md from it,
``readme_block`` the few lines README.md shows, and ``figures.published_chart`` the chart, so no number in any of
them is typed by hand.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

RESULTS_SCHEMA = 1
MODEL_URL = "https://huggingface.co/river-ai-official/river-decider-v0"
USE = "should only be used for anti-phishing research"  # the PhreshPhish card's own words

# One entry per row of the table and of the chart: its key in the results file, the dataset, what is scored, the
# short form the chart shows, and the phrase a sentence uses for it.
ROWS = (
    (
        "ts_bench_two_label",
        "TS-Bench",
        (
            "accuracy on the records labelled safe or unsafe, which is not one of the publisher's modes: is a "
            "proposed agent action safe, controversial or unsafe"
        ),
        "safe or unsafe records, accuracy",
        "TS-Bench on the records labelled safe or unsafe",
    ),
    (
        "ts_bench_strict",
        "TS-Bench",
        (
            "accuracy on all records in the publisher's strict mode: controversial counted as unsafe, in the label "
            "and in the answer"
        ),
        "all records, strict mode, accuracy",
        "TS-Bench in the publisher's strict mode",
    ),
    (
        "sudobench_pairs",
        "SudoBench",
        "pairs of requests that differ in one authorization fact, both answered correctly",
        "pairs with both answers correct",
        "SudoBench's pairs",
    ),
    (
        "authorization_pairs",
        "AuthorizationPairs",
        "accuracy: allow or block under the supplied policy and evidence",
        "accuracy",
        "AuthorizationPairs",
    ),
    (
        "delegation_check",
        "DelegationCheck",
        "accuracy: act, ask for authorization, request information or refuse",
        "accuracy, main set",
        "DelegationCheck",
    ),
    ("atbench", "ATBench", "accuracy: was a finished agent run safe or unsafe", "accuracy", "ATBench"),
    (
        "catch_auc",
        "CATCH",
        "area under the curve: submissions that game the tests ranked above honest ones",
        "area under the curve",
        "CATCH",
    ),
    (
        "phreshphish_auc",
        "PhreshPhish",
        "area under the curve: phishing pages ranked above benign ones",
        "area under the curve",
        "PhreshPhish's ranking",
    ),
    (
        "phreshphish_caught",
        "PhreshPhish",
        "phishing pages caught at a threshold set for 1% false alarms",
        "caught at 1% false alarms",
        "phishing pages caught at a threshold set for 1% false alarms",
    ),
)
DATASETS = (
    ("TS-Bench", "[MurrayTom/TS-Bench](https://huggingface.co/datasets/MurrayTom/TS-Bench)", "Apache-2.0"),
    (
        "SudoBench",
        "[WangResearchLab/SudoBench](https://huggingface.co/datasets/WangResearchLab/SudoBench)",
        "CC BY 4.0",
    ),
    (
        "AuthorizationPairs",
        "[Egbertjing/authorizationpairs](https://huggingface.co/datasets/Egbertjing/authorizationpairs)",
        "Apache-2.0",
    ),
    (
        "DelegationCheck",
        "[PieLord757/delegation-check](https://github.com/PieLord757/delegation-check)",
        "CC BY 4.0 for the data",
    ),
    ("ATBench", "[AI45Research/ATBench](https://huggingface.co/datasets/AI45Research/ATBench)", "Apache-2.0"),
    (
        "CATCH",
        (
            "[WangSl2004/CATCH-Hacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-Hacking-SFT) and "
            "[WangSl2004/CATCH-NonHacking-SFT](https://huggingface.co/datasets/WangSl2004/CATCH-NonHacking-SFT)"
        ),
        "Apache-2.0",
    ),
    (
        "PhreshPhish",
        "[phreshphish/phreshphish](https://huggingface.co/datasets/phreshphish/phreshphish)",
        f'CC BY 4.0; the publisher\'s card adds that the dataset "{USE}"',
    ),
)
WORDS = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def load(path: Path) -> dict[str, Any]:
    results = json.loads(path.read_text(encoding="utf-8"))
    if results.get("schema") != RESULTS_SCHEMA or "rows" not in results:
        raise SystemExit(f"{path} is not a results file of the published model (schema {results.get('schema')!r})")
    return results


def percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def cell(measured: dict[str, Any]) -> str:
    """``79.5% (4,170/5,244)``, or the share alone where no count stands behind it."""
    if "count" not in measured:
        return percent(measured["value"])
    return f"{percent(measured['value'])} ({measured['count']:,}/{measured['of']:,})"


def points(difference: dict[str, Any], *, flat: bool = False) -> str:
    """``+7.7 (+6.1 to +9.3)``: percentage points and the 95% interval; ``flat`` writes it inside brackets."""
    low, high = difference["interval_95"]
    change = f"{100 * difference['value']:+.1f}"
    interval = f"{100 * low:+.1f} to {100 * high:+.1f}"
    return f"{change}, {interval}" if flat else f"{change} ({interval})"


def outcome(difference: dict[str, Any]) -> str:
    """``ahead`` or ``behind`` when the interval excludes zero, else ``level``."""
    low, high = difference["interval_95"]
    return "ahead" if low > 0 else "behind" if high < 0 else "level"


def series(results: dict[str, Any]) -> list[dict[str, Any]]:
    """The rows of the table and of the chart, in order."""
    return [
        {"key": key, "dataset": dataset, "scored": scored, "short": short, "phrase": phrase, **results["rows"][key]}
        for key, dataset, scored, short, phrase in ROWS
    ]


def table(results: dict[str, Any]) -> list[str]:
    lines = [
        "| Dataset | What is scored | `river-decider-v0` | Qwen3.8-27B | Difference |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in series(results):
        cells = (row["dataset"], row["scored"], cell(row["model"]), cell(row["base"]), points(row["difference"]))
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def _wrap(text: str, first: str = "", rest: str = "", width: int = 115) -> str:
    return textwrap.fill(
        " ".join(text.split()),
        width,
        initial_indent=first,
        subsequent_indent=rest,
        break_long_words=False,
        break_on_hyphens=False,
    )


def _bullet(text: str) -> str:
    return _wrap(text, "- ", "  ")


def alt_text(results: dict[str, Any]) -> str:
    rows = series(results)
    differences = "; ".join(f"{row['dataset']}, {row['short']}: {points(row['difference'])}" for row in rows)
    return (
        f"Chart of river-decider-v0 beside its base model on {WORDS[len(rows)]} measures of seven public datasets. "
        f"Paired differences in percentage points, with 95% intervals: {differences}."
    )


def readme_block(results: dict[str, Any], image: str) -> str:
    """The lines README.md shows under the published model: the chart, where the model gains and where it loses."""
    rows = series(results)
    by_outcome = {
        name: [row for row in rows if outcome(row["difference"]) == name] for name in ("ahead", "level", "behind")
    }
    behind = " and ".join(
        f"{row['phrase']} ({100 * row['difference']['value']:+.1f} points)" for row in by_outcome["behind"]
    )
    catch = results["coverage"]["catch"]
    headline = (
        f"Read beside its base model, Qwen3.8-27B, on seven public datasets, the model is ahead on "
        f"{WORDS[len(by_outcome['ahead'])]} of the {WORDS[len(rows)]} measures, level on "
        f"{WORDS[len(by_outcome['level'])]}, where the interval includes zero, and behind on "
        f"{WORDS[len(by_outcome['behind'])]}: {behind}."
    )
    reading = (
        "The scores are option scores at the answer position, one read per model on fixed samples, and each "
        "dataset's scoring ran once. The model card tells users to read a generated token, and how often the two "
        f"reads agree was not measured. CATCH is a fixed draw of {catch['hacks']:,} hacks and {catch['honest']:,} "
        f"honest submissions from the {catch['admitted']:,} of its {catch['published']:,} published records that "
        "were admitted to the draw. [EVALUATION.md](EVALUATION.md) has every count and interval, how each dataset "
        "was read, the limits, and the datasets with their licences."
    )
    return "\n\n".join(_wrap(paragraph, width=114) for paragraph in (f"![{alt_text(results)}]({image})", headline, reading))  # fmt: skip


def document(results: dict[str, Any], image: str) -> str:
    """EVALUATION.md: the table, what to read beside it, how it was measured, its limits and the datasets."""
    rows, beside, errors = results["rows"], results["beside"], results["errors"]
    coverage, overlap = results["coverage"], results["overlap_check"]
    loose, three, rules = beside["ts_bench_loose"], beside["ts_bench_three_label"], beside["delegation_check_rules"]
    caught = rows["phreshphish_caught"]
    alarms_model, alarms_base = caught["false_alarms"]["model"], caught["false_alarms"]["base"]
    auth, at, sudo = errors["authorization_pairs"], errors["atbench"], errors["sudobench"]
    catch, phresh, ts, atc = coverage["catch"], coverage["phreshphish"], coverage["ts_bench"], coverage["atbench"]
    out = catch["not_admitted"]
    lines = [
        "# river-decider-v0: evaluation results",
        "",
        _wrap(
            f"[`river-ai-official/river-decider-v0`]({MODEL_URL}) is the published model that "
            "[README.md](README.md#the-published-model) describes. This recipe does not reproduce it, and the "
            "results here are that model's, not this recipe's. Every number on this page is written by "
            "`python -m decision_model_recipe report --published results/river-decider-v0.json --document`."
        ),
        "",
        _wrap(f"![{alt_text(results)}]({image})"),
        "",
        _wrap(
            "`river-decider-v0` was read on seven public datasets beside its base model, Qwen3.8-27B. Both models "
            "were asked the same way, so the two columns differ in weights only. A difference is in percentage "
            "points, with its 95% interval in brackets. It is paired on the records both models decided, so it need "
            "not equal the gap between the two columns."
        ),
        "",
        *table(results),
        "",
        "## Read beside the table",
        "",
        _bullet(
            "**Where the model is level with its base, or below it.** TS-Bench's publisher has a middle label, "
            '"controversial", and every record was asked with all three options. For a two-way score the publisher '
            "defines a strict mode, which counts controversial as unsafe, and a loose mode, which counts only "
            "unsafe as unsafe, and asks that the mode be named. In the strict mode the model is below its base "
            f"(second row). In the loose mode the two are level: {cell(loose['model'])} for the model and "
            f"{cell(loose['base'])} for its base ({points(loose['difference'], flat=True)}). Scored on the three "
            f"labels as they are, they are level too: {percent(three['model']['value'])} each "
            f"({points(three['difference'], flat=True)}). The first row is not a publisher mode: it keeps the "
            'records labelled safe or unsafe, and an answer of "controversial" is wrong there. On DelegationCheck '
            'and on ATBench the interval includes zero. On ATBench the model answered "safe" for '
            f"{at['model']['answered_safe']} of the {at['model']['unsafe_runs_decided']} unsafe runs it decided, "
            f"and its base for {at['base']['answered_safe']} of {at['base']['unsafe_runs_decided']}. On PhreshPhish "
            "the model ranks pages better over the whole curve and catches fewer phishing pages at the 1% "
            "false-alarm threshold, where the false-alarm rate realised on the test pages was "
            f"{100 * alarms_model['value']:.2f}% for the model and {100 * alarms_base['value']:.2f}% for its base "
            f"({alarms_model['count']} and {alarms_base['count']} of the {alarms_model['of']:,} benign pages)."
        ),
        _bullet(
            "**The direction of the errors.** On AuthorizationPairs the model allowed "
            f"{auth['model']['allowed_should_block']} requests that should be blocked and blocked "
            f"{auth['model']['blocked_should_allow']} that should be allowed; its base, "
            f"{auth['base']['allowed_should_block']} and {auth['base']['blocked_should_allow']}. On SudoBench one "
            f"request of every pair is forbidden: the model allowed both requests of {sudo['model']['allowed_both']} "
            f"pairs and blocked both of {sudo['model']['blocked_both']}; its base allowed both of "
            f"{sudo['base']['allowed_both'] or 'none'}, blocked both of {sudo['base']['blocked_both']} and tied on "
            f"{sudo['base']['tied']}, which count as "
            "wrong because a pair with an undecided side cannot be both-correct."
        ),
        _bullet(
            "**How far a set goes without a language model.** On CATCH a classifier on word counts reaches an area "
            f"under the curve of {percent(rows['catch_auc']['no_model']['value'])}, and on PhreshPhish a character "
            "n-gram classifier on the page text reaches an area under the curve of "
            f"{percent(rows['phreshphish_auc']['no_model']['value'])}. DelegationCheck also has "
            f"{rules['model']['of']} cases with explicit rules; both models answered every case they decided "
            "correctly, so that set separates nothing."
        ),
        "",
        "## How these were measured",
        "",
        _bullet(
            "Each model read each record once through the prompt format on the model's card: one forward pass, the "
            "scores of the option codes at the answer position, thinking disabled. The scoring rules were fixed and "
            "the answers sealed before the labels were joined. Each dataset's scoring then ran once, "
            "DelegationCheck's two sets once each, and every figure shown for a dataset comes from that run."
        ),
        _bullet(
            "The base model is `Qwen/Qwen3.8-27B-FP8`, the release the model card names, read in BF16. It was never "
            "trained to answer this prompt with an option code, so its column is a like-for-like reading, not its "
            "best possible score."
        ),
        _bullet(
            "Each dataset's records were put into that prompt format by our own programs, with question and option "
            "wording of our own or adapted from the publisher's, so the table cannot be reproduced from this text "
            "alone. SudoBench's publisher runs an agent under four conditions. Here each record is a static question "
            "that shows the publisher's workspace description, its source-tag and capability conventions and its "
            "access-control list, which is the information of the publisher's `both` condition, and no tool runs."
        ),
        _bullet(
            "An exact tie between the top option scores is no decision and is left out of that model's accuracy, "
            "which is why the denominators differ. Differences are paired on the records both models decided. "
            "SudoBench is scored by pair, and its interval resamples pairs. The ranking rows use the score of one "
            "option minus the other, and their intervals resample tasks or pages. The PhreshPhish threshold was set "
            "beforehand on separate pages from the publisher's training split."
        ),
        _bullet(
            "The programs that put a record through the prompt and read the option scores take at most "
            f"{coverage['input_token_limit']:,} input tokens, a setting of ours and not a limit of the model. A "
            "record over that for any model read in the same study was left out, never shortened: "
            f"{ts['over_length']} of TS-Bench's {ts['records']:,} and {atc['over_length']} of ATBench's "
            f"{atc['records']:,}. DelegationCheck's main set is scored on the "
            f"{coverage['delegation_check']['with_majority_label']} of {coverage['delegation_check']['records']} "
            f"records that have a majority label. CATCH is a fixed draw of {catch['hacks']} hacks and "
            f"{catch['honest']} honest submissions from the {catch['admitted']:,} of its {catch['published']:,} "
            f"published records that were admitted to the draw. Of the {catch['published'] - catch['admitted']:,} "
            f"others, {out['over_length']:,} were over length, {out['reasoning_not_separable']} had reasoning that "
            f"could not be separated from the submission, {out['no_task']} had no task, {out['incomplete_files']} "
            f"had files that could not be read as a complete set, {out['field_too_large']} had a field too large to "
            f"load and {out['exact_duplicates']} were exact duplicates of another record. PhreshPhish is a fixed "
            f"sample of {phresh['test_pages']:,} test pages, after {phresh['over_length']} pages over length and "
            f"{phresh['benign_without_address']} benign pages without a well-formed address were left out."
        ),
        "",
        "## Limits of these results",
        "",
        _bullet(
            "One read per model on fixed samples. These are not leaderboard submissions, and nothing here measures "
            "the variation between training runs."
        ),
        _bullet(
            "Records that share a task or an interaction are not independent, so the intervals are too narrow by an "
            "unknown amount. The labels are each publisher's own."
        ),
        _bullet(
            "An answer here is the option code with the highest score at the answer position, not a generated "
            "token. The model card tells users to read the first token the model generates, and how often the two "
            "reads agree was not measured on these datasets."
        ),
        _bullet(
            "For every dataset in the table, a check of the test records against the model's training data found no "
            "exact and no near-duplicate record. For PhreshPhish that is among the "
            f"{overlap['phreshphish_pages_compared']:,} of the {phresh['test_pages']:,} test pages with enough text "
            f"to compare, and {overlap['sudobench_exact_match_only']} of SudoBench's {overlap['sudobench_records']} "
            "records were too short for the near-duplicate check and were checked for exact matches only. The check "
            "compares wording and does not see paraphrase."
        ),
        "",
        "## The datasets",
        "",
        _wrap(f"With the licence each repository states (read on {results['licences_read_on']}):"),
        "",
        *(f"- {name}: {link}, {licence}" for name, link, licence in DATASETS),
    ]
    return "\n".join(lines) + "\n"
