"""Command line: ``python -m phishing_detection_recipe <command>``.

plan            print the resolved recipe for a preset (with any --set overrides)
setup data      download the pinned PhreshPhish files and check each against its pin
build-records   select pages and write the train, dev, threshold and test records
smoke           run the recipe end to end on the local toy model and generated pages; needs no key and no data
probe           send one call of each kind at a given row length, to see what a model accepts and how long it takes
train           train on River
evaluate        measure the base model, or the adapter a run saved, on the test records
report          write a finished run's results: tables, a file of every number, and the chart README.md shows
decide          ask the base model, or an adapter a run saved, about one page
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

from phishing_detection_recipe import config

README_CHART = "assets/results.svg"  # where README.md expects the chart ``report --figure`` draws

# gRPC statuses that mean the request itself is wrong; the same request will fail the same way again.
PERMANENT_STATUS = frozenset(
    {
        "UNAUTHENTICATED",
        "PERMISSION_DENIED",
        "NOT_FOUND",
        "INVALID_ARGUMENT",
        "FAILED_PRECONDITION",
        "ALREADY_EXISTS",
        "UNIMPLEMENTED",
        "CANCELLED",
    }
)


def _recipe_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--recipe",
        required=True,
        help="a preset name (" + ", ".join(config.presets()) + ") or the path to a recipe TOML",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="SECTION.KEY=VALUE",
        help="override one setting; repeatable",
    )


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="phishing_detection_recipe")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="print the resolved recipe")
    _recipe_args(plan)
    plan.add_argument("--diagram", type=Path, default=None, help="also draw how the recipe works, as SVG")

    setup = commands.add_parser("setup", help="download the recipe's inputs")
    data = setup.add_subparsers(dest="target", required=True).add_parser(
        "data", help="download the pinned PhreshPhish files (about 13 GB) and check every file"
    )
    data.add_argument("--data-dir", type=Path, default=None, help="default: PHISHING_DETECTION_DATA_DIR or ./data")
    data.add_argument(
        "--source", type=Path, default=None, help="copy from a directory with the same layout instead of downloading"
    )

    records = commands.add_parser("build-records", help="select pages and write the four record sets")
    _recipe_args(records)
    records.add_argument("--data-dir", type=Path, default=None, help="default: PHISHING_DETECTION_DATA_DIR or ./data")
    records.add_argument("--out", type=Path, default=None, help="default: the recipe's data.records directory")
    records.add_argument(
        "--pages", type=Path, default=None, metavar="FILE",
        help="build from a JSON Lines file of your own pages instead of PhreshPhish; needs no download",
    )  # fmt: skip

    smoke = commands.add_parser("smoke", help="run the recipe on the local toy model and generated pages")
    _recipe_args(smoke)
    smoke.add_argument("--steps", type=_positive_int, default=4)
    smoke.add_argument("--out", type=Path, default=None, help="keep the run here instead of a temporary directory")

    probe = commands.add_parser("probe", help="send one call of each kind at a given row length; trains nothing")
    _recipe_args(probe)
    probe.add_argument("--tokens", type=_positive_int, default=None, help="default: training.max_tokens")

    train = commands.add_parser("train", help="train on River")
    _recipe_args(train)
    train.add_argument("--run-name", default=None, help="the same name resumes the run")
    train.add_argument("--max-steps", type=_positive_int, default=None, help="stop after this many optimizer steps")

    evaluate = commands.add_parser("evaluate", help="measure the base model or a run's adapter on the test records")
    _recipe_args(evaluate)
    evaluate.add_argument(
        "--run-name", default=None, help="measure this run's last checkpoint; default: the base model"
    )
    evaluate.add_argument(
        "--out", type=Path, default=None, help="default: <output dir>/<run name or 'base'>/evaluation"
    )
    evaluate.add_argument(
        "--against", type=Path, default=None, metavar="DIR",
        help="another evaluation of the same test records, to report the difference from",
    )  # fmt: skip

    report = commands.add_parser("report", help="a finished run's results as Markdown; contacts nothing")
    report.add_argument("--run-name", default=None, help="the run whose adapter was evaluated with --against")
    report.add_argument("--base", type=Path, default=None, help="default: <output dir>/base/evaluation")
    report.add_argument("--results", type=Path, default=None, help="read a file written with --save, not a run")
    report.add_argument("--save", type=Path, default=None, help="also write every number as one JSON file")
    report.add_argument("--figure", type=Path, default=None, help="also draw the results chart, as SVG")
    report.add_argument("--readme", action="store_true", help="print the lines README.md shows, not the tables")
    report.add_argument("--sources", type=Path, default=None, help="also write where every figure came from, as JSON")

    decide = commands.add_parser("decide", help="ask a model about one page")
    _recipe_args(decide)
    decide.add_argument("--url", required=True, help="the page's address; it is not visited")
    decide.add_argument("--html-file", type=Path, required=True, help="the page's HTML as saved; it is not rendered")
    answering = decide.add_mutually_exclusive_group()
    answering.add_argument("--run-name", default=None, help="use this run's last checkpoint")
    answering.add_argument("--checkpoint", default=None, help="a River checkpoint path; default: the base model")
    return parser


def _smoke(args: argparse.Namespace) -> int:
    from phishing_detection_recipe.backends import LocalToyBackend
    from phishing_detection_recipe.evaluate import describe, evaluate
    from phishing_detection_recipe.fixtures import build_fixture_records
    from phishing_detection_recipe.records import load_set
    from phishing_detection_recipe.toy import ToyTokenizer
    from phishing_detection_recipe.train import Run

    recipe = config.load(args.recipe, args.overrides)
    recipe = dataclasses.replace(
        recipe,
        training=dataclasses.replace(
            recipe.training,
            max_steps=args.steps,
            batch_size=min(recipe.training.batch_size, 8),
            warmup_steps=min(recipe.training.warmup_steps, 1),
            save_steps=args.steps,
        ),
        evaluation=dataclasses.replace(recipe.evaluation, eval_steps=0, dev_limit=16),
    ).validate()
    with tempfile.TemporaryDirectory() as scratch:
        out = args.out or Path(scratch)
        records_dir = out / "fixture-records"
        manifest = build_fixture_records(records_dir, tokenizer=ToyTokenizer(), max_tokens=recipe.training.max_tokens)
        with LocalToyBackend(recipe) as backend:
            run = Run(
                recipe,
                load_set(records_dir, "train", manifest),
                load_set(records_dir, "dev", manifest),
                manifest,
                out / "run",
            )
            summary = run.train(backend)
            results = evaluate(recipe, backend, records_dir, out / "run" / "evaluation", checkpoint=None)
    census = summary["census"]
    report = {
        "recipe": args.recipe,
        "backend": "local-toy",
        "generated_pages": True,
        "steps": summary["steps"],
        "first_loss": summary["first_loss"],
        "last_loss": summary["last_loss"],
        "census": census,
        "evaluation": describe(results),
    }
    print(json.dumps(report, indent=2))
    if census["frozen_tensors_changed"] or census["trainable_tensors_unchanged"]:
        print("smoke failed: the parameters that moved are not the adapter's", file=sys.stderr)
        return 1
    return 0


def _river_backend(recipe, connection: config.Connection, run_name: str, checkpoint: dict | None):
    import river_client as river

    from phishing_detection_recipe.backends import RiverBackend

    restored = (
        river.Checkpoint(path=checkpoint["path"], step=checkpoint["step"], checkpoint_type="training")
        if checkpoint
        else None
    )
    return RiverBackend(
        recipe, api_key=connection.api_key, base_url=connection.base_url, run_name=run_name, checkpoint=restored
    )


def _with_retries(attempt, progress) -> None:
    """Run ``attempt`` until it returns, starting it again after a dropped connection.

    ``progress`` is a number that grows as work is saved. Six failures in a row without progress stop the command.
    """
    import river_client as river

    from phishing_detection_recipe.train import log

    retries, wait = 0, 10.0
    while True:
        before = progress()
        try:
            attempt()
            return
        except (river.RiverConnectionError, river.RiverTimeoutError) as error:
            # River's client reports every failed call this way, including ones a retry cannot fix: a rejected key,
            # a model the account may not use, a request the server refuses.
            if getattr(error, "status_code", None) in PERMANENT_STATUS:
                raise
            if progress() > before:
                retries, wait = 0, 10.0
            retries += 1
            if retries > 6:
                raise
            log(f"River call failed ({error}); continuing from what is saved in {wait:.0f}s")
            time.sleep(wait)
            wait = min(wait * 2, 300.0)


def _real_records(recipe):
    """The records directory and its manifest, refused when it holds generated pages or was built for other limits."""
    from phishing_detection_recipe.records import check_length_rule, load_manifest

    directory = config.records_dir(recipe)
    manifest = load_manifest(directory)
    if manifest["fixture"]:
        raise SystemExit(
            "these records are generated smoke fixtures, not pages; build real ones with: "
            "python -m phishing_detection_recipe build-records"
        )
    check_length_rule(manifest, recipe)
    return directory, manifest


def _train(args: argparse.Namespace) -> int:
    from phishing_detection_recipe.records import load_set
    from phishing_detection_recipe.train import Run, log

    overrides = [*args.overrides, *([f"training.max_steps={args.max_steps}"] if args.max_steps else [])]
    recipe = config.load(args.recipe, overrides)
    connection = config.connection()  # a missing key stops the command before it reads any data
    directory, manifest = _real_records(recipe)
    run_name = args.run_name or f"phishing-{time.strftime('%Y%m%d-%H%M%S')}"
    run = Run(
        recipe,
        load_set(directory, "train", manifest),
        load_set(directory, "dev", manifest),
        manifest,
        config.output_dir() / run_name,
    )
    run.check_identity(run.settings_identity())  # before any call to River
    if run.finished():
        log(f"{run.run_dir} already holds the finished run; see training-complete.json")
        return 0

    def attempt() -> None:
        progress = run.state()
        checkpoint = {"path": progress["checkpoint"], "step": progress["next_step"]} if progress["checkpoint"] else None
        # Only what a checkpoint holds survives; steps after it are trained again from the same seeds.
        with _river_backend(recipe, connection, run_name, checkpoint) as backend:
            run.train(backend)

    _with_retries(attempt, lambda: run.state()["next_step"])
    return 0


def _last_checkpoint(run_name: str, recipe) -> dict:
    """The path and step of the last checkpoint the run ``run_name`` saved; ``recipe`` must name the run's model."""
    state = config.output_dir() / run_name / "state.json"
    if not state.is_file():
        raise SystemExit(f"{state.parent} is not a run directory")
    saved = json.loads(state.read_text(encoding="utf-8"))
    if not saved["checkpoint"]:
        raise SystemExit(f"{state.parent} has not saved a checkpoint yet")
    trained = json.loads((state.parent / "plan.json").read_text(encoding="utf-8"))["identity"]["recipe"]["model"]
    if trained["name"] != recipe.model.name:
        raise SystemExit(f"{state.parent} trained {trained['name']}, not {recipe.model.name}; pass its recipe")
    return {"path": saved["checkpoint"], "step": saved["next_step"]}


def _evaluate(args: argparse.Namespace) -> int:
    from phishing_detection_recipe import evaluate as evaluation
    from phishing_detection_recipe.train import atomic_json, log

    recipe = config.load(args.recipe, args.overrides)
    connection = config.connection()
    directory, manifest = _real_records(recipe)
    checkpoint = _last_checkpoint(args.run_name, recipe) if args.run_name else None
    path = checkpoint["path"] if checkpoint else None
    out = args.out or config.output_dir() / (args.run_name or "base") / "evaluation"
    measured = evaluation.identity(recipe, manifest, path)
    if args.against and not (args.against / "results.json").is_file():
        raise SystemExit(f"{args.against} holds no finished evaluation")
    if evaluation.finished(out, measured):
        log(f"{out} already holds this evaluation; no page is read again")
    else:
        evaluation.check_identity(out, measured)  # before any call to River

        def attempt() -> None:
            with _river_backend(recipe, connection, f"evaluate-{args.run_name or 'base'}", checkpoint) as backend:
                evaluation.evaluate(recipe, backend, directory, out, checkpoint=path)

        def progress() -> int:
            return sum(len(evaluation.read_scores(out / f"{name}-scores.jsonl")) for name in ("threshold", "test"))

        _with_retries(attempt, progress)
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    against = None
    if args.against:
        against = evaluation.compare(directory, args.against, out)
        atomic_json(out / "comparison.json", {"against": str(args.against), "second_minus_first": against})
    for line in evaluation.describe(results, against):
        log(line)
    return 0


def _probe(args: argparse.Namespace) -> int:
    from phishing_detection_recipe.probe import probe
    from phishing_detection_recipe.train import log

    recipe = config.load(args.recipe, args.overrides)
    connection = config.connection()
    with _river_backend(recipe, connection, "probe", None) as backend:
        report = probe(
            backend,
            tokens=args.tokens or recipe.training.max_tokens,
            rows=recipe.training.batch_size,
            score_rows=recipe.evaluation.score_rows_per_call,
            log=log,
        )
    print(json.dumps(report, indent=2))
    return 0


def _build_records(args: argparse.Namespace) -> int:
    import river_client as river

    from phishing_detection_recipe import notices
    from phishing_detection_recipe.data_setup import verify
    from phishing_detection_recipe.phreshphish import PhreshPhishSource
    from phishing_detection_recipe.records import build_records, own_pages
    from phishing_detection_recipe.train import log

    recipe = config.load(args.recipe, args.overrides)
    name = [recipe.model.tokenizer or recipe.model.name, recipe.model.tokenizer_revision]
    tokenizer = river.load_tokenizer(name[0], revision=name[1])
    if args.pages:
        source, notice = own_pages(args.pages), None
    else:
        data_dir = args.data_dir or config.data_dir()
        log("checking the downloaded files against their pins")
        source, notice = PhreshPhishSource(verify(data_dir)), notices.render()
    manifest = build_records(
        source,
        args.out or config.records_dir(recipe),
        quotas=config.quotas(recipe),
        tokenizer=tokenizer,
        max_tokens=recipe.training.max_tokens,
        tokenizer_name=name,
        notices=notice,
        log=log,
    )
    print(json.dumps({key: manifest[key] for key in ("source", "length_rule", "sets", "files")}, indent=2))
    return 0


def _report(args: argparse.Namespace) -> int:
    from phishing_detection_recipe import report
    from phishing_detection_recipe.figures import results_chart

    if (args.run_name is None) == (args.results is None):
        raise SystemExit("report needs one of --run-name and --results")
    if args.results:
        results, files = report.load(args.results), dict.fromkeys(report.RUN_FILES, args.results.name)
    else:
        run_dir = config.output_dir() / args.run_name
        results = report.collect(run_dir, args.base or config.output_dir() / "base" / "evaluation")
        files = report.RUN_FILES
    text, sources = report.render(results, files)
    print(report.readme_block(results, README_CHART) if args.readme else text)
    if args.save:
        args.save.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    if args.figure:
        args.figure.write_text(results_chart(results), encoding="utf-8")
    if args.sources:
        args.sources.write_text(json.dumps(sources, indent=2) + "\n", encoding="utf-8")
    return 0


def _decide(args: argparse.Namespace) -> int:
    from phishing_detection_recipe.decide import decide

    recipe = config.load(args.recipe, args.overrides)
    connection = config.connection()
    checkpoint = _last_checkpoint(args.run_name, recipe)["path"] if args.run_name else args.checkpoint
    html = args.html_file.read_text(encoding="utf-8", errors="replace")
    print(json.dumps(decide(recipe, connection, url=args.url, html=html, checkpoint=checkpoint), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        recipe = config.load(args.recipe, args.overrides)
        print(json.dumps(recipe.as_dict(), indent=2))
        if args.diagram:
            from phishing_detection_recipe.figures import pipeline

            args.diagram.write_text(pipeline(recipe), encoding="utf-8")
        return 0
    if args.command == "setup":
        from phishing_detection_recipe.data_setup import setup_data

        setup_data(args.data_dir or config.data_dir(), source_dir=args.source)
        return 0
    commands = {
        "build-records": _build_records,
        "smoke": _smoke,
        "probe": _probe,
        "train": _train,
        "evaluate": _evaluate,
        "report": _report,
        "decide": _decide,
    }
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
