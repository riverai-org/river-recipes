"""Command line: ``python -m decision_model_recipe <command>``.

plan           print the resolved recipe for a preset (with any --set overrides)
setup data     download the allowlisted source files and check each against its pin
build-mix      recast the verified source files into a training mix
smoke          run the recipe end to end on the local toy model and generated fixtures; needs no key and no data
train          train on River
evaluate       evaluate the base model, or the adapter a run saved, on the mix's held-out records
report         write evaluations as tables, as one file of every number, and as the chart README.md shows
decide         ask the base model, or an adapter a run saved, one question
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import tempfile
import time
from pathlib import Path

from decision_model_recipe import config

README_CHART = "assets/results.svg"  # where README.md expects the chart ``report --figure`` draws
PUBLISHED_CHART = "assets/published-model.svg"  # and the chart ``report --published FILE --figure`` draws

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


def _count(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="decision_model_recipe")
    commands = parser.add_subparsers(dest="command", required=True)

    plan = commands.add_parser("plan", help="print the resolved recipe")
    _recipe_args(plan)
    plan.add_argument("--diagram", type=Path, default=None, help="also draw how the recipe works, as SVG")
    plan.add_argument("--data-mix", type=Path, default=None, help="also draw what the public mix holds, as SVG")

    setup = commands.add_parser("setup", help="download the recipe's inputs")
    data = setup.add_subparsers(dest="target", required=True).add_parser(
        "data", help="download the allowlisted source files (about 63 MB) and check every file"
    )
    data.add_argument("--data-dir", type=Path, default=None, help="default: DECISION_MODEL_DATA_DIR or ./data")
    data.add_argument(
        "--source", type=Path, default=None, help="copy from a directory with the same layout instead of downloading"
    )

    mix = commands.add_parser("build-mix", help="recast the verified source files into a training mix")
    mix.add_argument("--data-dir", type=Path, default=None, help="default: DECISION_MODEL_DATA_DIR or ./data")
    mix.add_argument("--out", type=Path, default=None, help="default: <data dir>/mix")
    mix.add_argument("--seed", type=int, default=42)
    mix.add_argument("--scale", type=float, default=1.0, help="multiply every source's record cap")
    mix.add_argument(
        "--dev-per-source", type=_positive_int, default=400, help="records of every source held out of training"
    )
    mix.add_argument(
        "--records", type=Path, action="append", default=[], metavar="FILE",
        help="a JSON Lines file of your own records to add as a source; repeatable",
    )  # fmt: skip
    mix.add_argument(
        "--no-public-sources", action="store_true", help="build the mix from --records alone; needs no download"
    )
    mix.add_argument(
        "--held-out-languages", type=_count, default=800, metavar="N",
        help="also write N MASSIVE questions in languages the mix does not train on, for evaluate --records; 0 for none",
    )  # fmt: skip

    smoke = commands.add_parser("smoke", help="run the recipe on the local toy model and generated fixtures")
    _recipe_args(smoke)
    smoke.add_argument("--steps", type=_positive_int, default=3)
    smoke.add_argument(
        "--out", type=Path, default=None, help="where to keep the smoke run; default: a temporary directory"
    )

    train = commands.add_parser(
        "train",
        help="train on River",
        description=(
            'Train a LoRA adapter on River. The presets train under objective.normalise_over = "vocabulary": '
            "cross-entropy of the answer token over the whole vocabulary. The other objective, the choice among a "
            "question's options only, is --set 'objective.normalise_over=\"options\"'."
        ),
    )
    _recipe_args(train)
    train.add_argument(
        "--run-name", default=None, help="run directory name under DECISION_MODEL_OUTPUT_DIR; the same name resumes"
    )
    train.add_argument(
        "--max-steps", type=_positive_int, default=None, help="stop after this many optimizer steps (a short trial)"
    )

    evaluate = commands.add_parser(
        "evaluate", help="evaluate the base model, or the adapter a run saved, on the mix's held-out records"
    )
    _recipe_args(evaluate)
    evaluate.add_argument(
        "--run-name", default=None, help="evaluate the last checkpoint of this run; omit for the base model"
    )
    evaluate.add_argument(
        "--records", type=Path, default=None, metavar="FILE",
        help="evaluate on a file of your own records (the format of build-mix --records) instead of the mix's dev records",
    )  # fmt: skip
    evaluate.add_argument("--out", type=Path, required=True, help="where to write the evaluation, as JSON")
    evaluate.add_argument(
        "--against", type=Path, default=None, help="an earlier evaluation of the same records to compare this one with"
    )

    report = commands.add_parser(
        "report", help="evaluations as Markdown tables, one file of every number, and a chart; contacts nothing"
    )
    report.add_argument("--recipe", default=None, help="the preset the evaluations read; needed with --reading")
    report.add_argument(
        "--reading", nargs=3, action="append", default=[], metavar=("NAME", "BEFORE", "AFTER"),
        help="two evaluate --out files of the same records, the earlier first; NAME is dev, held_out_languages "
        "or a name of your own; repeatable",
    )  # fmt: skip
    report.add_argument(
        "--compared", nargs=2, default=["base model", "adapter"], metavar=("FIRST", "SECOND"),
        help="what the two evaluations of a reading are",
    )  # fmt: skip
    report.add_argument("--run-name", default=None, help="add what this run's directory records about its training")
    report.add_argument("--save", type=Path, default=None, help="also write every number as one JSON file")
    report.add_argument(
        "--results", type=Path, action="append", default=[], metavar="FILE",
        help="read a file written with --save, not evaluations; repeat it to set runs side by side",
    )  # fmt: skip
    report.add_argument("--figure", type=Path, default=None, help="also draw the chart, as SVG")
    report.add_argument("--readme", action="store_true", help="print the lines README.md shows, not the tables")
    report.add_argument("--objectives", action="store_true", help="print the lines GUIDE.md shows about two objectives")
    report.add_argument(
        "--published", type=Path, default=None, metavar="FILE",
        help="the published model's results file: print the lines README.md shows about it",
    )  # fmt: skip
    report.add_argument("--document", action="store_true", help="with --published: print EVALUATION.md instead")

    decide = commands.add_parser("decide", help="ask the base model, or an adapter a run saved, one question")
    _recipe_args(decide)
    decide.add_argument("--state", required=True, help="the text to judge")
    decide.add_argument("--question", required=True)
    decide.add_argument(
        "--option", action="append", default=[], metavar="NAME", help="an option; repeat it. Omit for a yes/no question"
    )
    decide.add_argument(
        "--level",
        action="append",
        default=[],
        metavar="TEXT",
        help="a level of a score question, lowest first; repeat it",
    )
    source = decide.add_mutually_exclusive_group()
    source.add_argument("--run-name", default=None, help="use the last checkpoint of this run")
    source.add_argument("--checkpoint", default=None, help="use this River checkpoint path")
    return parser


def _smoke(args: argparse.Namespace) -> int:
    from decision_model_recipe.backends import LocalToyBackend
    from decision_model_recipe.mix import build_fixture_mix, load_mix
    from decision_model_recipe.train import Run

    recipe = config.load(args.recipe, args.overrides)
    # Toy scale: a few small steps on generated records. The LoRA shape, objective and optimizer settings are the
    # preset's.
    recipe = dataclasses.replace(
        recipe,
        training=dataclasses.replace(
            recipe.training,
            batch_size=8,
            max_steps=args.steps,
            warmup_steps=min(recipe.training.warmup_steps, 1),
            save_steps=args.steps,
        ),
        evaluation=dataclasses.replace(recipe.evaluation, eval_steps=0, dev_limit=16),
    ).validate()
    with tempfile.TemporaryDirectory() as scratch:
        out = args.out or Path(scratch)
        train_records, dev_records, manifest = load_mix(_fixture(build_fixture_mix, out / "fixture-mix"))
        with LocalToyBackend(recipe) as backend:
            summary = Run(recipe, train_records, dev_records, manifest, out / "run").train(backend)
    census = summary["census"]
    report = {
        "recipe": args.recipe,
        "backend": "local-toy",
        "fixture_mix": True,
        "steps": summary["steps"],
        "first_loss": summary["first_loss"],
        "last_loss": summary["last_loss"],
        "census": census,
    }
    print(json.dumps(report, indent=2))
    if census["frozen_tensors_changed"] or census["trainable_tensors_unchanged"]:
        print("smoke failed: the parameters that moved are not the adapter's", file=sys.stderr)
        return 1
    return 0


def _fixture(build, out: Path) -> Path:
    build(out)
    return out


def _river_backend(recipe, connection: config.Connection, run_name: str, checkpoint: dict | None):
    import river_client as river

    from decision_model_recipe.backends import RiverBackend

    restored = (
        river.Checkpoint(path=checkpoint["path"], step=checkpoint["step"], checkpoint_type="training")
        if checkpoint
        else None
    )
    return RiverBackend(
        recipe, api_key=connection.api_key, base_url=connection.base_url, run_name=run_name, checkpoint=restored
    )


def _train(args: argparse.Namespace) -> int:
    import river_client as river

    from decision_model_recipe.mix import load_mix
    from decision_model_recipe.train import Run, log

    overrides = [*args.overrides, *([f"training.max_steps={args.max_steps}"] if args.max_steps else [])]
    recipe = config.load(args.recipe, overrides)
    connection = config.connection()  # a missing key stops the command before it reads any data
    train_records, dev_records, manifest = load_mix(config.mix_dir(recipe))
    if manifest["fixture"]:
        raise SystemExit(
            "this mix holds generated smoke fixtures, not training data; build a real one with: python -m decision_model_recipe build-mix"
        )
    run_name = args.run_name or f"decision-{time.strftime('%Y%m%d-%H%M%S')}"
    run = Run(recipe, train_records, dev_records, manifest, config.output_dir() / run_name)
    run.check_identity(run.settings_identity())  # before any call to River
    if run.finished():
        log(f"{run.run_dir} already holds the finished run; see training-complete.json")
        return 0
    retries, wait = 0, 10.0
    while True:
        progress = run.state()
        checkpoint = {"path": progress["checkpoint"], "step": progress["next_step"]} if progress["checkpoint"] else None
        try:
            with _river_backend(recipe, connection, run_name, checkpoint) as backend:
                run.train(backend)
            return 0
        except (river.RiverConnectionError, river.RiverTimeoutError) as error:
            # River's client reports every failed call this way, including ones a retry cannot fix: a rejected key,
            # a model the account may not use, a request the server refuses.
            if getattr(error, "status_code", None) in PERMANENT_STATUS:
                raise
            # Only what a checkpoint holds survives; steps after it are trained again from the same seeds.
            if run.state()["next_step"] > progress["next_step"]:
                retries, wait = 0, 10.0
            retries += 1
            if retries > 6:
                raise
            log(f"River call failed ({error}); resuming from step {run.state()['next_step']} in {wait:.0f}s")
            time.sleep(wait)
            wait = min(wait * 2, 300.0)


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
    from decision_model_recipe.evaluate import compare, describe, differences, evaluate, evaluation_identity
    from decision_model_recipe.mix import load_mix, own_records
    from decision_model_recipe.prompt import option_codes
    from decision_model_recipe.train import atomic_json, log

    recipe = config.load(args.recipe, args.overrides)
    connection = config.connection()
    if args.records:
        source, dev_records = own_records(args.records)
        # The source is named after the file, and it is part of every record's id, which orders a choice's options.
        identity = evaluation_identity(
            recipe, records_sha256=hashlib.sha256(args.records.read_bytes()).hexdigest(), source=source
        )
    else:
        _, dev_records, manifest = load_mix(config.mix_dir(recipe))
        limit = recipe.evaluation.dev_limit
        dev_records = dev_records[:limit]
        if not dev_records:
            raise SystemExit("this mix holds no held-out records to evaluate on")
        identity = evaluation_identity(recipe, dev_sha256=manifest["files"]["dev.jsonl.gz"]["sha256"], dev_limit=limit)
    earlier = json.loads(args.against.read_text(encoding="utf-8")) if args.against else None
    if earlier is not None:  # before any call to River
        differing = differences(earlier.get("evaluated", {}), identity)
        if differing:
            raise SystemExit(
                f"{args.against} did not read the same questions the same way ({', '.join(differing)} differ); "
                "the two cannot be compared"
            )
    checkpoint = _last_checkpoint(args.run_name, recipe) if args.run_name else None
    with _river_backend(recipe, connection, f"evaluate-{args.run_name or 'base'}", checkpoint) as backend:
        codes, code_ids = option_codes(backend.tokenizer)
        result = evaluate(
            backend,
            dev_records,
            codes,
            code_ids,
            max_tokens=recipe.training.max_tokens,
            rows_per_call=recipe.evaluation.rows_per_call,
            seed=recipe.training.data_seed,
        )
    result = {
        "model": recipe.model.name,
        "checkpoint": checkpoint["path"] if checkpoint else None,
        "evaluated": identity,
        **result,
    }
    overall = result["overall"]
    if not overall["n"]:
        raise SystemExit(
            f"no question fits training.max_tokens = {recipe.training.max_tokens}: "
            f"{overall['skipped_too_long']} too long, {overall['skipped_unlabelled']} without a gold answer"
        )
    atomic_json(args.out, result)
    log(
        f"accuracy {overall['accuracy']:.3f} top token at least {overall['top_token_floor']:.3f} "
        f"nll {overall['nll']:.3f} option mass {overall['option_mass']:.3f} n {overall['n']}"
    )
    if earlier is not None:
        for line in describe(compare(earlier, result)):
            log(line)
    return 0


def _report(args: argparse.Namespace) -> int:
    from decision_model_recipe import figures, published, report

    if args.published:
        results = published.load(args.published)
        text = published.document(results, PUBLISHED_CHART) if args.document else published.readme_block(results, PUBLISHED_CHART) + "\n"  # fmt: skip
        sys.stdout.write(text)
        if args.figure:
            args.figure.write_text(figures.published_chart(results), encoding="utf-8")
        return 0
    if bool(args.reading) == bool(args.results):
        raise SystemExit("report needs --reading (with --recipe), --results or --published")
    if args.results:
        documents = [report.load(path) for path in args.results]
    else:
        if not args.recipe:
            raise SystemExit("report --reading needs --recipe")
        readings = {name: (Path(before), Path(after)) for name, before, after in args.reading}
        run_dir = config.output_dir() / args.run_name if args.run_name else None
        documents = [report.collect(args.recipe, readings, compared=tuple(args.compared), run_dir=run_dir)]
        if args.save:
            args.save.write_text(json.dumps(documents[0], indent=1) + "\n", encoding="utf-8")
    if args.objectives:
        text = report.objective_block(documents[0]) + "\n"
    else:
        text = report.readme_block(documents, README_CHART) + "\n" if args.readme else report.tables(documents)
    sys.stdout.write(text)
    if args.figure:
        args.figure.write_text(figures.results_chart(documents), encoding="utf-8")
    return 0


def _decide(args: argparse.Namespace) -> int:
    from decision_model_recipe.decide import decide
    from decision_model_recipe.schema import MAX_OPTIONS, choice, noul, score

    recipe = config.load(args.recipe, args.overrides)
    connection = config.connection()
    checkpoint = _last_checkpoint(args.run_name, recipe)["path"] if args.run_name else args.checkpoint
    given = args.option or args.level
    options = dict.fromkeys(option.strip() for option in given)
    if args.option and args.level:
        raise SystemExit("give --option values or --level values, not both")
    if "" in options or len(options) != len(given):
        raise SystemExit("every --option or --level needs a text of its own")
    if len(options) == 1 or len(options) > MAX_OPTIONS:
        raise SystemExit(f"give 2 to {MAX_OPTIONS} --option or --level values, or none for a yes/no question")
    if args.level:
        question = score(list(options), args.question)
    else:
        question = choice(options, args.question) if options else noul(args.question)
    print(json.dumps(decide(recipe, connection, state=args.state, question=question, checkpoint=checkpoint), indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "plan":
        recipe = config.load(args.recipe, args.overrides)
        print(json.dumps(recipe.as_dict(), indent=2))
        if args.diagram or args.data_mix:
            from decision_model_recipe import figures
            from decision_model_recipe.sources import registry

            if args.diagram:
                args.diagram.write_text(figures.pipeline(recipe, registry()), encoding="utf-8")
            if args.data_mix:
                args.data_mix.write_text(figures.data_mix(registry()), encoding="utf-8")
        return 0
    if args.command == "setup":
        from decision_model_recipe.data_setup import setup_data

        setup_data(args.data_dir or config.data_dir(), source_dir=args.source)
        return 0
    if args.command == "build-mix":
        from decision_model_recipe.mix import build_mix

        data_dir = args.data_dir or config.data_dir()
        manifest = build_mix(
            data_dir,
            args.out or data_dir / "mix",
            seed=args.seed,
            scale=args.scale,
            dev_per_source=args.dev_per_source,
            records=tuple(args.records),
            public=not args.no_public_sources,
            held_out=args.held_out_languages,
        )
        print(json.dumps({key: value for key, value in manifest.items() if key != "sources"}, indent=2))
        return 0
    commands = {"smoke": _smoke, "train": _train, "evaluate": _evaluate, "report": _report, "decide": _decide}
    return commands[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
