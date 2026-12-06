"""The training loop, shared by the River backend and the local toy backend.

One step takes ``training.batch_size`` records in the seeded order, renders every question with that step's option
permutation, and turns each into one decision-loss row that names the gold option. Rows are grouped by candidate
width; the backend runs one forward-backward per group, accumulating gradients, and, once all of them have
returned a finite loss, one optimizer step at the scheduled learning rate. Every row's denominator is the step's
number of questions, so the step's loss is the mean over them.

A run directory holds everything needed to continue it:

- ``plan.json``: what the run trains (the recipe, the mix's record files, the number of steps, the tokenizer and
  its option codes) and what it ran on (this package's source and the River client). A resumed run must train the
  same thing; it may change when it saves and evaluates.
- ``steps.jsonl``: one line per optimizer step, each step once.
- ``state.json``: the next step and the last checkpoint. Running the same command again resumes from it. Steps
  after that checkpoint run again, and their earlier lines and evaluations are dropped first.
- ``eval/step-<n>/summary.json``: the dev evaluation at the start, every ``evaluation.eval_steps`` steps and the
  end. The checkpoint of a step is saved before that step is evaluated.
- ``census.json``: what the backend trains. ``training-complete.json`` marks a finished run and summarises all of
  it: the steps taken, the questions trained on and skipped, and every evaluation. A step in which no question can
  be trained stops the run with an error rather than being counted.

Checkpoints hold weights and optimizer state, not the data cursor or the schedule; both are functions of the step
number and the seeds, which is why ``state.json`` needs only the step.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any

from decision_model_recipe import __version__
from decision_model_recipe.backends import Groups
from decision_model_recipe.config import RecipeConfig
from decision_model_recipe.evaluate import compare, describe, evaluate, evaluation_identity
from decision_model_recipe.loss import decision_row, width_for
from decision_model_recipe.prompt import option_codes, prompt_ids, render_question
from decision_model_recipe.schedule import lr_at
from decision_model_recipe.schema import Record


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".tmp")
    partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(partial, path)


def implementation_sha256() -> str:
    """A digest of this package's source and presets, so a run names the code that produced it."""
    digest = hashlib.sha256()
    package = Path(__file__).resolve().parent
    for source in sorted([*package.glob("*.py"), *package.glob("recipes/*.toml"), package / "sources.lock.json"]):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def tokenizer_identity(tokenizer, code_ids: list[int]) -> dict[str, Any]:
    """The tokenizer as loaded, and the option-code ids it yields, which decide every rendered and trained token."""
    digest = hashlib.sha256()
    get_vocab = getattr(tokenizer, "get_vocab", None)
    digest.update(
        json.dumps(
            sorted((get_vocab() if callable(get_vocab) else getattr(tokenizer, "vocab", {})).items()),
            ensure_ascii=False,
        ).encode()
    )
    digest.update(str(getattr(tokenizer, "chat_template", "") or "").encode())
    return {
        "name": str(getattr(tokenizer, "name_or_path", "")),
        "sha256": digest.hexdigest(),
        "option_codes_sha256": hashlib.sha256(json.dumps(code_ids).encode()).hexdigest(),
    }


def client_version() -> str | None:
    try:
        import river_client

        return river_client.__version__
    except ImportError:
        return None


def steps_for(records: int, recipe: RecipeConfig) -> int:
    """The run's optimizer steps: ``max_steps`` if set, as with the Hugging Face Trainer, else every epoch."""
    t = recipe.training
    return t.max_steps or math.ceil(records / t.batch_size) * t.num_train_epochs


def records_for(records: list[Record], step: int, batch_size: int) -> list[Record]:
    """The step's records; the last batch of a pass wraps around to the start of the order.

    One wrap fills a batch only when there are at least ``batch_size`` records, which ``Run`` requires: a smaller
    set would either train short batches or repeat a record inside one step, and both change the objective silently.
    """
    if len(records) < batch_size:
        raise ValueError(
            f"{len(records)} train records cannot fill a batch of {batch_size}; lower training.batch_size or build "
            "a larger mix"
        )
    start = (step * batch_size) % len(records)
    batch = records[start : start + batch_size]
    return batch + records[: batch_size - len(batch)]


def decision_groups(
    batch: list[Record],
    step: int,
    *,
    tokenizer,
    codes: list[str],
    code_ids: list[int],
    recipe: RecipeConfig,
) -> tuple[Groups, dict[str, int]]:
    """The step's rows grouped by candidate width, and counts of what went into them."""
    t = recipe.training
    pending: list[tuple[int, dict[str, Any]]] = []
    stats = {"questions": 0, "skipped_unlabelled": 0, "skipped_too_long": 0, "tokens": 0}
    for record in batch:
        for key, question in record.questions.items():
            rendered = render_question(record, key, question, codes, seed=t.data_seed + step)
            if rendered.gold_index is None:
                stats["skipped_unlabelled"] += 1
                continue
            ids = prompt_ids(tokenizer, rendered.prompt_text)
            if len(ids) + 1 > t.max_tokens:
                stats["skipped_too_long"] += 1
                continue
            options = len(rendered.keys)
            row = ([*ids, code_ids[rendered.gold_index]], code_ids[:options], rendered.gold_index)
            pending.append((width_for(options), row))
            stats["questions"] += 1
            stats["tokens"] += len(ids) + 1
    total_weight = float(len(pending))  # every question weighs 1
    groups: Groups = []
    for width in sorted({width for width, _ in pending}):
        rows = [
            decision_row(*row, width=width, weight=1.0, denominator=total_weight) for w, row in pending if w == width
        ]
        groups.append((width, rows))
    return groups, stats


# The settings a resumed run may change: they decide when the run saves and evaluates, not what it trains or which
# dev questions each evaluation call holds.
OPERATIONAL = {"training": ("save_steps",), "evaluation": ("eval_steps",)}


class Run:
    """One run directory and the loop that fills it."""

    def __init__(
        self,
        recipe: RecipeConfig,
        train_records: list[Record],
        dev_records: list[Record],
        manifest: dict[str, Any],
        run_dir: Path,
    ) -> None:
        self.recipe, self.manifest, self.run_dir = recipe, manifest, run_dir
        self.train_records = list(train_records)
        random.Random(recipe.training.data_seed).shuffle(self.train_records)
        self.dev_records = dev_records[: recipe.evaluation.dev_limit]
        if len(self.train_records) < recipe.training.batch_size:
            raise ValueError(
                f"the mix has {len(self.train_records)} train records, fewer than one batch of "
                f"{recipe.training.batch_size}; lower training.batch_size or build a larger mix"
            )
        self.total_steps = steps_for(len(self.train_records), recipe)

    # --- state ---

    def state(self) -> dict[str, Any]:
        path = self.run_dir / "state.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"next_step": 0, "checkpoint": None}

    def settings_identity(self) -> dict[str, Any]:
        """The recipe, the mix and the step count: the part of a run's identity that needs no tokenizer."""
        settings = self.recipe.as_dict()
        del settings["data"]  # where the mix is; what it holds is pinned by its digests
        for section, names in OPERATIONAL.items():
            for name in names:
                del settings[section][name]
        return {
            "recipe": settings,
            "mix": {"fixture": self.manifest["fixture"], "files": self.manifest["files"]},
            "total_steps": self.total_steps,
        }

    def plan(self, backend, code_ids: list[int]) -> dict[str, Any]:
        """What the run trains (``identity``, which a resumed run must match) and what it runs on (``environment``)."""
        return {
            "identity": {**self.settings_identity(), "tokenizer": tokenizer_identity(backend.tokenizer, code_ids)},
            "environment": {
                "package": {"version": __version__, "sha256": implementation_sha256()},
                "river_client": client_version(),
            },
        }

    def check_identity(self, identity: dict[str, Any]) -> None:
        """Refuse to continue a run directory that was started to train something else."""
        path = self.run_dir / "plan.json"
        if not path.is_file():
            return
        saved = json.loads(path.read_text(encoding="utf-8"))["identity"]
        changed = sorted(key for key in identity if saved.get(key) != identity[key])
        if changed:
            raise RuntimeError(f"{self.run_dir} was started with a different {', '.join(changed)}; use a new run name")

    def check_plan(self, plan: dict[str, Any]) -> None:
        path = self.run_dir / "plan.json"
        if not path.is_file():
            atomic_json(path, plan)
            return
        self.check_identity(plan["identity"])
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["environment"] != plan["environment"]:
            log("this package or the River client has changed since the run started; plan.json keeps the original")

    def discard_after(self, step: int) -> None:
        """Drop what a resumed run will redo: step lines and evaluations past the checkpoint it resumes from."""
        path = self.run_dir / "steps.jsonl"
        if path.is_file():
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            kept = [line for line in lines if json.loads(line)["step"] <= step]
            if len(kept) != len(lines):
                log(f"dropping {len(lines) - len(kept)} step line(s) after step {step}; those steps run again")
                partial = path.with_name(path.name + ".tmp")
                partial.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
                os.replace(partial, path)
        for directory in (self.run_dir / "eval").glob("step-*"):
            if int(directory.name.removeprefix("step-")) > step:
                shutil.rmtree(directory)

    def evaluation_due(self, step: int) -> bool:
        eval_steps = self.recipe.evaluation.eval_steps
        return step in (0, self.total_steps) or bool(eval_steps and step % eval_steps == 0)

    def evaluated(self, step: int) -> bool:
        return (self.run_dir / "eval" / f"step-{step:06d}" / "summary.json").is_file()

    def finished(self) -> bool:
        """Whether this run directory already holds the whole run this recipe describes, final evaluation included."""
        plan, complete = self.run_dir / "plan.json", self.run_dir / "training-complete.json"
        if not (plan.is_file() and complete.is_file()):
            return False
        saved = json.loads(plan.read_text(encoding="utf-8"))["identity"]
        if any(saved.get(key) != value for key, value in self.settings_identity().items()):
            return False  # ``train`` will name what changed
        done = self.state()["next_step"] == self.total_steps
        return done and (not self.dev_records or self.evaluated(self.total_steps))

    def step_lines(self) -> list[dict[str, Any]]:
        path = self.run_dir / "steps.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []

    def evaluations(self) -> dict[int, dict[str, Any]]:
        """Every evaluation the run directory holds, by step."""
        summaries = sorted((self.run_dir / "eval").glob("step-*/summary.json"))
        return {int(path.parent.name.removeprefix("step-")): json.loads(path.read_text()) for path in summaries}

    def comparison(self, evaluations: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
        """The untrained model against the trained one on the dev records, if the run evaluated both."""
        if 0 not in evaluations or self.total_steps not in evaluations:
            return None
        result = compare(evaluations[0], evaluations[self.total_steps])
        if result["overall"] is None:
            return None
        for line in describe(result):
            log(line)
        return result

    # --- loop ---

    def evaluation_identity(self) -> dict[str, Any]:
        return evaluation_identity(
            self.recipe,
            dev_sha256=self.manifest["files"]["dev.jsonl.gz"]["sha256"],
            dev_limit=self.recipe.evaluation.dev_limit,
        )

    def evaluate(self, backend, codes: list[str], code_ids: list[int], step: int) -> None:
        if not self.dev_records:
            return
        e, t = self.recipe.evaluation, self.recipe.training
        result = evaluate(
            backend,
            self.dev_records,
            codes,
            code_ids,
            max_tokens=t.max_tokens,
            rows_per_call=e.rows_per_call,
            seed=t.data_seed,
        )
        atomic_json(
            self.run_dir / "eval" / f"step-{step:06d}" / "summary.json",
            {"step": step, "evaluated": self.evaluation_identity(), **result},
        )
        overall = result["overall"]
        if overall["n"]:
            log(
                f"eval step {step}: accuracy {overall['accuracy']:.3f} top token at least "
                f"{overall['top_token_floor']:.3f} balanced skill {overall['balanced_skill']:.3f} "
                f"nll {overall['nll']:.3f} option mass {overall['option_mass']:.3f} n {overall['n']}"
            )

    def train(self, backend) -> dict[str, Any]:
        """Train from the saved state to the last step on ``backend``, and return a summary of the whole run."""
        t = self.recipe.training
        codes, code_ids = option_codes(backend.tokenizer)
        self.check_plan(self.plan(backend, code_ids))
        start = self.state()["next_step"]
        self.discard_after(start)
        atomic_json(self.run_dir / "census.json", backend.census())
        log(
            f"run in {self.run_dir}: {len(self.train_records)} train records, "
            f"steps {start} -> {self.total_steps} of {t.batch_size}"
        )
        # The model is at step ``start``. Its evaluation is missing when the run is new, and also when an earlier
        # invocation saved that step's checkpoint and failed before the evaluation finished.
        if self.evaluation_due(start) and not self.evaluated(start):
            self.evaluate(backend, codes, code_ids, start)
        for step in range(start, self.total_steps):
            started = time.monotonic()  # a step's seconds are its own: no checkpoint, no evaluation
            done = step + 1
            lr = lr_at(
                step,
                total_steps=self.total_steps,
                peak=t.learning_rate,
                warmup_steps=t.warmup_steps,
                min_lr_ratio=t.min_lr_ratio,
                schedule=t.lr_scheduler_type,
            )
            groups, stats = decision_groups(
                records_for(self.train_records, step, t.batch_size),
                step,
                tokenizer=backend.tokenizer,
                codes=codes,
                code_ids=code_ids,
                recipe=self.recipe,
            )
            if not groups:
                # Never count a step that updated nothing: a run that finished this way would report a trained model.
                raise RuntimeError(
                    f"step {done}: none of the batch's questions can be trained ({stats['skipped_too_long']} exceed "
                    f"training.max_tokens = {t.max_tokens}, {stats['skipped_unlabelled']} have no usable gold "
                    "answer); nothing was saved for this step"
                )
            measured = backend.forward_backward(groups)
            if not all(math.isfinite(value) for value in (measured.loss, *measured.metrics.values())):
                raise RuntimeError(
                    f"step {done}: the loss is not finite; no optimizer step was taken and the last checkpoint stands"
                )
            grad_norm = backend.optim_step(lr=lr)
            if grad_norm is not None and not math.isfinite(grad_norm):
                raise RuntimeError(
                    f"step {done}: the gradient norm is not finite; the step is not recorded and the last checkpoint "
                    "stands"
                )
            entry = {
                "step": done,
                "loss": measured.loss,
                "lr": lr,
                "grad_norm": grad_norm,
                "rows": measured.rows,
                **stats,
                **measured.metrics,
                "seconds": round(time.monotonic() - started, 2),
            }
            with (self.run_dir / "steps.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, allow_nan=False) + "\n")
            norm = "n/a" if grad_norm is None else f"{grad_norm:.3f}"
            log(
                f"step {done}/{self.total_steps} loss {measured.loss:.4f} accuracy {measured.metrics['accuracy']:.3f} "
                f"lr {lr:.2e} grad {norm} rows {measured.rows} tokens {stats['tokens']} "
                f"option mass {measured.metrics['option_mass']:.4f}"
            )
            last = done == self.total_steps
            # Save before evaluating: a failure during the evaluation must not cost the steps since the last save.
            if last or done % t.save_steps == 0:
                checkpoint = backend.save(f"step-{done:06d}")
                atomic_json(self.run_dir / "state.json", {"next_step": done, "checkpoint": checkpoint})
                if checkpoint:
                    log(f"checkpoint {checkpoint} (step {done})")
            if self.evaluation_due(done):
                self.evaluate(backend, codes, code_ids, done)
        lines = self.step_lines()
        evaluations = self.evaluations()
        summary = {
            "steps": self.total_steps,
            "optimizer_steps": len(lines),
            **{
                name: sum(line[name] for line in lines)
                for name in ("questions", "skipped_too_long", "skipped_unlabelled")
            },
            "first_loss": lines[0]["loss"] if lines else None,
            "last_loss": lines[-1]["loss"] if lines else None,
            "evaluations": {str(step): evaluation["overall"] for step, evaluation in evaluations.items()},
            "comparison": self.comparison(evaluations),
            "census": backend.census(),
            "checkpoint": self.state().get("checkpoint"),
        }
        atomic_json(self.run_dir / "census.json", summary["census"])
        atomic_json(self.run_dir / "training-complete.json", summary)
        log("training complete")
        return summary
