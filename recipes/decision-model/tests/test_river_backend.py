"""The River backend against a stand-in client that records every call. No network, no key.

The stand-in has the surface of ``river_client`` that the recipe uses. These tests pin down what the recipe asks
River to do; they cannot show what a River server does with the request.
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

from helpers import fixture_mix

from decision_model_recipe.__main__ import main
from decision_model_recipe.loss import METRICS
from decision_model_recipe.toy import ToyTokenizer


@dataclass
class _Result:
    metrics: dict

    def result(self):
        return self


def stand_in_client(
    *,
    fail_forward_backward: int = 0,
    fail_forward: int = 0,
    status: str | None = "UNAVAILABLE",
    sample_answer: str = "B",
) -> types.ModuleType:
    """A recording ``river_client``. ``fail_forward_backward=n`` makes the n-th such call fail once with the gRPC
    ``status``, as a dropped connection would by default; ``fail_forward`` does the same for forward-only calls."""
    module = types.ModuleType("river_client")
    module.__version__ = "stand-in"
    module.calls = []
    counts = {"forward_backward": 0, "forward": 0}

    @dataclass
    class LoraConfig:
        rank: int = 16
        train_attn: bool = True
        train_mlp: bool = True
        train_unembed: bool = False
        seed: int | None = None

    @dataclass
    class Checkpoint:
        path: str
        step: int
        checkpoint_type: str

    class CustomLoss:
        def __init__(self, objective, inputs):
            self.objective, self.inputs = objective, inputs

    class RiverConnectionError(Exception):
        def __init__(self, message):
            super().__init__(f"{message} [{status}]")
            self.status_code = status

    class RiverTimeoutError(Exception):
        pass

    def measured(rows, value):
        return _Result({"loss": value * len(rows), **{f"custom/{name}": value * len(rows) for name in METRICS}})

    def describe(rows, kwargs):
        loss = kwargs["loss_fn"]
        return {
            "rows": len(rows),
            "custom": isinstance(loss, CustomLoss),
            "width": loss.inputs["candidates"]["shape"][1],
            "smoothing": loss.label_smoothing,
            "normalise_over": loss.normalise_over,
            "columns": sorted(rows[0]["loss_data"]),
        }

    class Model:
        base_model = "stand-in/base"

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def prepare_loss(self, loss):
            # The constants of the captured graph, recovered from the objective's closure.
            constants = dict(zip(loss.objective.__code__.co_freevars, loss.objective.__closure__, strict=True))
            loss.label_smoothing = constants["label_smoothing"].cell_contents
            loss.normalise_over = constants["normalise_over"].cell_contents
            module.calls.append(
                ("prepare_loss", {"width": loss.inputs["candidates"]["shape"][1], "smoothing": loss.label_smoothing})
            )
            return loss

        def submit_forward_backward(self, rows, **kwargs):
            counts["forward_backward"] += 1
            if counts["forward_backward"] == fail_forward_backward:
                raise RiverConnectionError("stand-in outage")
            module.calls.append(("forward_backward", {**describe(rows, kwargs), "zero_out": kwargs["zero_out"]}))
            return measured(rows, 0.0625)

        def optim_step(self, **kwargs):
            module.calls.append(("optim_step", {key: value for key, value in kwargs.items() if key != "timeout"}))
            return _Result({"grad_norm": 2.0})

        def forward(self, rows, **kwargs):
            counts["forward"] += 1
            if counts["forward"] == fail_forward:
                raise RiverConnectionError("stand-in outage")
            module.calls.append(("forward", describe(rows, kwargs)))
            return measured(rows, 0.5)

        def save_weights(self, name, **kwargs):
            module.calls.append(
                ("save_weights", {"name": name, **{key: value for key, value in kwargs.items() if key != "timeout"}})
            )
            return Checkpoint(path=f"river://stand-in/weights/{name}", step=0, checkpoint_type="training")

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            module.calls.append(("session_closed", {}))

        def sample(self, **kwargs):
            module.calls.append(
                ("sample", {key: value for key, value in kwargs.items() if key not in ("tokenizer", "timeout")})
            )
            answer = kwargs["tokenizer"].encode(sample_answer)[0]
            return [[types.SimpleNamespace(tokens=[answer], text=sample_answer, logprobs=[-0.25])]]

        def create_model(self, **kwargs):
            module.calls.append(
                ("create_model", {key: value for key, value in kwargs.items() if key not in ("tokenizer", "timeout")})
            )
            return Model(kwargs["tokenizer"])

    class Client:
        def __init__(self, **kwargs):
            module.calls.append(("client", {key: value for key, value in kwargs.items() if key != "api_key"}))

        def session(self, **tags):
            module.calls.append(("session", tags))
            return Session()

        def close(self):
            module.calls.append(("client_closed", {}))

    def load_tokenizer(name, revision=None):
        module.calls.append(("load_tokenizer", {"name": name, "revision": revision}))
        return ToyTokenizer()

    for item in (LoraConfig, Checkpoint, CustomLoss, RiverConnectionError, RiverTimeoutError, Client):
        setattr(module, item.__name__, item)
    module.load_tokenizer = load_tokenizer
    return module


class RiverBackendTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        fixture_mix(self.root / "data" / "mix")
        # Stand in for a real mix: the content is generated, but the manifest no longer says so.
        manifest = json.loads((self.root / "data" / "mix" / "manifest.json").read_text())
        manifest["fixture"] = False
        (self.root / "data" / "mix" / "manifest.json").write_text(json.dumps(manifest))
        environment = mock.patch.dict(
            os.environ,
            {
                "RIVER_API_KEY": "not-a-real-key",
                "RIVER_BASE_URL": "https://api.river.ai",
                "DECISION_MODEL_DATA_DIR": str(self.root / "data"),
                "DECISION_MODEL_OUTPUT_DIR": str(self.root / "runs"),
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.run_dir = self.root / "runs" / "run"

    def train(self, *extra, preset="qwen3.6-35b-a3b", client=None, steps=2, save_steps=1):
        client = client or stand_in_client()
        settings = ["training.batch_size=8", f"training.save_steps={save_steps}", "evaluation.dev_limit=4"]
        arguments = ["train", "--recipe", preset, "--run-name", "run", "--max-steps", str(steps)]
        for setting in (*settings, *extra):
            arguments += ["--set", setting]
        with mock.patch.dict(sys.modules, {"river_client": client}), mock.patch("time.sleep"):
            self.assertEqual(main(arguments), 0)
        return client.calls

    def named(self, calls, *names):
        return [arguments for call, arguments in calls if call in names]

    def steps(self):
        return [json.loads(line) for line in (self.run_dir / "steps.jsonl").read_text().splitlines()]

    def test_the_model_is_created_with_the_recipes_adapter(self):
        calls = self.train()
        (created,) = self.named(calls, "create_model")
        self.assertEqual(set(created), {"base_model", "checkpoint", "lora"})
        self.assertEqual(created["base_model"], "Qwen/Qwen3.6-35B-A3B-FP8")
        lora = created["lora"]
        self.assertEqual(
            (lora.rank, lora.train_attn, lora.train_mlp, lora.train_unembed, lora.seed), (32, True, True, False, 42)
        )
        self.assertEqual(
            self.named(calls, "load_tokenizer"),
            [{"name": "Qwen/Qwen3.6-35B-A3B", "revision": "995ad96eacd98c81ed38be0c5b274b04031597b0"}],
        )
        self.assertEqual(
            self.named(calls, "save_weights"),
            [{"name": "step-000001", "mode": "training"}, {"name": "step-000002", "mode": "training"}],
        )
        census = json.loads((self.run_dir / "census.json").read_text())
        self.assertEqual(census["lora"], {"rank": 32, "train_attn": True, "train_mlp": True, "train_unembed": False})

    def test_a_step_accumulates_one_call_per_width_then_steps_adamw_with_the_recipe_settings(self):
        calls = self.train()
        training = [(call, arguments) for call, arguments in calls if call in ("forward_backward", "optim_step")]
        self.assertEqual([call for call, _ in training], ["forward_backward", "forward_backward", "optim_step"] * 2)
        passes = self.named(calls, "forward_backward")
        self.assertEqual([arguments["zero_out"] for arguments in passes], [True, False, True, False])
        for arguments in passes:
            self.assertTrue(arguments["custom"])
            self.assertEqual(arguments["smoothing"], 0.1)
            self.assertEqual(arguments["columns"], ["candidate_mask", "candidates", "denominator", "gold", "weight"])
        self.assertEqual(sum(arguments["rows"] for arguments in passes[:2]), 8)
        first, second = self.named(calls, "optim_step")
        self.assertEqual(
            {**first, "lr": None},
            {"lr": None, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0, "grad_clip_norm": 1.0},
        )
        self.assertAlmostEqual(first["lr"], 5e-5 / 30)  # the first of thirty warmup steps
        self.assertAlmostEqual(second["lr"], 2 * 5e-5 / 30)
        self.assertEqual(
            [(step["step"], step["loss"], step["accuracy"], step["grad_norm"]) for step in self.steps()],
            [(1, 0.5, 0.5, 2.0), (2, 0.5, 0.5, 2.0)],  # eight rows at 0.0625 each, summed over the step's calls
        )

    def test_the_evaluation_sends_one_forward_row_per_question_through_the_unsmoothed_loss(self):
        calls = self.train()
        forwards = self.named(calls, "forward")
        self.assertTrue(all(arguments["custom"] and arguments["smoothing"] == 0.0 for arguments in forwards))
        self.assertEqual(sum(arguments["rows"] for arguments in forwards), 2 * 4)  # four dev questions, twice
        summary = json.loads((self.run_dir / "eval" / "step-000002" / "summary.json").read_text())
        self.assertEqual(
            (summary["overall"]["n"], summary["overall"]["nll"], summary["overall"]["accuracy"]), (4, 0.5, 0.5)
        )
        self.assertEqual(sum(entry["n"] for entry in summary["by_source"].values()), 4)
        prepared = {(arguments["width"], arguments["smoothing"]) for arguments in self.named(calls, "prepare_loss")}
        self.assertEqual(len(prepared), len(self.named(calls, "prepare_loss")))  # each graph is prepared once
        self.assertTrue({(8, 0.1), (16, 0.1)} <= prepared)

    def test_the_options_objective_trains_under_it_and_is_evaluated_like_any_other_run(self):
        calls = self.train("objective.normalise_over='options'")
        trained = {arguments["normalise_over"] for arguments in self.named(calls, "forward_backward")}
        evaluated = {arguments["normalise_over"] for arguments in self.named(calls, "forward")}
        self.assertEqual((trained, evaluated), ({"options"}, {"vocabulary"}))
        # The objective is part of what a run is: the same run name does not continue under another one.
        client = stand_in_client()
        with (
            mock.patch.dict(sys.modules, {"river_client": client}),
            self.assertRaisesRegex(RuntimeError, "different recipe"),
        ):
            main(["train", "--recipe", "qwen3.6-35b-a3b", "--run-name", "run", "--max-steps", "2", "--set", "training.batch_size=8", "--set", "training.save_steps=1", "--set", "evaluation.dev_limit=4"])  # fmt: skip
        self.assertEqual(client.calls, [])  # refused before any call to River

    def evaluate(self, *arguments, client):
        with mock.patch.dict(sys.modules, {"river_client": client}):
            self.assertEqual(main(["evaluate", "--recipe", "qwen3.6-35b-a3b", *arguments]), 0)
        return client.calls

    def test_evaluate_reads_the_base_model_or_a_runs_last_checkpoint_and_compares_the_two(self):
        base, trained = self.root / "base.json", self.root / "trained.json"
        calls = self.evaluate("--out", str(base), "--set", "evaluation.rows_per_call=4", client=stand_in_client())
        self.assertIsNone(self.named(calls, "create_model")[0]["checkpoint"])
        self.assertEqual(self.named(calls, "forward_backward", "optim_step", "save_weights"), [])
        forwards = self.named(calls, "forward")
        self.assertTrue(all(arguments["custom"] and arguments["smoothing"] == 0.0 for arguments in forwards))
        saved = json.loads(base.read_text())
        self.assertEqual(saved["overall"]["n"], sum(arguments["rows"] for arguments in forwards))
        self.assertEqual((saved["model"], saved["checkpoint"]), ("Qwen/Qwen3.6-35B-A3B-FP8", None))

        self.train()
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            calls = self.evaluate(
                "--run-name", "run", "--out", str(trained), "--against", str(base),
                "--set", "evaluation.rows_per_call=4", client=stand_in_client(),
            )  # fmt: skip
        restored = self.named(calls, "create_model")[0]["checkpoint"]
        self.assertEqual((restored.path, restored.step), ("river://stand-in/weights/step-000002", 2))
        self.assertEqual(json.loads(trained.read_text())["checkpoint"], "river://stand-in/weights/step-000002")
        self.assertIn("dev all", output.getvalue())
        self.assertIn("top token at least", output.getvalue())

    def test_evaluate_compares_with_a_runs_own_evaluation(self):
        self.train()
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            calls = self.evaluate(
                "--run-name", "run", "--out", str(self.root / "again.json"), "--set", "evaluation.dev_limit=4",
                "--against", str(self.run_dir / "eval" / "step-000000" / "summary.json"), client=stand_in_client(),
            )  # fmt: skip
        self.assertEqual(sum(arguments["rows"] for arguments in self.named(calls, "forward")), 4)  # the dev limit
        self.assertIn("dev all", output.getvalue())

    def test_evaluate_reads_a_file_of_your_own_records_without_a_mix(self):
        own = self.root / "held-out.jsonl"
        lines = [
            {"state": f"Order {i} is {i % 3} days late.", "questions": {"late": {"kind": "noul", "instructions": "Is it late?"}}, "expected": {"late": i % 3 > 0}}
            for i in range(10)
        ]  # fmt: skip
        own.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        with mock.patch.dict(os.environ, {"DECISION_MODEL_DATA_DIR": str(self.root / "no-mix-here")}):
            calls = self.evaluate("--records", str(own), "--out", str(self.root / "own.json"), client=stand_in_client())
            self.assertEqual(sum(arguments["rows"] for arguments in self.named(calls, "forward")), 10)
            saved = json.loads((self.root / "own.json").read_text())
            self.assertEqual((saved["overall"]["n"], list(saved["by_source"])), (10, ["held-out"]))
            # A copy under another name is another source with other record ids: refused before any call.
            renamed = self.root / "renamed.jsonl"
            renamed.write_text(own.read_text(), encoding="utf-8")
            client = stand_in_client()
            command = ["evaluate", "--recipe", "qwen3.6-35b-a3b", "--records", str(renamed), "--out", str(self.root / "r.json"), "--against", str(self.root / "own.json")]  # fmt: skip
            with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit) as stop:
                main(command)
            self.assertIn("source differ", str(stop.exception))
            self.assertEqual(client.calls, [])
            # Nothing fits two tokens: an error that says so, and no evaluation file.
            command = ["evaluate", "--recipe", "qwen3.6-35b-a3b", "--records", str(own), "--out", str(self.root / "none.json"), "--set", "training.max_tokens=2"]  # fmt: skip
            with (
                mock.patch.dict(sys.modules, {"river_client": stand_in_client()}),
                self.assertRaises(SystemExit) as stop,
            ):
                main(command)
            self.assertIn("no question fits", str(stop.exception))
            self.assertFalse((self.root / "none.json").exists())
            # The mix's dev records are other questions: the two do not compare.
            client = stand_in_client()
            earlier = str(self.root / "own.json")
        with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit) as stop:
            main(["evaluate", "--recipe", "qwen3.6-35b-a3b", "--out", str(self.root / "e.json"), "--against", earlier])
        self.assertIn("differ", str(stop.exception))
        self.assertEqual(client.calls, [])

    def test_evaluate_refuses_an_evaluation_of_other_questions_before_it_calls_river(self):
        self.train()
        client = stand_in_client()
        arguments = ["evaluate", "--recipe", "qwen3.6-35b-a3b", "--out", str(self.root / "e.json")]
        earlier = str(self.run_dir / "eval" / "step-000000" / "summary.json")  # read four dev records, not all
        with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit) as stop:
            main([*arguments, "--against", earlier])
        self.assertIn("dev_limit differ", str(stop.exception))
        self.assertEqual(client.calls, [])
        self.assertFalse((self.root / "e.json").exists())

    def test_a_runs_checkpoint_is_only_used_with_the_model_that_trained_it(self):
        self.train()
        client = stand_in_client()
        for command in (
            ["evaluate", "--recipe", "qwen3.8-27b", "--run-name", "run", "--out", str(self.root / "e.json")],
            ["decide", "--recipe", "qwen3.8-27b", "--run-name", "run", "--state", "x", "--question", "y?"],
        ):
            with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit) as stop:
                main(command)
            self.assertIn("trained Qwen/Qwen3.6-35B-A3B-FP8", str(stop.exception))
        self.assertEqual(client.calls, [])

    def test_the_final_checkpoint_is_saved_before_the_final_evaluation(self):
        calls = self.train()
        order = [call for call, _ in calls if call in ("save_weights", "forward")]
        self.assertEqual(order[-1], "forward")
        last_save = max(index for index, call in enumerate(order) if call == "save_weights")
        self.assertTrue(all(call == "forward" for call in order[last_save + 1 :]))

    def test_an_evaluation_that_failed_after_its_checkpoint_is_run_on_resume_not_skipped(self):
        evaluation_calls = len(self.named(self.train(), "forward")) // 2
        # The connection drops in the last call of the final evaluation, after the final checkpoint was saved.
        with mock.patch.dict(os.environ, {"DECISION_MODEL_OUTPUT_DIR": str(self.root / "again")}):
            rerun = self.train(client=stand_in_client(fail_forward=2 * evaluation_calls))
            run_dir = self.root / "again" / "run"
            self.assertEqual(len(self.named(rerun, "optim_step")), 2)  # no step was lost or repeated
            self.assertEqual(
                self.named(rerun, "create_model")[1]["checkpoint"].path, "river://stand-in/weights/step-000002"
            )
            self.assertTrue((run_dir / "eval" / "step-000002" / "summary.json").is_file())
            complete = json.loads((run_dir / "training-complete.json").read_text())
            self.assertEqual(sorted(complete["evaluations"]), ["0", "2"])
            self.assertIsNotNone(complete["comparison"])

    def test_a_request_river_rejects_is_not_retried(self):
        for status in ("INVALID_ARGUMENT", "UNAUTHENTICATED", "FAILED_PRECONDITION"):
            client = stand_in_client(fail_forward=1, status=status)
            arguments = ["train", "--recipe", "qwen3.6-35b-a3b", "--run-name", f"rejected-{status}", "--max-steps", "1"]
            with (
                self.subTest(status=status),
                mock.patch.dict(sys.modules, {"river_client": client}),
                mock.patch("time.sleep") as sleep,
                self.assertRaisesRegex(client.RiverConnectionError, status),
            ):
                main([*arguments, "--set", "training.batch_size=8"])
            self.assertEqual(len(self.named(client.calls, "create_model")), 1)
            sleep.assert_not_called()

    def test_an_optimizer_step_is_never_sent_after_a_failed_forward_backward(self):
        calls = self.train(client=stand_in_client(fail_forward_backward=2))
        training = [call for call, _ in calls if call in ("forward_backward", "optim_step", "create_model")]
        # The first attempt got one forward-backward through, lost the second, and sent no optimizer step.
        self.assertEqual(training[:3], ["create_model", "forward_backward", "create_model"])
        self.assertEqual(training[3:], ["forward_backward", "forward_backward", "optim_step"] * 2)
        self.assertEqual(len(self.named(calls, "session_closed")), 2)

    def test_a_resumed_run_redoes_the_steps_after_its_checkpoint_and_keeps_one_line_per_step(self):
        # Checkpoints every two steps; the connection drops in step four, after step three was logged.
        calls = self.train(client=stand_in_client(fail_forward_backward=7), steps=4, save_steps=2)
        restored = self.named(calls, "create_model")[1]["checkpoint"]
        self.assertEqual(
            (restored.path, restored.step, restored.checkpoint_type),
            ("river://stand-in/weights/step-000002", 2, "training"),
        )
        self.assertEqual(len(self.named(calls, "optim_step")), 3 + 2)  # steps one to three, then three and four again
        self.assertEqual([step["step"] for step in self.steps()], [1, 2, 3, 4])
        complete = json.loads((self.run_dir / "training-complete.json").read_text())
        self.assertEqual((complete["optimizer_steps"], complete["questions"]), (4, 32))
        self.assertEqual(sorted(complete["evaluations"]), ["0", "4"])
        self.assertEqual(json.loads((self.run_dir / "state.json").read_text())["next_step"], 4)

    def test_a_finished_run_is_recognised_without_opening_a_session(self):
        self.train()
        self.assertEqual(self.train(), [])

    def test_a_resumed_run_may_change_when_it_saves_and_evaluates_but_not_what_it_trains(self):
        # Checkpoints every step; River rejects a call in step two, which stops the run after step one's checkpoint.
        with mock.patch.dict(os.environ, {"DECISION_MODEL_OUTPUT_DIR": str(self.root / "interrupted")}):
            arguments = ["train", "--recipe", "qwen3.6-35b-a3b", "--run-name", "run", "--max-steps", "3"]
            common = ["--set", "training.batch_size=8", "--set", "evaluation.dev_limit=4"]
            client = stand_in_client(fail_forward_backward=3, status="INVALID_ARGUMENT")
            with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(client.RiverConnectionError):
                main([*arguments, *common, "--set", "training.save_steps=1"])
            for changed in ("training.learning_rate=1e-4", "evaluation.rows_per_call=2", "evaluation.dev_limit=2"):
                with (
                    self.subTest(changed=changed),
                    mock.patch.dict(sys.modules, {"river_client": stand_in_client()}),
                    self.assertRaisesRegex(RuntimeError, "different recipe"),
                ):
                    main([*arguments, *common, "--set", "training.save_steps=1", "--set", changed])
            resumed = stand_in_client()
            with mock.patch.dict(sys.modules, {"river_client": resumed}):
                self.assertEqual(
                    main([*arguments, *common, "--set", "training.save_steps=2", "--set", "evaluation.eval_steps=1"]), 0
                )
            self.assertEqual(len(self.named(resumed.calls, "optim_step")), 2)  # steps two and three
            self.assertEqual(
                sorted(
                    json.loads((self.root / "interrupted" / "run" / "training-complete.json").read_text())[
                        "evaluations"
                    ]
                ),
                ["0", "1", "2", "3"],
            )  # step one is evaluated on resume: it is due now and the model is at it

    def decide(self, *arguments, client):
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {"river_client": client}), contextlib.redirect_stdout(output):
            self.assertEqual(main(["decide", "--recipe", "qwen3.6-35b-a3b", *arguments]), 0)
        return json.loads(output.getvalue())

    def test_decide_asks_for_one_greedy_token_and_maps_it_back_to_the_option(self):
        client = stand_in_client(sample_answer="B")
        question = ["--state", "The parcel never arrived.", "--question", "What does the customer want?"]
        result = self.decide(
            *question, "--option", "refund", "--option", "tracking", "--option", "other", client=client
        )
        (sent,) = self.named(client.calls, "sample")
        self.assertEqual((sent["base_model"], sent["checkpoint"]), ("Qwen/Qwen3.6-35B-A3B-FP8", None))
        self.assertEqual((sent["max_tokens"], sent["temperature"]), (1, 0.0))
        self.assertEqual(result["answer"], result["options"]["B"])
        self.assertEqual(set(result["options"].values()), {"refund", "tracking", "other"})
        self.assertEqual((result["code"], result["logprob"]), ("B", -0.25))
        self.assertEqual(self.named(client.calls, "create_model"), [])  # no training model is created to answer

    def test_decide_uses_a_runs_last_checkpoint_and_reads_yes_or_no(self):
        self.train()
        client = stand_in_client(sample_answer="B")
        result = self.decide(
            "--state", "It rained all day.", "--question", "Was it dry?", "--run-name", "run", client=client
        )
        self.assertEqual(self.named(client.calls, "sample")[0]["checkpoint"], "river://stand-in/weights/step-000002")
        self.assertEqual((result["answer"], result["options"]), ("true", {"A": "false", "B": "true"}))
        off_menu = self.decide("--state", "x", "--question", "y?", client=stand_in_client(sample_answer="Q"))
        self.assertEqual((off_menu["answer"], off_menu["generated"]), (None, "Q"))
        with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit):
            main(["decide", "--recipe", "qwen3.6-35b-a3b", "--state", "x", "--question", "y", "--run-name", "missing"])
        levels = self.decide(
            "--state", "Two days late.", "--question", "How late?", "--level", "on time", "--level", "a day or two",
            "--level", "longer", client=stand_in_client(sample_answer="B"),
        )  # fmt: skip
        # Levels keep their order, and the answer is what its code stands for, as for every kind of question.
        self.assertEqual((levels["answer"], levels["level"], levels["code"]), ("a day or two", 1, "B"))
        self.assertEqual(levels["answer"], levels["options"][levels["code"]])
        for options in (
            ["--option", "same", "--option", "same"],
            ["--option", "one"],
            ["--option", " "],
            ["--option", "a", "--option", "b", "--level", "low", "--level", "high"],
        ):
            with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit):
                main(["decide", "--recipe", "qwen3.6-35b-a3b", "--state", "x", "--question", "y", *options])

    def test_the_api_key_is_only_sent_over_https_or_to_loopback(self):
        from decision_model_recipe.config import endpoint_arguments

        self.assertEqual(
            endpoint_arguments("https://api.river.ai"), {"endpoint": "api.river.ai", "port": 443, "use_ssl": True}
        )
        self.assertEqual(
            endpoint_arguments("http://localhost:8080"), {"endpoint": "localhost", "port": 8080, "use_ssl": False}
        )
        for url in ("http://api.river.ai", "http://198.51.100.7:8080", "api.river.ai", "ftp://api.river.ai"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                endpoint_arguments(url)
        client = stand_in_client()
        with (
            mock.patch.dict(sys.modules, {"river_client": client}),
            mock.patch.dict(os.environ, {"RIVER_BASE_URL": "http://api.river.ai"}),
            self.assertRaisesRegex(ValueError, "https"),
        ):
            main(["train", "--recipe", "qwen3.6-35b-a3b"])
        self.assertEqual(client.calls, [])

    def test_generated_fixtures_are_refused(self):
        fixture_mix(self.root / "data" / "mix")
        client = stand_in_client()
        with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit):
            main(["train", "--recipe", "qwen3.6-35b-a3b"])
        self.assertEqual(client.calls, [])

    def test_a_missing_key_stops_before_any_call(self):
        client = stand_in_client()
        with (
            mock.patch.dict(sys.modules, {"river_client": client}),
            mock.patch.dict(os.environ, {"RIVER_API_KEY": ""}),
            self.assertRaises(SystemExit),
        ):
            main(["train", "--recipe", "qwen3.6-35b-a3b"])
        self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
