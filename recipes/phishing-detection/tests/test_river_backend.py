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

from helpers import fixture_records

from phishing_detection_recipe.__main__ import main
from phishing_detection_recipe.figures import results_chart
from phishing_detection_recipe.fixtures import fixture_pages
from phishing_detection_recipe.loss import METRICS, SLOTS
from phishing_detection_recipe.toy import ToyTokenizer

PRESET = "qwen3.8-27b"
MODEL = "Qwen/Qwen3.8-27B-FP8"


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

    def is_score(loss) -> bool:
        return "sign" in loss.inputs

    def describe(rows, kwargs):
        loss = kwargs["loss_fn"]
        described = {
            "rows": len(rows),
            "custom": isinstance(loss, CustomLoss),
            "graph": "score" if is_score(loss) else "decision",
            "columns": sorted(rows[0]["loss_data"]),
            "lengths": [len(row["input_ids"]) for row in rows],
        }
        if not is_score(loss):
            described |= {"smoothing": loss.label_smoothing, "normalise_over": loss.normalise_over}
        return described

    class Model:
        base_model = "stand-in/base"

        def __init__(self, tokenizer):
            self.tokenizer = tokenizer

        def prepare_loss(self, loss):
            if is_score(loss):
                module.calls.append(("prepare_loss", {"graph": "score"}))
                return loss
            # The constants of the captured graph, recovered from the objective's closure.
            constants = dict(zip(loss.objective.__code__.co_freevars, loss.objective.__closure__, strict=True))
            loss.label_smoothing = constants["label_smoothing"].cell_contents
            loss.normalise_over = constants["normalise_over"].cell_contents
            module.calls.append(("prepare_loss", {"graph": "decision", "smoothing": loss.label_smoothing}))
            return loss

        def submit_forward_backward(self, rows, **kwargs):
            counts["forward_backward"] += 1
            if counts["forward_backward"] == fail_forward_backward:
                raise RiverConnectionError("stand-in outage")
            module.calls.append(("forward_backward", {**describe(rows, kwargs), "zero_out": kwargs["zero_out"]}))
            return _Result({"loss": 0.0625 * len(rows), **{f"custom/{name}": 0.0625 * len(rows) for name in METRICS}})

        def optim_step(self, **kwargs):
            module.calls.append(("optim_step", {key: value for key, value in kwargs.items() if key != "timeout"}))
            return _Result({"grad_norm": 2.0})

        def forward(self, rows, **kwargs):
            counts["forward"] += 1
            if counts["forward"] == fail_forward:
                raise RiverConnectionError("stand-in outage")
            module.calls.append(("forward", describe(rows, kwargs)))
            if is_score(kwargs["loss_fn"]):
                # As River does: each metric summed over the rows. A row's own score here is its length.
                sums = dict.fromkeys(SLOTS, 0.0)
                for row in rows:
                    for name in SLOTS:
                        sums[name] += float(row["loss_data"][name].sum()) * len(row["input_ids"])
                return _Result({"loss": 0.0, **{f"custom/{name}": value for name, value in sums.items()}})
            return _Result({"loss": 0.5 * len(rows), **{f"custom/{name}": 0.5 * len(rows) for name in METRICS}})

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
        self.records = self.root / "data" / "records"
        fixture_records(self.records)
        self.mark_real()
        environment = mock.patch.dict(
            os.environ,
            {
                "RIVER_API_KEY": "not-a-real-key",
                "RIVER_BASE_URL": "https://api.river.ai",
                "PHISHING_DETECTION_DATA_DIR": str(self.root / "data"),
                "PHISHING_DETECTION_OUTPUT_DIR": str(self.root / "runs"),
            },
        )
        environment.start()
        self.addCleanup(environment.stop)
        self.run_dir = self.root / "runs" / "run"

    def mark_real(self, **length_rule):
        """Stand in for real records: the content is generated, but the manifest no longer says so."""
        path = self.records / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["fixture"] = False
        manifest["length_rule"] = {
            "max_tokens": 8192,
            "tokenizer": [MODEL, "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"],
            **length_rule,
        }
        path.write_text(json.dumps(manifest))

    def train(self, *extra, client=None, steps=2, save_steps=1):
        client = client or stand_in_client()
        settings = ["training.batch_size=8", f"training.save_steps={save_steps}", "evaluation.dev_limit=4"]
        arguments = ["train", "--recipe", PRESET, "--run-name", "run", "--max-steps", str(steps)]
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
        self.assertEqual(created["base_model"], MODEL)
        lora = created["lora"]
        self.assertEqual(
            (lora.rank, lora.train_attn, lora.train_mlp, lora.train_unembed, lora.seed), (32, True, True, False, 42)
        )
        self.assertEqual(
            self.named(calls, "load_tokenizer"),
            [{"name": MODEL, "revision": "017b9c7af6b5689d5dd426a76e0bc077eb5ca20a"}],
        )
        self.assertEqual(
            self.named(calls, "save_weights"),
            [{"name": "step-000001", "mode": "training"}, {"name": "step-000002", "mode": "training"}],
        )
        census = json.loads((self.run_dir / "census.json").read_text())
        self.assertEqual(census["lora"], {"rank": 32, "train_attn": True, "train_mlp": True, "train_unembed": False})

    def test_a_step_is_one_unsmoothed_call_then_one_adamw_step_with_the_recipe_settings(self):
        calls = self.train()
        training = [call for call, _ in calls if call in ("forward_backward", "optim_step")]
        self.assertEqual(training, ["forward_backward", "optim_step"] * 2)
        for arguments in self.named(calls, "forward_backward"):
            self.assertTrue(arguments["custom"] and arguments["zero_out"])
            self.assertEqual(
                (arguments["rows"], arguments["smoothing"], arguments["normalise_over"]), (8, 0.0, "vocabulary")
            )
            self.assertEqual(arguments["columns"], ["candidate_mask", "candidates", "denominator", "gold", "weight"])
        first, second = self.named(calls, "optim_step")
        self.assertEqual(
            {**first, "lr": None},
            {"lr": None, "beta1": 0.9, "beta2": 0.999, "eps": 1e-8, "weight_decay": 0.0, "grad_clip_norm": 1.0},
        )
        self.assertAlmostEqual(first["lr"], 1e-4 / 30)  # the first of thirty warmup steps
        self.assertAlmostEqual(second["lr"], 2 * 1e-4 / 30)
        self.assertEqual(
            [(step["step"], step["loss"], step["accuracy"], step["grad_norm"]) for step in self.steps()],
            [(1, 0.5, 0.5, 2.0), (2, 0.5, 0.5, 2.0)],  # eight rows at 0.0625 each
        )

    def test_a_step_cut_into_smaller_calls_accumulates_into_one_gradient(self):
        calls = self.train("training.rows_per_call=3", steps=1)
        passes = self.named(calls, "forward_backward")
        self.assertEqual([arguments["rows"] for arguments in passes], [3, 3, 2])
        self.assertEqual([arguments["zero_out"] for arguments in passes], [True, False, False])
        self.assertEqual(len(self.named(calls, "optim_step")), 1)
        self.assertEqual(self.steps()[0]["loss"], 0.5)

    def test_the_dev_read_sends_each_page_once_through_the_unsmoothed_loss(self):
        calls = self.train("objective.label_smoothing=0.1")
        self.assertEqual({arguments["smoothing"] for arguments in self.named(calls, "forward_backward")}, {0.1})
        forwards = self.named(calls, "forward")
        self.assertTrue(
            all(arguments["graph"] == "decision" and arguments["smoothing"] == 0.0 for arguments in forwards)
        )
        self.assertEqual(sum(arguments["rows"] for arguments in forwards), 2 * 4)  # four dev pages, twice
        summary = json.loads((self.run_dir / "eval" / "step-000002" / "summary.json").read_text())
        self.assertEqual((summary["overall"]["n"], summary["overall"]["nll"]), (4, 0.5))
        prepared = [arguments["smoothing"] for arguments in self.named(calls, "prepare_loss")]
        self.assertEqual(sorted(prepared), [0.0, 0.1])  # each graph is prepared once

    def test_a_dropped_connection_is_retried_from_the_last_checkpoint(self):
        # Checkpoints every two steps; the connection drops in step four, after step three was logged.
        calls = self.train(client=stand_in_client(fail_forward_backward=4), steps=4, save_steps=2)
        restored = self.named(calls, "create_model")[1]["checkpoint"]
        self.assertEqual(
            (restored.path, restored.step, restored.checkpoint_type),
            ("river://stand-in/weights/step-000002", 2, "training"),
        )
        self.assertEqual(len(self.named(calls, "optim_step")), 3 + 2)  # steps one to three, then three and four again
        self.assertEqual([step["step"] for step in self.steps()], [1, 2, 3, 4])
        complete = json.loads((self.run_dir / "training-complete.json").read_text())
        self.assertEqual((complete["optimizer_steps"], complete["pages"]), (4, 32))
        self.assertEqual(len(self.named(calls, "session_closed")), 2)

    def test_an_optimizer_step_is_never_sent_after_a_failed_forward_backward(self):
        calls = self.train(client=stand_in_client(fail_forward_backward=1), steps=1)
        training = [call for call, _ in calls if call in ("forward_backward", "optim_step", "create_model")]
        self.assertEqual(training, ["create_model", "create_model", "forward_backward", "optim_step"])

    def test_a_request_river_rejects_is_not_retried(self):
        for status in ("INVALID_ARGUMENT", "UNAUTHENTICATED", "FAILED_PRECONDITION"):
            client = stand_in_client(fail_forward=1, status=status)
            arguments = ["train", "--recipe", PRESET, "--run-name", f"rejected-{status}", "--max-steps", "1"]
            with (
                self.subTest(status=status),
                mock.patch.dict(sys.modules, {"river_client": client}),
                mock.patch("time.sleep") as sleep,
                self.assertRaisesRegex(client.RiverConnectionError, status),
            ):
                main([*arguments, "--set", "training.batch_size=8"])
            self.assertEqual(len(self.named(client.calls, "create_model")), 1)
            sleep.assert_not_called()

    def test_a_finished_run_is_recognised_without_opening_a_session(self):
        self.train()
        self.assertEqual(self.train(), [])

    def test_a_resumed_run_may_not_train_something_else(self):
        self.train()
        client = stand_in_client()
        with (
            mock.patch.dict(sys.modules, {"river_client": client}),
            self.assertRaisesRegex(RuntimeError, "different recipe"),
        ):
            main(["train", "--recipe", PRESET, "--run-name", "run", "--max-steps", "2", "--set", "training.batch_size=8", "--set", "objective.normalise_over='options'"])  # fmt: skip
        self.assertEqual(client.calls, [])  # refused before any call to River

    def evaluate(self, *arguments, client):
        output = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"river_client": client}),
            mock.patch("time.sleep"),
            contextlib.redirect_stdout(output),
        ):
            self.assertEqual(main(["evaluate", "--recipe", PRESET, *arguments]), 0)
        return client.calls, output.getvalue()

    def test_evaluate_scores_threshold_pages_then_test_pages_fourteen_to_a_call_and_trains_nothing(self):
        calls, _ = self.evaluate(client=stand_in_client())
        self.assertIsNone(self.named(calls, "create_model")[0]["checkpoint"])
        self.assertEqual(self.named(calls, "forward_backward", "optim_step", "save_weights"), [])
        forwards = self.named(calls, "forward")
        self.assertTrue(all(arguments["custom"] and arguments["graph"] == "score" for arguments in forwards))
        self.assertEqual([arguments["rows"] for arguments in forwards], [14, 4, 14, 4])  # 18 threshold, then 18 test
        self.assertEqual(len(forwards[0]["columns"]), 16)
        self.assertEqual(self.named(calls, "prepare_loss"), [{"graph": "score"}])
        out = self.root / "runs" / "base" / "evaluation"
        # The stand-in's score for a row is its length, and each page reads back its own.
        scores = [json.loads(line) for line in (out / "test-scores.jsonl").read_text().splitlines()]
        self.assertEqual([entry["score"] for entry in scores[:14]], [float(n) for n in forwards[2]["lengths"]])
        self.assertEqual(json.loads((out / "evaluated.json").read_text())["checkpoint"], None)

    def test_evaluate_uses_a_runs_last_checkpoint_and_reports_the_change_against_the_base(self):
        self.evaluate(client=stand_in_client())
        self.train()
        base = self.root / "runs" / "base" / "evaluation"
        calls, output = self.evaluate("--run-name", "run", "--against", str(base), client=stand_in_client())
        restored = self.named(calls, "create_model")[0]["checkpoint"]
        self.assertEqual((restored.path, restored.step), ("river://stand-in/weights/step-000002", 2))
        out = self.run_dir / "evaluation"
        self.assertEqual(
            json.loads((out / "evaluated.json").read_text())["checkpoint"], "river://stand-in/weights/step-000002"
        )
        comparison = json.loads((out / "comparison.json").read_text())
        for reading in ("as_drawn", "without_repeats"):  # the stand-in scores both alike
            self.assertEqual(comparison["second_minus_first"][reading]["auc"]["value"], 0.0)
        self.assertIn("false alarms realised", output)
        self.assertIn("change against the other evaluation", output)

    def test_report_writes_every_figure_from_the_runs_files_and_says_where_each_came_from(self):
        self.evaluate(client=stand_in_client())
        self.train()
        base = self.root / "runs" / "base" / "evaluation"
        self.evaluate("--run-name", "run", "--against", str(base), client=stand_in_client())
        sources = self.root / "sources.json"
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["report", "--run-name", "run", "--sources", str(sources)]), 0)
        text = output.getvalue()
        for heading in ("### The test set as drawn", "### Without the test pages that repeat a training page"):
            self.assertIn(heading, text)
        for column in (
            "Adapter",
            "Base model",
            "Length alone",
            "Adapter minus base model",
            "Adapter minus length alone",
        ):
            self.assertIn(column, text)
        self.assertIn("No text alone flags", text)
        self.assertIn("false alarms realised", text)
        files = {
            "adapter": self.run_dir / "evaluation" / "results.json",
            "base": base / "results.json",
            "comparison": self.run_dir / "evaluation" / "comparison.json",
            "run": self.run_dir / "training-complete.json",
        }
        listed = json.loads(sources.read_text())
        self.assertGreater(len(listed), 100)
        for source in listed:
            self.assertIn(source["figure"], text)
            node = json.loads(files[source["of"]].read_text())
            for key in source["path"]:
                node = node[key]  # every figure names a place that exists in the file it names
            self.assertEqual(files[source["of"]].name, source["file"])
        results = json.loads(files["adapter"].read_text())
        caught = results["targets"]["0.01"]["caught"]
        self.assertIn(f"{100 * caught['value']:.1f}% ({caught['pages']:,} of {results['pages']['phish']:,}; ", text)

    def test_report_saves_every_number_without_naming_a_place_and_reads_it_back(self):
        self.evaluate(client=stand_in_client())
        self.train()
        base = self.root / "runs" / "base" / "evaluation"
        self.evaluate("--run-name", "run", "--against", str(base), client=stand_in_client())
        saved, chart = self.root / "saved.json", self.root / "chart.svg"
        from_run, from_file, lines = io.StringIO(), io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(from_run):
            self.assertEqual(main(["report", "--run-name", "run", "--save", str(saved), "--figure", str(chart)]), 0)
        with contextlib.redirect_stdout(from_file):
            self.assertEqual(main(["report", "--results", str(saved)]), 0)
        self.assertEqual(from_file.getvalue(), from_run.getvalue())  # the saved file gives the same tables
        results = json.loads((self.run_dir / "evaluation" / "results.json").read_text())
        text = saved.read_text()
        self.assertTrue(results["evaluated"]["checkpoint"])
        self.assertNotIn(results["evaluated"]["checkpoint"], text)
        self.assertNotIn(str(self.root), text)
        kept = json.loads(text)
        self.assertEqual(kept["adapter"]["targets"], results["targets"])
        self.assertEqual(kept["run"]["step_tokens"], sum(json.loads(line)["tokens"] for line in (
            self.run_dir / "steps.jsonl").read_text().splitlines()))  # fmt: skip
        self.assertEqual(chart.read_text(), results_chart(kept))
        with contextlib.redirect_stdout(lines):
            self.assertEqual(main(["report", "--results", str(saved), "--readme"]), 0)
        self.assertTrue(lines.getvalue().startswith("![Bar chart of the phishing pages caught"))
        for arguments in (["report"], ["report", "--run-name", "run", "--results", str(saved)]):
            with self.assertRaises(SystemExit):
                main(arguments)

    def test_a_finished_evaluation_reads_no_page_again_and_a_dropped_one_continues(self):
        calls, _ = self.evaluate(client=stand_in_client(fail_forward=3))  # drops on the first call of test pages
        self.assertEqual(len(self.named(calls, "create_model")), 2)
        self.assertEqual([arguments["rows"] for arguments in self.named(calls, "forward")], [14, 4, 14, 4])
        again, output = self.evaluate(client=stand_in_client())
        self.assertEqual(self.named(again, "create_model", "forward"), [])
        self.assertIn("area under the curve", output)

    def test_probe_sends_one_call_of_each_kind_and_takes_no_step(self):
        client = stand_in_client()
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {"river_client": client}), contextlib.redirect_stdout(output):
            self.assertEqual(main(["probe", "--recipe", PRESET, "--tokens", "900"]), 0)
        report = json.loads(output.getvalue()[output.getvalue().index("{") :])
        shortest, longest = report["tokens_per_row"]  # as close to the asked length as whole words allow
        self.assertTrue(880 < shortest <= longest <= 900, report["tokens_per_row"])
        self.assertEqual({name: call["rows"] for name, call in report["calls"].items()},
                         {"forward": 16, "scores": 14, "forward_backward": 16})  # fmt: skip
        self.assertEqual(report["calls"]["scores"]["largest_gap"], 0.0)
        self.assertEqual(self.named(client.calls, "optim_step", "save_weights"), [])
        self.assertTrue(
            all(length <= 900 for call in self.named(client.calls, "forward_backward") for length in call["lengths"])
        )

    def decide(self, *arguments, client):
        page = fixture_pages(3)[2]
        html = self.root / "page.html"
        html.write_text(page.html)
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {"river_client": client}), contextlib.redirect_stdout(output):
            self.assertEqual(
                main(["decide", "--recipe", PRESET, "--url", page.url, "--html-file", str(html), *arguments]), 0
            )
        return json.loads(output.getvalue())

    def test_decide_asks_for_one_greedy_token_and_maps_it_back_to_the_answer(self):
        client = stand_in_client(sample_answer="B")
        result = self.decide(client=client)
        (sent,) = self.named(client.calls, "sample")
        self.assertEqual((sent["base_model"], sent["checkpoint"]), (MODEL, None))
        self.assertEqual((sent["max_tokens"], sent["temperature"]), (1, 0.0))
        self.assertEqual((result["answer"], result["code"], result["logprob"]), ("phish", "B", -0.25))
        self.assertEqual(result["options"], {"A": "benign", "B": "phish"})
        self.assertEqual(self.named(client.calls, "create_model"), [])  # no training model is created to answer
        self.assertEqual(self.decide(client=stand_in_client(sample_answer="A"))["answer"], "benign")
        off_menu = self.decide(client=stand_in_client(sample_answer="Q"))
        self.assertEqual((off_menu["answer"], off_menu["generated"]), (None, "Q"))

    def test_decide_uses_a_runs_last_checkpoint(self):
        self.train()
        client = stand_in_client()
        self.decide("--run-name", "run", client=client)
        self.assertEqual(self.named(client.calls, "sample")[0]["checkpoint"], "river://stand-in/weights/step-000002")

    def test_generated_fixtures_are_refused(self):
        fixture_records(self.records)  # rebuilt: the manifest says the pages are generated again
        for command in (["train"], ["evaluate"]):
            client = stand_in_client()
            with mock.patch.dict(sys.modules, {"river_client": client}), self.assertRaises(SystemExit):
                main([*command, "--recipe", PRESET])
            self.assertEqual(client.calls, [])

    def test_records_built_for_another_limit_or_tokenizer_are_refused(self):
        for changed in ({"max_tokens": 4096}, {"tokenizer": ["other/tokenizer", None]}):
            self.mark_real(**changed)
            client = stand_in_client()
            with (
                self.subTest(changed=changed),
                mock.patch.dict(sys.modules, {"river_client": client}),
                self.assertRaisesRegex(SystemExit, "build them again"),
            ):
                main(["train", "--recipe", PRESET])
            self.assertEqual(client.calls, [])

    def test_a_missing_key_or_a_plain_http_endpoint_stops_before_any_call(self):
        for environment, error in (
            ({"RIVER_API_KEY": ""}, SystemExit),
            ({"RIVER_BASE_URL": "http://api.river.ai"}, ValueError),
        ):
            client = stand_in_client()
            with (
                mock.patch.dict(sys.modules, {"river_client": client}),
                mock.patch.dict(os.environ, environment),
                self.assertRaises(error),
            ):
                main(["train", "--recipe", PRESET])
            self.assertEqual(client.calls, [])


if __name__ == "__main__":
    unittest.main()
