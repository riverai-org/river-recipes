"""The evaluation on the toy backend: its order, what its files hold, and that it reads each page once."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from helpers import fixture_records, toy_recipe

from phishing_detection_recipe import evaluate as evaluation
from phishing_detection_recipe import metrics
from phishing_detection_recipe.backends import LocalToyBackend
from phishing_detection_recipe.baselines import has_no_text
from phishing_detection_recipe.prompt import code_ids, prompt_ids
from phishing_detection_recipe.records import load_set, repeated_test_ids
from phishing_detection_recipe.schema import BENIGN, PHISH


class Recording:
    """A backend wrapper that notes every score call and can fail on a chosen one."""

    def __init__(self, backend, fail_on: int = 0):
        self.backend, self.tokenizer, self.fail_on = backend, backend.tokenizer, fail_on
        self.calls: list[list[list[int]]] = []

    def scores(self, rows):
        if len(self.calls) + 1 == self.fail_on:
            self.fail_on = 0
            raise ConnectionError("stand-in outage")
        self.calls.append([row["input_ids"] for row in rows])
        return self.backend.scores(rows)


class EvaluationTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.records = self.root / "records"
        _, _, self.manifest = fixture_records(self.records)
        self.recipe = toy_recipe()
        self.backend = LocalToyBackend(self.recipe)
        self.out = self.root / "evaluation"

    def evaluate(self, backend=None, out=None):
        return evaluation.evaluate(self.recipe, backend or self.backend, self.records, out or self.out, checkpoint=None)

    def test_the_stages_leave_their_files_and_the_results_follow_from_them(self):
        results = self.evaluate()
        for name in (
            "evaluated.json",
            "threshold-scores.jsonl",
            "thresholds.json",
            "test-scores.jsonl",
            "results.json",
        ):
            self.assertTrue((self.out / name).is_file(), name)
        self.assertEqual(results, json.loads((self.out / "results.json").read_text()))
        test = load_set(self.records, "test", self.manifest)
        scores = evaluation.read_scores(self.out / "test-scores.jsonl")
        self.assertEqual(set(scores), {record.id for record in test})
        benign = np.array([scores[r.id] for r in test if r.label == BENIGN])
        phish = np.array([scores[r.id] for r in test if r.label == PHISH])
        self.assertAlmostEqual(results["auc"]["value"], metrics.auc(benign, phish))
        thresholds = json.loads((self.out / "thresholds.json").read_text())
        for target, entry in results["targets"].items():
            cut = thresholds["targets"][target]["threshold"]
            self.assertEqual(entry["threshold"], cut)
            self.assertEqual(entry["false_alarms"]["pages"], int((benign > cut).sum()))
            self.assertEqual(entry["caught"]["pages"], int((phish > cut).sum()))
        self.assertEqual(results["pages"], {"benign": 12, "phish": 6})
        self.assertEqual(results["records"], self.manifest["sets"])  # every count of pages selected and left out

    def test_the_numbers_are_given_again_without_test_pages_that_repeat_a_training_page(self):
        results = self.evaluate()
        fresh = results["without_repeats"]
        repeats = repeated_test_ids(self.records, self.manifest)
        self.assertEqual(fresh["left_out"]["phish"] + fresh["left_out"]["benign"], len(repeats))
        test = load_set(self.records, "test", self.manifest)
        scores = evaluation.read_scores(self.out / "test-scores.jsonl")
        kept = [record for record in test if record.id not in repeats]
        benign = np.array([scores[r.id] for r in kept if r.label == BENIGN])
        phish = np.array([scores[r.id] for r in kept if r.label == PHISH])
        self.assertEqual(fresh["pages"], {"benign": len(benign), "phish": len(phish)})
        self.assertAlmostEqual(fresh["auc"]["value"], metrics.auc(benign, phish))
        for target, entry in fresh["targets"].items():  # the same thresholds, nothing refitted
            self.assertEqual(entry["threshold"], results["targets"][target]["threshold"])
        self.assertTrue(any("without the test pages that repeat" in line for line in evaluation.describe(results)))

    def test_both_readings_carry_the_two_baselines_and_the_models_margin_over_length(self):
        results = self.evaluate()
        for reading in (results, results["without_repeats"]):
            baselines = reading["baselines"]
            self.assertEqual(set(baselines), {"length", "no_text", "model_minus_length"})
            self.assertEqual(baselines["length"]["pages"], reading["pages"])
            self.assertAlmostEqual(
                baselines["model_minus_length"]["auc"]["value"],
                reading["auc"]["value"] - baselines["length"]["auc"]["value"],
            )
            for target in reading["targets"]:
                self.assertAlmostEqual(
                    baselines["model_minus_length"][f"caught@{target}"]["value"],
                    reading["targets"][target]["caught"]["value"]
                    - baselines["length"]["targets"][target]["caught"]["value"],
                )
        test = load_set(self.records, "test", self.manifest)
        no_text = results["baselines"]["no_text"]
        self.assertEqual(no_text["caught"]["pages"], sum(r.label == PHISH and has_no_text(r) for r in test))
        text = "\n".join(evaluation.describe(results))
        self.assertIn("length alone", text)
        self.assertIn("no text alone", text)
        self.assertIn("the model minus length alone", text)

    def test_the_thresholds_come_from_the_benign_threshold_pages_and_from_no_test_page(self):
        self.evaluate()
        thresholds = json.loads((self.out / "thresholds.json").read_text())
        threshold_set = load_set(self.records, "threshold", self.manifest)
        scores = evaluation.read_scores(self.out / "threshold-scores.jsonl")
        benign = np.array([scores[r.id] for r in threshold_set if r.label == BENIGN])
        self.assertEqual(thresholds["set_on"]["benign_pages"], 12)
        for target in metrics.TARGETS:
            self.assertEqual(thresholds["targets"][str(target)]["threshold"], metrics.threshold(benign, target))
        test_ids = {record.id for record in load_set(self.records, "test", self.manifest)}
        self.assertFalse(test_ids & set(scores))

    def test_a_score_is_the_models_own_preference_for_the_phishing_code(self):
        self.evaluate()
        record = load_set(self.records, "test", self.manifest)[0]
        ids = prompt_ids(self.backend.tokenizer, record.state)
        with self.backend.torch.no_grad():
            logits = self.backend.model(self.backend.torch.as_tensor(ids))[-1].double()
        benign_code, phish_code = code_ids(self.backend.tokenizer)
        expected = float(logits[phish_code] - logits[benign_code])
        self.assertAlmostEqual(evaluation.read_scores(self.out / "test-scores.jsonl")[record.id], expected, places=4)

    def test_no_test_page_is_read_before_the_thresholds_are_written(self):
        test = load_set(self.records, "test", self.manifest)
        test_prompts = {tuple(prompt_ids(self.backend.tokenizer, record.state)) for record in test}
        recording = Recording(self.backend, fail_on=3)  # the threshold pages take two calls
        with self.assertRaises(ConnectionError):
            self.evaluate(recording)
        self.assertTrue((self.out / "thresholds.json").is_file())
        self.assertEqual(evaluation.read_scores(self.out / "test-scores.jsonl"), {})
        self.assertFalse(any(tuple(row) in test_prompts for call in recording.calls for row in call))

    def test_a_continued_evaluation_scores_only_what_is_missing_and_a_finished_one_nothing(self):
        recording = Recording(self.backend, fail_on=4)  # fails on the second call of test pages
        with self.assertRaises(ConnectionError):
            self.evaluate(recording)
        partly = evaluation.read_scores(self.out / "test-scores.jsonl")
        self.assertEqual(len(partly), 14)
        resumed = Recording(self.backend)
        results = self.evaluate(resumed)
        self.assertEqual([len(call) for call in resumed.calls], [4])  # the four test pages that had no score
        self.assertEqual(results, self.evaluate(Recording(self.backend), out=self.root / "fresh"))
        again = Recording(self.backend)
        self.evaluate(again)
        self.assertEqual(again.calls, [])
        identity = evaluation.identity(self.recipe, self.manifest, None)
        self.assertTrue(evaluation.finished(self.out, identity))

    def test_score_rows_do_not_depend_on_the_labels(self):
        flipped = self.root / "flipped"
        flipped.mkdir()
        manifest = json.loads(json.dumps(self.manifest))
        import gzip
        import hashlib

        for name in ("train", "dev", "threshold", "test"):
            lines = []
            for line in gzip.decompress((self.records / f"{name}.jsonl.gz").read_bytes()).decode().splitlines():
                entry = json.loads(line)
                entry["label"] = PHISH if entry["label"] == BENIGN else BENIGN
                lines.append(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
            (flipped / f"{name}.jsonl.gz").write_bytes(gzip.compress("".join(lines).encode()))
            manifest["files"][f"{name}.jsonl.gz"]["sha256"] = hashlib.sha256("".join(lines).encode()).hexdigest()
        (flipped / "manifest.json").write_text(json.dumps(manifest))
        self.evaluate()
        evaluation.evaluate(self.recipe, self.backend, flipped, self.root / "other", checkpoint=None)
        for name in ("threshold-scores.jsonl", "test-scores.jsonl"):
            self.assertEqual(
                evaluation.read_scores(self.out / name), evaluation.read_scores(self.root / "other" / name), name
            )

    def test_thresholds_are_never_refitted(self):
        self.evaluate()
        path = self.out / "thresholds.json"
        thresholds = json.loads(path.read_text())
        thresholds["targets"]["0.01"]["threshold"] += 1.0
        path.write_text(json.dumps(thresholds))
        (self.out / "results.json").unlink()
        with self.assertRaisesRegex(RuntimeError, "not refitted"):
            self.evaluate()

    def test_a_directory_holds_one_evaluation(self):
        self.evaluate()
        with self.assertRaisesRegex(RuntimeError, "different checkpoint"):
            evaluation.evaluate(self.recipe, self.backend, self.records, self.out, checkpoint="river://other")

    def test_a_record_over_the_limit_stops_the_evaluation_and_is_not_cut(self):
        import dataclasses

        short = dataclasses.replace(self.recipe, training=dataclasses.replace(self.recipe.training, max_tokens=10))
        with self.assertRaisesRegex(RuntimeError, "longer than training.max_tokens"):
            evaluation.evaluate(short, self.backend, self.records, self.out, checkpoint=None)

    def test_two_evaluations_of_the_same_pages_are_compared_page_by_page(self):
        self.evaluate()
        trained = LocalToyBackend(toy_recipe())
        for parameter in trained.model.parameters():  # a different model: the same pages get other scores
            if parameter.requires_grad:
                parameter.data.add_(0.05)
        evaluation.evaluate(self.recipe, trained, self.records, self.root / "second", checkpoint="river://trained")
        same = evaluation.compare(self.records, self.out, self.out)
        self.assertEqual(set(same), {"as_drawn", "without_repeats"})
        self.assertTrue(all(entry["value"] == 0.0 for reading in same.values() for entry in reading.values()))
        change = evaluation.compare(self.records, self.out, self.root / "second")
        first = json.loads((self.out / "results.json").read_text())
        second = json.loads((self.root / "second" / "results.json").read_text())
        self.assertAlmostEqual(change["as_drawn"]["auc"]["value"], second["auc"]["value"] - first["auc"]["value"])
        self.assertAlmostEqual(
            change["without_repeats"]["auc"]["value"],
            second["without_repeats"]["auc"]["value"] - first["without_repeats"]["auc"]["value"],
        )
        self.assertIn("caught@0.01", change["as_drawn"])
        lines = evaluation.describe(second, change)
        self.assertTrue(any("false alarms realised" in line for line in lines))
        self.assertTrue(any("by base rate" in line for line in lines))


if __name__ == "__main__":
    unittest.main()
