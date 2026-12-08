"""The allowlist, the adapters and the mix builder, on small rows written for these tests in each source's format."""

import csv
import dataclasses
import hashlib
import io
import json
import re
import tarfile
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

from decision_model_recipe import mix as mix_module
from decision_model_recipe.data_setup import PinMismatch, setup_data, verify
from decision_model_recipe.fixtures import fixture_records
from decision_model_recipe.mix import HELD_OUT_LANGUAGES, build_fixture_mix, build_mix, load_mix, own_records, split
from decision_model_recipe.notices import notice_text, render
from decision_model_recipe.prompt import option_codes, render_question
from decision_model_recipe.schema import Record, choice
from decision_model_recipe.sources import (
    MASSIVE_LOCALES,
    Gsm8kChoice,
    PinnedFile,
    final_answer,
    load_lock,
    registry,
)
from decision_model_recipe.toy import ToyTokenizer

ANIMALS = ("otter", "heron", "lynx", "newt", "wren", "pike", "mole", "ibis", "crab", "moth", "seal", "toad")


def write_raw(root: Path) -> None:
    """Invented rows in the native layout of every file-based source."""

    def directory(name: str) -> Path:
        path = root / "raw" / name
        path.mkdir(parents=True)
        return path

    with (directory("banking77") / "train.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "category"])
        for index in range(40):
            writer.writerow(
                [
                    f"My {ANIMALS[index % 12]} card number {index} is stuck, what now?",
                    ("card_stuck", "card_lost", "fee_query")[index % 3],
                ]
            )
    clinc = {
        "train": [
            [f"book a table for {index} {ANIMALS[index % 12]}s", ("booking", "weather")[index % 2]]
            for index in range(40)
        ],
        "oos_train": [[f"sing about {index} moons", "oos"] for index in range(10)],
        "test": [["never read", "booking"]],
    }
    (directory("clinc150") / "data_full.json").write_text(json.dumps(clinc))
    with (directory("gsm8k") / "train.jsonl").open("w") as handle:
        for index in range(40):
            handle.write(
                json.dumps(
                    {
                        "question": f"A {ANIMALS[index % 12]} has {index} shells and finds 3 more. How many now?",
                        "answer": f"{index} + 3 = {index + 3}\n#### {index + 3:,}",
                    }
                )
                + "\n"
            )
    with (directory("hans") / "heuristics_train_set.txt").open("w") as handle:
        handle.write("gold_label\tsentence1\tsentence2\tpairID\theuristic\n")
        for index in range(40):
            handle.write(
                f"{('entailment', 'non-entailment')[index % 2]}\tThe {ANIMALS[index % 12]} saw {index} boats .\tThe boats saw the {ANIMALS[index % 12]} {index} .\tex{index}\tlexical_overlap\n"
            )
    with tarfile.open(directory("massive") / "amazon-massive-dataset-1.1.tar.gz", "w:gz") as archive:
        for locale in (*MASSIVE_LOCALES, "sv-SE", "tr-TR"):  # two locales the mix does not train on
            rows = [
                {
                    "id": str(index),
                    "locale": locale,
                    "partition": ("train", "train", "train", "test")[index % 4],
                    "intent": ("alarm_set", "play_music", "weather_query")[index % 3],
                    "utt": f"{locale} request {index} about the {ANIMALS[index % 12]}",
                }
                for index in range(12 if locale in MASSIVE_LOCALES else 40)
            ]
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
            member = tarfile.TarInfo(f"1.1/data/{locale}.jsonl")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))


def pinned(root: Path, sources):
    """The given sources with their pins replaced by the pins of the test files, and small caps."""
    repinned = []
    for source in sources:
        files = tuple(
            PinnedFile(
                path=pin.path,
                url=pin.url,
                sha256=hashlib.sha256((root / "raw" / source.name / pin.path).read_bytes()).hexdigest(),
                bytes=(root / "raw" / source.name / pin.path).stat().st_size,
            )
            for pin in source.files
        )
        repinned.append(dataclasses.replace(source, files=files, cap=20))
    return repinned


FILE_SOURCES = ("banking77", "clinc150", "gsm8k", "massive", "hans")


class LockTest(unittest.TestCase):
    def test_every_entry_is_pinned_and_carries_licence_evidence(self):
        lock = load_lock()
        self.assertGreaterEqual(len(lock["sources"]), 5)
        for entry in lock["sources"]:
            with self.subTest(source=entry["name"]):
                for key in ("license", "license_url", "homepage", "publisher", "split", "upstream", "attribution"):
                    self.assertTrue(entry[key].strip(), key)
                self.assertTrue(entry["files"] and entry["license_evidence"])
                for file in entry["files"]:
                    self.assertEqual(urlsplit(file["url"]).scheme, "https")
                    self.assertRegex(file["sha256"], r"^[0-9a-f]{64}$")
                    self.assertGreater(file["bytes"], 0)
                for evidence in entry["license_evidence"]:
                    self.assertRegex(evidence["sha256"], r"^[0-9a-f]{64}$")
                    self.assertTrue(evidence["states"].strip())

    def test_urls_that_can_be_pinned_to_a_commit_are(self):
        for entry in load_lock()["sources"]:
            for file in entry["files"]:
                host = urlsplit(file["url"]).hostname or ""
                if host == "huggingface.co" or host.endswith(".githubusercontent.com"):
                    self.assertRegex(file["url"], r"/[0-9a-f]{40}/", file["url"])

    def test_every_source_is_under_an_attribution_only_licence(self):
        licences = {source.name: source.license for source in registry()}
        self.assertEqual(set(licences.values()), {"CC-BY-4.0", "CC-BY-3.0", "MIT"})
        self.assertFalse([name for name, licence in licences.items() if re.search(r"SA|NC|ND", licence)])

    def test_notices_carry_every_attribution_and_the_full_mit_texts(self):
        lock = load_lock()
        notices = render()
        for entry in lock["sources"]:
            for text in (entry["attribution"], entry["homepage"], entry["license_url"]):
                self.assertIn(text, notices, entry["name"])
            if entry["license"] == "MIT":
                text = notice_text(entry["notice_file"])
                self.assertIn("Permission is hereby granted", text)
                self.assertIn(text, notices)
                # The bundled notice is the publisher's licence file at the pinned commit, byte for byte.
                bundled = (Path(mix_module.__file__).parent / "notices" / entry["notice_file"]).read_bytes()
                self.assertEqual(hashlib.sha256(bundled).hexdigest(), entry["license_evidence"][0]["sha256"])
            else:
                self.assertIsNone(entry["notice_file"])
        self.assertNotIn("hans", render(["gsm8k"]).lower())
        self.assertIn(notices.strip(), (Path(__file__).resolve().parents[1] / "NOTICE.md").read_text())

    def test_a_source_needs_both_a_lock_entry_and_an_adapter(self):
        lock = load_lock()
        lock["sources"].append({**lock["sources"][0], "name": "unreviewed"})
        with mock.patch("decision_model_recipe.sources.load_lock", return_value=lock), self.assertRaises(RuntimeError):
            registry()


class MixTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        write_raw(self.root)
        sources = pinned(self.root, [source for source in registry() if source.name in FILE_SOURCES])
        patcher = mock.patch.object(mix_module, "registry", return_value=sources)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.sources = sources

    def build(self, out: str, **kwargs):
        return build_mix(self.root, self.root / out, log=lambda _line: None, **kwargs)

    def test_build_recasts_only_training_rows_and_records_provenance(self):
        manifest = self.build("mix")
        train, dev, loaded = load_mix(self.root / "mix")
        self.assertEqual(loaded, manifest)
        self.assertFalse(manifest["fixture"])
        self.assertEqual({record.source for record in train + dev}, set(FILE_SOURCES))
        self.assertEqual(manifest["sources"]["clinc150"]["rows"], 50)  # train and oos_train, never the test key
        self.assertEqual(manifest["sources"]["massive"]["rows"], 12 * 9)  # nine train rows per locale
        for name, entry in manifest["sources"].items():
            self.assertLessEqual(entry["train"], 20, name)  # the cap
            unique = entry["rows"] - entry["rejected"] - entry["duplicates"]
            self.assertEqual(entry["train"] + entry["dev"] + sum(entry["dropped"].values()), unique, name)
            self.assertEqual(
                entry["inputs"][0]["sha256"], next(s for s in self.sources if s.name == name).files[0].sha256
            )
            self.assertTrue(entry["license"] and entry["attribution"])
        self.assertFalse(any("never read" in json.dumps(record.to_json()) for record in train + dev))
        notices = (self.root / "mix" / "NOTICES.md").read_text()
        for source in self.sources:
            self.assertIn(source.attribution, notices)

    def test_records_have_the_expected_shapes(self):
        self.build("mix")
        train, dev, _ = load_mix(self.root / "mix")
        by_source = {record.source: record for record in train + dev}
        banking = by_source["banking77"]
        question = banking.questions["q"]
        self.assertEqual(
            (question.kind, sorted(question.criteria)), ("choice", ["card_lost", "card_stuck", "fee_query"])
        )
        self.assertEqual(question.instructions, "Which banking intent does this customer request express?")
        self.assertTrue(banking.state.startswith("My "))  # the utterance is the state, as for every intent source
        self.assertIn("oos", by_source["clinc150"].questions["q"].criteria)
        self.assertTrue(by_source["clinc150"].state and by_source["massive"].state)
        self.assertIn(by_source["massive"].meta["locale"], MASSIVE_LOCALES)
        hans = by_source["hans"]
        self.assertEqual(hans.questions["q"].kind, "noul")
        self.assertTrue(hans.state.startswith("Premise: The ") and isinstance(hans.expected["q"], bool))

    def test_multiple_choice_options_are_shown_as_their_text_alone(self):
        self.build("mix")
        train, dev, _ = load_mix(self.root / "mix")
        codes, _ = option_codes(ToyTokenizer())
        record = next(record for record in train + dev if record.source == "gsm8k")
        rendered = render_question(record, "q", record.questions["q"], codes, seed=0)
        options = rendered.prompt_text.split("Options:\n")[1].split("\n\n")[0].splitlines()
        self.assertEqual(len(options), 5)
        for line in options:
            self.assertRegex(line, r"^[A-E]: -?[0-9.]+$")
        self.assertEqual(options[rendered.gold_index].split(": ")[1], record.expected["q"])

    def test_gsm8k_options_are_the_gold_answer_and_four_other_problems_answers(self):
        self.build("mix")
        train, dev, _ = load_mix(self.root / "mix")
        gsm = [record for record in train + dev if record.source == "gsm8k"]
        for record in gsm:
            question = record.questions["q"]
            self.assertEqual(len(question.criteria), 5)
            shells = int(re.search(r"has (\d+) shells", record.state).group(1))
            self.assertEqual(record.expected["q"], str(shells + 3))
            self.assertIn(record.expected["q"], question.criteria)
        self.assertGreater(len({record.expected["q"] for record in gsm}), 2)

    def test_gsm8k_distractors_follow_the_answer_frequencies(self):
        # Nine problems in ten answer 4; one in ten answers a large number. Sampling distinct answers would offer the
        # large numbers as often as 4, and the smallest option would almost always be the gold one.
        adapter = Gsm8kChoice()
        rows = [{"question": f"q{i}", "answer": f"#### {4 if i % 10 else 1000 + i}"} for i in range(2000)]
        adapter.prime(rows)
        offered = Counter()
        for index, row in enumerate(rows):
            record = adapter(row, index)
            offered.update(option for option in record.questions["q"].criteria if option != record.expected["q"])
        self.assertGreater(offered["4"], 150)  # the 200 problems that do not answer 4 nearly all offer it
        self.assertEqual(final_answer("... #### 1,000.50"), "1000.5")
        self.assertEqual(final_answer("... #### 18"), final_answer("... #### 18.0"))
        self.assertEqual([final_answer(f"#### {zero}") for zero in ("0", "-0", "0.00")], ["0", "0", "0"])
        self.assertIsNone(final_answer("no marker"))

    def test_no_train_record_shares_a_group_with_a_dev_record(self):
        # The test archive holds each utterance id in all twelve locales, as MASSIVE does.
        manifest = self.build("mix")
        train, dev, _ = load_mix(self.root / "mix")
        held = {record.meta["group"] for record in dev if record.source == "massive"}
        self.assertTrue(held)
        self.assertFalse([record.id for record in train if record.meta.get("group") in held])
        self.assertEqual(len(held), sum(record.source == "massive" for record in dev))  # one record per utterance
        self.assertGreater(manifest["sources"]["massive"]["dropped"]["shares_a_group_with_dev"], 0)

    def test_records_with_the_same_state_never_straddle_train_and_dev(self):
        # A source may ask one question twice with different options; without a declared group, the state is the group.
        repeated = [
            Record(id=f"s:{i}", source="s", area="other", state=f"question {i % 30}", questions={"q": choice({f"a{i}": None, "b": None}, "Which?")}, expected={"q": "b"})
            for i in range(120)
        ]  # fmt: skip
        train, dev, drops = split({"s": repeated}, caps={"s": 100}, seed=3, dev_per_source=10)
        self.assertEqual(len({record.state for record in dev}), len(dev))
        self.assertFalse({record.state for record in dev} & {record.state for record in train})
        self.assertEqual(len(dev), 10)
        self.assertEqual(drops["s"]["shares_a_group_with_dev"], 30)  # the other three askings of each dev question
        self.assertEqual(len(train), 80)
        capped, _, drops = split({"s": repeated}, caps={"s": 50}, seed=3, dev_per_source=10)
        self.assertEqual((len(capped), drops["s"]["beyond_the_cap"]), (50, 30))

    def test_the_held_out_languages_file_shares_no_language_and_no_utterance_with_the_mix(self):
        manifest = self.build("mix")
        train, dev, _ = load_mix(self.root / "mix")
        path = self.root / "mix" / HELD_OUT_LANGUAGES
        name, held_out = own_records(path)  # it is a file evaluate --records reads
        self.assertEqual(name, "massive-held-out-languages")
        mixed = [record for record in train + dev if record.source == "massive"]
        self.assertFalse({record.meta["locale"] for record in held_out} & {record.meta["locale"] for record in mixed})
        self.assertEqual({record.meta["locale"] for record in held_out}, {"sv-SE", "tr-TR"})
        utterances = {record.id.rsplit("-", 1)[1] for record in held_out}
        self.assertFalse(utterances & {record.id.rsplit("-", 1)[1] for record in mixed})
        self.assertEqual(len(utterances), len(held_out))  # every utterance in one language only
        # The same intents are offered as in the mix, so the two read the same task.
        self.assertEqual(held_out[0].questions["q"].option_keys(), mixed[0].questions["q"].option_keys())
        entry = manifest["held_out_languages"]
        self.assertEqual((entry["records"], entry["languages"]), (len(held_out), 2))
        self.assertEqual(entry["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        # It is not part of the mix: a run's identity and the mix's digests do not move with it.
        without = self.build("without", held_out=0)
        self.assertEqual(without["files"], manifest["files"])
        self.assertFalse((self.root / "without" / HELD_OUT_LANGUAGES).exists())
        # A rebuild without it removes the file an earlier build left; asking for more than there are says so.
        self.build("mix", held_out=0)
        self.assertFalse(path.exists())
        logged = []
        many = build_mix(self.root, self.root / "many", held_out=1000, log=logged.append)
        self.assertLess(many["held_out_languages"]["records"], 1000)
        self.assertIn("of the 1000 asked for", logged[-1])
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            self.build("negative", held_out=-1)
        self.build("mix")
        self.build("mix2")
        self.assertEqual((self.root / "mix2" / HELD_OUT_LANGUAGES).read_bytes(), path.read_bytes())

    def test_your_records_join_the_public_sources_as_a_source_of_their_own(self):
        own = self.root / "tickets.jsonl"
        own.write_text("".join(json.dumps(line) + "\n" for line in own_lines()), encoding="utf-8")
        manifest = self.build("with-own", records=(own,))
        self.assertEqual(set(manifest["sources"]), {*FILE_SOURCES, "tickets"})
        self.assertEqual(manifest["sources"]["tickets"]["train"], 36)  # never capped; a tenth held out
        self.assertTrue((self.root / "with-own" / "NOTICES.md").is_file())
        self.assertNotIn("tickets", (self.root / "with-own" / "NOTICES.md").read_text())
        clash = self.root / "gsm8k.jsonl"
        clash.write_text(own.read_text(), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already in the mix"):
            self.build("clash", records=(clash,))

    def test_the_same_inputs_build_the_same_mix_and_another_seed_does_not(self):
        first, again, other = self.build("a"), self.build("b"), self.build("c", seed=7)
        self.assertEqual(first["files"], again["files"])
        self.assertNotEqual(first["files"], other["files"])

    def test_a_changed_input_file_is_refused(self):
        with (self.root / "raw" / "gsm8k" / "train.jsonl").open("a") as handle:
            handle.write("\n")
        with self.assertRaises(PinMismatch):
            self.build("mix")

    def test_a_tampered_mix_is_refused(self):
        self.build("mix")
        manifest = json.loads((self.root / "mix" / "manifest.json").read_text())
        manifest["files"]["train.jsonl.gz"]["sha256"] = "0" * 64
        (self.root / "mix" / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaises(RuntimeError):
            load_mix(self.root / "mix")


def own_lines(count: int = 40) -> list[dict]:
    """Records as a reader would write them: one of each question kind in turn."""
    lines = []
    for index in range(count):
        state = f"Order {index}: {index % 7} parcels, {index % 4} days late."
        if index % 3 == 0:
            question = {"kind": "choice", "instructions": "Who handles it?", "criteria": {"depot": None, "courier": "the carrier", "support": None}}  # fmt: skip
            gold = ("depot", "courier")[index % 2]
        elif index % 3 == 1:
            question = {"kind": "noul", "instructions": "Is the order late?"}
            gold = index % 4 > 0
        else:
            question = {"kind": "score", "instructions": "How late is it?", "criteria": ["on time", "a day or two", "longer"]}  # fmt: skip
            gold = min(index % 4, 2)
        lines.append({"state": state, "questions": {"q": question}, "expected": {"q": gold}})
    return lines


class OwnRecordsTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)

    def write(self, lines, name="tickets.jsonl") -> Path:
        path = self.root / name
        path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
        return path

    def test_a_mix_is_built_from_your_own_records_alone_without_any_download(self):
        path = self.write(own_lines())
        manifest = build_mix(self.root / "none", self.root / "mix", records=(path,), public=False, log=lambda _: None)
        train, dev, loaded = load_mix(self.root / "mix")
        self.assertEqual((len(train), len(dev)), (36, 4))  # a tenth is held out when there are few records
        self.assertEqual({record.source for record in train + dev}, {"tickets"})
        self.assertEqual((set(loaded["kinds"]), sum(loaded["kinds"].values())), ({"choice", "noul", "score"}, 36))
        entry = manifest["sources"]["tickets"]
        self.assertIn("your own records", entry["license"])
        self.assertEqual(entry["inputs"][0]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertFalse(manifest["fixture"])
        self.assertFalse((self.root / "mix" / "NOTICES.md").exists())  # no third-party data, no attributions
        self.assertFalse({record.id for record in train} & {record.id for record in dev})

    def test_every_question_of_such_a_mix_can_be_trained(self):
        build_mix(self.root / "none", self.root / "mix", records=(self.write(own_lines()),), public=False, log=lambda _: None)  # fmt: skip
        train, dev, _ = load_mix(self.root / "mix")
        codes, _ = option_codes(ToyTokenizer())
        for record in train + dev:
            for key, question in record.questions.items():
                self.assertIsNotNone(render_question(record, key, question, codes, seed=0).gold_index, record.id)

    def test_a_line_that_could_not_be_trained_is_refused_with_its_place(self):
        good = own_lines(3)
        for change, message in (
            ({"expected": {"q": "warehouse"}}, "no gold answer among its options"),
            ({"expected": {}}, "no gold answer among its options"),
            ({"questions": {"q": {"kind": "ranking", "instructions": "x"}}}, "unknown kind 'ranking'"),
            ({"questions": {"q": {"kind": "choice", "instructions": "x", "criteria": {"only": None}}}}, "needs 2 to"),
            ({"questions": {}}, "at least one question"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "line 2: .*" + message):
                own_records(self.write([good[0], {**good[0], **change}, good[2]]))
        noul = {"kind": "noul", "instructions": "x"}
        for change, message in (
            ({"state": None}, "needs a state"),
            ({"questions": {"q": {"kind": "choice", "instructions": "x", "criteria": ["cat", "dog"]}}}, "criteria of a choice"),
            ({"questions": {"q": {"kind": "score", "instructions": "x", "criteria": {"0": "low", "1": "high"}}}}, "criteria of a score"),
            ({"questions": {"q": {"kind": "score", "instructions": "x", "criteria": "low, high"}}}, "criteria of a score"),
            ({"questions": {"q": {**noul, "criteria": ["reject", "approve"]}}}, "criteria of a noul"),
            ({"questions": {"q": {"kind": "noul", "instructions": None}}}, "needs instructions"),
            ({"questions": {"q": {"kind": "noul", "instructions": "  "}}}, "needs instructions"),
            ({"questions": {"q": {"kind": "ranking", "instructions": "x", "criteria": ["a", "b"]}}}, "unknown kind 'ranking'"),
            ({"questions": {"q": {"instructions": "x", "criteria": ["a", "b"]}}}, "unknown kind None"),
            ({"state": "   "}, "needs a state"),
            ({"meta": []}, "meta must be an object"),
            ({"meta": {"group": 0}}, "meta.group a string"),
            ({"meta": {"group": False}}, "meta.group a string"),
            ({"meta": {"group": []}}, "meta.group a string"),
            ({"meta": 0}, "meta must be an object"),
            ({"id": ""}, "id must be a string"),
            ({"id": [1, 2]}, "id must be a string"),
            ({"id": True}, "id must be a string"),
            ({"questions": {"q": {**noul, "weight": 2}}}, "unexpected keyword"),
            ({"expected": [True]}, "expected must be an object"),
            ({"meta": {"group": ["a"]}}, "meta.group a string"),
            ({"meta": "x"}, "meta must be an object"),
            ({"area": ["ops"]}, "area must be a string"),
        ):  # fmt: skip
            line = {"state": "s", "questions": {"q": noul}, "expected": {"q": True}, **change}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "line 1: .*" + message):
                own_records(self.write([line]))
        with self.assertRaisesRegex(ValueError, "line 1: a line must be a JSON object"):
            own_records(self.write([["not", "an", "object"]]))
        with self.assertRaisesRegex(ValueError, "needs a name before its first dot"):
            own_records(self.write(good, ".hidden.jsonl"))
        # What may be left out, or null, takes its default.
        optional = {"id": None, "meta": None, "area": None}
        _, (plain,) = own_records(self.write([{"state": "s", "questions": {"q": noul}, "expected": {"q": "yes"}, **optional}]))  # fmt: skip
        self.assertEqual((plain.id, plain.meta, plain.area, plain.source), ("tickets:1", {}, "other", "tickets"))
        described = {**noul, "criteria": {"false": None, "true": "it is late"}}
        _, (kept,) = own_records(self.write([{"state": "s", "questions": {"q": described}, "expected": {"q": True}, "id": 7, "area": "  ", "meta": {"group": None, "note": None}}]))  # fmt: skip
        self.assertEqual(
            (kept.id, kept.area, kept.meta), ("7", "other", {"note": None})
        )  # only a null group is dropped
        self.assertEqual(kept.questions["q"].descriptions(), ["No / false", "it is late"])
        with self.assertRaisesRegex(ValueError, "needs a name before its first dot"):
            own_records(self.write(good, "   .jsonl"))
        with self.assertRaisesRegex(ValueError, "holds no records"):
            own_records(self.write([]))

    def test_the_records_the_readme_and_the_guide_show_are_ones_this_package_accepts(self):
        root = Path(__file__).resolve().parents[1]
        shown = {}
        for name in ("README.md", "GUIDE.md"):
            text = (root / name).read_text(encoding="utf-8")
            examples = [
                block for block in re.findall(r"```json\n(.*?)\n```", text, re.DOTALL) if '"questions"' in block
            ]
            self.assertEqual(len(examples), 1, name)
            _, records = own_records(self.write([json.loads(examples[0])]))
            shown[name] = {question.kind for question in records[0].questions.values()}
        self.assertEqual(shown, {"README.md": {"noul"}, "GUIDE.md": {"choice", "noul", "score"}})

    def test_a_mix_needs_some_source(self):
        with self.assertRaisesRegex(ValueError, "needs the public sources"):
            build_mix(self.root / "none", self.root / "mix", public=False, log=lambda _: None)
        # Without the public sources, a file may carry the name of one of them.
        named = build_mix(self.root / "none", self.root / "named", records=(self.write(own_lines(), "gsm8k.jsonl"),), public=False, log=lambda _: None)  # fmt: skip
        self.assertEqual(list(named["sources"]), ["gsm8k"])


class SetupDataTest(unittest.TestCase):
    def test_copies_verified_files_resumes_and_discards_a_mismatch(self):
        with tempfile.TemporaryDirectory() as scratch:
            origin, target = Path(scratch) / "origin", Path(scratch) / "target"
            write_raw(origin)
            sources = pinned(origin, [source for source in registry() if source.name in FILE_SOURCES])
            with mock.patch("decision_model_recipe.data_setup.registry", return_value=sources):
                lines: list[str] = []
                self.assertEqual(len(setup_data(target, source_dir=origin, log=lines.append)), 5)
                self.assertEqual(setup_data(target, source_dir=origin, log=lines.append), [])
                for source in sources:
                    verify(target, source)
                (origin / "raw" / "hans" / "heuristics_train_set.txt").write_text("changed upstream")
                (target / "raw" / "hans" / "heuristics_train_set.txt").unlink()
                with self.assertRaises(PinMismatch):
                    setup_data(target, source_dir=origin, log=lines.append)
                self.assertEqual(list((target / "raw" / "hans").iterdir()), [])


class FixtureTest(unittest.TestCase):
    def test_fixtures_are_flagged_generated_and_cover_every_kind(self):
        records = fixture_records(40, seed=1)
        self.assertEqual(records, fixture_records(40, seed=1))
        self.assertTrue(all(record.fixture and record.source == "smoke-fixture" for record in records))
        self.assertEqual(
            {question.kind for record in records for question in record.questions.values()}, {"choice", "noul", "score"}
        )
        self.assertEqual({len(record.questions["q"].option_keys()) for record in records}, {2, 4, 12})

    def test_fixture_mix_is_flagged_in_its_manifest(self):
        with tempfile.TemporaryDirectory() as scratch:
            build_fixture_mix(Path(scratch))
            train, dev, manifest = load_mix(Path(scratch))
            self.assertTrue(manifest["fixture"])
            self.assertTrue(all(record.fixture for record in train + dev))


if __name__ == "__main__":
    unittest.main()
