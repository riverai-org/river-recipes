"""The pictures README.md shows, the lines beside them, and the documents written from the results files.

All of them are written by program. The checks here are of two kinds: that a picture says what its numbers say,
on results made up for the test, and that the files committed beside the recipe are the ones the code writes from
the committed results files and the shipped presets.
"""

import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from decision_model_recipe import config, figures, published, report
from decision_model_recipe.__main__ import PUBLISHED_CHART, README_CHART, main
from decision_model_recipe.loss import METRICS
from decision_model_recipe.report import DEV, HELD_OUT
from decision_model_recipe.sources import registry

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRESETS = ("qwen3.6-35b-a3b", "qwen3.8-27b")
SVG = "{http://www.w3.org/2000/svg}"


def entry(before: float, after: float) -> dict:
    return {"before": before, "after": after, "change": after - before, "interval_95": [after - before - 0.01, after - before + 0.02]}  # fmt: skip


def made_up_document(preset: str, shift: float) -> dict:
    """A document with the shape ``report.collect`` writes, holding numbers that are easy to tell apart."""

    def reading(n: int, before: float, after: float) -> dict:
        row = {"n": n, **{metric: entry(before, after) for metric in report.METRIC_NAMES}}
        return {"evaluated": {}, "overall": row, "by_source": {"one": copy.deepcopy(row), "two": copy.deepcopy(row)}}

    return {
        "schema": report.RESULTS_SCHEMA,
        "preset": preset,
        "model": "made-up/model",
        "compared": ["base model", "adapter"],
        "readings": {
            DEV: reading(2000, 0.60 + shift, 0.80 + shift),
            HELD_OUT: reading(800, 0.50 + shift, 0.75 + shift),
        },
        "run": {"optimizer_steps": 230, "questions": 22080, "step_tokens": 1000, "step_seconds": 7200.0,
                "median_step_seconds": 20.4, "command_hours": 2.26, "objective": "vocabulary"},
    }  # fmt: skip


def texts(svg: str) -> list[str]:
    return [node.text for node in ElementTree.fromstring(svg).iter(f"{SVG}text")]


def flat(text: str) -> str:
    return " ".join(text.split())


class ResultsChartTest(unittest.TestCase):
    def setUp(self):
        self.documents = [made_up_document("preset-a", 0.0), made_up_document("preset-b", 0.1)]
        self.svg = figures.results_chart(self.documents)

    def bars(self, svg: str) -> list[ElementTree.Element]:
        root = ElementTree.fromstring(svg)
        return [rect for rect in root.iter(f"{SVG}rect") if rect.get("class") in ("before", "after") and float(rect.get("width")) > 20]  # fmt: skip

    def test_every_bar_is_as_tall_as_its_accuracy_and_drawn_for_the_right_thing(self):
        drawn = self.bars(self.svg)
        expected = [
            (key, e[key]) for group in report.series(self.documents) for e in group["presets"] for key in ("before", "after")
        ]  # fmt: skip
        self.assertEqual(len(drawn), 8)
        full = figures.CHART_BOTTOM - figures.CHART_TOP
        for rect, (key, value) in zip(drawn, expected, strict=True):
            self.assertEqual(rect.get("class"), key)
            self.assertAlmostEqual(float(rect.get("height")), full * value, delta=0.06)
            self.assertAlmostEqual(float(rect.get("y")) + float(rect.get("height")), figures.CHART_BOTTOM, delta=0.11)
        lefts = [float(rect.get("x")) for rect in drawn]
        self.assertEqual(lefts, sorted(lefts))  # readings left to right, a preset's two bars together

    def test_the_change_and_its_interval_stand_under_every_pair(self):
        shown = texts(self.svg)
        for group in report.series(self.documents):
            self.assertIn(f"{group['name']}, {group['n']:,}", shown)
            for e in group["presets"]:
                for said in (e["preset"], f"{e['before']:.3f}", f"{e['after']:.3f}", f"{e['change']:+.3f}",
                             f"({e['interval_95'][0]:+.3f} to {e['interval_95'][1]:+.3f})"):  # fmt: skip
                    self.assertIn(said, shown)

    def test_the_chart_follows_the_numbers_and_is_the_same_for_the_same_numbers(self):
        changed = copy.deepcopy(self.documents)
        changed[0]["readings"][DEV]["overall"]["accuracy"]["before"] = 0.5
        self.assertEqual(float(self.bars(figures.results_chart(changed))[0].get("height")), (figures.CHART_BOTTOM - figures.CHART_TOP) / 2)  # fmt: skip
        self.assertEqual(figures.results_chart(copy.deepcopy(self.documents)), self.svg)

    def test_the_lines_for_the_readme_carry_the_numbers_in_words(self):
        written = report.readme_block(self.documents, "chart.svg")
        self.assertLessEqual(max(map(len, written.splitlines())), 114)
        block = flat(written)
        self.assertRegex(block, r"^!\[[^\]]+\]\(chart\.svg\) On the mix's 2,000 dev records")
        self.assertIn("from 0.600 to **0.800** on `preset-a` (+0.200, +0.190 to +0.220)", block)
        self.assertIn("from 0.700 to **0.900** on `preset-b`", block)
        self.assertIn("On 800 requests in languages the mix does not train on, it rose from 0.500 to 0.750", block)
        self.assertIn("preset-b 0.600 to 0.850", block.split("](")[0])  # the alt text gives the same numbers

    def test_the_tables_hold_every_reading_source_and_metric(self):
        written = report.tables(self.documents)
        for title in report.METRIC_NAMES.values():
            self.assertIn(f"### {title}", written)
        self.assertIn("| Dev records, 2,000 | 0.600 to 0.800 (+0.200, +0.190 to +0.220) | 0.700 to 0.900 (", written)
        self.assertIn("| Held-out languages: two | 0.500 to 0.750", written)
        self.assertIn("| Hours from the command's start to its exit | 2.26 | 2.26 |", written)
        self.assertIn("about 2.3 hours on `preset-a` (a median step of 20 seconds)", report.timing_line(self.documents))


class PublishedChartTest(unittest.TestCase):
    def setUp(self):
        self.results = published.load(RESULTS / "river-decider-v0.json")
        self.svg = figures.published_chart(self.results)

    def dots(self, svg: str) -> list[ElementTree.Element]:
        root = ElementTree.fromstring(svg)
        return [c for c in root.iter(f"{SVG}circle") if float(c.get("cx")) >= figures.SCALE_LEFT - 0.1]

    def test_every_measure_has_both_dots_where_its_scores_are_and_says_who_leads(self):
        rows, drawn = published.series(self.results), self.dots(self.svg)
        self.assertEqual((len(rows), len(drawn)), (9, 18))
        span = figures.SCALE_RIGHT - figures.SCALE_LEFT
        for index, row in enumerate(rows):
            base, model = drawn[2 * index], drawn[2 * index + 1]
            self.assertEqual((base.get("class"), model.get("class")), ("base", published.outcome(row["difference"])))
            self.assertAlmostEqual(float(base.get("cx")), figures.SCALE_LEFT + span * row["base"]["value"], delta=0.06)
            self.assertAlmostEqual(
                float(model.get("cx")), figures.SCALE_LEFT + span * row["model"]["value"], delta=0.06
            )
            self.assertEqual(base.get("cy"), model.get("cy"))
        shown = texts(self.svg)
        for row in rows:
            for said in (row["dataset"], row["short"], published.percent(row["model"]["value"]), published.points(row["difference"])):  # fmt: skip
                self.assertIn(said, shown)

    def test_a_loss_is_drawn_as_a_loss(self):
        self.assertEqual([published.outcome({"interval_95": pair}) for pair in ([0.01, 0.2], [-0.2, -0.01], [-0.1, 0.1])], ["ahead", "behind", "level"])  # fmt: skip
        outcomes = [published.outcome(row["difference"]) for row in published.series(self.results)]
        self.assertEqual(sorted(set(outcomes)), ["ahead", "behind", "level"])  # the committed results have all three
        flipped = copy.deepcopy(self.results)
        first = flipped["rows"][published.ROWS[0][0]]
        first["difference"] = {"value": -0.07, "interval_95": [-0.09, -0.05]}
        first["model"]["value"] = 0.25
        dots = self.dots(figures.published_chart(flipped))
        self.assertEqual(dots[1].get("class"), "behind")
        self.assertAlmostEqual(float(dots[1].get("cx")), figures.SCALE_LEFT + (figures.SCALE_RIGHT - figures.SCALE_LEFT) / 4, delta=0.06)  # fmt: skip
        self.assertIn("-7.0 (-9.0 to -5.0)", texts(figures.published_chart(flipped)))

    def test_the_lines_for_the_readme_count_gains_and_losses_alike(self):
        written = published.readme_block(self.results, "chart.svg")
        self.assertLessEqual(max(map(len, written.splitlines())), 114)
        block = flat(written)
        rows = published.series(self.results)
        count = {name: sum(published.outcome(row["difference"]) == name for row in rows) for name in ("ahead", "level", "behind")}  # fmt: skip
        self.assertIn(
            f"ahead on {published.WORDS[count['ahead']]} of the nine measures, level on {published.WORDS[count['level']]}, "
            f"where the interval includes zero, and behind on {published.WORDS[count['behind']]}:",
            block,
        )
        for row in rows:
            self.assertIn(f"{row['dataset']}, {row['short']}: {published.points(row['difference'])}", block)
            if published.outcome(row["difference"]) == "behind":
                self.assertIn(f"{row['phrase']} ({100 * row['difference']['value']:+.1f} points)", block)
        catch = self.results["coverage"]["catch"]
        self.assertIn(f"a fixed draw of {catch['hacks']:,} hacks and {catch['honest']:,} honest submissions", block)


class PicturesTest(unittest.TestCase):
    def setUp(self):
        self.recipe = config.load(PRESETS[0], [])
        self.pictures = {
            "results": figures.results_chart([made_up_document("preset-a", 0.0)]),
            "published": figures.published_chart(published.load(RESULTS / "river-decider-v0.json")),
            "mix": figures.data_mix(registry()),
            "diagram": figures.pipeline(self.recipe, registry()),
        }

    def test_each_picture_is_one_file_that_reads_without_anything_else(self):
        for name, svg in self.pictures.items():
            with self.subTest(picture=name):
                root = ElementTree.fromstring(svg)
                self.assertEqual(root.tag, f"{SVG}svg")
                self.assertTrue(root.find(f"{SVG}title").text and root.find(f"{SVG}desc").text)
                tags = {node.tag.removeprefix(SVG) for node in root.iter()}
                self.assertEqual(tags & {"script", "image", "use", "foreignObject", "a"}, set())
                self.assertEqual(re.findall(r"url\(([^)]*)\)", svg), ["#tip"] * svg.count("marker-end"))
                self.assertIn("prefers-color-scheme: dark", root.find(f"{SVG}style").text)
                drawn = [node for node in root if node.tag.removeprefix(SVG) not in ("title", "desc", "style")]
                self.assertEqual(drawn[0].get("class"), "card")  # a background of its own, drawn first
                self.assertEqual([node.get("fill") for node in root.iter() if node.get("fill")], [])  # colours by class

    def test_the_diagram_takes_its_numbers_from_the_recipe_and_the_sources(self):
        shown = texts(self.pictures["diagram"])
        sources, counts = registry(), figures.mix_defaults()
        train, dev = sum(source.cap for source in sources), counts["dev_per_source"] * len(sources)
        for said in (f"{train:,} train, {dev:,} dev records", f"{self.recipe.training.batch_size} records, one AdamW step",
                     f"rank-{self.recipe.lora.rank} LoRA, base frozen", f"{counts['held_out']:,} requests in languages",
                     "over the whole vocabulary"):  # fmt: skip
            self.assertIn(said, shown)
        other = config.load(PRESETS[0], ["training.batch_size=8", "lora.rank=16", 'objective.normalise_over="options"'])
        changed = texts(figures.pipeline(other, sources))
        for said in ("8 records, one AdamW step", "rank-16 LoRA, base frozen", "over the question's options"):
            self.assertIn(said, changed)

    def test_no_line_of_a_box_is_longer_than_the_box(self):
        # The pictures are drawn without font metrics, so the room a line has is kept by its length in characters.
        for text in texts(self.pictures["diagram"]):
            self.assertLessEqual(len(text), 31, text)

    def test_the_mix_picture_has_a_bar_as_long_as_each_source_s_share(self):
        sources = registry()
        root = ElementTree.fromstring(self.pictures["mix"])
        bars = [rect for rect in root.iter(f"{SVG}rect") if rect.get("class") == "after"]
        self.assertEqual(len(bars), len(sources))
        largest = max(source.cap for source in sources)
        longest = max(float(bar.get("width")) for bar in bars)
        shown = texts(self.pictures["mix"])
        for bar, source in zip(bars, sources, strict=True):
            self.assertAlmostEqual(float(bar.get("width")), longest * source.cap / largest, delta=0.06)
            for said in (figures.short_title(source), f"{source.cap:,}", figures.ASKED[source.name]):
                self.assertIn(said, shown)
            self.assertIn(source.license, shown)
        self.assertIn(f"The public mix: {sum(source.cap for source in sources):,} train records from {len(sources)} datasets", shown)  # fmt: skip


class CommittedFilesTest(unittest.TestCase):
    """The pictures and the written lines beside the recipe are the ones the code writes."""

    def setUp(self):
        self.documents = [report.load(RESULTS / f"{preset}-seed42.json") for preset in PRESETS]
        self.objectives = report.load(RESULTS / "qwen3.8-27b-seed42-objectives.json")
        self.published = published.load(RESULTS / "river-decider-v0.json")
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.guide = (ROOT / "GUIDE.md").read_text(encoding="utf-8")

    def committed(self, name: str) -> str:
        return (ROOT / name).read_text(encoding="utf-8")

    def test_the_charts_are_drawn_from_the_results_files(self):
        self.assertEqual(self.committed(README_CHART), figures.results_chart(self.documents))
        self.assertEqual(self.committed(PUBLISHED_CHART), figures.published_chart(self.published))

    def test_the_diagram_and_the_mix_picture_are_drawn_from_the_shipped_presets_and_sources(self):
        sources = registry()
        drawn = {figures.pipeline(config.load(preset, []), sources) for preset in PRESETS}
        self.assertEqual(drawn, {self.committed("assets/how-it-works.svg")})  # the presets differ in the model only
        self.assertEqual(self.committed("assets/data-mix.svg"), figures.data_mix(sources))

    def test_the_readme_shows_the_lines_written_from_the_results_files(self):
        self.assertEqual([d["preset"] for d in self.documents], list(PRESETS))
        self.assertIn(report.readme_block(self.documents, README_CHART), self.readme)
        self.assertIn(published.readme_block(self.published, PUBLISHED_CHART), self.readme)
        self.assertIn(flat(report.timing_line(self.documents)), flat(self.readme))
        for name in ("assets/how-it-works.svg", "assets/data-mix.svg"):
            described = ElementTree.fromstring(self.committed(name)).find(f"{SVG}desc").text
            self.assertIn(f"![{described}]({name})", flat(self.readme))  # the alt text is the picture's own
        sources, counts = registry(), figures.mix_defaults()
        train, dev = sum(source.cap for source in sources), counts["dev_per_source"] * len(sources)
        self.assertIn(f"# {train:,} train records and {dev:,} dev records", self.readme)
        self.assertIn(f"A full run is {self.documents[0]['run']['optimizer_steps']} steps.", flat(self.readme))

    def test_the_guide_shows_the_lines_written_from_the_results_files(self):
        self.assertIn(report.objective_block(self.objectives), self.guide)
        self.assertIn(flat(report.timing_line(self.documents)), flat(self.guide))
        tokens = {document["run"]["step_tokens"] for document in self.documents}
        self.assertEqual(len(tokens), 1)
        self.assertIn(f"over about {tokens.pop() / 1e6:.1f} million tokens", self.guide)

    def test_what_the_guide_says_about_the_results_holds_in_them(self):
        for document in self.documents:  # "the top-token floor equals the accuracy on every source and on both files"
            for reading in document["readings"].values():
                for row in (reading["overall"], *reading["by_source"].values()):
                    self.assertEqual(row["top_token_floor"]["after"], row["accuracy"]["after"])
        self.assertEqual(self.objectives["compared"], ["vocabulary", "options"])

        def excludes_zero(reading: str, metric: str) -> bool:
            low, high = self.objectives["readings"][reading]["overall"][metric]["interval_95"]
            return low > 0 or high < 0

        for reading in (DEV, HELD_OUT):  # "did not differ beyond their intervals on either file"
            self.assertFalse(excludes_zero(reading, "accuracy"))
            self.assertFalse(excludes_zero(reading, "top_token_floor"))
        self.assertTrue(excludes_zero(HELD_OUT, "decision_nll"))  # "lower under options on the held-out languages"
        self.assertLess(self.objectives["readings"][HELD_OUT]["overall"]["decision_nll"]["change"], 0)
        self.assertFalse(excludes_zero(DEV, "decision_nll"))  # "and no different on the dev records"

    def test_the_evaluation_page_is_written_from_the_published_model_s_results_file(self):
        self.assertEqual(self.committed("EVALUATION.md"), published.document(self.published, PUBLISHED_CHART))
        self.assertEqual(len(published.table(self.published)), 2 + len(published.ROWS))

    def test_the_results_files_name_no_place(self):
        for path in sorted(RESULTS.glob("*.json")):
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("river://", text)
            self.assertNotIn("checkpoint", text)
            self.assertEqual(re.findall(r'"(?:/|[a-z]+://)[^"]*"', text), [], path.name)
        self.assertEqual(sorted(path.name for path in RESULTS.glob("*.json")),
                         ["qwen3.6-35b-a3b-seed42.json", "qwen3.8-27b-seed42-objectives.json", "qwen3.8-27b-seed42.json", "river-decider-v0.json"])  # fmt: skip


class ReportCommandTest(unittest.TestCase):
    """``report`` on evaluation files made up here: what it keeps, what it leaves out, and what it writes."""

    def evaluation(self, shift: float, checkpoint: str | None) -> dict:
        def source(base: float) -> dict:
            calls = [{"n": 16, **{metric: 16 * (base + shift) + index % 3 for metric in METRICS}} for index in range(6)]
            return {"n": 96, "calls": calls}

        return {
            "model": "made-up/model",
            "checkpoint": checkpoint,
            "evaluated": {"dev_sha256": "0" * 64, "dev_limit": 10000, "rows_per_call": 16, "data_seed": 42,
                          "max_tokens": 8192, "tokenizer": ["made-up/tokenizer", None]},
            "overall": {"n": 192},
            "by_source": {"one": source(0.2), "two": source(0.4)},
        }  # fmt: skip

    def test_report_compares_two_evaluations_and_keeps_no_address(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch)
            before, after, saved, chart = (
                root / name for name in ("base.json", "trained.json", "saved.json", "chart.svg")
            )
            before.write_text(json.dumps(self.evaluation(0.0, None)), encoding="utf-8")
            after.write_text(json.dumps(self.evaluation(0.3, "river://made-up/weights/step-000002")), encoding="utf-8")
            arguments = ["report", "--recipe", PRESETS[0], "--reading", "dev", str(before), str(after)]
            self.assertEqual(main([*arguments, "--save", str(saved), "--figure", str(chart)]), 0)
            document = report.load(saved)
            self.assertNotIn("river://", saved.read_text(encoding="utf-8"))
            self.assertEqual((document["preset"], document["model"], document["compared"]), (PRESETS[0], "made-up/model", ["base model", "adapter"]))  # fmt: skip
            accuracy = document["readings"]["dev"]["overall"]["accuracy"]
            self.assertAlmostEqual(accuracy["change"], 0.3)
            self.assertEqual(sorted(document["readings"]["dev"]["by_source"]), ["one", "two"])
            self.assertEqual(chart.read_text(encoding="utf-8"), figures.results_chart([document]))
            self.assertEqual(main(["report", "--results", str(saved), "--readme"]), 0)
            other = root / "other.json"
            other.write_text(json.dumps({**self.evaluation(0.3, None), "model": "another/model"}), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "different models"):
                main(["report", "--recipe", PRESETS[0], "--reading", "dev", str(before), str(other)])
            with self.assertRaisesRegex(SystemExit, "not a results file"):
                report.load(before)

    def test_plan_draws_the_two_pictures_of_the_recipe(self):
        with tempfile.TemporaryDirectory() as scratch:
            diagram, mix = Path(scratch) / "diagram.svg", Path(scratch) / "mix.svg"
            self.assertEqual(
                main(["plan", "--recipe", PRESETS[1], "--diagram", str(diagram), "--data-mix", str(mix)]), 0
            )
            self.assertEqual(
                diagram.read_text(encoding="utf-8"), figures.pipeline(config.load(PRESETS[1], []), registry())
            )
            self.assertEqual(mix.read_text(encoding="utf-8"), figures.data_mix(registry()))


if __name__ == "__main__":
    unittest.main()
