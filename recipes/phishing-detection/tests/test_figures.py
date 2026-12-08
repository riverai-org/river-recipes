"""The chart and the diagram README.md shows, and the lines beside the chart.

All three are written by program. The checks here are of two kinds: that the pictures say what the numbers say,
on results made up for the test, and that the files committed beside the recipe are the ones the code writes from
the committed results file and the shipped preset.
"""

import copy
import re
import unittest
from pathlib import Path
from xml.etree import ElementTree

from phishing_detection_recipe import config, figures, report
from phishing_detection_recipe.__main__ import README_CHART
from phishing_detection_recipe.metrics import BASE_RATES, TARGETS
from phishing_detection_recipe.page import TEXT_CHARS

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "qwen3.8-27b-seed42.json"
SVG = "{http://www.w3.org/2000/svg}"


def measured(caught: float, false_alarms: float) -> dict:
    precision = {
        str(rate): {"value": caught * rate / (caught * rate + false_alarms * (1 - rate))} for rate in BASE_RATES
    }
    return {
        "caught": {"value": caught},
        "false_alarms": {"value": false_alarms},
        "precision_at_base_rate": precision,
    }


def made_up_results() -> dict:
    """Results with the shape ``report.collect`` writes, holding numbers that are easy to tell apart."""

    def reading(shift: float) -> dict:
        targets = {str(t): measured(0.60 + shift + t, t + 0.001) for t in TARGETS}
        length = {str(t): measured(0.10 + shift + t, t / 2) for t in TARGETS}
        return {
            "pages": {"benign": 400, "phish": 200},
            "auc": {"value": 0.9 + shift},
            "targets": targets,
            "baselines": {
                "length": {"auc": {"value": 0.7 + shift}, "targets": length},
                "no_text": {"caught": {"value": 0.25}, "false_alarms": {"value": 0.04}},
            },
        }

    adapter, base = reading(0.2), reading(0.0)
    for model, shift in ((adapter, 0.15), (base, -0.05)):
        fresh = reading(shift)
        fresh["pages"] = {"benign": 390, "phish": 170}
        model["without_repeats"] = fresh
    return {"schema": report.RESULTS_SCHEMA, "adapter": adapter, "base": base}


def bars(svg: str) -> list[ElementTree.Element]:
    """The chart's bars: the rectangles as wide as a bar, in the order they were drawn."""
    root = ElementTree.fromstring(svg)
    return [rect for rect in root.iter(f"{SVG}rect") if rect.get("fill") and float(rect.get("width")) > 20]


class ResultsChartTest(unittest.TestCase):
    def setUp(self):
        self.results = made_up_results()
        self.svg = figures.results_chart(self.results)

    def test_every_bar_is_as_tall_as_its_share_and_drawn_for_the_right_thing(self):
        drawn = bars(self.svg)
        entries = report.series(self.results)
        expected = [(target, entry) for target in TARGETS for entry in entries]
        self.assertEqual(len(drawn), len(expected))
        full = figures.CHART_BOTTOM - figures.CHART_TOP
        for rect, (target, entry) in zip(drawn, expected, strict=True):
            share = entry["targets"][str(target)]["caught"]["value"]
            self.assertAlmostEqual(float(rect.get("height")), full * share, delta=0.06, msg=(target, entry["key"]))
            self.assertAlmostEqual(float(rect.get("y")) + float(rect.get("height")), figures.CHART_BOTTOM, delta=0.11)
            self.assertEqual(rect.get("fill"), figures.COLOURS[entry["key"]])
        lefts = [float(rect.get("x")) for rect in drawn]
        self.assertEqual(lefts, sorted(lefts))  # targets left to right, and the three bars of a target together

    def test_the_cost_is_written_under_every_bar_and_the_baselines_are_in_the_picture(self):
        texts = [node.text for node in ElementTree.fromstring(self.svg).iter(f"{SVG}text")]
        for entry in report.series(self.results):
            self.assertIn(entry["name"], texts)
            self.assertIn(f"area under the curve {entry['auc']:.4f}", texts)
            for target in TARGETS:
                at = entry["targets"][str(target)]
                self.assertIn(f"{100 * at['caught']['value']:.1f}%", texts)
                self.assertIn(f"{100 * at['false_alarms']['value']:.1f}%", texts)
        self.assertIn("No visible text, no model", texts)
        self.assertIn("25.0% caught, 4.0% false alarms", texts)
        under = [text for text in texts if re.fullmatch(r"\d+% target", text)]
        self.assertEqual(under, [f"{t:.0%} target" for t in TARGETS])

    def test_the_chart_follows_the_numbers_and_is_the_same_for_the_same_numbers(self):
        changed = copy.deepcopy(self.results)
        changed["adapter"]["targets"][str(TARGETS[0])]["caught"]["value"] = 0.5
        half = float(bars(figures.results_chart(changed))[0].get("height"))
        self.assertEqual(half, (figures.CHART_BOTTOM - figures.CHART_TOP) / 2)
        self.assertEqual(figures.results_chart(copy.deepcopy(self.results)), self.svg)

    def test_the_lines_for_the_readme_carry_the_numbers_in_words(self):
        written = report.readme_block(self.results, "chart.svg")
        self.assertLessEqual(max(map(len, written.splitlines())), 114)
        block = " ".join(written.split())  # the paragraphs are wrapped; read them as running text
        image = re.match(r"!\[(?P<alt>[^\]]+)\]\(chart\.svg\) ", block)
        self.assertIsNotNone(image)
        first = str(TARGETS[0])

        def shares(entry: dict) -> tuple[str, str]:
            return f"{100 * entry['caught']['value']:.1f}%", f"{100 * entry['false_alarms']['value']:.1f}%"

        caught, false_alarms = shares(self.results["adapter"]["targets"][first])
        self.assertIn(f"**{caught}** of the phishing pages with {false_alarms} false alarms realised", block)
        caught, false_alarms = shares(self.results["base"]["targets"][first])
        self.assertIn(f"The same model untrained catches {caught} ({false_alarms})", block)
        caught, false_alarms = shares(self.results["adapter"]["baselines"]["length"]["targets"][first])
        self.assertIn(f"page length alone, with no model, {caught} ({false_alarms})", block)
        for entry in report.series(self.results):
            self.assertIn(f"{entry['auc']:.4f}", block)
            for target in TARGETS:
                self.assertIn(shares(entry["targets"][str(target)])[0], image["alt"])
        self.assertIn("Without the 40 test pages that repeat a training page", block)
        fresh = self.results["adapter"]["without_repeats"]["targets"][first]["caught"]["value"]
        self.assertIn(f"the adapter catches {100 * fresh:.1f}% at that target", block)
        precision = self.results["adapter"]["targets"][first]["precision_at_base_rate"][str(BASE_RATES[1])]["value"]
        self.assertIn(f"{100 * precision:.1f}% of the pages the adapter flags", block)


class PicturesTest(unittest.TestCase):
    def setUp(self):
        self.recipe = config.load("qwen3.8-27b", [])
        self.pictures = {
            "chart": figures.results_chart(made_up_results()),
            "diagram": figures.pipeline(self.recipe),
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

    def test_the_diagram_takes_its_numbers_from_the_recipe(self):
        texts = [node.text for node in ElementTree.fromstring(self.pictures["diagram"]).iter(f"{SVG}text")]
        self.assertIn("first 12,000 characters of text", texts)
        self.assertIn("16 pages, one AdamW step", texts)
        self.assertIn("rank-32 LoRA, base frozen", texts)
        self.assertIn("for 1%, 2%, 5% false alarms", texts)
        other = config.load("qwen3.8-27b", ["training.batch_size=8", "training.rows_per_call=8", "lora.rank=16"])
        changed = [node.text for node in ElementTree.fromstring(figures.pipeline(other)).iter(f"{SVG}text")]
        self.assertIn("8 pages, one AdamW step", changed)
        self.assertIn("rank-16 LoRA, base frozen", changed)

    def test_no_line_of_a_box_is_longer_than_the_box(self):
        # The pictures are drawn without font metrics, so the room a line has is kept by its length in characters.
        for node in ElementTree.fromstring(self.pictures["diagram"]).iter(f"{SVG}text"):
            self.assertLessEqual(len(node.text), 31, node.text)


class CommittedFilesTest(unittest.TestCase):
    """The pictures and the README lines beside the recipe are the ones the code writes."""

    def setUp(self):
        self.results = report.load(RESULTS)
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_the_chart_is_drawn_from_the_results_file(self):
        self.assertEqual((ROOT / README_CHART).read_text(encoding="utf-8"), figures.results_chart(self.results))

    def test_the_diagram_is_drawn_from_the_shipped_preset(self):
        committed = (ROOT / "assets" / "how-it-works.svg").read_text(encoding="utf-8")
        self.assertEqual(committed, figures.pipeline(config.load("qwen3.8-27b", [])))

    def test_the_readme_shows_the_lines_written_from_the_results_file(self):
        self.assertIn(report.readme_block(self.results, README_CHART), self.readme)

    def test_every_picture_in_the_readme_is_in_the_recipe_and_has_words_for_it(self):
        pictures = re.findall(r"!\[([^\]]*)\]\(([^)]+)\)", self.readme)
        self.assertEqual(sorted(path for _, path in pictures), ["assets/how-it-works.svg", README_CHART])
        for alt, path in pictures:
            self.assertTrue((ROOT / path).is_file(), path)
            self.assertGreater(len(alt.split()), 8, path)
        diagram = " ".join({path: alt for alt, path in pictures}["assets/how-it-works.svg"].split())
        recipe = config.load("qwen3.8-27b", [])
        for said in (f"first {TEXT_CHARS:,} characters", f"{recipe.training.batch_size} pages to a step",
                     f"rank-{recipe.lora.rank} LoRA"):  # fmt: skip
            self.assertIn(said, diagram)  # the words for the diagram give the numbers the diagram gives

    def test_the_results_file_names_no_place(self):
        text = RESULTS.read_text(encoding="utf-8")
        self.assertNotIn("river://", text)
        self.assertEqual(re.findall(r'"(?:/|[a-z]+://)[^"]*"', text), [])
        self.assertEqual(sorted(self.results), ["adapter", "base", "comparison", "run", "schema"])
        self.assertNotIn("checkpoint", self.results["adapter"]["evaluated"])


if __name__ == "__main__":
    unittest.main()
