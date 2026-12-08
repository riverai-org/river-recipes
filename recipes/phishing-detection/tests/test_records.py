"""Selecting pages and building records, on generated pages and on generated Parquet shards."""

import gzip
import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from urllib.parse import urlsplit

from phishing_detection_recipe import notices
from phishing_detection_recipe.data_setup import PinMismatch, setup_data, verify
from phishing_detection_recipe.fixtures import FIXTURE_QUOTAS, build_fixture_records, fixture_pages, fixture_source
from phishing_detection_recipe.phreshphish import PhreshPhishSource, PinnedFile, load_lock, pinned_files
from phishing_detection_recipe.prompt import prompt_ids
from phishing_detection_recipe.records import (
    SELECTION_SALT,
    SETS,
    ListSource,
    build_records,
    content_key,
    load_set,
    own_pages,
    percentile,
    repeated_test_ids,
    select,
    selection_key,
    token_summary,
)
from phishing_detection_recipe.schema import BENIGN, LABELS, PHISH
from phishing_detection_recipe.toy import ToyTokenizer


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def is_https_address(url: str) -> bool:
    """Whether ``url`` parses as an https address with a host. The parsed scheme is compared, not a prefix."""
    parts = urlsplit(url)
    return parts.scheme == "https" and bool(parts.hostname)


class SelectTest(unittest.TestCase):
    def setUp(self):
        self.candidates = {
            "train": {BENIGN: [f"b{n:03d}" for n in range(50)][::-1], PHISH: [f"p{n:03d}" for n in range(30)]},
            "test": {BENIGN: [f"tb{n:03d}" for n in range(20)], PHISH: [f"tp{n:03d}" for n in range(20)][::-1]},
        }
        self.quotas = {
            "train": {BENIGN: 10, PHISH: 5},
            "dev": {BENIGN: 4, PHISH: 2},
            "threshold": {BENIGN: 6, PHISH: 3},
            "test": {BENIGN: 8, PHISH: 4},
        }

    def test_each_pool_is_ordered_by_a_salted_hash_and_dealt_to_threshold_then_dev_then_train(self):
        selected = select(self.candidates, self.quotas)
        ordered = sorted(self.candidates["train"][BENIGN], key=selection_key)
        self.assertEqual(selected["threshold"][BENIGN], ordered[:6])
        self.assertEqual(selected["dev"][BENIGN], ordered[6:10])
        self.assertEqual(selected["train"][BENIGN], ordered[10:20])
        self.assertEqual(selected["test"][PHISH], sorted(self.candidates["test"][PHISH], key=selection_key)[:4])
        ids = [i for sets in selected.values() for chosen in sets.values() for i in chosen]
        self.assertEqual(len(ids), len(set(ids)))

    def test_the_order_does_not_follow_the_ids_themselves(self):
        # Ids that follow the order of collection must not put the sets in different stretches of time.
        self.assertEqual(selection_key("b000"), hashlib.sha256(f"{SELECTION_SALT}:b000".encode()).hexdigest())
        ordered = sorted(self.candidates["train"][BENIGN], key=selection_key)
        self.assertNotEqual(ordered, sorted(ordered))
        threshold = select(self.candidates, self.quotas)["threshold"][BENIGN]
        self.assertGreater(max(threshold), "b010")  # not the first six by id

    def test_the_order_in_which_the_source_lists_ids_does_not_matter(self):
        shuffled = {
            split: {label: sorted(ids, key=digest) for label, ids in pools.items()}
            for split, pools in self.candidates.items()
        }
        self.assertEqual(select(shuffled, self.quotas), select(self.candidates, self.quotas))

    def test_a_pool_that_cannot_fill_its_quotas_is_an_error_not_a_smaller_set(self):
        self.quotas["train"][PHISH] = 26
        with self.assertRaisesRegex(ValueError, "30 phish pages and the quotas ask for 31"):
            select(self.candidates, self.quotas)
        self.quotas["train"][PHISH] = 5
        self.quotas["test"][BENIGN] = 21
        with self.assertRaisesRegex(ValueError, "test pool has 20 benign"):
            select(self.candidates, self.quotas)

    def test_a_page_in_both_pools_is_refused(self):
        self.candidates["test"][BENIGN] = list(self.candidates["train"][BENIGN])  # the same order picks the same pages
        with self.assertRaisesRegex(ValueError, "two sets"):
            select(self.candidates, self.quotas)


class BuildTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.tokenizer = ToyTokenizer()

    def test_the_four_sets_are_disjoint_and_hold_their_quotas(self):
        manifest = build_fixture_records(self.root, tokenizer=self.tokenizer)
        seen: set[str] = set()
        for name in SETS:
            records = load_set(self.root, name, manifest)
            for label in LABELS:
                count = sum(record.label == label for record in records)
                self.assertEqual(count, FIXTURE_QUOTAS[name][label], (name, label))
                self.assertEqual(manifest["sets"][name][label]["records"], count)
            self.assertEqual([record.id for record in records], sorted(record.id for record in records))
            self.assertFalse(seen & {record.id for record in records})
            seen |= {record.id for record in records}
        self.assertTrue(manifest["fixture"])
        self.assertTrue(all(record.fixture for record in load_set(self.root, "train", manifest)))

    def test_a_rebuild_writes_the_same_records(self):
        first = build_fixture_records(self.root / "a", tokenizer=self.tokenizer)
        second = build_fixture_records(self.root / "b", tokenizer=self.tokenizer)
        self.assertEqual(first["files"], second["files"])
        self.assertNotEqual(
            first["files"], build_fixture_records(self.root / "c", tokenizer=self.tokenizer, seed=1)["files"]
        )

    def test_a_record_holds_the_reduced_page_without_its_query_string(self):
        manifest = build_fixture_records(self.root, tokenizer=self.tokenizer)
        for record in load_set(self.root, "train", manifest):
            field, _, address = record.state.splitlines()[0].partition(": ")
            self.assertEqual(field, "URL")
            self.assertTrue(is_https_address(address), record.id)
            self.assertEqual((urlsplit(address).query, urlsplit(address).fragment), ("", ""))
            self.assertNotIn("?", address)
            self.assertNotIn("<", record.state)  # no markup survives

    def test_the_test_pages_come_from_the_test_pool_only(self):
        source = fixture_source()
        pools = source.candidates()
        manifest = build_records(source, self.root, quotas=FIXTURE_QUOTAS, tokenizer=self.tokenizer, max_tokens=8192)
        test_pool = {i for ids in pools["test"].values() for i in ids}
        self.assertTrue({record.id for record in load_set(self.root, "test", manifest)} <= test_pool)
        for name in ("train", "dev", "threshold"):
            self.assertFalse({record.id for record in load_set(self.root, name, manifest)} & test_pool)

    def test_pages_that_are_left_out_are_counted_by_reason_and_not_replaced(self):
        pages = fixture_pages(96)
        quotas = {name: dict(FIXTURE_QUOTAS[name]) for name in SETS}
        marked = [("test" if index % 4 == 3 else "train", page) for index, page in enumerate(pages)]
        train_benign = sorted(
            (page.id for split, page in marked if split == "train" and page.label == BENIGN), key=selection_key
        )
        bad_url, no_html, too_long = train_benign[0], train_benign[1], train_benign[20]  # threshold, threshold, train
        script_only = train_benign[2]  # kept, with no text
        changed = []
        for split, page in marked:
            if page.id == bad_url:
                page = type(page)(id=page.id, url="shop.example.com/no-scheme", html=page.html, label=page.label)
            elif page.id == no_html:
                page = type(page)(id=page.id, url=page.url, html=None, label=page.label)
            elif page.id == script_only:
                page = type(page)(id=page.id, url=page.url, html="<script>draw()</script>", label=page.label)
            elif page.id == too_long:
                page = type(page)(id=page.id, url=page.url, html=f"<p>{'pear ' * 2000}</p>", label=page.label)
            changed.append((split, page))
        source = ListSource("generated", changed, fixture=True, detail={})
        manifest = build_records(source, self.root, quotas=quotas, tokenizer=self.tokenizer, max_tokens=2000)
        threshold = manifest["sets"]["threshold"][BENIGN]
        self.assertEqual((threshold["selected"], threshold["records"]), (12, 10))
        self.assertEqual(threshold["left_out"], {"url": 1, "html": 1, "too_long": 0})
        self.assertEqual(threshold["no_text"], 1)
        train = manifest["sets"]["train"][BENIGN]
        self.assertEqual((train["selected"], train["records"], train["left_out"]["too_long"]), (24, 23, 1))
        kept = {record.id for name in SETS for record in load_set(self.root, name, manifest)}
        self.assertFalse(kept & {bad_url, no_html, too_long})
        # Nothing over the limit was cut to fit: every record is within it as written.
        for name in SETS:
            for record in load_set(self.root, name, manifest):
                self.assertLessEqual(len(prompt_ids(self.tokenizer, record.state)) + 1, 2000)

    def test_the_manifest_counts_long_pages_and_token_lengths_per_set_and_class(self):
        pages = fixture_pages(96)
        marked = [("test" if index % 4 == 3 else "train", page) for index, page in enumerate(pages)]
        test_phish = sorted((p.id for split, p in marked if split == "test" and p.label == PHISH), key=selection_key)
        long_page = f"<html><body><p>{'plum ' * 3000}</p></body></html>"
        changed = [
            (split, type(page)(id=page.id, url=page.url, html=long_page, label=page.label))
            if page.id == test_phish[0]
            else (split, page)
            for split, page in marked
        ]
        source = ListSource("generated", changed, fixture=True, detail={})
        manifest = build_records(source, self.root, quotas=FIXTURE_QUOTAS, tokenizer=self.tokenizer, max_tokens=20000)
        self.assertEqual(manifest["sets"]["test"][PHISH]["reached_text_limit"], 1)
        self.assertEqual(manifest["sets"]["test"][PHISH]["no_text"], 0)
        self.assertEqual(manifest["sets"]["test"][BENIGN]["reached_text_limit"], 0)
        lengths = sorted(
            len(prompt_ids(self.tokenizer, record.state)) + 1 for record in load_set(self.root, "test", manifest)
        )
        self.assertEqual(manifest["tokens"]["test"], token_summary(lengths))
        self.assertEqual(manifest["tokens"]["test"]["max"], lengths[-1])
        self.assertGreater(manifest["sets"]["test"][PHISH]["tokens"]["max"], 12000)
        self.assertEqual(
            (percentile([1, 2, 3, 4], 0.5), percentile(list(range(1, 101)), 0.95), percentile([], 0.5)), (2, 95, 0)
        )

    def test_test_pages_that_repeat_a_training_page_under_another_address_are_counted(self):
        pages = fixture_pages(96)
        marked = [("test" if index % 4 == 3 else "train", page) for index, page in enumerate(pages)]
        order = lambda split, label: sorted(
            (p for s, p in marked if s == split and p.label == label), key=lambda p: selection_key(p.id)
        )
        kit = order("train", PHISH)[10]  # a train page; the first two test phishing pages become its copies
        copies = {page.id: n for n, page in enumerate(order("test", PHISH)[:2])}
        changed = [
            (
                split,
                type(page)(id=page.id, url=f"https://copy-{copies[page.id]}.example.net/x", html=kit.html, label=PHISH),
            )
            if page.id in copies
            else (split, page)
            for split, page in marked
        ]
        source = ListSource("generated", changed, fixture=True, detail={})
        manifest = build_records(source, self.root, quotas=FIXTURE_QUOTAS, tokenizer=self.tokenizer, max_tokens=8192)
        repeated = manifest["test_records_repeating_a_training_record"]
        self.assertEqual((repeated[BENIGN], repeated[PHISH]), (0, 2))
        self.assertEqual(repeated_test_ids(self.root, manifest), set(copies))
        first, second = (
            "URL: https://a.example.com/\nTitle: T\nText:\nsame",
            "URL: https://b.example.org/\nTitle: T\nText:\nsame",
        )
        self.assertEqual(content_key(first), content_key(second))
        self.assertNotEqual(content_key(first), content_key(first + "!"))

    def test_a_record_file_that_was_changed_is_refused(self):
        manifest = build_fixture_records(self.root, tokenizer=self.tokenizer)
        path = self.root / "dev.jsonl.gz"
        lines = gzip.decompress(path.read_bytes()).decode().splitlines()
        path.write_bytes(gzip.compress(("\n".join(lines[:-1]) + "\n").encode()))
        with self.assertRaisesRegex(RuntimeError, "does not match"):
            load_set(self.root, "dev", manifest)

    def test_own_pages_build_the_same_way_and_are_marked_as_not_reviewed(self):
        path = self.root / "pages.jsonl"
        with path.open("w") as handle:
            for index, page in enumerate(fixture_pages(96)):
                entry = {"url": page.url, "html": page.html, "label": page.label}
                handle.write(json.dumps({**entry, "split": "test" if index % 4 == 3 else "train"}) + "\n")
        source = own_pages(path)
        manifest = build_records(
            source, self.root / "records", quotas=FIXTURE_QUOTAS, tokenizer=self.tokenizer, max_tokens=8192
        )
        self.assertEqual((manifest["fixture"], manifest["source"]["license"]), (False, "not reviewed"))
        self.assertEqual(manifest["files"]["train.jsonl.gz"]["records"], 36)
        path.write_text('{"url": "https://example.com/", "html": "<p>x</p>", "label": "spam", "split": "train"}\n')
        with self.assertRaisesRegex(ValueError, "pages.jsonl:1"):
            own_pages(path)


def write_shards(raw: Path, pages, *, per_shard: int = 16) -> dict[str, list]:
    """Generated pages as Parquet shards laid out like the dataset: every fourth page in the test split."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    (raw / "data").mkdir(parents=True)
    (raw / "benchmark").mkdir()
    splits = {"train": [], "test": []}
    for index, page in enumerate(pages):
        splits["test" if index % 4 == 3 else "train"].append(page)
    files = []
    for split, members in splits.items():
        for shard, start in enumerate(range(0, len(members), per_shard)):
            rows = members[start : start + per_shard]
            table = pa.table(
                {
                    "sha256": [page.id for page in rows],
                    "url": pa.array([page.url for page in rows], type=pa.large_string()),
                    "html": pa.array([page.html for page in rows], type=pa.large_string()),
                    "label": [page.label for page in rows],
                    "target": [None] * len(rows),
                }
            )
            path = f"data/{split}-{shard:03d}.parquet"
            pq.write_table(table, raw / path)
            files.append((path, split))
    for label in LABELS:
        ids = [page.id for page in splits["test"] if page.label == label]
        (raw / "benchmark" / f"{label}.txt").write_text("\n".join(ids) + "\n")
        files.append((f"benchmark/{label}.txt", f"benchmark-{label}"))
    return {"files": files, "test": splits["test"]}


def lock_for(raw: Path, written) -> dict:
    return {
        "dataset": {
            "title": "Generated",
            "repository": "https://example.com/generated",
            "commit": "0" * 40,
            "license": "Apache-2.0",
            "license_url": "https://www.apache.org/licenses/LICENSE-2.0",
            "condition": "generated for tests",
            "attribution": "Generated pages.",
        },
        "train_shards_rule": "all",
        "benchmark_lists": {label: sum(page.label == label for page in written["test"]) for label in LABELS},
        "files": [
            {
                "path": path,
                "url": f"https://example.com/generated/{path}",
                "sha256": hashlib.sha256((raw / path).read_bytes()).hexdigest(),
                "bytes": (raw / path).stat().st_size,
                "role": role,
            }
            for path, role in written["files"]
        ],
    }


class ParquetSourceTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.pages = fixture_pages(96)
        self.written = write_shards(self.root / "raw", self.pages)
        self.lock = lock_for(self.root / "raw", self.written)
        self.source = PhreshPhishSource(self.root / "raw", self.lock)

    def test_the_shards_give_the_same_records_as_the_pages_they_were_written_from(self):
        tokenizer = ToyTokenizer()
        from_shards = build_records(
            self.source, self.root / "a", quotas=FIXTURE_QUOTAS, tokenizer=tokenizer, max_tokens=8192
        )
        from_memory = build_fixture_records(self.root / "b", tokenizer=tokenizer)
        self.assertEqual(
            {name: entry["records"] for name, entry in from_shards["files"].items()},
            {name: entry["records"] for name, entry in from_memory["files"].items()},
        )
        ids = lambda directory, manifest: [r.id for name in SETS for r in load_set(directory, name, manifest)]
        self.assertEqual(ids(self.root / "a", from_shards), ids(self.root / "b", from_memory))
        self.assertEqual(from_shards["source"]["commit"], "0" * 40)

    def test_the_test_pool_is_the_benchmark_lists_and_their_counts_are_checked(self):
        pools = self.source.candidates()
        self.assertEqual({label: len(ids) for label, ids in pools["test"].items()}, self.lock["benchmark_lists"])
        self.lock["benchmark_lists"][BENIGN] += 1
        with self.assertRaisesRegex(ValueError, "benchmark lists"):
            PhreshPhishSource(self.root / "raw", self.lock).candidates()

    def test_a_label_that_disagrees_with_the_list_a_page_was_selected_from_is_an_error(self):
        benign = sorted(page.id for page in self.written["test"] if page.label == BENIGN)
        with self.assertRaisesRegex(ValueError, "labelled 'benign'"):
            list(self.source.pages("test", {benign[0]: PHISH}))

    def test_a_test_shard_that_holds_a_page_of_another_set_is_an_error(self):
        test_id = self.written["test"][0].id
        with self.assertRaisesRegex(ValueError, "another set selected"):
            list(self.source.pages("test", {}, frozenset({test_id})))

    def test_a_selected_page_that_is_missing_from_the_shards_is_an_error(self):
        lists = self.root / "raw" / "benchmark" / "benign.txt"
        present = lists.read_text().split()
        missing = [f"{n:064x}" for n in range(40)]  # ids no shard holds; some of them are among the first selected
        lists.write_text("\n".join(present + missing) + "\n")
        self.lock["benchmark_lists"][BENIGN] += len(missing)
        self.assertTrue(set(sorted(present + missing, key=selection_key)[:12]) & set(missing))
        with self.assertRaisesRegex(ValueError, "selected pages were not found"):
            build_records(
                PhreshPhishSource(self.root / "raw", self.lock),
                self.root / "out",
                quotas=FIXTURE_QUOTAS,
                tokenizer=ToyTokenizer(),
                max_tokens=8192,
            )

    def test_setup_copies_and_verifies_files_and_refuses_a_changed_one(self):
        files = pinned_files(self.lock)
        data = self.root / "data"
        fetched = setup_data(data, source_dir=self.root, files=files, log=lambda message: None)
        self.assertEqual(len(fetched), len(files))
        self.assertEqual(setup_data(data, source_dir=self.root, files=files, log=lambda message: None), [])
        self.assertEqual(verify(data, files), data / "raw")
        (data / "raw" / files[0].path).write_bytes(b"changed")
        with self.assertRaises(PinMismatch):
            verify(data, files)
        wrong = [PinnedFile(**{**vars(files[0]), "sha256": "0" * 64})]
        with self.assertRaisesRegex(PinMismatch, "discarded"):
            setup_data(self.root / "other", source_dir=self.root, files=wrong, log=lambda message: None)
        self.assertEqual(list((self.root / "other").rglob("*.parquet*")), [])


class LockTest(unittest.TestCase):
    """The shipped lock: every file pinned to one commit of the publisher's repository."""

    def setUp(self):
        self.lock = load_lock()
        self.files = pinned_files(self.lock)

    def test_every_file_is_pinned_to_the_commit_by_size_and_sha256(self):
        dataset = self.lock["dataset"]
        self.assertRegex(dataset["commit"], r"^[0-9a-f]{40}$")
        prefix = f"{dataset['repository']}/resolve/{dataset['commit']}/"
        self.assertEqual(len({pin.path for pin in self.files}), len(self.files))
        for pin in self.files:
            self.assertEqual(pin.url, prefix + pin.path)
            self.assertRegex(pin.sha256, r"^[0-9a-f]{64}$")
            self.assertGreater(pin.bytes, 0)

    def test_the_lock_reads_some_train_shards_every_test_shard_and_the_two_full_lists(self):
        roles: dict[str, list[str]] = {}
        for pin in self.files:
            roles.setdefault(pin.role, []).append(pin.path)
        self.assertEqual(set(roles), {"train", "test", "benchmark-benign", "benchmark-phish"})
        self.assertEqual(roles["benchmark-benign"], ["benchmark/benign.txt"])
        self.assertEqual(roles["benchmark-phish"], ["benchmark/phish.txt"])
        self.assertEqual(roles["test"], [f"data/test-{n:03d}.parquet" for n in range(21)])
        self.assertTrue(all(re.fullmatch(r"data/train-\d{3}\.parquet", path) for path in roles["train"]))
        self.assertEqual(self.lock["benchmark_lists"], {"benign": 90262, "phish": 28476})

    def test_the_licence_entry_carries_the_publishers_condition_and_its_evidence(self):
        dataset = self.lock["dataset"]
        self.assertEqual(dataset["license"], "CC-BY-4.0")
        self.assertTrue(dataset["condition"].strip())
        for evidence in dataset["license_evidence"]:
            self.assertTrue(is_https_address(evidence["url"]), evidence["url"])
            self.assertTrue(evidence["states"])
        text = notices.render(self.lock)
        self.assertIn(dataset["condition"], text)
        self.assertIn(dataset["commit"], text)

    def test_the_address_check_compares_the_parsed_scheme_and_needs_a_host(self):
        self.assertTrue(is_https_address("https://example.org/paper.pdf"))
        for url in ("http://example.org/paper.pdf", "https:///paper.pdf", "example.org/https://", "ftp://example.org/"):
            with self.subTest(url=url):
                self.assertFalse(is_https_address(url))


if __name__ == "__main__":
    unittest.main()
