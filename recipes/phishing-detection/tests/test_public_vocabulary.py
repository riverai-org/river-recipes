"""Fails on anything in this example's files that looks private: home or shared-storage paths, in-cluster hosts,
e-mail addresses and credentials. The patterns are written so that none matches its own source line."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", "build", "dist", "data", "runs"}
PATTERNS = {
    "absolute home path": r"/(?:Users|home)/[A-Za-z]",
    "shared storage path": r"/shared(?=/)",
    "in-cluster host": r"\.svc\.cluster\.local|[.]internal\b",
    "e-mail address": r"[\w.+-]+@[\w-]+\.[a-z]{2,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "access token": r"\b(?:sk|ghp|xox[bp])-[A-Za-z0-9]{20,}",
}


def exported_files():
    for path in sorted(ROOT.rglob("*")):
        rel = path.relative_to(ROOT)
        if path.is_file() and not any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel.parts):
            yield path


def scan(name: str, text: str) -> list[str]:
    return [
        f"{name}:{text.count(chr(10), 0, match.start()) + 1}: {label}: {match.group(0)!r}"
        for label, pattern in PATTERNS.items()
        for match in re.finditer(pattern, text, flags=re.IGNORECASE)
    ]


class PublicVocabularyTest(unittest.TestCase):
    def test_no_private_vocabulary(self):
        hits = [
            hit
            for path in exported_files()
            for hit in scan(str(path.relative_to(ROOT)), path.read_text(errors="replace"))
        ]
        self.assertEqual(hits, [], "\n" + "\n".join(hits))

    def test_scan_covers_the_package_the_lock_and_this_file(self):
        names = {path.relative_to(ROOT).as_posix() for path in exported_files()}
        for expected in (
            "src/phishing_detection_recipe/train.py",
            "src/phishing_detection_recipe/sources.lock.json",
            "PROTOCOL.md",
            "tests/test_public_vocabulary.py",
            "README.md",
            "DATA_LICENSES.md",
        ):
            self.assertIn(expected, names)

    def test_the_patterns_catch_what_they_are_for(self):
        for sample in (
            "/" + "Users/someone/data",
            "/" + "shared/runs",
            "api.svc" + ".cluster.local",
            "a" + "@example.com",
            "-----BEGIN " + "RSA PRIVATE KEY-----",
        ):
            self.assertTrue(scan("sample", sample), sample)
        for legal in ("Qwen/Qwen3.8-27B-FP8", "CC-BY-4.0", "/workspace/data", "river://run/weights/step"):
            self.assertEqual(scan("legal", legal), [])


if __name__ == "__main__":
    unittest.main()
