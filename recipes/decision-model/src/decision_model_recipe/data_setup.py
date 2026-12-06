"""``setup data``: download the allowlisted source files and check each against its pin.

Files land in ``<data dir>/raw/<source>/<path>``. A file already present with the pinned size and SHA-256 is kept, so
the command resumes; a file that fails its check is removed and named, never used. ``--source DIR`` copies from a
directory with the same layout instead of downloading, for machines without network access.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

from decision_model_recipe import __version__
from decision_model_recipe.sources import PinnedFile, Source, registry

CHUNK = 1 << 20


class PinMismatch(RuntimeError):
    """A file is missing, or does not match its pinned size and SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def raw_dir(data_dir: Path, source: Source) -> Path:
    return data_dir / "raw" / source.name


def matches(path: Path, pin: PinnedFile) -> bool:
    return path.is_file() and path.stat().st_size == pin.bytes and sha256_of(path) == pin.sha256


def verify(data_dir: Path, source: Source) -> Path:
    """The directory holding ``source``'s files, after checking every one of them against its pin."""
    directory = raw_dir(data_dir, source)
    for pin in source.files:
        if not matches(directory / pin.path, pin):
            raise PinMismatch(
                f"{directory / pin.path} is missing or does not match its pin; run: python -m decision_model_recipe setup data"
            )
    return directory


def fetch(pin: PinnedFile, destination: Path, *, copy_from: Path | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if copy_from is not None:
        shutil.copyfile(copy_from, partial)
    else:
        request = urllib.request.Request(pin.url, headers={"User-Agent": f"decision-model-recipe/{__version__}"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, CHUNK)
    if not matches(partial, pin):
        found = f"{partial.stat().st_size} bytes, sha256 {sha256_of(partial)}"
        partial.unlink()
        raise PinMismatch(
            f"{pin.url}: expected {pin.bytes} bytes, sha256 {pin.sha256}; got {found}. The file was discarded."
        )
    partial.replace(destination)


def setup_data(data_dir: Path, *, source_dir: Path | None = None, log=print) -> list[Path]:
    fetched: list[Path] = []
    for source in registry():
        for pin in source.files:
            destination = raw_dir(data_dir, source) / pin.path
            if matches(destination, pin):
                log(f"ok       {source.name}/{pin.path}")
                continue
            fetch(pin, destination, copy_from=source_dir / "raw" / source.name / pin.path if source_dir else None)
            log(f"fetched  {source.name}/{pin.path} ({pin.bytes} bytes, {source.license})")
            fetched.append(destination)
    return fetched
