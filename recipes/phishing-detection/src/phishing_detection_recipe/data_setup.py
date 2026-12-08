"""``setup data``: download the pinned PhreshPhish files and check each against its pin.

Files land in ``<data dir>/raw/<path>``, laid out as in the dataset's repository. A file already present with the
pinned size and SHA-256 is kept, so the command resumes; a file that fails its check is removed and named, never
used. ``--source DIR`` copies from a directory with the same layout instead of downloading, for machines without
network access.

The files are other people's web pages, some of them phishing pages. Nothing here opens, renders or runs them.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

from phishing_detection_recipe import __version__
from phishing_detection_recipe.phreshphish import PinnedFile, pinned_files

CHUNK = 1 << 20


class PinMismatch(RuntimeError):
    """A file is missing, or does not match its pinned size and SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def raw_dir(data_dir: Path) -> Path:
    return data_dir / "raw"


def matches(path: Path, pin: PinnedFile) -> bool:
    return path.is_file() and path.stat().st_size == pin.bytes and sha256_of(path) == pin.sha256


def verify(data_dir: Path, files: list[PinnedFile] | None = None) -> Path:
    """The directory holding the pinned files, after checking every one of them against its pin."""
    directory = raw_dir(data_dir)
    for pin in files if files is not None else pinned_files():
        if not matches(directory / pin.path, pin):
            raise PinMismatch(
                f"{directory / pin.path} is missing or does not match its pin; run: "
                "python -m phishing_detection_recipe setup data"
            )
    return directory


def fetch(pin: PinnedFile, destination: Path, *, copy_from: Path | None) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if copy_from is not None:
        shutil.copyfile(copy_from, partial)
    else:
        request = urllib.request.Request(pin.url, headers={"User-Agent": f"phishing-detection-recipe/{__version__}"})
        with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle, CHUNK)
    if not matches(partial, pin):
        found = f"{partial.stat().st_size} bytes, sha256 {sha256_of(partial)}"
        partial.unlink()
        raise PinMismatch(
            f"{pin.url}: expected {pin.bytes} bytes, sha256 {pin.sha256}; got {found}. The file was discarded."
        )
    partial.replace(destination)


def setup_data(
    data_dir: Path, *, source_dir: Path | None = None, files: list[PinnedFile] | None = None, log=print
) -> list[Path]:
    fetched: list[Path] = []
    for pin in files if files is not None else pinned_files():
        destination = raw_dir(data_dir) / pin.path
        if matches(destination, pin):
            log(f"ok       {pin.path}")
            continue
        fetch(pin, destination, copy_from=source_dir / "raw" / pin.path if source_dir else None)
        log(f"fetched  {pin.path} ({pin.bytes} bytes)")
        fetched.append(destination)
    return fetched
