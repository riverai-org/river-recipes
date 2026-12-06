"""The attributions that must travel with anything built from the allowlisted sources.

Every source is under an attribution licence. ``render`` writes, for each one, who published it, where it came from,
its licence and what this recipe changed; MIT-licensed sources also get their full copyright and permission notice,
which that licence requires copies to carry. ``build-mix`` saves the result as ``NOTICES.md`` beside the records, so a
mix that is copied or shared keeps its attributions; NOTICE.md at the top of the package holds the same text.
"""

from __future__ import annotations

from importlib import resources
from typing import Any

from decision_model_recipe.sources import load_lock

CHANGES = (
    "Changes: a seeded sample of the training rows was selected and each row was recast as a typed-decision record "
    "with a question written for this recipe. The text kept from a row is not reworded, and fields the record does "
    "not need are left out."
)


def notice_text(name: str) -> str:
    return resources.files("decision_model_recipe").joinpath("notices", name).read_text(encoding="utf-8").strip()


def render(names: list[str] | None = None) -> str:
    """The attribution block of the named sources, or of every source, in lock order."""
    entries: list[dict[str, Any]] = [
        entry for entry in load_lock()["sources"] if names is None or entry["name"] in names
    ]
    parts = ["# Data notices", "", "This mix is derived from the datasets below. Keep this file with the records.", ""]
    for entry in entries:
        parts += [
            f"## {entry['title']}",
            "",
            entry["attribution"],
            "",
            f"- Source: {entry['homepage']}",
            f"- Licence: {entry['license']} ({entry['license_url']})",
            f"- {CHANGES}{' ' + entry['changes'] if entry.get('changes') else ''}",
        ]
        if entry["notice_file"]:
            parts += ["", "```text", notice_text(entry["notice_file"]), "```"]
        parts.append("")
    return "\n".join(parts)
