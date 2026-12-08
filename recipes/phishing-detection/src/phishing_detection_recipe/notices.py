"""The notice that travels with built records.

Records hold text taken from the dataset's pages. ``render`` writes who published the dataset, where it came from,
its licence with the publisher's condition of use, what this recipe changed, and how to handle the pages.
``build-records`` saves it as ``NOTICES.md`` beside the records.
"""

from __future__ import annotations

from typing import Any

from phishing_detection_recipe.phreshphish import load_lock

CHANGES = (
    "Changes: pages were selected by record id, and each was reduced to its URL without query string and fragment, "
    "its title, four counts and the first part of its text, and recast as a yes/no record with a question written "
    "for this recipe. The text kept from a page is not reworded."
)


HANDLING = (
    "The records contain the text and addresses of web pages, phishing pages among them, and can contain personal "
    "data. Treat every URL in them as hostile: do not visit it and do not turn it into a link."
)


def render(lock: dict[str, Any] | None = None) -> str:
    dataset = (lock or load_lock())["dataset"]
    return "\n".join(
        [
            "# Data notices",
            "",
            "These records are derived from the dataset below. Keep this file with them.",
            "",
            f"## {dataset['title']}",
            "",
            dataset["attribution"],
            "",
            f"- Source: {dataset['repository']} at commit {dataset['commit']}",
            (
                f"- Licence: {dataset['license']} ({dataset['license_url']}). The publisher's card adds that the "
                f'dataset "{dataset["condition"]}".'
            ),
            f"- {CHANGES}",
            "",
            HANDLING,
            "",
        ]
    )
