"""A web page, reduced to the text the model reads.

The input is a URL and the page's HTML as it was saved. The HTML is hostile input: it may be a live phishing page.
Nothing here renders it, runs its scripts, loads anything it refers to or visits its URL. It is parsed as text
and reduced to a fixed set of fields:

- the URL without its query string and fragment;
- the first ``<title>``, at most ``TITLE_CHARS`` characters;
- four counts over the whole document: forms, password fields, links, and links to another host;
- the text outside ``head``, ``script``, ``style``, ``template`` and ``noscript`` and outside elements marked
  hidden, in document order, at most ``TEXT_CHARS`` characters.

The same reduction is applied to every page of every class, so the model sees at most the first ``TEXT_CHARS``
characters of a page's text. The two character limits are part of what a record is, not a way to fit a model:
they do not depend on a tokenizer or on a label. ``records.py`` counts the pages that reached the text limit. A record that is still longer than a model's
token limit is left out and counted by ``records.py``; it is never cut to fit.

The reader follows HTML's rules only as far as text needs: a head that is not closed ends at the body, and a list
item, table cell, table row, option or paragraph that is not closed ends where its sibling starts.

The parser is the copy of the standard library's ``html.parser`` in ``_vendor``, not the interpreter's own. The
standard library's parser has changed how it reads malformed HTML between patch releases of Python, and a record
must not depend on the Python that built it. ``tests/test_page.py`` pins what the copy makes of such HTML.

This is static text extraction. It does not know what a browser would show: a page that draws its content with
scripts has little text here, and an element hidden by a style sheet is not recognised as hidden.

The query string is removed from every URL because PhreshPhish's publisher removed it from benign pages only; left
in, it would tell the classes apart for a reason that has nothing to do with phishing. A URL that does not parse as
an ``http`` or ``https`` address with a host is not guessed at: the page is left out and counted.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from urllib.parse import urlsplit

from ._vendor.html_parser import HTMLParser

TITLE_CHARS = 256
TEXT_CHARS = 12_000
VOID = frozenset(
    {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
)
NO_TEXT = frozenset({"head", "script", "style", "template", "noscript"})
MISSING = "(none)"  # what a record shows for a title or a text that is not there
NO_TEXT_STATE = f"\nText:\n{MISSING}"  # how the record of a page without any text ends
# HTML lets these end tags be left out: the element ends where a sibling starts. Each entry names the open elements
# a start tag closes, and the enclosing elements at which the search for one stops.
SIBLINGS = {
    "li": ({"li"}, {"ul", "ol", "menu"}),
    "dt": ({"dt", "dd"}, {"dl"}),
    "dd": ({"dt", "dd"}, {"dl"}),
    "tr": ({"tr"}, {"table", "tbody", "thead", "tfoot"}),
    "td": ({"td", "th"}, {"tr", "table"}),
    "th": ({"td", "th"}, {"tr", "table"}),
    "option": ({"option"}, {"select", "datalist", "optgroup"}),
}


class Excluded(ValueError):
    """A page that is left out; ``reason`` is the name it is counted under."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def page_url(url: object) -> str:
    """The URL as given, without query string and fragment; ``Excluded('url')`` unless it is an http(s) address."""
    if not isinstance(url, str):
        raise Excluded("url")
    try:
        parts = urlsplit(url.strip())
        _ = parts.port  # raises for a port that is not a number
    except ValueError:
        raise Excluded("url") from None
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
        raise Excluded("url")
    return url.strip().split("#", 1)[0].split("?", 1)[0]


def clean(text: str) -> str:
    """Control and format characters become spaces, and runs of whitespace become one space."""
    return " ".join("".join(" " if unicodedata.category(c).startswith("C") else c for c in text).split())


def _hidden(attributes: dict[str, str | None]) -> bool:
    style = (attributes.get("style") or "").replace(" ", "").lower()
    return (
        "hidden" in attributes
        or (attributes.get("aria-hidden") or "").strip().lower() == "true"
        or "display:none" in style
        or "visibility:hidden" in style
    )


def _host(url: str) -> str | None:
    try:
        return urlsplit(url).hostname
    except ValueError:
        return None


def _link(href: str | None) -> tuple[bool, str | None]:
    """Whether an anchor's address is an http(s) address with an authority, and the host it names, if any.

    The address is split where its authority begins. The part before that must parse as the scheme http or https
    and hold nothing else. The host comes from parsing the whole address; an authority that does not parse still
    makes a link, with no host.
    """
    address = (href or "").strip()
    before, marker, _ = address.partition("//")
    scheme = urlsplit(before).scheme
    if not marker or scheme not in ("http", "https") or before.lower() != f"{scheme}:":
        return False, None
    return True, _host(address)


class _Reader(HTMLParser):
    def __init__(self, host: str | None) -> None:
        super().__init__(convert_charrefs=True)
        self.host = host
        self.open: list[tuple[str, bool]] = []  # open elements, and whether each one silences its text
        self.silenced = 0
        self.title: list[str] = []
        self.title_state = "none"  # none, open, done
        self.text: list[str] = []
        self.text_chars = 0
        self.counts = {"forms": 0, "password_fields": 0, "links": 0, "links_to_other_hosts": 0}

    def _count(self, tag: str, attributes: dict[str, str | None]) -> None:
        if tag == "form":
            self.counts["forms"] += 1
        elif tag == "input" and (attributes.get("type") or "").strip().lower() == "password":
            self.counts["password_fields"] += 1
        elif tag == "a":
            is_link, host = _link(attributes.get("href"))
            if is_link:
                self.counts["links"] += 1
                if host and self.host and host.lower() != self.host.lower():
                    self.counts["links_to_other_hosts"] += 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        self._count(tag, attributes)
        if self.title_state == "open":
            self.title_state = "done"  # a title holds no elements: one that was never closed ends at the next tag
        elif tag == "title" and self.title_state == "none":
            self.title_state = "open"
        if tag == "body":
            self.handle_endtag("head")  # a head that was never closed ends where the body starts
        if tag in SIBLINGS:
            self._close_sibling(*SIBLINGS[tag])
        elif tag == "p" and self.open and self.open[-1][0] == "p":
            self._close(len(self.open) - 1)
        if tag in VOID:
            return
        silent = tag in NO_TEXT or _hidden(attributes)
        self.open.append((tag, silent))
        self.silenced += silent

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._count(tag, dict(attrs))

    def _close(self, index: int) -> None:
        """Close the open element at ``index`` and everything opened inside it."""
        self.silenced -= sum(silent for _, silent in self.open[index:])
        del self.open[index:]

    def _close_sibling(self, closes: set[str], stops: set[str]) -> None:
        for index in range(len(self.open) - 1, -1, -1):
            if self.open[index][0] in closes:
                self._close(index)
                return
            if self.open[index][0] in stops:
                return

    def handle_endtag(self, tag: str) -> None:
        if tag == "title" and self.title_state == "open":
            self.title_state = "done"
        # Close up to the nearest open element of this name; an end tag that matches nothing is ignored.
        for index in range(len(self.open) - 1, -1, -1):
            if self.open[index][0] == tag:
                self._close(index)
                return

    def handle_data(self, data: str) -> None:
        if self.title_state == "open":
            if sum(map(len, self.title)) <= 4 * TITLE_CHARS:
                self.title.append(data)
            return
        if self.silenced or self.text_chars > TEXT_CHARS:
            return
        piece = clean(data)
        if piece:
            self.text.append(piece)
            self.text_chars += len(piece) + 1


@dataclass(frozen=True)
class Page:
    url: str
    title: str
    text: str
    forms: int
    password_fields: int
    links: int
    links_to_other_hosts: int
    text_limit_reached: bool = False  # the page has more text than ``TEXT_CHARS``; the record holds the first part

    def state(self) -> str:
        """The text of the record: what the model is shown about the page."""
        return (
            f"URL: {self.url}\n"
            f"Title: {self.title or MISSING}\n"
            f"Forms: {self.forms}. Password fields: {self.password_fields}. "
            f"Links: {self.links}. Links to other hosts: {self.links_to_other_hosts}.\n"
            f"Text:\n{self.text or MISSING}"
        )


def extract(url: object, html: object) -> Page:
    """The page's fields; ``Excluded`` names why a page is left out (``url`` or ``html``)."""
    address = page_url(url)
    if not isinstance(html, str):
        raise Excluded("html")
    reader = _Reader(_host(address))
    reader.feed(html)
    reader.close()
    text = " ".join(reader.text)
    return Page(
        url=clean(address),
        title=clean("".join(reader.title))[:TITLE_CHARS],
        text=text[:TEXT_CHARS],
        text_limit_reached=len(text) > TEXT_CHARS,
        **reader.counts,
    )
