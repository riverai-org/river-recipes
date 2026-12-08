"""The page reader on generated HTML. No real page is used anywhere in these tests."""

import itertools
import re
import unittest

from parser_cases import CASES

from phishing_detection_recipe.page import TEXT_CHARS, TITLE_CHARS, Excluded, _link, _Reader, extract, page_url


def page(body: str, head: str = "<title>Orchard news</title>") -> str:
    return f"<html><head>{head}</head><body>{body}</body></html>"


class UrlTest(unittest.TestCase):
    def test_query_and_fragment_are_removed_and_the_rest_is_kept_as_written(self):
        self.assertEqual(
            page_url("https://shop.example.com/a%3Fb/Index.HTML?user=7&token=abc#top"),
            "https://shop.example.com/a%3Fb/Index.HTML",
        )
        self.assertEqual(page_url(" http://example.org:8080/x "), "http://example.org:8080/x")

    def test_an_address_that_is_not_http_with_a_host_is_left_out_not_guessed_at(self):
        for url in (
            "shop.example.com/login",
            "ftp://example.com/x",
            "https:///path",
            "http://example.com:port/",
            None,
            7,
        ):
            with self.subTest(url=url), self.assertRaises(Excluded) as raised:
                page_url(url)
            self.assertEqual(raised.exception.reason, "url")


class LinkTest(unittest.TestCase):
    def test_a_link_has_an_http_scheme_and_an_authority(self):
        for href, host in (
            ("https://example.com/a?b#c", "example.com"),
            ("  HTTP://Example.ORG:8080/x ", "example.org"),
            ("http://user@localhost/x", "localhost"),
            ("https://", None),
            ("http:///path", None),
        ):
            with self.subTest(href=href):
                self.assertEqual(_link(href), (True, host))

    def test_an_authority_that_does_not_parse_is_a_link_without_a_host(self):
        for href in ("http://[not-an-address]/x", "https://[::1"):
            with self.subTest(href=href):
                self.assertEqual(_link(href), (True, None))

    def test_other_addresses_are_not_links(self):
        for href in (
            None,
            "",
            "/account/login",
            "//example.com/x",
            "example.com/https://example.org",
            "https:example.com",
            "https:/example.com",
            "xhttps://example.com",
            "ftp://example.com/x",
            "javascript:void(0)//",
            "mailto:someone//https://example.org",
            "http:x//example.com",
            "?next=https://example.com",
            "#https://example.com",
        ):
            with self.subTest(href=href):
                self.assertEqual(_link(href), (False, None))

    def test_every_address_built_from_these_pieces_is_judged_by_its_scheme_and_authority_marker(self):
        # A reference written another way: the scheme, a colon and the two slashes that open an authority, at the
        # start of the address and nowhere else.
        reference = re.compile(r"https?://", re.IGNORECASE)
        pieces = ("http", "https", "HTTP", "ftp", ":", "/", "//", "#", "?", "@", "[", "]", "x", "example.com", " ")
        for parts in itertools.product(pieces, repeat=4):
            href = "".join(parts)
            self.assertEqual(_link(href)[0], reference.match(href.strip()) is not None, href)


class ExtractTest(unittest.TestCase):
    def test_title_text_and_counts(self):
        html = page(
            "<h1>Stock</h1><p>Pears &amp; plums\n  today</p>"
            '<form><input type="text"><input type="PASSWORD"></form><form></form>'
            '<a href="https://shop.example.com/about">About</a> <a href="https://other.example.org/">Partner</a>'
            '<a href="/relative">Relative</a>'
        )
        reduced = extract("https://shop.example.com/news?id=3", html)
        self.assertEqual(reduced.url, "https://shop.example.com/news")
        self.assertEqual(reduced.title, "Orchard news")
        self.assertEqual(reduced.text, "Stock Pears & plums today About Partner Relative")
        self.assertEqual(
            (reduced.forms, reduced.password_fields, reduced.links, reduced.links_to_other_hosts), (2, 1, 2, 1)
        )

    def test_scripts_styles_and_hidden_elements_give_no_text_but_are_still_counted(self):
        html = page(
            "<p>Shown</p><script>var secret = 'never shown';</script><style>p { color: red }</style>"
            '<div style="display: none"><p>Hidden one</p><input type="password"></div>'
            '<div hidden>Hidden two</div><span aria-hidden="true">Hidden three</span>'
            '<p style="visibility:hidden">Hidden four</p><noscript>Hidden five</noscript><p>Shown again</p>'
        )
        reduced = extract("https://example.com/", html)
        self.assertEqual(reduced.text, "Shown Shown again")
        self.assertEqual(reduced.password_fields, 1)

    def test_broken_markup_does_not_swallow_the_page(self):
        # A head that is never closed, a stray end tag, and hidden elements whose end tags are left out.
        html = (
            "<html><head><title>Broken</title><body></span><ul><li hidden>gone<li>kept</ul>"
            "<table><tr><td hidden>gone<td>cell<tr hidden><td>gone</table><p hidden>gone<p>after"
        )
        reduced = extract("https://example.com/", html)
        self.assertEqual((reduced.title, reduced.text), ("Broken", "kept cell after"))

    def test_a_title_that_is_never_closed_does_not_take_the_page_as_its_text(self):
        reduced = extract("https://example.com/", "<html><head><title>Open<body><p>Body text</p>")
        self.assertEqual((reduced.title, reduced.text), ("Open", "Body text"))

    def test_a_hidden_element_stays_hidden_through_nested_lists(self):
        html = page("<ul hidden><li>a<ul><li>b</ul><li>c</ul><p>shown</p>")
        self.assertEqual(extract("https://example.com/", html).text, "shown")

    def test_only_the_first_title_counts_and_it_is_not_page_text(self):
        html = page("<p>Body</p><title>Second</title>", head="<title> First\n title </title>")
        reduced = extract("https://example.com/", html)
        self.assertEqual((reduced.title, reduced.text), ("First title", "Body Second"))

    def test_the_character_limits_are_the_same_for_every_page(self):
        html = page("<p>" + "word " * 5000 + "</p>", head="<title>" + "t" * 600 + "</title>")
        reduced = extract("https://example.com/", html)
        self.assertEqual((len(reduced.title), len(reduced.text)), (TITLE_CHARS, TEXT_CHARS))

    def test_control_characters_become_spaces(self):
        reduced = extract("https://example.com/", page("<p>a\x00b\u200bc\td</p>"))
        self.assertEqual(reduced.text, "a b c d")

    def test_nothing_in_the_page_is_fetched_or_run(self):
        # The reader has no network or script engine to call; a page that asks for both yields only its text.
        html = page('<img src="https://tracker.example.net/p.gif"><script src="https://example.net/x.js"></script>ok')
        self.assertEqual(extract("https://example.com/", html).text, "ok")

    def test_a_page_without_html_is_left_out(self):
        with self.assertRaises(Excluded) as raised:
            extract("https://example.com/", None)
        self.assertEqual(raised.exception.reason, "html")

    def test_the_state_shows_every_field_and_marks_missing_ones(self):
        state = extract("https://example.com/a?b=c", "<html><body></body></html>").state()
        self.assertEqual(
            state,
            "URL: https://example.com/a\nTitle: (none)\n"
            "Forms: 0. Password fields: 0. Links: 0. Links to other hosts: 0.\nText:\n(none)",
        )


class CarriedParserTest(unittest.TestCase):
    """The reader's parser is its own copy, so malformed HTML reads the same on every Python version."""

    def test_the_reader_does_not_use_the_interpreters_parser(self):
        self.assertEqual(_Reader.__mro__[1].__module__, "phishing_detection_recipe._vendor.html_parser")

    def test_malformed_html_gives_the_pinned_title_text_and_counts(self):
        self.assertGreaterEqual(len(CASES), 40)
        for name, html, title, text, counts in CASES:
            with self.subTest(name):
                reduced = extract("https://example.org/", html)
                found = (reduced.forms, reduced.password_fields, reduced.links, reduced.links_to_other_hosts)
                self.assertEqual((reduced.title, reduced.text, found), (title, text, counts))


if __name__ == "__main__":
    unittest.main()
