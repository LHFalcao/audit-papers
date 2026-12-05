"""The published documents must not drift from the code: commands exist, links resolve."""

import re
import unittest

import click
from _util import ROOT
from test_hygiene import _walk

from auditpapers.cli import main

COMMAND = re.compile(r"\bauditpapers((?: [a-z][a-z-]*)+)")
LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")
HEADING = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)
FENCE = re.compile(r"^```.*?^```", re.MULTILINE | re.DOTALL)
SPAN = re.compile(r"`([^`\n]+)`")


def documents():
    return [path for path in _walk() if path.suffix == ".md"]


def code(text: str) -> str:
    """Only what a document shows as code: fenced blocks and inline spans, not prose."""
    return "\n".join(FENCE.findall(text) + SPAN.findall(FENCE.sub("", text)))


def anchors(text: str) -> set[str]:
    """Heading anchors as the hosting site builds them: lower case, punctuation dropped, spaces to hyphens."""
    found = set()
    for title in HEADING.findall(FENCE.sub("", text)):
        plain = re.sub(r"[`*_]", "", title).lower()
        found.add(re.sub(r"[^\w\- ]", "", plain).replace(" ", "-"))
    return found


def unknown_command(words: list[str]) -> str | None:
    """The first word that is not a command, following groups as far as the words go."""
    node = main
    for word in words:
        if not isinstance(node, click.Group):
            return None                      # what follows a command is its arguments
        if word not in node.commands:
            return word
        node = node.commands[word]
    return None


class Documents(unittest.TestCase):
    def test_every_command_a_document_mentions_exists(self):
        seen = 0
        for path in documents():
            for match in COMMAND.finditer(code(path.read_text(encoding="utf-8"))):
                seen += 1
                words = match.group(1).split()
                self.assertIsNone(unknown_command(words),
                                  f"{path.relative_to(ROOT)}: no such command: auditpapers {' '.join(words)}")
        self.assertGreater(seen, 20)

    def test_relative_links_resolve(self):
        for path in documents():
            text = path.read_text(encoding="utf-8")
            own = anchors(text)
            for target in LINK.findall(FENCE.sub("", text)):
                if target.startswith(("http://", "https://", "mailto:")):
                    continue
                file_part, _, anchor = target.partition("#")
                where = f"{path.relative_to(ROOT)}: broken link {target}"
                if not file_part:
                    self.assertIn(anchor, own, where)
                    continue
                linked = (path.parent / file_part).resolve()
                self.assertTrue(linked.exists(), where)
                if anchor and linked.suffix == ".md":
                    self.assertIn(anchor, anchors(linked.read_text(encoding="utf-8")), where)

    def test_the_checks_themselves_catch_a_stale_document(self):
        self.assertEqual(unknown_command(["literature", "serach"]), "serach")
        self.assertEqual(unknown_command(["nonexistent"]), "nonexistent")
        self.assertIsNone(unknown_command(["literature", "search", "now"]))
        self.assertIsNone(unknown_command(["status"]))
        self.assertEqual(code("the auditpapers authors wrote `auditpapers status`\n"), "auditpapers status")
        self.assertEqual(anchors("# Result of the pilot\n\n## `uv` and *tests*\n"),
                         {"result-of-the-pilot", "uv-and-tests"})


if __name__ == "__main__":
    unittest.main()
