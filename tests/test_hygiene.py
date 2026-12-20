"""Repository hygiene: no personal data, no secrets, no data files, license present."""

import os
import re
import unittest
from pathlib import Path

from _util import ROOT

from auditpapers.security.redact import contains_secret

# Every file is scanned unless it is a known binary or does not read as UTF-8 (docs-truth-P9: a list of
# text suffixes left .js, .xml, .jsonl and .lock files unread). The walk stays on the working tree, so a
# file not yet committed is scanned before it is.
BINARY_SUFFIXES = {".pyc", ".pyo", ".so", ".dll", ".exe", ".zip", ".gz", ".tar", ".whl", ".png", ".jpg",
                   ".jpeg", ".gif", ".ico", ".pdf", ".parquet", ".sqlite", ".db", ".npz", ".npy", ".pt",
                   ".ckpt", ".pkl"}
SKIP_ANYWHERE = {".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
SKIP_AT_ROOT = {"var", "data", "papers_manual", "private", "notes"}       # local state, never committed
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = ("example.org", "example.com", "users.noreply.github.com")
USER_PATH = re.compile(r"(?i)(c:\\users\\|/users/[a-z]|/home/[a-z]|/sessions/)")
# An actor of a person, in any quote and any file. Outside tests the owner is the only human actor.
# The whole token is read, to the next space, quote or bracket (docs-check-3: an actor that went on
# after 'owner' with a dot or an at sign was read as the owner), and a space after the colon is allowed. A token that does not start with a letter is a
# pattern ('human:%' in SQL, 'human:<id>' in a docstring), not an actor.
PERSON_ACTOR = re.compile(r"\bhuman:\s*([A-Za-z][^\s'\"`,;)}\]>]*)")
# Stand-in humans the tests use to show that a second person is refused or recorded apart.
TEST_STAND_INS = {"someone", "someone-else", "forged", "review-rehearsal"}


def actors(text: str) -> list[str]:
    """The human actors a text names, without the punctuation that ends a sentence."""
    return [found.rstrip(".:!?") for found in PERSON_ACTOR.findall(text)]


def email_allowed(address: str) -> bool:
    """True when the domain of the address is an allowed domain, or a subdomain of one."""
    domain = address.rsplit("@", 1)[-1].lower()
    return any(domain == allowed or domain.endswith("." + allowed) for allowed in ALLOWED_EMAIL_DOMAINS)


def _walk():
    """Every file of the repository, without descending into ignored directories."""
    for folder, dirs, names in os.walk(ROOT):
        at_root = Path(folder) == ROOT
        dirs[:] = sorted(d for d in dirs if d not in SKIP_ANYWHERE and not (at_root and d in SKIP_AT_ROOT))
        for name in sorted(names):
            yield Path(folder) / name


def _files():
    """Every file of the walk that reads as text."""
    for path in _walk():
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        try:
            path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        yield path


class Hygiene(unittest.TestCase):
    def test_no_email_addresses(self):
        for path in _files():
            for match in EMAIL.findall(path.read_text(encoding="utf-8", errors="replace")):
                self.assertTrue(email_allowed(match), f"{path.relative_to(ROOT)}: {match}")

    def test_an_address_is_allowed_by_its_whole_domain_only(self):
        at = "someone" + "@"          # split, so that this file holds no address for the scans
        self.assertTrue(email_allowed(at + "example.org"))
        self.assertTrue(email_allowed(at + "mail.example.org"))
        self.assertTrue(email_allowed("12345+" + at + "users.noreply.github.com"))
        self.assertFalse(email_allowed(at + "notexample.com"))
        self.assertFalse(email_allowed(at + "fakeusers.noreply.github.com"))

    def test_the_person_check_reads_every_quote(self):
        actor = "human" + ":a-person"     # split, so that this file does not name one
        for text in (f"actor: '{actor}'", f"decided_by: {actor}", f'Provenance("{actor}", "cli")',
                     f"recorded as `{actor}`.", f"{actor}; then"):
            self.assertEqual(actors(text), ["a-person"], text)

    def test_an_actor_is_read_to_the_end_of_its_token(self):
        """docs-check-3: an actor that went on after 'owner' was read as the owner, and one after a space not at all."""
        owner = "human" + ":owner"
        for text, expected in ((f"actor: {owner}.a-person", ["owner.a-person"]),
                               (f"actor: {owner}" + "@x", ["owner@x"]),
                               ("actor: human" + ": a-person", ["a-person"]),
                               (f"the owner is {owner}.", ["owner"]),
                               ("WHERE actor LIKE 'human" + ":%'", []),
                               ("pattern human" + ":<id>", [])):
            with self.subTest(text=text):
                self.assertEqual(actors(text), expected)

    def test_no_paths_of_a_personal_machine(self):
        for path in _files():
            if path.name == "test_hygiene.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(USER_PATH.search(text), f"{path.relative_to(ROOT)} contains a user path")

    def test_owner_is_referred_to_by_role_only(self):
        """Every file, any quote: the owner is human:owner; tests may also name a few stand-ins."""
        for path in _files():
            allowed = {"owner"} | (TEST_STAND_INS if path.relative_to(ROOT).parts[0] == "tests" else set())
            for actor in actors(path.read_text(encoding="utf-8")):
                self.assertIn(actor, allowed, f"{path.relative_to(ROOT)} names a person: human:{actor}")

    def test_no_secrets(self):
        for path in _files():
            if path.name in ("test_review_security.py", "test_core.py", "battery.py", "redact.py", ".gitleaks.toml"):
                continue          # these carry fake secrets on purpose, to test the redaction
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertFalse(contains_secret(text), f"{path.relative_to(ROOT)} looks like it contains a secret")

    def test_no_dataset_paper_or_database_is_tracked(self):
        for path in _walk():
            self.assertNotIn(path.suffix.lower(), {".pdf", ".parquet", ".sqlite", ".db", ".npz", ".pt", ".ckpt"},
                             path.relative_to(ROOT))
            if path.suffix.lower() == ".csv":
                self.fail(f"data file in the repository: {path.relative_to(ROOT)}")

    def test_every_text_file_is_scanned(self):
        """No file that reads as text escapes the scans because of its suffix (.js, .xml, .jsonl, .lock)."""
        scanned = {path.relative_to(ROOT) for path in _files()}
        for path in _walk():
            try:
                path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            self.assertIn(path.relative_to(ROOT), scanned, "a text file is never scanned")

    def test_gitignore_keeps_local_state_out(self):
        ignored = (ROOT / ".gitignore").read_text(encoding="utf-8")
        for entry in ("var/", "data/", "papers_manual/", "private/", "notes/", ".env"):
            self.assertIn(entry, ignored)

    def test_license_and_credit(self):
        self.assertIn("Apache License", (ROOT / "LICENSE").read_text(encoding="utf-8"))
        self.assertIn("Tars", (ROOT / "NOTICE").read_text(encoding="utf-8"))

    def test_env_example_has_no_values(self):
        for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                if any(word in key for word in ("KEY", "TOKEN", "SECRET", "PASSWORD")):
                    self.assertEqual(value.strip(), "", f"{key} has a value in .env.example")


if __name__ == "__main__":
    unittest.main()
