"""Repository hygiene: no personal data, no secrets, no data files, license present."""

import ast
import os
import unittest
from pathlib import Path

from _util import PROVIDER_ADAPTERS, ROOT

from auditpapers import hygiene
from auditpapers.security.redact import contains_secret

# Every file is scanned unless it is a known binary or does not read as UTF-8 (docs-truth-P9: a list of
# text suffixes left .js, .xml, .jsonl and .lock files unread). The walk stays on the working tree, so a
# file not yet committed is scanned before it is.
BINARY_SUFFIXES = {".pyc", ".pyo", ".so", ".dll", ".exe", ".zip", ".gz", ".tar", ".whl", ".png", ".jpg",
                   ".jpeg", ".gif", ".ico", ".pdf", ".parquet", ".sqlite", ".db", ".npz", ".npy", ".pt",
                   ".ckpt", ".pkl"}
SKIP_ANYWHERE = {".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
SKIP_AT_ROOT = {"var", "data", "papers_manual", "private", "notes"}       # local state, never committed
# The shapes looked for are the ones the export of a submission bundle looks for (auditpapers/hygiene.py).
EMAIL, USER_PATH = hygiene.EMAIL, hygiene.USER_PATH
actors, email_allowed = hygiene.actors, hygiene.email_allowed
# Stand-in humans the tests use to show that a second person is refused or recorded apart.
TEST_STAND_INS = {"someone", "someone-else", "forged", "review-rehearsal"}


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


class NoRealProvider(unittest.TestCase):
    """The suite never builds a real adapter of a vendor: tests/_util.py replaces all three on import."""

    def test_building_an_adapter_of_the_command_line_fails_the_test(self):
        from auditpapers import cli

        for name in PROVIDER_ADAPTERS:
            with self.subTest(name), self.assertRaisesRegex(AssertionError, "real provider"):
                getattr(cli, name)()

    def test_every_test_module_of_the_command_line_imports_the_helpers_that_hold_the_guard(self):
        """A module run on its own gets the guard only through an import of _util, direct or not."""
        texts = {path.stem: path.read_text(encoding="utf-8") for path in (ROOT / "tests").glob("*.py")}

        def local_imports(text):
            names = set()
            for node in ast.walk(ast.parse(text)):
                if isinstance(node, ast.Import):
                    names |= {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                    names.add(node.module)
            return names & set(texts)

        imports = {name: local_imports(text) for name, text in texts.items()}

        def reaches_util(name, seen=frozenset()):
            return name == "_util" or any(reaches_util(other, seen | {name})
                                          for other in imports[name] - seen)

        missing = sorted(name for name, text in texts.items()
                         if name.startswith("test_") and ("CliRunner" in text or "auditpapers.cli" in text)
                         and not reaches_util(name))
        self.assertEqual(missing, [])
