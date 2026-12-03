"""Repository hygiene: no personal data, no secrets, no data files, license present."""

import os
import re
import unittest
from pathlib import Path

from _util import ROOT

from auditpapers.security.redact import contains_secret

TEXT_SUFFIXES = {".py", ".md", ".yaml", ".yml", ".toml", ".json", ".sql", ".txt", ".cfg", ".example", ""}
SKIP_ANYWHERE = {".git", "__pycache__", ".venv", ".pytest_cache", ".ruff_cache"}
SKIP_AT_ROOT = {"var", "data", "papers_manual", "private", "notes"}       # local state, never committed
EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
ALLOWED_EMAIL_DOMAINS = ("example.org", "example.com", "users.noreply.github.com")
USER_PATH = re.compile(r"(?i)(c:\\users\\|/users/[a-z]|/home/[a-z]|/sessions/)")


def _walk():
    """Every file of the repository, without descending into ignored directories."""
    for folder, dirs, names in os.walk(ROOT):
        at_root = Path(folder) == ROOT
        dirs[:] = sorted(d for d in dirs if d not in SKIP_ANYWHERE and not (at_root and d in SKIP_AT_ROOT))
        for name in sorted(names):
            yield Path(folder) / name


def _files():
    for path in _walk():
        if path.suffix in TEXT_SUFFIXES or path.name in ("LICENSE", "NOTICE", "Dockerfile", ".gitignore"):
            yield path


class Hygiene(unittest.TestCase):
    def test_no_email_addresses(self):
        for path in _files():
            for match in EMAIL.findall(path.read_text(encoding="utf-8", errors="replace")):
                self.assertTrue(match.endswith(ALLOWED_EMAIL_DOMAINS), f"{path.relative_to(ROOT)}: {match}")

    def test_no_paths_of_a_personal_machine(self):
        for path in _files():
            if path.name == "test_hygiene.py":
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            self.assertIsNone(USER_PATH.search(text), f"{path.relative_to(ROOT)} contains a user path")

    def test_owner_is_referred_to_by_role_only(self):
        for path in _files():
            if path.suffix == ".py" and "src" in path.parts:
                for actor in re.findall(r'"human:([^"]+)"', path.read_text(encoding="utf-8")):
                    self.assertEqual(actor, "owner", f"{path.relative_to(ROOT)} names a person: human:{actor}")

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
