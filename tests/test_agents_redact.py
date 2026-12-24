"""Redaction of secrets: the token shapes and the names a log line may carry.

Every value here is made up, and each one is put together from parts when the test runs:
the repository's secret scan (test_hygiene) reads this file and must find nothing in it.
"""

import base64
import unittest
from unittest import mock

from auditpapers.security import redact as redact_module
from auditpapers.security.redact import contains_secret, redact, sensitive_field


def made_up(prefix: str, length: int, alphabet: str = "a1B2c3D4e5F6g7H8") -> str:
    """A string of the shape of a token: the prefix, then `length` characters. Nothing real."""
    return prefix + (alphabet * (length // len(alphabet) + 1))[:length]


def tokens() -> list[tuple[str, str]]:
    """One made-up value of each vendor shape, with the name the shape is known by."""
    dot = "."
    return [
        ("fine-grained GitHub token", made_up("github" + "_pat_", 82, "a1B2c3D4_e5F6g7H8")),
        ("GitLab token", made_up("gl" + "pat-", 20)),
        ("Kaggle API token", made_up("KG" + "AT_", 32, "0a1b2c3d4e5f6789")),
        ("Google API key", made_up("AI" + "za", 35, "a1B2c3D4e5F6g7H8_-")),
        ("Google OAuth access token", made_up("ya" + "29.", 60, "a1B2c3D4e5F6g7H8_-")),
        ("Slack bot token", "xo" + "xb-" + made_up("", 12, "0123456789") + "-" + made_up("", 24)),
        ("npm token", made_up("np" + "m_", 36)),
        ("Stripe secret key", made_up("sk" + "_live_", 24)),
        ("Stripe restricted key", made_up("rk" + "_test_", 24)),
        ("JSON web token", dot.join(("ey" + "JhbGciOiJIUzI1NiJ9", "ey" + "JzdWIiOiIxMjM0NTY3ODkwIn0",
                                     made_up("", 43, "s1G2n3A4t5U6r7E8_-")))),
    ]


class Shapes(unittest.TestCase):
    """A token whose form gives it away is redacted wherever it is written."""

    def test_each_vendor_token_is_redacted_and_the_words_around_it_stay(self):
        for kind, token in tokens():
            text = f"the registry said 401 for {token} (retry later)"
            clean, fired = redact(text)
            self.assertTrue(fired, kind)
            self.assertTrue(contains_secret(text), kind)
            self.assertNotIn(token[-12:], clean, kind)
            self.assertTrue(clean.startswith("the registry said 401 for "), (kind, clean))
            self.assertTrue(clean.endswith(" (retry later)"), (kind, clean))

    def test_a_value_inside_json_that_sits_in_a_json_string_is_redacted(self):
        """Sweep S-125: after the name came a backslash, and the value stayed in the stored text."""
        import json
        value = made_up("", 14)
        for name in ("pass" + "word", "api" + "_key", "to" + "ken"):
            with self.subTest(name):
                said = json.dumps({"error": json.dumps({name: value})})
                cleaned, labels = redact(said)
                self.assertNotIn(value, cleaned)
                self.assertIn(name, cleaned)
                self.assertEqual(labels, ["assignment"])

    def test_a_value_that_holds_a_backslash_is_still_redacted_whole(self):
        """Review of the sweep's fixes, R-12: the fix of S-125 made a backslash end the value, so a value
        with one was left in the text, whole or by its tail."""
        slash, value = chr(92), made_up("", 5)
        for name in ("pass" + "word", "api" + "_key", "to" + "ken"):
            for held in (value[:2] + slash + value + "12", value + value + slash + value):
                with self.subTest(name=name, held=held):
                    cleaned, labels = redact(f"{name}={held} and more")
                    self.assertEqual((cleaned, labels), (f"{name}=[REDACTED] and more", ["assignment"]))
        quoted = value + value + slash + value
        cleaned, _ = redact("pass" + "word" + f'="{quoted}"')
        self.assertNotIn(value, cleaned)

    def test_a_basic_authorization_keeps_its_header_and_loses_its_credential(self):
        credential = base64.b64encode(b"auditor:" + made_up("", 14).encode()).decode()
        for header in ("Authorization: Basic ", "authorization=basic ", '"Authorization": "Basic '):
            clean, fired = redact(f"curl -H '{header}{credential}' https://example.org")
            self.assertTrue(fired, header)
            self.assertNotIn(credential, clean)
            self.assertIn(header + "[REDACTED]", clean)

    def test_the_password_in_a_url_is_redacted_whatever_the_host(self):
        hidden = made_up("", 14)
        for host in ("127.0.0.1:5432", "db", "localhost", "[::1]:5432", "data.example.org"):
            text = f"connect postgresql://auditor:{hidden}@{host}/papers failed"
            clean, fired = redact(text)
            self.assertTrue(fired, host)
            self.assertNotIn(hidden, clean, host)
            self.assertEqual(clean, f"connect postgresql://auditor:[REDACTED]@{host}/papers failed")

    def test_a_placeholder_or_a_reference_in_a_url_is_not_a_secret(self):
        for text in ("postgresql://auditpapers:CHANGE_ME@127.0.0.1:5432/auditpapers",
                     "postgresql://auditpapers:${DB_PASSWORD}@db:5432/auditpapers",
                     "postgresql://auditpapers:$DB_PASSWORD@db/auditpapers",
                     "https://user:<password>@example.org/",
                     "postgresql://127.0.0.1:5432/auditpapers", "sqlite:///var/auditpapers.sqlite"):
            self.assertEqual(redact(text), (text, []))

    def test_a_private_key_cut_before_its_last_line_is_redacted_to_the_end(self):
        header = "-----BEGIN " + "PRIVATE KEY-----"
        body = made_up("", 64, "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC")
        clean, fired = redact(f"the file starts with\n{header}\n{body}")
        self.assertTrue(fired)
        self.assertNotIn(body[:20], clean)
        self.assertTrue(clean.startswith("the file starts with\n"))


class Names(unittest.TestCase):
    """A value written after a name that says it is a credential."""

    def test_the_credentials_this_project_reads_are_redacted_by_their_names(self):
        value = made_up("", 20)
        for name in ("KAGGLE_KEY", "kaggle_key", "pwd", "DB_PWD"):
            for written in (f"{name}={value}", f"{name}: {value}", f'"{name}": "{value}"'):
                clean, fired = redact(written)
                self.assertTrue(fired, written)
                self.assertNotIn(value, clean)
                self.assertTrue(clean.startswith(written[: len(name) + 1]), clean)

    def test_a_field_named_as_a_credential_is_sensitive(self):
        for name in ("db_url", "AUDITPAPERS_DB_URL", "database_url", "DATABASE_URL", "KAGGLE_KEY",
                     "credential", "credentials", "pwd", "api_key", "password", "token"):
            self.assertTrue(sensitive_field(name), name)

    def test_fields_that_only_look_alike_are_not(self):
        # auth_context is what the audit entry of every send records (SECURITY.md); the
        # keys of plans, jobs and calls are identifiers; tokens_in counts tokens.
        for name in ("auth_context", "author", "authors", "plan_key", "job_key", "idempotency_key",
                     "tokens_in", "tokens_out", "url", "base_url_env", "credential_kind_count"):
            self.assertFalse(sensitive_field(name), name)


class Cut(unittest.TestCase):
    """Text kept in part (an error message) is redacted before the cut, from its start only."""

    def reads(self, text, limit):
        """What `redact_and_cut` keeps, and the lengths of the texts it handed the redactor."""
        seen = []

        def spy(value):
            seen.append(len(value))
            return redact(value)

        with mock.patch.object(redact_module, "redact", side_effect=spy):
            kept = redact_module.redact_and_cut(text, limit)
        return kept, seen

    def test_a_key_across_the_cut_is_redacted_and_a_long_text_is_read_from_its_start_only(self):
        # Some patterns take time that grows faster than the length of a long text without
        # spaces (64,000 characters of 'a.a.a' took half a minute): only the start is read.
        key = made_up("s" + "k-", 32)
        text = "x" * 290 + " " + key + " " + "a." * 200_000
        kept, seen = self.reads(text, 300)
        self.assertEqual(len(kept), 300)
        self.assertTrue(kept.startswith("x" * 290 + " [REDACTED"), kept[280:])
        self.assertNotIn(key[:5], kept)
        self.assertEqual(len(seen), 1)
        self.assertLessEqual(seen[0], 300 + redact_module.READ_PAST_CUT)

    def test_a_private_key_that_starts_before_the_cut_is_redacted_however_long(self):
        header = "-----BEGIN " + "PRIVATE KEY-----"
        body = made_up("", 3 * redact_module.READ_PAST_CUT, "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC")
        kept, _ = self.reads(f"the key is\n{header}\n{body}\n-----END PRIVATE KEY-----", 400)
        self.assertTrue(kept.startswith("the key is\n[REDACTED"), kept)
        self.assertNotIn(body[:20], kept)

    def test_a_short_text_is_kept_whole_once_redacted(self):
        self.assertEqual(redact_module.redact_and_cut("nothing secret here", 300),
                         "nothing secret here")


class Untouched(unittest.TestCase):
    def test_ordinary_text_code_and_counters_are_left_as_they_are(self):
        for text in ("tokens_in=1234567 tokens_out=7654321", "a lookback of 336 and a horizon of 96",
                     "basic statistics of the training rows", "https://example.org/path?x=1",
                     "self._credential = credential or None",
                     "clients = OpenAlex(credential=os.environ.get(KEY_ENV))",
                     "auth_context: claude subscription login", "pwd && ls -la"):
            self.assertEqual(redact(text), (text, []))


if __name__ == "__main__":
    unittest.main()
