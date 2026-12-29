"""Fetching a paper or a dataset into the bronze layer, and pinning its hash in the manifest.

No test here reaches the network: a paywalled paper and an http address are refused before any
request, and the download tests stand in for `urllib.request.urlopen`.
"""

import unittest
from pathlib import Path
from unittest import mock

import yaml
from _util import PROTOCOL_DIR, temp_home

from auditpapers.data import fetch
from auditpapers.hashing import sha256_file


class Papers(unittest.TestCase):
    def _manifest(self, tmp, **pdf):
        body = yaml.safe_load((PROTOCOL_DIR / "paper_manifest.yaml").read_text(encoding="utf-8"))
        body["pdf"].update(pdf)
        path = Path(tmp) / "paper_manifest.yaml"
        path.write_text(yaml.safe_dump(body, sort_keys=False), encoding="utf-8")
        return path

    def test_paywalled_paper_is_never_downloaded_automatically(self):
        with temp_home() as tmp, self.assertRaises(fetch.NotOpenAccess):
            fetch.fetch_paper(self._manifest(tmp, open_access=False), tmp)

    def test_manual_registration_pins_the_hash_and_refuses_another_file(self):
        with temp_home() as tmp:
            manifest = self._manifest(tmp, open_access=False, sha256=None)
            first = Path(tmp) / "paper.pdf"
            first.write_bytes(b"%PDF-1.7 first")
            stored = fetch.register_manual_paper(manifest, first, tmp)
            self.assertTrue(stored.exists())
            pinned = yaml.safe_load(manifest.read_text(encoding="utf-8"))["pdf"]["sha256"]
            self.assertEqual(pinned, sha256_file(first))
            other = Path(tmp) / "other.pdf"
            other.write_bytes(b"%PDF-1.7 second")
            with self.assertRaises(fetch.HashMismatch):
                fetch.register_manual_paper(manifest, other, tmp)

    def test_a_pdf_refused_at_manual_registration_leaves_no_object_in_the_bronze_layer(self):
        """Final review R-0516: a refused PDF was filed under its own hash before the comparison."""
        with temp_home() as tmp:
            manifest = self._manifest(tmp, open_access=False, sha256="a" * 64)
            wrong = Path(tmp) / "wrong.pdf"
            wrong.write_bytes(b"%PDF-1.7 not the pinned one")
            with self.assertRaises(fetch.HashMismatch) as raised:
                fetch.register_manual_paper(manifest, wrong, tmp)
            self.assertIn("is not the pinned version", str(raised.exception))
            self.assertFalse(fetch.bronze_path(tmp, sha256_file(wrong), "wrong.pdf").parent.exists())

    def test_a_dataset_whose_url_ends_in_a_slash_is_located_under_the_name_it_was_stored_with(self):
        """Final review R-0515: the name of a URL ending in '/' was empty in locate, which hashed a folder."""
        with temp_home() as tmp:
            source = Path(tmp) / "download"
            source.write_text("date,OT\n", encoding="utf-8")
            stored, digest = fetch.store_bronze(tmp, source)
            manifest = {"origin": {"url": "https://example.org/data/"}, "sha256": digest}
            self.assertEqual(fetch.locate(tmp, manifest), stored)

    def test_pinning_a_hash_keeps_the_comments_of_the_manifest(self):
        with temp_home() as tmp:
            path = Path(tmp) / "dataset_manifest.yaml"
            path.write_text("name: x\nsha256: null   # pinned on first download\nbytes: null\nnote: keep me\n",
                            encoding="utf-8")
            manifest = {"name": "x", "sha256": "a" * 64, "bytes": 10, "note": "keep me"}
            fetch._pin(path, manifest, {"sha256": "a" * 64, "bytes": 10})
            text = path.read_text(encoding="utf-8")
            self.assertIn("# pinned on first download", text)
            self.assertEqual(yaml.safe_load(text), manifest)

    def test_pinning_falls_back_to_a_full_rewrite_when_the_field_is_not_a_plain_null(self):
        with temp_home() as tmp:
            path = Path(tmp) / "m.yaml"
            path.write_text("name: x\n", encoding="utf-8")
            manifest = {"name": "x", "sha256": "b" * 64}
            fetch._pin(path, manifest, {"sha256": "b" * 64})
            self.assertEqual(yaml.safe_load(path.read_text(encoding="utf-8")), manifest)

    def test_only_https_sources(self):
        with temp_home() as tmp, self.assertRaises(ValueError):
            fetch._download("http://example.org/ETTh1.csv", tmp, None, 5)

    def test_a_download_cut_short_too_long_or_redirected_off_https_stores_nothing(self):
        """Sweep S-081, S-142: a cut file was hashed and pinned; an endless body filled the disk."""
        import io

        class Answer(io.BytesIO):
            def __init__(self, body, length=None, arrived="https://example.org/ETTh1.csv"):
                super().__init__(body)
                self.headers = {} if length is None else {"Content-Length": str(length)}
                self._arrived = arrived

            def geturl(self):
                return self._arrived

        cases = {"ended at 4 of the 9 bytes": Answer(b"date", 9),
                 "is over 3 bytes": Answer(b"date,HUFL"),
                 "redirected off https": Answer(b"date", 4, arrived="http://example.org/ETTh1.csv")}
        for said, answer in cases.items():
            with self.subTest(said), temp_home() as tmp, \
                    mock.patch.object(fetch.urllib.request, "urlopen", return_value=answer), \
                    mock.patch.object(fetch.received, "__defaults__", (3 if "over" in said else fetch.MAX_BYTES,)):
                with self.assertRaises(ValueError) as raised:
                    fetch._download("https://example.org/ETTh1.csv", tmp, None, 5)
                self.assertIn(said, str(raised.exception))
                self.assertFalse((Path(tmp) / "bronze").exists())
        with temp_home() as tmp, mock.patch.object(fetch.urllib.request, "urlopen", return_value=Answer(b"date", 4)):
            _, _, size = fetch._download("https://example.org/ETTh1.csv", tmp, None, 5)
        self.assertEqual(size, 4)

    def test_bronze_layer_is_content_addressed_and_never_overwritten(self):
        with temp_home() as tmp:
            source = Path(tmp) / "ETTh1.csv"
            source.write_text("date,OT\n", encoding="utf-8")
            first, digest = fetch.store_bronze(tmp, source)
            second, _ = fetch.store_bronze(tmp, source)
            self.assertEqual(first, second)
            self.assertIn(digest, first.as_posix())
            first.write_text("corrupted", encoding="utf-8")
            with self.assertRaises(fetch.HashMismatch):
                fetch.store_bronze(tmp, source)

    def test_a_copy_cut_short_leaves_no_object_and_the_next_one_stores_it(self):
        """Sweep S-080: a truncated file stayed under the hash and every later store was refused."""
        with temp_home() as tmp:
            source = Path(tmp) / "ETTh1.csv"
            source.write_text("date,OT\n" * 50, encoding="utf-8")

            def cut_short(origin, target):
                Path(target).write_text("date,", encoding="utf-8")
                raise KeyboardInterrupt

            with mock.patch.object(fetch.shutil, "copyfile", cut_short), self.assertRaises(KeyboardInterrupt):
                fetch.store_bronze(tmp, source)
            self.assertEqual([path for path in (Path(tmp) / "bronze").rglob("*") if path.is_file()], [])
            stored, digest = fetch.store_bronze(tmp, source)
            self.assertEqual(sha256_file(stored), digest)


if __name__ == "__main__":
    unittest.main()
