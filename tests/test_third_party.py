"""Third-party code: a pinned commit, a permissive licence, only the files that are used."""

import json
import shutil
import unittest
import zipfile
from pathlib import Path

import yaml
from _util import ROOT, temp_home

from auditpapers import third_party
from auditpapers.contracts import errors_for
from auditpapers.data.fetch import HashMismatch

COMMIT = "a" * 40
MANIFEST = {
    "name": "somemodel", "purpose": "a baseline",
    "origin": {"repository": "https://github.com/someone/somemodel", "commit": COMMIT},
    "license": {"spdx": "MIT", "file": "LICENSE"},
    "used_files": ["LICENSE", "pkg/models/model.py", "pkg/layers/block.py"],
    "import_root": "pkg",
}
FILES = {"LICENSE": "MIT License\n", "pkg/models/model.py": "from layers.block import Block\n",
         "pkg/layers/block.py": "class Block: pass\n", "pkg/unused.py": "print('not shipped')\n",
         "README.md": "# somemodel\n"}


class Archive:
    """Stands for GitHub: writes the archive of the commit and counts the downloads."""

    def __init__(self, files=None, top=f"somemodel-{COMMIT}"):
        self.files, self.top, self.urls = dict(files or FILES), top, []

    def __call__(self, url, target):
        self.urls.append(url)
        with zipfile.ZipFile(target, "w") as packed:
            for name, text in self.files.items():
                packed.writestr(f"{self.top}/{name}", text)


class Pinned(unittest.TestCase):
    def setUp(self):
        self._tmp = temp_home()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.home = self.root / "var"
        self.path = self.root / "third_party" / "somemodel" / "manifest.yaml"
        self.path.parent.mkdir(parents=True)
        self.path.write_text(yaml.safe_dump(MANIFEST), encoding="utf-8")
        self.lock = self.path.with_name(third_party.LOCK)

    def test_the_first_fetch_pins_every_file_used_and_the_second_downloads_nothing(self):
        github = Archive()
        first = third_party.fetch(self.path, self.home, download=github)
        self.assertEqual(github.urls, [f"https://github.com/someone/somemodel/archive/{COMMIT}.zip"])
        self.assertTrue(first["pinned_now"])
        lock = json.loads(self.lock.read_text(encoding="utf-8"))
        self.assertEqual((lock["commit"], sorted(lock["files"])), (COMMIT, sorted(MANIFEST["used_files"])))
        again = third_party.fetch(self.path, self.home, download=github)
        self.assertEqual((again["pinned_now"], len(github.urls), again["files"]), (False, 1, first["files"]))

    def test_a_file_that_differs_from_the_pinned_one_is_refused(self):
        third_party.fetch(self.path, self.home, download=Archive())
        shutil.rmtree(self.home)
        changed = Archive({**FILES, "pkg/layers/block.py": "class Block: backdoor = True\n"})
        with self.assertRaisesRegex(HashMismatch, "pkg/layers/block.py"):
            third_party.fetch(self.path, self.home, download=changed)

    def test_the_same_files_in_an_archive_built_differently_are_accepted(self):
        third_party.fetch(self.path, self.home, download=Archive())
        shutil.rmtree(self.home)
        rebuilt = Archive({**FILES, "README.md": "# somemodel, archive rebuilt by the host\n"})
        self.assertFalse(third_party.fetch(self.path, self.home, download=rebuilt)["pinned_now"])

    def test_an_archive_built_differently_is_found_again_and_not_downloaded_twice(self):
        """Final review R-1018: an archive stored under a hash other than the lock's was never looked up again."""
        third_party.fetch(self.path, self.home, download=Archive())
        shutil.rmtree(self.home)
        rebuilt = Archive({**FILES, "README.md": "# somemodel, archive rebuilt by the host\n"})
        third_party.fetch(self.path, self.home, download=rebuilt)
        third_party.fetch(self.path, self.home, download=rebuilt)
        self.assertEqual(len(rebuilt.urls), 1)

    def test_a_new_commit_is_not_taken_under_the_old_lock(self):
        third_party.fetch(self.path, self.home, download=Archive())
        moved = dict(MANIFEST, origin=dict(MANIFEST["origin"], commit="b" * 40))
        self.path.write_text(yaml.safe_dump(moved), encoding="utf-8")
        with self.assertRaisesRegex(third_party.ThirdPartyError, "another commit"):
            third_party.fetch(self.path, self.home, download=Archive(top="somemodel-" + "b" * 40))

    def test_a_lock_that_is_not_the_object_this_code_writes_is_refused_and_nothing_is_pinned_again(self):
        """Final review R-0099: a lock without one of its keys was a KeyError, and an empty one (`{}`, `[]`)
        counted as no lock, so the code was silently pinned again."""
        third_party.fetch(self.path, self.home, download=Archive())
        written = json.loads(self.lock.read_text(encoding="utf-8"))
        damaged = ["{", "[]", "{}", "null", json.dumps({k: v for k, v in written.items() if k != "files"}),
                   json.dumps({k: v for k, v in written.items() if k != "archive_sha256"}),
                   json.dumps(dict(written, files=[]))]
        for text in damaged:
            with self.subTest(text=text[:40]):
                self.lock.write_text(text, encoding="utf-8")
                github = Archive()
                with self.assertRaisesRegex(third_party.ThirdPartyError, "manifest.lock.json is not a lock file"):
                    third_party.fetch(self.path, self.home, download=github)
                self.assertEqual((github.urls, self.lock.read_text(encoding="utf-8")), ([], text))

    def test_what_is_not_the_expected_archive_is_refused(self):
        for github in (Archive({k: v for k, v in FILES.items() if k != "pkg/layers/block.py"}),
                       lambda url, target: Path(target).write_text("<html>Sign in</html>", encoding="utf-8")):
            with self.assertRaises(third_party.ThirdPartyError):
                third_party.fetch(self.path, self.home, download=github)
        self.assertFalse(self.lock.exists())

    def test_only_the_files_used_are_unpacked_where_the_imports_expect_them(self):
        written = third_party.unpack(self.path, self.home, self.root / "job" / "code", download=Archive())
        target = self.root / "job" / "code" / "somemodel"
        found = sorted(p.relative_to(target).as_posix() for p in target.rglob("*") if p.is_file())
        self.assertEqual(found, ["LICENSE", "ORIGIN.json", "layers/block.py", "models/model.py"])
        self.assertEqual(sorted(written), ["LICENSE", "layers/block.py", "models/model.py"])
        origin = json.loads((target / "ORIGIN.json").read_text(encoding="utf-8"))
        self.assertEqual((origin["commit"], origin["license"]), (COMMIT, "MIT"))

    def test_two_used_files_that_would_land_on_one_place_are_refused_before_anything_is_fetched(self):
        """Final review R-1019: a file outside the import root goes to the top by its name, so one silently replaced another."""
        flat = {k: v for k, v in MANIFEST.items() if k != "import_root"}
        flat["used_files"] = ["LICENSE", "a/__init__.py", "b/__init__.py"]
        self.path.write_text(yaml.safe_dump(flat), encoding="utf-8")
        github = Archive({"LICENSE": "MIT License\n", "a/__init__.py": "A = 1\n", "b/__init__.py": "B = 2\n"})
        with self.assertRaisesRegex(third_party.ThirdPartyError, "__init__.py"):
            third_party.unpack(self.path, self.home, self.root / "job" / "code", download=github)
        self.assertEqual((github.urls, (self.root / "job").exists()), ([], False))

    def test_the_manifest_takes_permissive_licences_and_github_at_a_full_commit_only(self):
        self.assertEqual(errors_for("third_party_manifest", MANIFEST), [])
        bad = (dict(MANIFEST, license={"spdx": "GPL-3.0", "file": "LICENSE"}),
               dict(MANIFEST, origin={"repository": "https://github.com/someone/somemodel", "commit": "main"}),
               dict(MANIFEST, origin={"repository": "https://example.org/x/y", "commit": COMMIT}),
               dict(MANIFEST, used_files=["../outside.py"]),
               {k: v for k, v in MANIFEST.items() if k != "license"})
        for manifest in bad:
            self.assertTrue(errors_for("third_party_manifest", manifest))
        without_licence = dict(MANIFEST, used_files=["pkg/models/model.py"])
        self.path.write_text(yaml.safe_dump(without_licence), encoding="utf-8")
        with self.assertRaisesRegex(third_party.ThirdPartyError, "licence file"):
            third_party.fetch(self.path, self.home, download=Archive())

    def test_a_manifest_whose_licence_file_is_not_used_is_refused_when_loaded_before_any_download(self):
        """Final review R-0123: the rule reads two fields of the manifest, yet was asked only after the archive was downloaded and opened."""
        self.path.write_text(yaml.safe_dump(dict(MANIFEST, used_files=["pkg/models/model.py"])), encoding="utf-8")
        with self.assertRaisesRegex(third_party.ThirdPartyError, "licence file"):
            third_party.load(self.path)
        github = Archive()
        with self.assertRaisesRegex(third_party.ThirdPartyError, "licence file"):
            third_party.fetch(self.path, self.home, download=github)
        self.assertEqual(github.urls, [])

    def test_downloads_come_from_github_over_https(self):
        for url, expected in {"https://github.com/a/b/archive/x.zip": True,
                              "https://codeload.github.com/a/b/zip/x": True,
                              "http://github.com/a/b/archive/x.zip": False,
                              "https://github.com.example.org/a/b": False}.items():
            self.assertEqual(third_party._from_github(url), expected, url)

    def test_an_archive_shorter_than_github_announced_is_refused_before_it_is_kept(self):
        """Final review R-0122: this copy of the download loop lacked the check S-142 added to the others."""
        import io
        from types import MappingProxyType
        from unittest import mock

        class Short(io.BytesIO):
            headers = MappingProxyType({"Content-Length": "5000"})

            def geturl(self):
                return "https://codeload.github.com/a/b/zip/x"

        target = self.root / "archive.zip"
        with mock.patch.object(third_party.urllib.request, "urlopen", lambda request, timeout: Short(b"PK cut")), \
                self.assertRaisesRegex(third_party.ThirdPartyError, "ended at 6 of the 5000 bytes announced"):
            third_party._http_download("https://github.com/a/b/archive/x.zip", target)

    def test_the_manifest_of_the_repository_is_valid_and_names_its_licence(self):
        manifest = third_party.load(ROOT / "third_party" / "patchtst" / "manifest.yaml")
        self.assertEqual((manifest["license"]["spdx"], len(manifest["origin"]["commit"])), ("Apache-2.0", 40))
        self.assertIn(manifest["license"]["file"], manifest["used_files"])


if __name__ == "__main__":
    unittest.main()
