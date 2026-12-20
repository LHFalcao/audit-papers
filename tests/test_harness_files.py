"""Files in a folder that untrusted code wrote: read and written without following it anywhere."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from auditpapers.security import untrusted_files
from auditpapers.security.untrusted_files import UnsafeFile, read_plain, write_new


@unittest.skipIf(os.name == "nt", "links and FIFOs as a POSIX container leaves them")
class ReadPlain(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.folder = self.base / "out"
        self.folder.mkdir()
        self.outside = self.base / "outside.txt"
        self.outside.write_bytes(b"not the job's")

    def test_a_plain_file_is_read_whole(self):
        (self.folder / "a.txt").write_bytes(b"x" * 10)
        self.assertEqual(read_plain(self.folder, "a.txt", limit=10), b"x" * 10)

    def test_nothing_of_that_name_is_not_found(self):
        with self.assertRaises(FileNotFoundError):
            read_plain(self.folder, "a.txt", limit=10)

    def test_links_fifos_and_folders_are_refused(self):
        made = {
            "absolute link": lambda path: path.symlink_to(self.outside),
            "relative link": lambda path: path.symlink_to(Path("..") / "outside.txt"),
            "dangling link": lambda path: path.symlink_to(self.base / "nothing"),
            "link to a device": lambda path: path.symlink_to("/dev/zero"),
            "fifo": os.mkfifo,
            "folder": Path.mkdir,
        }
        for kind, make in made.items():
            with self.subTest(kind):
                path = self.folder / kind.replace(" ", "-")
                make(path)
                with self.assertRaises(UnsafeFile):
                    read_plain(self.folder, path.name, limit=1 << 20)

    def test_a_file_over_the_limit_is_refused(self):
        (self.folder / "a.txt").write_bytes(b"x" * 11)
        with self.assertRaises(UnsafeFile):
            read_plain(self.folder, "a.txt", limit=10)

    def test_a_name_that_is_a_path_is_refused(self):
        for name in ("../outside.txt", "sub/a.txt", "", "..", "."):
            with self.subTest(name), self.assertRaises(ValueError):
                read_plain(self.folder, name, limit=10)

    def test_a_file_swapped_for_a_link_after_the_look_is_not_followed(self):
        (self.folder / "a.txt").symlink_to(self.outside)
        looked = os.lstat(self.outside)                     # what a plain file looked like
        with mock.patch.object(untrusted_files.os, "lstat", return_value=looked), \
                self.assertRaises(UnsafeFile):
            read_plain(self.folder, "a.txt", limit=100)

    def test_a_file_swapped_for_another_after_the_look_is_refused(self):
        (self.folder / "a.txt").write_bytes(b"swapped in")
        looked = os.lstat(self.outside)
        with mock.patch.object(untrusted_files.os, "lstat", return_value=looked), \
                self.assertRaises(UnsafeFile):
            read_plain(self.folder, "a.txt", limit=100)


@unittest.skipIf(os.name == "nt", "links as a POSIX container leaves them")
class WriteNew(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.folder = self.base / "out"
        self.folder.mkdir()

    def test_a_new_file_is_written(self):
        write_new(self.folder, "note.json", b"{}")
        self.assertEqual((self.folder / "note.json").read_bytes(), b"{}")

    def test_a_dangling_link_is_removed_and_its_target_never_made(self):
        target = self.base / "made-by-the-host.sh"
        (self.folder / "note.json").symlink_to(Path("..") / target.name)
        write_new(self.folder, "note.json", b"{}")
        self.assertFalse(target.exists())
        self.assertFalse((self.folder / "note.json").is_symlink())
        self.assertEqual((self.folder / "note.json").read_bytes(), b"{}")

    def test_a_link_to_a_file_leaves_that_file_as_it_was(self):
        target = self.base / "kept.txt"
        target.write_bytes(b"the owner's")
        (self.folder / "note.json").symlink_to(target)
        write_new(self.folder, "note.json", b"{}")
        self.assertEqual(target.read_bytes(), b"the owner's")

    def test_a_file_already_there_is_replaced_and_a_folder_is_not(self):
        (self.folder / "note.json").write_bytes(b"old")
        write_new(self.folder, "note.json", b"new")
        self.assertEqual((self.folder / "note.json").read_bytes(), b"new")
        (self.folder / "dir.json").mkdir()
        with self.assertRaises(OSError):
            write_new(self.folder, "dir.json", b"{}")


if __name__ == "__main__":
    unittest.main()
