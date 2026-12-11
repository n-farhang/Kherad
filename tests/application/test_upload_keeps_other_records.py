"""Supplying one report's paper must not delete another report's.

Stored files are named for the record key, and a DOI may continue another DOI
after a dot: a Cochrane review and its update differ by ``.pub2``. The clean-up
before a new copy is written matched ``<key>.*``, which is both of them.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from kherad.application.service.decisions import _other_copies

SUFFIXES = {".pdf", ".txt", ".html", ".xml"}
KEY = "10.1002_14651858.cd001234"


class OnlyThisRecordsFilesAreReplaced(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)

    def _write(self, *names: str) -> None:
        for name in names:
            (self.directory / name).write_bytes(b"x")

    def test_a_key_that_continues_this_one_after_a_dot_is_another_record(self):
        self._write(f"{KEY}.pub2.pdf", f"{KEY}.pub2.md", f"{KEY}.pub2.txt")
        self.assertEqual(_other_copies(self.directory, KEY, SUFFIXES), [])

    def test_this_records_copies_and_what_was_read_from_them_are_found(self):
        own = [f"{KEY}.pdf", f"{KEY}.md", f"{KEY}.ocr.md", f"{KEY}.visual.md", f"{KEY}.html", f"{KEY}.html.md", f"{KEY}.txt"]
        self._write(*own, f"{KEY}.pub2.pdf")
        self.assertEqual(sorted(path.name for path in _other_copies(self.directory, KEY, SUFFIXES)), sorted(own))


if __name__ == "__main__":
    unittest.main()
