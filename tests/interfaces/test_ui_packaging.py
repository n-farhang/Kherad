"""An installed package serves its page, not only its API.

The UI lives outside the package; setup.py copies it into the wheel as
kherad/ui. Building a wheel needs the network for its build environment, so
these check the two halves that make it work: the server looks where the wheel
puts the UI, and the sdist a wheel is built from carries it.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from kherad.interfaces.http.server import default_ui_dir

ROOT = Path(__file__).resolve().parents[2]


INSTALLED = "lib/python3.12/site-packages"


def layout(root: Path, package_parent: str, *ui_dirs: str) -> Path:
    """Where server.py would be under ``package_parent``, with index.html in each named directory."""
    here = root / package_parent / "kherad" / "interfaces" / "http" / "server.py"
    here.parent.mkdir(parents=True)
    for name in ui_dirs:
        (root / name).mkdir(parents=True)
        (root / name / "index.html").write_text("<!doctype html>")
    return here


class FindingTheUI(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        environ = {k: v for k, v in os.environ.items() if k != "KHERAD_UI_DIR"}
        patcher = mock.patch.dict(os.environ, environ, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_an_installed_wheel_serves_the_copy_it_carries(self):
        here = layout(self.tmp, INSTALLED, f"{INSTALLED}/kherad/ui")
        self.assertEqual(default_ui_dir(here), self.tmp / INSTALLED / "kherad" / "ui")

    def test_a_checkout_serves_its_own_ui_first(self):
        # A stale build copy under src/ must not shadow the ui/ being edited.
        here = layout(self.tmp, "src", "src/kherad/ui", "ui")
        self.assertEqual(default_ui_dir(here), self.tmp / "ui")

    def test_the_environment_wins_and_nothing_found_is_none(self):
        here = layout(self.tmp, INSTALLED)
        self.assertIsNone(default_ui_dir(here))
        with mock.patch.dict(os.environ, {"KHERAD_UI_DIR": "/srv/ui"}):
            self.assertEqual(default_ui_dir(here), Path("/srv/ui"))


class TheBuildCarriesTheUI(unittest.TestCase):
    def test_the_sdist_includes_the_ui_and_the_build_copies_it(self):
        self.assertIn("graft ui", (ROOT / "MANIFEST.in").read_text())
        setup = (ROOT / "setup.py").read_text()
        self.assertIn('"kherad" / "ui"', setup)
        self.assertIn("cmdclass", setup)


if __name__ == "__main__":
    unittest.main()
