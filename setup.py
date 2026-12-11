"""Put the workspace UI in the wheel, as data beside the package.

Everything else about the build is in pyproject.toml. The UI lives in ui/, at
the repository root and outside the package, and nothing in kherad imports it.
A checkout serves it from there; an installed package has no checkout, so
without this a `pip install kherad` served the API with no page. The copy is
made into the build directory only, never into src/, and an editable install
skips it because the checkout's ui/ is found first.
"""
from __future__ import annotations

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

UI = Path(__file__).resolve().parent / "ui"


class BuildWithUI(build_py):
    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False):
            return
        if not (UI / "index.html").is_file():
            # A wheel without its page is the defect this file exists to prevent.
            raise SystemExit(f"cannot build: the workspace UI is missing ({UI / 'index.html'})")
        shutil.copytree(UI, Path(self.build_lib) / "kherad" / "ui", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("README.md"))


setup(cmdclass={"build_py": BuildWithUI})
