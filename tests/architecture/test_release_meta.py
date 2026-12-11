"""What a release says about itself agrees: the version, its changelog, and what an environment records.

There is no CI and no release workflow, so a version bumped without a
changelog entry, or a changelog written for a version that was never set,
reaches a tag unnoticed. It is caught here, at edit time.
"""
from __future__ import annotations

import re
import tomllib
import unittest
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def version() -> str:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]


def sections() -> dict[str, str]:
    """Changelog sections by heading, in file order."""
    parts = re.split(r"^## +(.+?) *$", (ROOT / "docs" / "CHANGELOG.md").read_text(), flags=re.M)
    return {heading: body.strip() for heading, body in zip(parts[1::2], parts[2::2])}


class ReleaseMetadataAgrees(unittest.TestCase):
    def test_the_version_has_a_changelog_section_that_says_something(self):
        self.assertTrue(sections().get(version()), f"CHANGELOG.md has no entries under '## {version()}'")

    def test_the_newest_released_section_is_the_current_version(self):
        """An 'Unreleased' section may sit on top; the first version below it is this one."""
        released = [heading for heading in sections() if heading.lower() != "unreleased"]
        self.assertTrue(released)
        self.assertEqual(released[0], version())

    def test_every_section_heading_is_a_version_or_unreleased(self):
        for heading in sections():
            with self.subTest(heading=heading):
                self.assertRegex(heading, r"^(\d+\.\d+\.\d+([.-]?(a|b|rc)\d+)?|Unreleased)$")

    def test_the_license_is_the_same_wherever_it_is_named(self):
        """pyproject, CITATION.cff and the LICENSE file; a package that says one thing and ships another misleads."""
        declared = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["license"]
        cited = re.search(r"^license: *(\S+)", (ROOT / "CITATION.cff").read_text(), flags=re.M)
        self.assertIsNotNone(cited, "CITATION.cff names no license")
        self.assertEqual(cited.group(1), declared)
        self.assertTrue((ROOT / "LICENSE").read_text().startswith(f"{declared} License"))

    def test_the_installed_version_is_the_one_in_pyproject(self):
        """The run environment records the installed version; a stale install records the wrong one."""
        try:
            installed = metadata.version("kherad")
        except metadata.PackageNotFoundError:
            self.skipTest("kherad is not installed in this environment")
        self.assertEqual(installed, version(), "reinstall the package: pip install -e .")


if __name__ == "__main__":
    unittest.main()
