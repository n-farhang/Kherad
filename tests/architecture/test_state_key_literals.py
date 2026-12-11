"""No new bare state-key literals.

Phase 2 replaced 830 string literals with constants. 228 survive, every one
of them classified: the same word naming a stage, a phase_table row, a
checkpoint, a gate, an event's target, a tool's name, or a field in an API
response. Those are recorded per file in
``tests/golden/state_key_literals.json``.

This test fails when a file gains a literal it did not have. That is the
guard the migration is worth having: without it the constants are a
convention, and a convention decays one hurried edit at a time.

If you are adding a use of the *word* in one of the other roles -- a new
stage key, a new gate name -- regenerate the baseline deliberately:

    python tests/architecture/test_state_key_literals.py --update

and say in the commit message which role the new literal is. If you are
adding a use of the *state key*, use the constant instead; that is the
whole point.

Two keys are outside this guard. ``status`` is excluded: of its
117 occurrences only 19 read the review's own status, and a count-based
guard over the other 98 would be noise. ``synthesis`` is a phase word as much
as a state key and is migrated with the stage vocabulary, not here.
"""
from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "src" / "kherad"
BASELINE = ROOT / "tests" / "golden" / "state_key_literals.json"


def measure(keys: list[str]) -> dict[str, dict[str, int]]:
    found: dict[str, dict[str, int]] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        if path.name == "keys.py":
            continue
        text = path.read_text(encoding="utf-8")
        for key in keys:
            n = len(re.findall(rf'"{re.escape(key)}"', text))
            if n:
                found.setdefault(key, {})[str(path.relative_to(PACKAGE))] = n
    return found


class NoNewStateKeyLiterals(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        self.current = measure(sorted(self.baseline))

    def test_no_file_gains_a_literal(self) -> None:
        grew = []
        for key, files in self.current.items():
            for name, count in files.items():
                before = self.baseline.get(key, {}).get(name, 0)
                if count > before:
                    grew.append(f'{name}: "{key}" x{count}, was x{before}')
        self.assertEqual(sorted(grew), [], "new bare state-key literals; use the constant")

    def test_the_baseline_does_not_describe_a_file_that_is_gone(self) -> None:
        """A file that lost its last literal should leave the baseline too."""
        stale = [f'{name}: "{key}"'
                 for key, files in self.baseline.items() for name in files
                 if self.current.get(key, {}).get(name, 0) == 0]
        self.assertEqual(sorted(stale), [], "regenerate the baseline: these literals are gone")


def update() -> None:
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    BASELINE.write_text(json.dumps(measure(sorted(baseline)), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print(f"wrote {BASELINE.relative_to(ROOT)}")


if __name__ == "__main__":
    if "--update" in sys.argv:
        update()
    else:
        unittest.main()
