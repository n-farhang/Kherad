"""No function in the package over 120 lines.

Phase 3's exit criterion, enforced rather than inspected. A long function is
not a style problem here: derive_workflow was 408 lines and phase_table 260,
and both were long because they did several things whose order mattered and
which nothing could test apart.

Three are still over, each waiting on the phase that owns it. They are listed
with their current length, so they cannot quietly grow either.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "kherad"
LIMIT = 120

#: name -> (current length, the phase that will split it). Update only by
#: making one shorter, never by making room.
#: Empty: the last entry, create_server at 275 lines, became 50 when its handler
#: class moved to module level and read its state from the server.
KNOWN_LONG: dict[str, tuple[int, str]] = {}


def functions() -> dict[str, int]:
    found: dict[str, int] = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                found[f"{path.relative_to(PACKAGE)}:{node.name}"] = node.end_lineno - node.lineno + 1
    return found


class NothingIsTooLong(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self.lengths = functions()

    def test_no_new_function_is_over_the_limit(self) -> None:
        over = {name: n for name, n in self.lengths.items() if n > LIMIT and name not in KNOWN_LONG}
        self.assertEqual(over, {}, f"functions over {LIMIT} lines; split them or say which phase will")

    def test_the_known_long_ones_have_not_grown(self) -> None:
        grew = {name: (n, KNOWN_LONG[name][0]) for name, n in self.lengths.items()
                if name in KNOWN_LONG and n > KNOWN_LONG[name][0]}
        self.assertEqual(grew, {}, "a function that is already too long got longer")

    def test_the_list_does_not_outlive_its_entries(self) -> None:
        """A function that has been split or shortened leaves the list."""
        stale = [name for name, (recorded, _phase) in KNOWN_LONG.items()
                 if self.lengths.get(name, 0) < recorded]
        self.assertEqual(stale, [], "shorter than recorded now: update or remove the entry")

    def test_the_functions_this_phase_split_are_under_the_limit(self) -> None:
        for name in ("domain/derivations/workflow.py:derive_workflow", "application/orchestration/table.py:phase_table",
                     "application/orchestration/table.py:phase_row", "application/orchestration/table.py:initial_status",
                     "application/service/__init__.py:search_metadata"):
            with self.subTest(function=name):
                self.assertLessEqual(self.lengths[name], LIMIT)


if __name__ == "__main__":
    unittest.main()
