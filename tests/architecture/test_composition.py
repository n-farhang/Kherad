"""The composition root composes; it does not define.

Phase 6 moved four classes out of it -- two dedup, an artifact resolver, a
synthesis agent -- on the principle that a module which wires everything
together should contain nothing that could be wired. The test is here so the
next class added there fails rather than settles.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "kherad"

#: Every phase of a review that owns a tool. Deliberately not a uniform file
#: set -- see the phase READMEs: screening has a planner rather
#: than an agent because it iterates records, extraction is driven by the
#: full-text agent, and synthesis and reporting are single-tool phases.
PHASE_PACKAGES = ("search", "screening", "fulltext", "extraction", "risk_bias",
                  "synthesis", "reporting")


class TheCompositionRootDefinesNothing(unittest.TestCase):
    def test_it_declares_no_classes(self) -> None:
        tree = ast.parse((PACKAGE / "application" / "composition.py").read_text(encoding="utf-8"))
        classes = [n.name for n in tree.body if isinstance(n, ast.ClassDef)]
        self.assertEqual(classes, ["Evaluators"],
                         "composition.py should wire things together, not define them; "
                         "Evaluators is the one exception, a return type for its own helper")


class EveryPhaseHasATool(unittest.TestCase):
    def test_each_phase_package_has_a_tool_module(self) -> None:
        for name in PHASE_PACKAGES:
            with self.subTest(phase=name):
                self.assertTrue((PACKAGE / "agents" / name / "tool.py").is_file())

    def test_each_tool_satisfies_the_protocol(self) -> None:
        """A Tool has a name and executes an action against state."""
        import importlib
        for name in PHASE_PACKAGES:
            with self.subTest(phase=name):
                module = importlib.import_module(f"kherad.agents.{name}.tool")
                tools = [obj for obj in vars(module).values()
                         if isinstance(obj, type) and obj.__module__ == module.__name__
                         and hasattr(obj, "execute") and hasattr(obj, "name")]
                self.assertTrue(tools, f"{name}/tool.py defines no Tool")
                for tool in tools:
                    # Tool is a plain Protocol, so this checks the shape rather
                    # than the nominal type: a name, and execute(state, action).
                    self.assertTrue(callable(getattr(tool, "execute", None)), f"{tool.__name__}")

    def test_every_phase_package_says_what_it_is(self) -> None:
        for name in PHASE_PACKAGES:
            with self.subTest(phase=name):
                readme = PACKAGE / "agents" / name / "README.md"
                self.assertTrue(readme.is_file(), f"{name}/ has no README.md")
                self.assertGreaterEqual(len(readme.read_text(encoding="utf-8").split()), 15)


if __name__ == "__main__":
    unittest.main()

