"""The CLI starts.

Every command module is imported by ``main`` before a single argument is
parsed, so one stale import there takes down every command including ``serve``
-- and nothing else in the suite imports these modules, which is how
``kherad.automation`` survived being moved to ``kherad.application`` and
broke the workspace at start-up rather than in a test.
"""
from __future__ import annotations

import importlib
import pkgutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

CLI_COMMANDS = ("init", "state", "auto", "live", "serve", "user", "doctor")


class TheCommandModulesImport(unittest.TestCase):
    def test_every_command_module_imports(self) -> None:
        for name in CLI_COMMANDS:
            with self.subTest(command=name):
                module = importlib.import_module(f"kherad.interfaces.cli.{name}")
                self.assertTrue(hasattr(module, f"cmd_{name}"), f"cmd_{name} is missing")

    def test_no_module_under_the_package_fails_to_import(self) -> None:
        """A move that leaves an import behind fails here, not at start-up."""
        import kherad

        skip = {"kherad.infrastructure.llm"}  # lazy re-exports by design
        for info in pkgutil.walk_packages(kherad.__path__, prefix="kherad."):
            if info.name in skip:
                continue
            with self.subTest(module=info.name):
                importlib.import_module(info.name)


class TheCliRuns(unittest.TestCase):
    def test_help_exits_cleanly(self) -> None:
        """``--help`` runs main(), which imports all five command modules."""
        result = subprocess.run(
            [sys.executable, "-m", "kherad.interfaces.cli", "--help"],
            cwd=ROOT, capture_output=True, text=True, timeout=120,
            env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(SRC), "HOME": str(ROOT)},
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for command in CLI_COMMANDS:
            self.assertIn(command, result.stdout)


class TheDataDirectoryFollowsTheEnvironment(unittest.TestCase):
    """In the container KHERAD_DATA_DIR is /data/reviews; `kherad user add` run
    there without --data-dir must write where the server reads."""

    def test_kherad_data_dir_is_the_default_and_the_flag_still_wins(self) -> None:
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(SRC), "HOME": tmp, "KHERAD_DATA_DIR": tmp}
            listed = subprocess.run([sys.executable, "-m", "kherad.interfaces.cli", "user", "list"],
                                    cwd=tmp, capture_output=True, text=True, timeout=120, env=env)
            self.assertEqual(listed.returncode, 0, listed.stderr)
            from kherad.infrastructure.accounts import AccountStore
            AccountStore.for_data_dir(tmp).add("ada", "123456")
            listed = subprocess.run([sys.executable, "-m", "kherad.interfaces.cli", "user", "list"],
                                    cwd=tmp, capture_output=True, text=True, timeout=120, env=env)
            self.assertIn("ada", listed.stdout, "read from KHERAD_DATA_DIR, not ./data/reviews")
            elsewhere = subprocess.run([sys.executable, "-m", "kherad.interfaces.cli", "--data-dir", tmp + "/other",
                                        "user", "list"], cwd=tmp, capture_output=True, text=True, timeout=120, env=env)
            self.assertIn("no accounts", elsewhere.stdout)


class PlaceholdersAreAnnouncedOnStart(unittest.TestCase):
    """No model configured is said when a run starts, not only at sign-off."""

    def _warn(self, orchestrator: object) -> tuple[bool, str]:
        import contextlib
        import io

        from kherad.interfaces.cli import warn_if_placeholders

        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            warned = warn_if_placeholders(orchestrator)
        return warned, err.getvalue()

    def test_a_placeholder_orchestrator_is_announced(self) -> None:
        from types import SimpleNamespace

        warned, said = self._warn(SimpleNamespace(heuristic_evaluators=True))
        self.assertTrue(warned)
        self.assertIn("rule-based stand-ins", said)
        self.assertIn("KHERAD_LLM_MODEL", said)

    def test_a_model_backed_orchestrator_is_not(self) -> None:
        from types import SimpleNamespace

        self.assertEqual(self._warn(SimpleNamespace(heuristic_evaluators=False)), (False, ""))
        self.assertEqual(self._warn(None), (False, ""))


if __name__ == "__main__":
    unittest.main()
