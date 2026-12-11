"""The UI's own tests, run from the one gate.

app.js has no test of its own and never has: 2,242 lines of browser
JavaScript that the Python suite cannot see. The polling module is the first
piece extracted with tests, and this runs them, so a change that breaks them
fails here rather than in a reviewer's browser three seconds after they typed
something.
"""
from __future__ import annotations

import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUITE = ROOT / "tests" / "js"


class TheJavaScriptTestsPass(unittest.TestCase):
    def test_node_runs_them(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed; the UI tests need it")
        files = sorted(str(p) for p in SUITE.glob("*.test.mjs"))
        self.assertTrue(files, "no JavaScript tests found")
        result = subprocess.run([node, "--test", *files], cwd=ROOT,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0,
                         f"node --test failed:\n{result.stdout}\n{result.stderr}")


class TheModulesAreServable(unittest.TestCase):
    def test_every_module_matches_the_route_that_serves_it(self) -> None:
        """The server matches /static/js/<name>.js rather than joining a path."""
        from kherad.interfaces.http.server import _MODULE_PATH
        modules = sorted((ROOT / "ui" / "js").rglob("*.js"))
        self.assertTrue(modules)
        for module in modules:
            with self.subTest(module=module.name):
                relative = module.relative_to(ROOT / "ui" / "js").as_posix()
                self.assertTrue(_MODULE_PATH.fullmatch(f"/static/js/{relative}"), relative)

    def test_the_route_refuses_a_path_that_is_not_one(self) -> None:
        from kherad.interfaces.http.server import _MODULE_PATH
        for path in ("/static/js/../app.js", "/static/js/sub/dir.js", "/static/js/x.css", "/static/js/pages/../x.js",
                     "/static/js/", "/static/js/../../etc/passwd"):
            with self.subTest(path=path):
                self.assertIsNone(_MODULE_PATH.fullmatch(path))


if __name__ == "__main__":
    unittest.main()


class NothingAsksThroughABlockedDialog(unittest.TestCase):
    """window.prompt and window.confirm are not available everywhere.

    A sandboxed iframe blocks them, and so does an embedded browser -- a
    desktop app's web view, an editor's preview pane, anything reached through
    a port forward. Blocked, they do not raise where a reviewer can see it:
    they return undefined, and the handler reads that as a cancelled question.
    Re-run and Reset silently did nothing. ui/js/components/dialog.js asks in
    the page instead, and this keeps the old calls from coming back.
    """

    def test_no_module_calls_prompt_or_confirm(self) -> None:
        import re

        call = re.compile(r"(?<![\w.])(prompt|confirm)\s*\(")
        for module in sorted((ROOT / "ui" / "js").rglob("*.js")):
            source = module.read_text(encoding="utf-8")
            # askConfirm is ours; the pattern already refuses a dotted call.
            found = [m.group(1) for m in call.finditer(source)]
            with self.subTest(module=module.relative_to(ROOT).as_posix()):
                self.assertEqual(found, [], f"use askText/askConfirm from components/dialog.js instead of {found}")


class EveryModuleParsesAndResolves(unittest.TestCase):
    """A browser reports a bad import as a blank page; this reports it here."""

    def test_each_module_parses_as_an_es_module(self) -> None:
        node = shutil.which("node")
        if node is None:
            self.skipTest("node is not installed")
        for module in sorted((ROOT / "ui" / "js").rglob("*.js")):
            with self.subTest(module=module.relative_to(ROOT).as_posix()):
                result = subprocess.run([node, "--input-type=module", "--check"],
                                        input=module.read_text(encoding="utf-8"),
                                        capture_output=True, text=True, timeout=30)
                self.assertEqual(result.returncode, 0, result.stderr)

    def test_every_import_names_a_file_that_exists(self) -> None:
        import re
        for module in sorted((ROOT / "ui" / "js").rglob("*.js")):
            for spec in re.findall(r'^import .* from "([^"]+)";', module.read_text(encoding="utf-8"), re.M):
                with self.subTest(module=module.name, imports=spec):
                    target = (module.parent / spec).resolve() if spec.startswith(".") else ROOT / "ui" / spec.lstrip("/").removeprefix("static/")
                    self.assertTrue(target.is_file(), f"{module.name} imports {spec}, which is not a file")
