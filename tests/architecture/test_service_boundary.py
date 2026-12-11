"""The review service's underscore members are its package's, not its callers'.

``HumanReviewService`` is the facade the HTTP layer and the CLI call. Its work
is split across the modules of ``application/service``, which reach the
machinery they share -- the state, the write lock, the event ids, the run
thread -- through the service's underscore members. That is the package's
own surface. A caller outside it that used one would be bound to how the
service is built rather than to what it offers.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "kherad"
SERVICE = PACKAGE / "application" / "service"


def _names_a_service(node: ast.expr) -> bool:
    """``service``, ``review_service``, ``self.service``: what the code calls a review service."""
    name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""
    return name == "service" or name.endswith("_service")


class OnlyTheServicePackageUsesItsInternals(unittest.TestCase):
    def test_no_module_outside_the_package_reaches_an_underscore_member(self) -> None:
        for path in sorted(PACKAGE.rglob("*.py")):
            if SERVICE in path.parents:
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if (isinstance(node, ast.Attribute) and node.attr.startswith("_")
                        and not node.attr.startswith("__") and _names_a_service(node.value)):
                    with self.subTest(at=f"{path.relative_to(PACKAGE).as_posix()}:{node.lineno}"):
                        self.fail(f"{ast.unparse(node)}: call a public method of the service, or add one")

    def test_the_check_sees_the_spellings_the_code_uses(self) -> None:
        for source in ("service._state()", "self.service._busy()", "review_service._exclusive()"):
            attribute = ast.parse(source).body[0].value.func
            self.assertTrue(_names_a_service(attribute.value), source)
        self.assertFalse(_names_a_service(ast.parse("self._services").body[0].value.value))


if __name__ == "__main__":
    unittest.main()
