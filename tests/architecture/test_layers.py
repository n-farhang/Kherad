"""A layer imports only from the layers below it, and nothing imports the UI.

The five layers are the answer to thirteen import cycles. A cycle
cannot come back while this holds, because every edge points down.
"""
from __future__ import annotations

import ast
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "kherad"

#: Top to bottom. A module may import from its own layer or any layer later
#: in this list; never from an earlier one. The domain is last: it imports
#: nothing above it, and infrastructure implements what the domain declares.
LAYERS = ("interfaces", "application", "agents", "infrastructure", "domain")


def layer_of(module: str) -> str | None:
    parts = module.split(".")
    return parts[1] if len(parts) > 1 and parts[0] == "kherad" and parts[1] in LAYERS else None


def edges() -> list[tuple[str, str, str]]:
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        module = ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts)
        source = layer_of(module)
        if source is None:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.ImportFrom) and node.module:
                targets = [node.module]
            elif isinstance(node, ast.Import):
                targets = [alias.name for alias in node.names]
            for target in targets:
                found.append((module, source, target))
    return found


class TheDependenciesPointDown(unittest.TestCase):
    def test_no_layer_imports_a_layer_above_it(self) -> None:
        upward = []
        for module, source, target in edges():
            target_layer = layer_of(target)
            if target_layer and LAYERS.index(target_layer) < LAYERS.index(source):
                upward.append(f"{module} ({source}) -> {target} ({target_layer})")
        self.assertEqual(sorted(set(upward)), [], "imports pointing up a layer")

    def test_nothing_in_the_package_imports_the_ui(self) -> None:
        offenders = [module for module, _source, target in edges()
                     if target == "ui" or target.startswith("ui.") or ".ui." in f".{target}."]
        self.assertEqual(offenders, [])

    def test_every_module_is_in_a_layer(self) -> None:
        """A module at the package root is a module nobody placed."""
        loose = sorted(p.name for p in PACKAGE.iterdir() if p.suffix == ".py" and p.name != "__init__.py")
        self.assertEqual(loose, [], "modules outside every layer")


if __name__ == "__main__":
    unittest.main()
