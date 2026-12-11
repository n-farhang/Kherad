"""Load an evaluation script for a test.

The scripts under ``scripts/evaluation/`` are run as files and import each other
as ``<group>.<module>``, with ``scripts/evaluation`` on the path. Importing this
module puts it there.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parents[2]
EVALUATION = ROOT / "scripts" / "evaluation"
sys.path.insert(0, str(EVALUATION))


def path_of(name: str) -> Path:
    """The file of the evaluation script called ``name``, whichever group holds it."""
    (path,) = EVALUATION.glob(f"*/{name}.py")
    return path


def load(name: str) -> ModuleType:
    """A copy of the script that is this test module's own.

    Several scripts point the others at another benchmark by setting their
    module constants, so a test that shared ``sys.modules`` with another would
    read what that one left behind.
    """
    spec = importlib.util.spec_from_file_location(name, path_of(name))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
