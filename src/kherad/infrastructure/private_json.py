"""A JSON file only its owner can read, replaced whole on every write.

For the workspace's accounts and its remembered logins: a crash mid-write leaves
the old file or the new one, never half of each, and the file is mode 600 from
the moment it exists rather than chmod-ed after the content is already there.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def read_private_json(path: Path) -> dict[str, Any] | None:
    """The file's object, or None where there is no file."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def write_private_json(path: Path, data: dict[str, Any] | None) -> None:
    """Replace the file with ``data``; None removes it."""
    path = Path(path)
    if data is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}-", suffix=".json")
    try:
        # mkstemp already creates the file readable by its owner alone; this
        # says so again where the system can. Windows has no fchmod before
        # Python 3.13, and there the file's ACL is the user's profile's.
        if hasattr(os, "fchmod"):
            os.fchmod(handle, 0o600)
        with os.fdopen(handle, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise
