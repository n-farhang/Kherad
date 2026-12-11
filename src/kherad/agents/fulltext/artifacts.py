"""Finding the file a report's full text was saved as.

A retrieval writes an artifact; extraction and risk of bias read it back.
Which file belongs to which report is a lookup, not a decision, and it
was living in the composition root."""
from __future__ import annotations

import re
from pathlib import Path


def artifact_index(directory: Path | None) -> dict[str, Path]:
    """Map record keys to supplied full-text files in ``artifacts/``.

    File names are the record key with ``/`` replaced by ``_`` (the same
    convention ``FullTextRetriever`` uses when copying files), e.g.
    ``10.1000_xyz123.pdf`` or ``12345678.txt``.
    """
    if directory is None:
        return {}
    root = directory / "artifacts"
    if not root.is_dir():
        return {}
    return {path.stem: path for path in sorted(root.iterdir()) if path.is_file()}


class ArtifactResolver:
    """Resolve artifacts lazily so files added after start-up are found."""

    def __init__(self, directory: Path | None) -> None:
        self.directory = directory

    def get(self, record_key: str) -> Path | None:
        index = artifact_index(self.directory)
        return index.get(record_key.replace("/", "_")) or index.get(re.sub(r"[^A-Za-z0-9._-]", "_", record_key))

    # dict-like protocol used by FullTextRetriever
    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None

    def items(self):
        return artifact_index(self.directory).items()
