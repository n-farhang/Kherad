"""Print the persisted state document."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.cli import paths


def cmd_state(args: argparse.Namespace) -> None:
    _, database = paths(Path(args.data_dir), args.review_id)
    store = ReviewStateStore(database)
    print(json.dumps(store.get_state(args.review_id), indent=2, sort_keys=True))
