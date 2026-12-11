"""Create a persisted review from a JSON protocol."""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from kherad.domain.config import ReviewConfig, initial_state
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.cli import paths


def cmd_init(args: argparse.Namespace) -> None:
    config = ReviewConfig.load(args.config)
    review_id = args.review_id or config.review_id or f"review-{uuid.uuid4().hex[:8]}"
    root, database = paths(Path(args.data_dir), review_id)
    if database.exists():
        raise SystemExit(f"review already exists: {database}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(exist_ok=True)
    store = ReviewStateStore(database)
    store.create(review_id, config.version, initial_state(config, review_id))
    config.review_id = review_id
    config.save(root / "config.json")
    print(f"created review {review_id}")
    print(f"state: {database}")
    print(f"place full-text files for included records in: {root / 'artifacts'} (named <record_key>.pdf|.txt|.md)")
