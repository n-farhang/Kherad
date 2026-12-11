"""Advance a review unattended, stopping at the reviewer's decisions."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kherad.application import HumanReviewService
from kherad.application.automation import run_unattended
from kherad.application.composition import public_adapters
from kherad.domain.config import ReviewConfig, initial_state
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.cli import build_orchestrator, paths, warn_if_placeholders


def cmd_auto(args: argparse.Namespace) -> None:
    """Run a review from its protocol file without a browser in the loop.

    The protocol names the review, so the same file both creates the review and
    identifies it on later runs: ``auto`` is resumable, and picks up wherever the
    previous run handed back.
    """
    config = ReviewConfig.load(args.config)
    review_id = args.review_id or config.review_id
    root, database = paths(Path(args.data_dir), review_id)
    if not database.exists():
        root.mkdir(parents=True, exist_ok=True)
        (root / "artifacts").mkdir(exist_ok=True)
        ReviewStateStore(database).create(review_id, config.version, initial_state(config, review_id))
        config.save(root / "config.json")
        print(f"created review {review_id}")
    store = ReviewStateStore(database)
    args.review_id = review_id  # build_orchestrator reads it from the namespace
    orchestrator = build_orchestrator(args, store)
    if orchestrator is None:
        raise SystemExit("--no-agent leaves nothing to run")
    service = HumanReviewService(store, review_id, args.reviewer, orchestrator, "screening", public_adapters())
    print(f"review: {review_id}")
    print(f"evaluators: {orchestrator.model_version}")
    warn_if_placeholders(orchestrator)
    result = run_unattended(service, max_gates=args.max_gates, on_event=lambda message: print(f"  {message}", flush=True))
    print(f"status: {result.status} · approval points resolved: {len(result.resolved)}")
    if result.needs_human:
        print(f"your turn: {result.reason}")
        print(f"  serve it with: {Path(sys.argv[0]).as_posix()} serve {review_id} --data-dir {args.data_dir}")
    # A blocked review is a failed run, not a finished one, and the exit code is
    # the only thing a script or a scheduler will read.
    raise SystemExit(1 if result.stopped_at == "unknown" or result.status == "blocked" else 0)
