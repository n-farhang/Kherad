"""Check a review's stored extraction quotes again under the current rule."""
from __future__ import annotations

import argparse
from pathlib import Path

from kherad.application.quote_recheck import recheck_extraction_quotes
from kherad.infrastructure.store import ReviewStateStore
from kherad.interfaces.cli import paths


def cmd_recheck_quotes(args: argparse.Namespace) -> None:
    _, database = paths(Path(args.data_dir), args.review_id)
    if not database.is_file():
        raise SystemExit(f"no review database at {database}")
    store = ReviewStateStore(database)
    try:
        lines = recheck_extraction_quotes(store, args.review_id, dry_run=args.dry_run)
    finally:
        store.close()
    changed = [line for line in lines if line["changed"]]
    for line in lines:
        if line.get("skipped"):
            print(f"skipped  {line['report_id']}: {line['skipped']}")
        elif line["changed"]:
            cited = f"; cites another study: {', '.join(line['cites_other_study'])}" if line["cites_other_study"] else ""
            print(f"changed  {line['report_id']}: unverified {len(line['before'])} -> {len(line['after'])}"
                  f"{' (' + ', '.join(line['after']) + ')' if line['after'] else ''}{cited}")
    verb = "would change" if args.dry_run else "changed"
    print(f"{len(changed)} of {len(lines)} extracted reports {verb}."
          + ("" if args.dry_run or not changed else
             " Re-run synthesis for its tables and warnings to use the new verdicts."))
