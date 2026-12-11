"""The derivations must keep saying the same thing while the code moves.

See ``tests/golden/make_fixtures.py`` for what is recorded and why. This
compares the recording against a fresh computation.

The demo review is rebuilt from scratch, so these tests run on every clone.
Snapshots of the real reviews on one machine were once compared too; none was
ever committed, and one that was would skip everywhere else and again as soon
as the review advanced, so that path is gone.
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "tests" / "golden"
sys.path.insert(0, str(GOLDEN))

import make_fixtures as fixtures  # noqa: E402  (path set above)


def load(name: str) -> dict:
    return json.loads((GOLDEN / f"{name}.json").read_text(encoding="utf-8"))


def portable(value):
    """``value`` with every float rounded to twelve significant digits.

    The fixtures were recorded on Linux, and a pooled estimate goes through
    ``exp`` and ``log``, whose last bit is the C library's: macOS answers
    0.7943872055077995 where glibc answered ...996. That is the platform, not
    a change in a derivation, and a suite that is red on a clean clone hides
    the failures that are.
    """
    if isinstance(value, float):
        return float(f"{value:.12g}")
    if isinstance(value, dict):
        return {key: portable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [portable(item) for item in value]
    return value


class DerivationsUnchanged(unittest.TestCase):
    maxDiff = None

    def assert_same(self, fresh: dict, recorded: dict) -> None:
        """Compare section by section, so a failure names the derivation."""
        for section in ("event_count", "record_count", "replays_to_the_same_state",
                        "workflow", "prisma", "phase_table", "pending_actions",
                        "records_digest", "records"):
            with self.subTest(section=section):
                self.assertEqual(portable(fresh[section]), portable(recorded[section]))

    def test_the_demo_review_derives_what_it_derived_before(self) -> None:
        self.assert_same(fixtures.demo_snapshot(), load("demo"))

    def test_the_demo_review_replays_from_its_ledger(self) -> None:
        """No reset ever ran on the demo, so its ledger reproduces its state."""
        self.assertTrue(fixtures.demo_snapshot()["replays_to_the_same_state"])


class HttpContractUnchanged(unittest.TestCase):
    """What a GET returns is the contract app.js is written against.

    Phase 4 moves every service method and phase 9 rewrites the request layer;
    neither may change a status or a body. Recorded against the demo review,
    so this runs everywhere.
    """
    maxDiff = None

    @classmethod
    def setUpClass(cls) -> None:
        cls.fresh = fixtures.http_snapshots()

    def test_every_recorded_route_is_still_a_route(self) -> None:
        recorded = sorted(p.stem for p in (GOLDEN / "http").glob("*.json"))
        self.assertEqual(sorted(self.fresh), recorded)

    def test_every_route_answers_what_it_answered_before(self) -> None:
        for name in sorted(self.fresh):
            with self.subTest(route=self.fresh[name]["route"]):
                recorded = json.loads((GOLDEN / "http" / f"{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(portable(self.fresh[name]), portable(recorded))


if __name__ == "__main__":
    unittest.main()
