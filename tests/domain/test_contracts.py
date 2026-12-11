"""The contracts are validated, and they still describe what is on disk.

Action, Observation and HumanDecision are frozen and refuse unknown fields.
That is only safe if the ledger's existing rows still parse, so the last
class here reads every output_json row from every review on this machine and
round-trips it.
"""
from __future__ import annotations

import json
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from kherad.domain.contracts import Action, HumanDecision, Observation, ToolResult
from kherad.domain.state import SCHEMA_VERSION, schema_version

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "golden"))
import make_fixtures as fixtures  # noqa: E402  (path set above)


class TheyRefuseWhatTheyShould(unittest.TestCase):
    def test_an_unknown_field_is_refused(self) -> None:
        for build in (lambda: Action("screen", typo=1),
                      lambda: Observation(True, mesage="typo"),
                      lambda: HumanDecision(approved=True, reviewer="me", reviwer="typo")):
            with self.assertRaises((ValidationError, TypeError)):
                build()

    def test_they_cannot_be_edited_after_the_fact(self) -> None:
        action, observation = Action("screen"), Observation(True)
        decision = HumanDecision(approved=True, reviewer="me")
        for obj, attr, value in ((action, "name", "other"), (observation, "success", False),
                                 (decision, "approved", False)):
            with self.assertRaises((ValidationError, AttributeError, TypeError)):
                setattr(obj, attr, value)

    def test_the_dictionaries_inside_them_are_still_mutable(self) -> None:
        """The orchestrator stamps a gate id onto an action before recording it."""
        action = Action("screen", input={"record_key": "r1"})
        action.input["gate_id"] = "g1"
        self.assertEqual(action.input["gate_id"], "g1")

    def test_a_wrong_type_is_refused(self) -> None:
        with self.assertRaises(ValidationError):
            HumanDecision(approved=True, reviewer="me", workflow_version="not a number")


class TheResultIsAMapping(unittest.TestCase):
    def test_a_plain_dict_is_accepted_and_read_back_the_same_way(self) -> None:
        observation = Observation(True, result={"state_update": {"a": 1}, "applied": 2})
        self.assertIsInstance(observation.result, ToolResult)
        self.assertEqual(observation.result["applied"], 2)
        self.assertEqual(dict(observation.result), {"state_update": {"a": 1}, "applied": 2})

    def test_state_update_is_the_one_key_with_a_contract(self) -> None:
        self.assertEqual(Observation(True, result={"state_update": {"a": 1}}).result.state_update, {"a": 1})
        self.assertEqual(Observation(True).result.state_update, {})

    def test_an_empty_result_is_falsy(self) -> None:
        self.assertFalse(Observation(True).result)
        self.assertTrue(Observation(True, result={"a": 1}).result)

    def test_a_tool_s_own_payload_is_not_forbidden(self) -> None:
        """state_update has a contract; everything else is the tool's to say."""
        result = ToolResult({"report": {"sections": 3}, "anything_new": True})
        self.assertEqual(result.to_dict(), {"report": {"sections": 3}, "anything_new": True})


class EveryLedgerRowStillRoundTrips(unittest.TestCase):
    maxDiff = None

    def rows(self, database: Path) -> list[dict]:
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        try:
            return [json.loads(row[0]) for row in
                    connection.execute("SELECT output_json FROM provenance_events")]
        finally:
            connection.close()

    def assert_round_trips(self, rows: list[dict], where: str) -> None:
        self.assertTrue(rows, f"{where}: no events to check")
        for index, row in enumerate(rows):
            restored = ToolResult.from_dict(row).to_dict()
            self.assertEqual(json.dumps(restored, sort_keys=True), json.dumps(row, sort_keys=True),
                             f"{where}: event {index} did not survive the round trip")

    def test_the_demo_review_s_ledger(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kherad-contracts-") as tmp:
            store, review_id = fixtures.build_demo(Path(tmp))
            rows = [json.loads(json.dumps(event.get("output_json"))) if isinstance(event.get("output_json"), dict)
                    else json.loads(event["output_json"])
                    for event in store.events(review_id)]
            self.assert_round_trips(rows, "demo")

    def test_every_review_on_this_machine(self) -> None:
        sources = fixtures.local_sources()
        if not sources:
            self.skipTest("no local reviews or backups on this machine")
        for name, path in sources.items():
            with self.subTest(review=name):
                self.assert_round_trips(self.rows(path), name)


class EveryEventSaysWhichShapeItIs(unittest.TestCase):
    """schema_version, written from 2.9 on and defaulted for everything older."""

    def test_a_new_event_carries_the_version(self) -> None:
        with tempfile.TemporaryDirectory(prefix="kherad-schema-") as tmp:
            store, review_id = fixtures.build_demo(Path(tmp))
            outputs = [json.loads(event["output_json"]) for event in store.events(review_id)]
            self.assertTrue(outputs)
            for index, output in enumerate(outputs):
                with self.subTest(event=index):
                    self.assertEqual(output.get("schema_version"), SCHEMA_VERSION)

    def test_the_creation_event_carries_it_too(self) -> None:
        """It is written by a different insert from every other event."""
        with tempfile.TemporaryDirectory(prefix="kherad-schema-") as tmp:
            store, review_id = fixtures.build_demo(Path(tmp))
            first = store.events(review_id)[0]
            self.assertEqual(first["action"], "review_created")
            self.assertEqual(json.loads(first["output_json"])["schema_version"], SCHEMA_VERSION)

    def test_an_event_written_before_the_field_existed_is_version_one(self) -> None:
        self.assertEqual(schema_version({"state_update": {}}), 1)
        self.assertEqual(schema_version({}), 1)
        self.assertEqual(schema_version(None), 1)

    def test_a_version_that_is_not_a_number_is_read_as_one(self) -> None:
        """A reader must not crash on a row it cannot make sense of."""
        self.assertEqual(schema_version({"schema_version": "two"}), 1)
        self.assertEqual(schema_version({"schema_version": None}), 1)
        self.assertEqual(schema_version({"schema_version": "3"}), 3)

    def test_the_reviews_on_this_machine_predate_it_and_read_as_one(self) -> None:
        sources = fixtures.local_sources()
        if not sources:
            self.skipTest("no local reviews or backups on this machine")
        for name, path in sources.items():
            with self.subTest(review=name):
                versions = {schema_version(row) for row in self.rows(path)}
                self.assertEqual(versions, {1}, f"{name}: unexpected event shapes")

    rows = EveryLedgerRowStillRoundTrips.rows


if __name__ == "__main__":
    unittest.main()
