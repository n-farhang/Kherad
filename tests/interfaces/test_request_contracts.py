"""A request body says what it means, or it is refused.

The server read bodies with str(payload.get("record_id", "")). A decision
submitted with no record id became a decision about the record whose key is
the empty string -- recorded, counted, and attributed to a reviewer.
"""
from __future__ import annotations

import unittest

from pydantic import ValidationError

from kherad.interfaces.http import requests


class WhatIsRequiredIsRequired(unittest.TestCase):
    def test_a_decision_needs_a_record_and_a_decision(self) -> None:
        for payload in ({}, {"record_id": "r"}, {"decision": "include"},
                        {"record_id": "", "decision": "include"}):
            with self.subTest(payload=payload):
                with self.assertRaises(ValidationError):
                    requests.RecordDecision(**payload)

    def test_a_phase_action_needs_a_phase(self) -> None:
        with self.assertRaises(ValidationError):
            requests.PhaseAction(phase="")
        self.assertEqual(requests.PhaseAction(phase="ai_screening").note, "")

    def test_a_duplicate_resolution_needs_both_sides(self) -> None:
        with self.assertRaises(ValidationError):
            requests.DuplicateResolution(record_key="k")


class WhatIsOptionalStaysOptional(unittest.TestCase):
    def test_a_note_defaults_to_empty_not_missing(self) -> None:
        self.assertEqual(requests.Note().note, "")
        self.assertEqual(requests.GateResolution().approved, False)

    def test_a_field_the_server_does_not_know_is_ignored(self) -> None:
        """The browser may be a version ahead; that is not a bad request."""
        decision = requests.RecordDecision(record_id="r", decision="include",
                                           something_a_newer_ui_sends=True)
        self.assertEqual(decision.record_id, "r")
        self.assertFalse(hasattr(decision, "something_a_newer_ui_sends"))

    def test_a_validation_error_is_a_bad_request_not_a_server_error(self) -> None:
        """_guard maps ValueError to 400, and ValidationError is one."""
        self.assertTrue(issubclass(ValidationError, ValueError))


if __name__ == "__main__":
    unittest.main()
