"""Deleting a review: guarded, audited, and never while the agents are working."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from examples.research_demo_review import build_review
from kherad.application.registry import ReviewRegistry

REVIEW_ID = "demo-readmission-review"


class Deletion(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        build_review(self.root)
        self.registry = ReviewRegistry(data_dir=self.root, reviewer="researcher")

    def test_it_takes_the_review_id_typed_back_and_a_reason(self):
        for bad in ({"confirmation": "", "note": "done with it"},
                    {"confirmation": "demo-readmission", "note": "done with it"},
                    {"confirmation": REVIEW_ID, "note": "   "}):
            with self.assertRaises(ValueError):
                self.registry.delete(REVIEW_ID, **bad)
        self.assertIn(REVIEW_ID, self.registry.ids(), "nothing was removed by a refused attempt")
        with self.assertRaises(KeyError):
            self.registry.delete("no-such-review", confirmation="no-such-review", note="x")

    def test_the_data_goes_and_the_record_of_it_stays(self):
        state = self.registry.service(REVIEW_ID).store.get_state(REVIEW_ID)
        result = self.registry.delete(REVIEW_ID, confirmation=REVIEW_ID,
                                      note="a test review; the protocol was never registered")
        self.assertFalse((self.root / REVIEW_ID).exists(), "the review's data was removed")
        self.assertEqual(self.registry.ids(), [])
        self.assertEqual(result["deleted"], REVIEW_ID)
        tombstone = result["tombstone"]
        self.assertEqual(tombstone["review_id"], REVIEW_ID)
        self.assertEqual(tombstone["records"], len(state.get("records") or {}))
        self.assertEqual(tombstone["deleted_by"], "researcher")
        self.assertIn("never registered", tombstone["note"])
        self.assertGreater(tombstone["events"], 0)
        # And it is on disk, so the deletion survives a restart of the workspace.
        line = json.loads((self.root / ReviewRegistry.TOMBSTONE_FILE).read_text().strip())
        self.assertEqual(line["review_id"], REVIEW_ID)
        self.assertEqual([row["review_id"] for row in self.registry.deleted()], [REVIEW_ID])

    def test_a_review_the_agents_are_working_on_is_refused(self):
        service = self.registry.service(REVIEW_ID)
        import threading
        release = threading.Event()

        class Blocking:
            def run(self, **kwargs):
                release.wait(10)
                return service.store.get_state(REVIEW_ID)

        service.orchestrator = Blocking()
        service._run_thread = threading.Thread(target=lambda: Blocking().run(), daemon=True)
        service._run_thread.start()
        try:
            with self.assertRaises(RuntimeError) as caught:
                self.registry.delete(REVIEW_ID, confirmation=REVIEW_ID, note="delete during a run")
            self.assertIn("stop the run", str(caught.exception))
            self.assertTrue((self.root / REVIEW_ID).exists())
        finally:
            release.set(); service._run_thread.join(10)

    def test_deleting_one_review_leaves_the_others_alone(self):
        build_review(self.root, review_id="second-review")
        self.registry = ReviewRegistry(data_dir=self.root, reviewer="researcher")
        self.assertEqual(sorted(self.registry.ids()), ["demo-readmission-review", "second-review"])
        result = self.registry.delete(REVIEW_ID, confirmation=REVIEW_ID, note="superseded")
        self.assertEqual(self.registry.ids(), ["second-review"])
        self.assertEqual(result["remaining"], ["second-review"])
        self.assertTrue((self.root / "second-review").exists())
        self.assertTrue(self.registry.service("second-review").overview()["counts"] is not None,
                        "the surviving review still works")
