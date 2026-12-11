"""A full text the reviewer uploads is the one retrieval, eligibility and extraction read.

Traced on the workspace: a report that already held a copy -- retrieved from a
route, or supplied earlier -- was given a new one by upload, and the file was
stored and never read. Retrieval does not run again for a report it has, so
eligibility and extraction kept reading the copy the reviewer was replacing.
Each case follows one file by its SHA-256 from the upload to the extraction.
"""
from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from tests.support.demo_review import REVIEW_ID, demo_service
from tests.support.uploads import paper, run_all


class UploadedFullTextReachesExtraction(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.store, self.service = demo_service(Path(self.tmp.name), [])
        run_all(self.service)

    def state(self):
        return self.store.get_state(REVIEW_ID)

    def held(self, available: bool) -> str:
        return next(k for k, v in self.state()["retrieval"].items() if bool(v.get("available")) is available)

    def assert_read_throughout(self, key: str, data: bytes):
        sha, state = hashlib.sha256(data).hexdigest(), self.state()
        self.assertEqual(state["retrieval"][key]["artifact_hash"], sha, "retrieval")
        self.assertEqual(state["fulltext_eligibility"][key]["document_hash"], sha, "eligibility")
        self.assertEqual(state["extraction"][key]["document_hash"], sha, "extraction")

    def test_a_report_without_a_copy_reads_the_upload(self):
        key = self.held(False)
        data = paper(key, self.state()["records"][key]["title"], "first copy")
        self.service.upload_fulltext(key, data, filename="a.txt", content_type="text/plain")
        run_all(self.service)
        self.assert_read_throughout(key, data)

    def test_an_upload_replaces_the_copy_a_report_already_had(self):
        key = self.held(True)
        before = self.state()["extraction"][key]["document_hash"]
        data = paper(key, self.state()["records"][key]["title"], "the reviewer's copy")
        self.service.upload_fulltext(key, data, filename="b.txt", content_type="text/plain")
        state = self.state()
        # What was read from the old copy is withdrawn, not deleted.
        self.assertTrue(state["retrieval"][key]["withdrawn"])
        self.assertTrue(state["extraction"][key]["withdrawn"])
        run_all(self.service)
        self.assert_read_throughout(key, data)
        self.assertNotEqual(self.state()["extraction"][key]["document_hash"], before)

    def test_another_paper_is_replaced_by_the_right_one(self):
        key = self.held(False)
        wrong = paper("10.9999/another.paper", "Knee replacement outcomes in a national registry study", "wrong")
        self.service.upload_fulltext(key, wrong, filename="wrong.txt", content_type="text/plain")
        run_all(self.service)
        self.assertIs(self.state()["fulltext_eligibility"][key]["full_text_available"], False)
        right = paper(key, self.state()["records"][key]["title"], "right")
        self.service.upload_fulltext(key, right, filename="right.txt", content_type="text/plain")
        run_all(self.service)
        self.assert_read_throughout(key, right)

    def test_the_same_file_again_changes_nothing(self):
        key = self.held(True)
        path = self.state()["retrieval"][key]["artifact_path"]
        same = Path(path).read_bytes()
        self.service.upload_fulltext(key, same, filename="same.txt", content_type="text/plain")
        self.assertFalse(self.state()["retrieval"][key].get("withdrawn"))
        self.assertFalse(self.state()["extraction"][key].get("withdrawn"))

    def test_a_bulk_upload_naming_a_report_reaches_extraction(self):
        key = self.held(False)
        data = paper(key, self.state()["records"][key]["title"], "bulk")
        self.service.receive_chunk("upload-reach-1", 0, data)
        self.assertEqual(self.service.finish_upload("upload-reach-1", filename="x.pdf")["attached_to"], key)
        run_all(self.service)
        self.assert_read_throughout(key, data)


if __name__ == "__main__":
    unittest.main()
