"""Full texts a reviewer uploads: stored and read first, linked afterwards.

Nothing is matched against the searches. The document says what it is; a
recheck then links it to the report it names, or leaves it for the reviewer.
"""
from __future__ import annotations

import base64
import tempfile
import unittest
from pathlib import Path

from kherad.agents.fulltext.recheck import link_document
from kherad.application.service import HumanReviewService
from kherad.domain.derivations.summary import event_targets
from kherad.infrastructure.store import ReviewStateStore
from tests.support.bulk_papers import BODY, A, B, C, paper


class Recheck(unittest.TestCase):
    RECORDS = {"a": A, "b": B, "c": C}

    def test_the_documents_own_doi_links_it(self):
        found = link_document({"doi": "10.1136/BMJ.N71"}, self.RECORDS, {"a", "b"})
        self.assertEqual((found["status"], found["record_id"], found["method"]), ("linked", "a", "doi"))

    def test_then_its_pmid_then_its_title(self):
        self.assertEqual(link_document({"pmid": "33789819"}, self.RECORDS, {"a", "b"})["record_id"], "b")
        self.assertEqual(link_document({"title": B["title"]}, self.RECORDS, {"a", "b"})["method"], "title")

    def test_a_record_not_sought_is_named_and_not_linked(self):
        found = link_document({"doi": C["doi"]}, self.RECORDS, {"a", "b"})
        self.assertEqual((found["status"], found["record_id"]), ("not_sought", None))
        self.assertIn("not included at title and abstract", found["reason"])

    def test_two_sought_reports_on_the_same_evidence_are_left_to_the_reviewer(self):
        twice = {"a": A, "a2": {**A, "doi": None, "pmid": None}}
        found = link_document({"title": A["title"]}, twice, {"a", "a2"})
        self.assertEqual((found["status"], [c["record_id"] for c in found["candidates"]]), ("ambiguous", ["a", "a2"]))

    def test_a_doi_the_review_found_for_the_record_counts(self):
        found = link_document({"doi": "10.5555/found.later"},
                              {"x": {"title": "t", "resolved_identifiers": {"doi": "10.5555/found.later"}}}, {"x"})
        self.assertEqual(found["record_id"], "x")

    def test_a_document_naming_nothing_in_the_review_is_unassigned(self):
        self.assertEqual(link_document({"doi": "10.5/elsewhere.1"}, self.RECORDS, {"a"})["status"], "unassigned")
        self.assertIn("states no DOI", link_document({}, self.RECORDS, {"a"})["reason"])


class WhichRecordAnEventIsAbout(unittest.TestCase):
    def test_every_key_a_tool_names_it_by_and_a_record_reference(self):
        self.assertEqual(event_targets({"record_id": "a"}), ["a"])
        self.assertEqual(event_targets({"report_id": "a", "target_id": "a"}), ["a"])
        self.assertEqual(event_targets({"filename": "x.pdf"}, ["sha256://f", "record://b"]), ["b"])
        self.assertEqual(event_targets({}, ["record://"]), [])


class Uploads(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        store = ReviewStateStore(str(Path(self.tmp.name) / "review.sqlite3"))
        include = {"human_final_decision": {"decision": "include"}}
        store.create("r", 1, {
            "review_config": {"review_id": "r", "research_question": "q", "inclusion_criteria": ["adults"],
                              "exclusion_criteria": [], "search_sources": ["pubmed"], "search_strategy": {}},
            "records": {"a": A, "b": B, "c": C},
            "screening": {"a": include, "b": include, "c": {"human_final_decision": {"decision": "exclude"}}},
            "fulltext_eligibility": {}, "status": "running"})
        self.svc = HumanReviewService(store=store, review_id="r", default_reviewer="me")

    def upload(self, data: bytes, *, chunk=7, record_id=None, upload_id="upload-0001"):
        for index, start in enumerate(range(0, len(data), chunk)):
            self.svc.receive_chunk(upload_id, index, data[start:start + chunk])
        return self.svc.finish_upload(upload_id, filename="whatever-name.txt", content_type="text/plain",
                                      note="library access", record_id=record_id)

    def state(self):
        return self.svc.store.get_state("r")

    def test_the_file_is_assembled_from_its_chunks_and_read_before_anything_else(self):
        entry = self.upload(paper(f"doi: {A['doi']}"))
        self.assertEqual(entry["details"]["doi"], A["doi"])
        self.assertEqual(Path(entry["path"]).read_bytes(), paper(f"doi: {A['doi']}"))
        self.assertEqual(entry["filename"], "whatever-name.txt")   # the name decides nothing

    def test_a_document_that_names_a_sought_report_is_attached_to_it(self):
        entry = self.upload(paper(f"PMID: {B['pmid']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("linked", "b"))
        self.assertEqual(self.state()["supplied_fulltext"]["b"]["matched_by"], "pmid")
        self.assertIn(entry["sha256"], self.state()["uploaded_fulltext"])

    def test_a_document_naming_nothing_is_kept_with_what_was_read_from_it(self):
        entry = self.upload(paper("A paper about something else entirely, with no identifiers at all."))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("unassigned", None))
        self.assertNotIn("supplied_fulltext", self.state())
        listed = self.svc.uploads()
        self.assertEqual(listed["uploads"][0]["sha256"], entry["sha256"])
        self.assertEqual({r["record_id"] for r in listed["reports"]}, {"a", "b"})

    def test_a_paper_not_in_the_review_becomes_a_record_with_its_full_text(self):
        """Not matched against the searches: the paper is a report of its own,
        identified by another method, screened on the abstract it printed."""
        new = f"# Sleep regularity and mood in adolescents: a cohort study\n\ndoi: 10.5555/new.2024\n\nAbstract\n{'An abstract sentence. ' * 20}\n"
        entry = self.upload(new.encode() + BODY.encode())
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("added", "10.5555/new.2024"))
        state = self.state()
        record = state["records"]["10.5555/new.2024"]
        self.assertEqual(record["title"], "Sleep regularity and mood in adolescents: a cohort study")
        self.assertTrue(record["abstract"].startswith("An abstract sentence."))
        self.assertEqual(state["supplied_fulltext"]["10.5555/new.2024"]["matched_by"], "document")
        self.assertTrue((self.svc.artifacts_dir() / "10.5555_new.2024.txt").is_file())
        batch = [b for b in state["search_history"] if b.get("method") == "fulltext_upload"]
        self.assertEqual(batch[0]["source"], "other_method")

    def test_a_waiting_upload_can_be_added_as_a_record_later(self):
        entry = self.upload(paper("An unlabelled manuscript the author sent."))
        self.assertEqual(entry["recheck"]["status"], "unassigned")        # no title, nothing to screen
        with self.assertRaises(ValueError):
            self.svc.add_upload_as_record(entry["sha256"])

    def waiting_paper(self, title: str, upload_id: str):
        """An upload in no record of the review, refused as one while the review is closed, so it waits."""
        return self.upload(f"# {title}\n\n{BODY}".encode(), upload_id=upload_id)

    def close(self, status: str):
        self.svc.store.record_event("r", event_id=f"status-{status}", action="close", state_update={"status": status})

    def test_adding_a_batch_adds_exactly_what_the_server_previewed(self):
        self.close("completed")
        one = self.waiting_paper("A first paper that arrived after the review closed", "upload-a1")
        two = self.waiting_paper("A second paper that arrived after the review closed", "upload-a2")
        self.close("running")
        preview = self.svc.preview_adding_records()
        self.assertEqual({u["sha256"] for u in preview["uploads"]}, {one["sha256"], two["sha256"]})
        self.assertEqual(set(self.svc.uploads()["addable"]), {one["sha256"], two["sha256"]})
        done = self.svc.add_previewed_records({"preview_id": preview["preview_id"],
                                               "selected": [one["sha256"], two["sha256"]]})
        self.assertEqual(len(done["added"]), 2)
        self.assertEqual(done["skipped"], [])
        self.assertEqual(self.svc.uploads()["addable"], [])

    def test_a_document_the_preview_did_not_list_is_refused_before_anything_is_added(self):
        self.close("completed")
        one = self.waiting_paper("A paper listed in the preview", "upload-b1")
        preview = self.svc.preview_adding_records()
        late = self.waiting_paper("A paper uploaded after the preview was taken", "upload-b2")
        self.close("running")
        with self.assertRaisesRegex(ValueError, "not in this preview"):
            self.svc.add_previewed_records({"preview_id": preview["preview_id"],
                                            "selected": [one["sha256"], late["sha256"]]})
        self.assertEqual(set(self.svc.uploads()["addable"]), {one["sha256"], late["sha256"]})

    def test_a_preview_is_used_once_and_an_unknown_one_is_refused(self):
        self.close("completed")
        one = self.waiting_paper("A paper added through a preview used once", "upload-c1")
        self.close("running")
        preview = self.svc.preview_adding_records()
        self.svc.add_previewed_records({"preview_id": preview["preview_id"], "selected": [one["sha256"]]})
        for preview_id in (preview["preview_id"], "not-a-preview"):
            with self.subTest(preview_id=preview_id), self.assertRaisesRegex(ValueError, "no longer held"):
                self.svc.add_previewed_records({"preview_id": preview_id, "selected": [one["sha256"]]})

    def test_a_document_attached_since_the_preview_is_skipped_not_added_twice(self):
        self.close("completed")
        one = self.waiting_paper("A paper the reviewer attaches in another tab", "upload-d1")
        self.close("running")
        preview = self.svc.preview_adding_records()
        self.svc.add_upload_as_record(one["sha256"])
        done = self.svc.add_previewed_records({"preview_id": preview["preview_id"], "selected": [one["sha256"]]})
        self.assertEqual(done["added"], [])
        self.assertEqual([s["sha256"] for s in done["skipped"]], [one["sha256"]])

    def test_a_completed_review_refuses_a_new_record_and_keeps_the_upload(self):
        self.svc.store.record_event("r", event_id="done", action="close", state_update={"status": "completed"})
        new = f"# A paper that arrived after the review closed for good\n\n{BODY}"
        entry = self.upload(new.encode())
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("refused", None))
        self.assertIn("complete", entry["recheck"]["reason"])

    def test_an_excluded_records_paper_is_not_attached(self):
        entry = self.upload(paper(f"doi: {C['doi']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("not_sought", None))

    def test_the_reviewer_assigns_what_the_recheck_could_not_place(self):
        entry = self.upload(paper("An unlabelled manuscript the author sent."))
        self.svc.assign_upload(entry["sha256"], "a", "sent by the author")
        self.assertEqual(self.state()["supplied_fulltext"]["a"]["matched_by"], "reviewer")
        self.assertEqual(self.state()["uploaded_fulltext"][entry["sha256"]]["attached_to"], "a")

    def test_a_report_chosen_on_its_page_gets_the_file_and_keeps_the_recheck_beside_it(self):
        entry = self.upload(paper(f"doi: {B['doi']}"), record_id="a")
        self.assertEqual(entry["attached_to"], "a")
        self.assertEqual((entry["recheck"]["record_id"], entry["recheck"]["chosen_by_reviewer"]), ("b", "a"))

    def test_there_is_no_size_limit(self):
        big = paper(f"doi: {A['doi']}") + b"x" * (70 * 1024 * 1024)
        entry = self.upload(big, chunk=8 * 1024 * 1024)
        self.assertEqual((entry["bytes"], entry["attached_to"]), (len(big), "a"))

    def test_starting_again_from_chunk_zero_replaces_what_had_arrived(self):
        self.svc.receive_chunk("upload-0005", 0, b"half of a first try")
        entry = self.upload(paper(f"doi: {A['doi']}"), upload_id="upload-0005")
        self.assertEqual(Path(entry["path"]).read_bytes(), paper(f"doi: {A['doi']}"))

    def test_a_refused_attachment_keeps_the_document_and_says_why(self):
        self.svc.store.record_event("r", event_id="e1", action="decide", state_update={
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "include"}}}})
        entry = self.upload(paper(f"doi: {A['doi']}"))
        self.assertEqual((entry["recheck"]["status"], entry["attached_to"]), ("refused", None))
        self.assertIn("eligibility decision", entry["recheck"]["reason"])
        self.assertTrue(Path(entry["path"]).is_file())

    def test_chunks_out_of_order_are_refused(self):
        self.svc.receive_chunk("upload-0002", 0, b"abc")
        with self.assertRaises(ValueError):
            self.svc.receive_chunk("upload-0002", 2, b"def")

    def test_an_empty_file_and_a_bad_id_are_refused(self):
        self.svc.receive_chunk("upload-0003", 0, b"")
        with self.assertRaises(ValueError):
            self.svc.finish_upload("upload-0003")
        with self.assertRaises(ValueError):
            self.svc.receive_chunk("../../etc", 0, b"x")

    def events_of(self, key):
        return [e["action"] for e in self.svc.record_detail(key)["events"]]

    def test_an_upload_is_among_its_records_events(self):
        """They named the record as record_id, which the record page did not
        read, so an upload never appeared among the events of its record."""
        self.upload(paper(f"PMID: {B['pmid']}"))
        self.assertIn("fulltext_supplied", self.events_of("b"))
        self.assertIn("fulltext_uploaded", self.events_of("b"))

    def test_a_record_made_from_an_upload_lists_how_it_was_made(self):
        new = f"# Sleep regularity and mood in adolescents: a cohort study\n\ndoi: 10.5555/new.2024\n\n{BODY}"
        self.upload(new.encode())
        self.assertIn("record_added_from_full_text", self.events_of("10.5555/new.2024"))

    def test_the_routes_carry_what_the_page_sends(self):
        from kherad.interfaces.http.server import get_route, post_routes
        data = paper(f"doi: {A['doi']}")
        post_routes(self.svc, {"upload_id": "upload-0004", "index": 0,
                               "content_base64": base64.b64encode(data).decode()})["/api/upload-chunk"]()
        entry = post_routes(self.svc, {"upload_id": "upload-0004", "filename": "x.txt"})["/api/fulltext-upload"]()
        self.assertEqual(entry["attached_to"], "a")
        self.assertEqual(get_route(self.svc, "/api/uploads", {})()["uploads"][0]["sha256"], entry["sha256"])


class OnePaperWhileTheAgentsRun(unittest.TestCase):
    """A reviewer had to pause the review to give a report the PDF the agents could not fetch.

    Choosing one report by its title now goes ahead during a run: the file is
    stored and queued, and attached on the run's own thread between actions,
    where nothing is in flight to overwrite it.
    """

    upload = Uploads.upload
    state = Uploads.state

    def setUp(self):
        Uploads.setUp(self)
        import threading
        done = threading.Event()
        self.svc._run_thread = threading.Thread(target=done.wait, daemon=True)
        self.svc._run_thread.start()
        self.addCleanup(self.svc._run_thread.join)
        self.addCleanup(done.set)

    def as_the_run(self):
        """Call on the run's thread: the service lets the run through its own mutations."""
        import threading
        self.svc._run_thread = threading.current_thread()

    def test_a_report_the_reviewer_chose_is_queued_without_stopping_the_run(self):
        self.assertTrue(self.svc.agent_running)
        entry = self.upload(paper("A PDF whose text names nothing at all."), record_id="a")
        self.assertEqual((entry["queued_for"], entry["attached_to"]), ("a", None))
        self.assertNotIn("supplied_fulltext", self.state(), "nothing the run reads is touched mid-action")
        self.assertEqual(self.svc.uploads()["uploads"][0]["progress"]["step"], "queued")
        self.assertTrue(self.svc.agent_running, "the run was not stopped")

    def test_between_actions_it_is_attached_through_the_ordinary_upload(self):
        from kherad.application.service.uploads import apply_queued_uploads
        entry = self.upload(paper("A PDF whose text names nothing at all."), record_id="a")
        self.assertEqual(apply_queued_uploads(self.svc), [], "not from a request thread")
        self.as_the_run()
        self.assertEqual(apply_queued_uploads(self.svc), ["a"])
        state = self.state()
        self.assertEqual(state["supplied_fulltext"]["a"]["matched_by"], "reviewer")
        applied = state["uploaded_fulltext"][entry["sha256"]]
        self.assertEqual((applied["attached_to"], applied["queued_for"]), ("a", None))
        self.assertEqual(apply_queued_uploads(self.svc), [], "applied once")

    def test_one_that_can_no_longer_be_attached_is_kept_with_the_reason(self):
        from kherad.application.service.uploads import apply_queued_uploads
        entry = self.upload(paper("anything"), record_id="a")
        self.svc.store.record_event("r", event_id="e-dec", action="decided", agent="human", state_update={
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "exclude"}}}})
        self.as_the_run()
        self.assertEqual(apply_queued_uploads(self.svc), [])
        kept = self.state()["uploaded_fulltext"][entry["sha256"]]
        self.assertEqual((kept["recheck"]["status"], kept["attached_to"], kept["queued_for"]), ("refused", None, None))
        self.assertIn("eligibility decision", kept["recheck"]["reason"])

    def test_a_moment_of_contention_leaves_it_queued_not_refused(self):
        from unittest import mock

        from kherad.application.service.uploads import apply_queued_uploads
        from kherad.domain.errors import Busy
        entry = self.upload(paper("anything"), record_id="a")
        self.as_the_run()
        with mock.patch.object(self.svc, "upload_fulltext", side_effect=Busy("held for a moment")):
            self.assertEqual(apply_queued_uploads(self.svc), [])
        self.assertEqual(self.state()["uploaded_fulltext"][entry["sha256"]]["queued_for"], "a")
        self.assertEqual(apply_queued_uploads(self.svc), ["a"], "applied at the next step")

    def test_a_report_already_decided_is_refused_at_once_not_queued(self):
        self.svc.store.record_event("r", event_id="e-dec", action="decided", agent="human", state_update={
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "include"}}}})
        with self.assertRaises(RuntimeError) as caught:
            self.upload(paper("anything"), record_id="a")
        self.assertIn("eligibility decision", str(caught.exception))
        self.assertNotIn("uploaded_fulltext", self.state())

    def test_one_file_is_one_reports_and_sending_it_again_changes_nothing(self):
        data = paper("one file")
        first = self.upload(data, record_id="a")
        self.assertEqual(self.upload(data, record_id="a", upload_id="upload-0002")["queued_for"], "a")
        with self.assertRaises(ValueError) as caught:
            self.upload(data, record_id="b", upload_id="upload-0003")
        self.assertIn("already queued for a", str(caught.exception))
        self.assertEqual(self.state()["uploaded_fulltext"][first["sha256"]]["queued_for"], "a", "not overwritten")

    def test_once_the_run_is_closed_an_upload_attaches_directly(self):
        self.svc._run_closed = True
        self.assertFalse(self.svc.agent_running)
        entry = self.upload(paper("anything"), record_id="a")
        self.assertEqual((entry["attached_to"], entry.get("queued_for")), ("a", None))

    def test_a_bulk_upload_still_waits_for_the_run(self):
        with self.assertRaises(RuntimeError) as caught:
            self.upload(paper(f"doi: {A['doi']}"))
        self.assertIn("agent is currently running", str(caught.exception))
        self.assertNotIn("supplied_fulltext", self.state(), "nothing half-applied")


class TheRunsEnd(unittest.TestCase):
    """What the run thread does last: settle a pause or stop, attach what was queued, close."""

    def test_a_failure_attaching_uploads_does_not_leave_the_control_unsettled(self):
        from unittest import mock
        Uploads.setUp(self)
        settled = []
        self.svc._finalise_control = lambda: settled.append(True)
        with mock.patch("kherad.application.service.uploads.apply_queued_uploads", side_effect=OSError("disk")), \
                self.assertLogs("kherad.application.service.running", level="ERROR"):
            self.svc._launch_thread(lambda: None)
            self.svc._run_thread.join(5)
        self.assertEqual(settled, [True])
        self.assertTrue(self.svc._run_closed)
        self.assertIsNone(self.svc._run_error, "an upload's failure is not the run's")


class ReportsListedForAnUpload(unittest.TestCase):
    def test_not_retrieved_only_once_retrieval_has_tried_and_those_come_first(self):
        Uploads.setUp(self)
        listed = self.svc.uploads()
        self.assertEqual({r["standing"] for r in listed["reports"]}, {"not_tried"})
        self.assertEqual((listed["reports_missing"], listed["reports_not_tried"]), (0, 2),
                         "before retrieval runs nobody knows which papers are missing")
        self.svc.store.record_event("r", event_id="e-ret", action="retrieve_full_text", agent="t",
                                    state_update={"retrieval": {"a": {"available": True}, "b": {"available": False}}})
        listed = self.svc.uploads()
        self.assertEqual([(r["record_id"], r["standing"]) for r in listed["reports"]],
                         [("b", "not_retrieved"), ("a", "has_full_text")])
        self.assertEqual((listed["reports_missing"], listed["reports_not_tried"]), (1, 0))
        self.svc.store.record_event("r", event_id="e-sup", action="fulltext_supplied", agent="human", state_update={
            "retrieval": {"b": {"available": False, "withdrawn": True}}, "supplied_fulltext": {"b": {"sha256": "x"}}})
        standings = {r["record_id"]: r["standing"] for r in self.svc.uploads()["reports"]}
        self.assertEqual(standings["b"], "supplied", "a file given to it waits to be read; it is not missing")

    def test_a_missing_report_already_decided_is_counted_apart_and_the_page_can_ask_for_reports_only(self):
        from kherad.interfaces.http.server import get_route
        Uploads.setUp(self)
        self.svc.store.record_event("r", event_id="e-dec", action="decided", agent="human", state_update={
            "retrieval": {"a": {"available": False}, "b": {"available": False}},
            "fulltext_eligibility": {"a": {"human_final_decision": {"decision": "exclude"}}}})
        lean = get_route(self.svc, "/api/uploads", {"reports_only": "1"})()
        self.assertEqual(set(lean), {"reports", "reports_missing", "reports_not_tried", "reports_missing_decided"},
                         "no upload history, and no control panel derived for it")
        self.assertEqual((lean["reports_missing"], lean["reports_missing_decided"]), (1, 1))

    def test_a_report_whose_retrieval_failed_is_missing_not_decided(self):
        """The decision of record reads a failed retrieval as "not_retrieved"; that disabled the very reports to supply."""
        Uploads.setUp(self)
        self.svc.store.record_event("r", event_id="e-nr", action="assessed", agent="t", state_update={
            "retrieval": {"a": {"available": False}},
            "fulltext_eligibility": {"a": {"full_text_available": False,
                                           "automated_final_decision": {"decision": "exclude"}}}})
        standings = {r["record_id"]: r["standing"] for r in self.svc.uploads()["reports"]}
        self.assertEqual(standings["a"], "not_retrieved")


class TheRunAppliesQueuedWorkBetweenActions(unittest.TestCase):
    def test_the_hook_runs_before_each_action_and_its_failure_does_not_end_the_run(self):
        from kherad.application.orchestrator import Orchestrator
        from kherad.domain.contracts import Action, Observation
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store = ReviewStateStore(str(Path(tmp.name) / "review.sqlite3"))
        store.create("r", 1, {"status": "running"})
        calls = []

        class Planner:
            name = "production_review_orchestrator"
            def choose_action(self, state):
                if state.get("done"):
                    return Action("complete_review", requires_human=True, input={"gate": "final"})
                return Action("assess_fulltext_eligibility", "tool", {"report_id": "10.1/x"})

        class Tool:
            name = "tool"
            def execute(self, state, action):
                calls.append("tool")
                return Observation(True, result={"state_update": {"done": True}})

        def hook():
            calls.append("hook")
            raise ValueError("a queued upload failed")

        orchestrator = Orchestrator("r", store, Planner(), {"tool": Tool()})
        orchestrator.between_actions = hook
        orchestrator.run()
        self.assertEqual(calls, ["hook", "tool", "hook"])
        self.assertTrue(store.get_state("r")["status"].startswith("awaiting_human"))


class WhereToOpenThePaper(unittest.TestCase):
    """The reviewer fetches a missing paper themselves; the card links to the article."""

    def test_the_doi_then_pubmed_then_nothing(self):
        from kherad.application.service.uploads import article_link
        self.assertEqual(article_link({"doi": "10.1136/BMJ.N71"})["link"], "https://doi.org/10.1136/bmj.n71")
        found = article_link({"resolved_identifiers": {"doi": "10.5555/found.later"}})
        self.assertEqual(found["link_label"], "doi:10.5555/found.later", "a DOI the review found later counts")
        self.assertEqual(article_link({"pmid": "33782057"})["link"], "https://pubmed.ncbi.nlm.nih.gov/33782057/")
        self.assertIsNone(article_link({"title": "t"})["link"])
        self.assertEqual(article_link({"doi": "10.1016/S0140-6736(20)30183-5"})["link"],
                         "https://doi.org/10.1016/s0140-6736(20)30183-5")
        self.assertIsNone(article_link({"doi": "10.1000/a b<c>"})["link"], "what is not a DOI is not linked")

    def test_each_listed_report_carries_its_link(self):
        Uploads.setUp(self)
        reports = {r["record_id"]: r for r in self.svc.uploads()["reports"]}
        self.assertEqual(reports["a"]["link"], "https://doi.org/10.1136/bmj.n71")
        self.assertEqual(reports["b"]["pmid"], "33789819")


if __name__ == "__main__":
    unittest.main()
