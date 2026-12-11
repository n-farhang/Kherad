"""A protocol saved from one review starts another, and never changes an approved one."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from kherad.application.policy import PROTOCOL_FIELDS
from kherad.application.registry import ReviewRegistry
from kherad.domain import protocol_template
from kherad.domain.errors import InvalidRequest
from kherad.domain.protocol_template import KIND, read_template
from kherad.domain.state.keys import StateKey

STRATEGY = {"database_queries": {"pubmed": '("sleep"[Title/Abstract]) AND (actigraphy[Title/Abstract])'},
            "concepts": {"condition": ["sleep"]}, "max_revisions": 2, "notes": "Run in June."}
PROTOCOL = {"title": "Sleep and actigraphy", "research_question": "Does actigraphy measure sleep?",
            "inclusion_criteria": ["Adults", "Actigraphy"], "exclusion_criteria": ["Case reports"],
            "search_sources": ["pubmed", "crossref"], "search_strategy": STRATEGY,
            "population": "Adults", "outcomes": ["total sleep time"],
            "search_policy": {"max_records_per_source": 50},
            "screening_policy": {"models": ["a", "b", "c"]}, "version": 1,
            "human_approval_gates": ["criteria", "search", "screening", "final"]}
BLANK = {"research_question": "placeholder", "search_sources": ["pubmed"], "version": 1,
         "human_approval_gates": ["criteria", "search", "screening", "final"]}


class ProtocolTemplates(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        self.reg.create(PROTOCOL, "source")
        self.template = self.reg.service("source").export_protocol()

    def tearDown(self):
        self.tmp.cleanup()

    def events(self, review_id, action):
        return [e for e in self.reg.service(review_id).store.events(review_id) if e["action"] == action]

    def test_the_template_fields_are_the_protocol_fields(self):
        self.assertEqual(set(protocol_template.PROTOCOL_FIELDS), set(PROTOCOL_FIELDS))

    def test_export_carries_the_question_criteria_and_search_and_nothing_run(self):
        protocol = self.template["protocol"]
        self.assertEqual(self.template["kind"], KIND)
        for key in ("title", "research_question", "inclusion_criteria", "exclusion_criteria",
                    "search_sources", "search_strategy", "population", "outcomes", "search_policy"):
            self.assertEqual(protocol[key], PROTOCOL[key], key)
        self.assertNotIn("screening_policy", protocol)
        self.assertEqual(self.template["source"]["review_id"], "source")
        self.assertEqual(self.template["source"]["exported_by"], "me")
        json.dumps(self.template)  # it is saved as a file

    def test_import_fills_a_new_review_and_records_where_it_came_from(self):
        self.reg.create(BLANK, "target")
        service = self.reg.service("target")
        service.import_protocol(json.loads(json.dumps(self.template)))
        config = service.configuration()
        for key in ("research_question", "inclusion_criteria", "search_sources", "search_strategy",
                    "population", "search_policy"):
            self.assertEqual(config[key], PROTOCOL[key], key)
        self.assertEqual(service._state()["inclusion_criteria"], PROTOCOL["inclusion_criteria"])
        self.assertFalse(service._state().get(StateKey.CRITERIA_APPROVED))
        event = self.events("target", "protocol_template_imported")[-1]
        self.assertEqual(json.loads(event["input_json"])["template_source"]["review_id"], "source")

    def test_an_approved_protocol_is_not_replaced(self):
        self.reg.create(BLANK, "approved")
        service = self.reg.service("approved")
        service.store.record_event("approved", event_id="approve", action="approve_criteria",
                                   state_update={StateKey.CRITERIA_APPROVED: True})
        with self.assertRaisesRegex(RuntimeError, "already approved"):
            service.import_protocol(self.template)
        self.assertEqual(service.configuration()["research_question"], "placeholder")
        self.assertEqual(self.events("approved", "protocol_template_imported"), [])

    def test_a_bad_file_is_refused_with_its_reason_and_changes_nothing(self):
        self.reg.create(BLANK, "target")
        service = self.reg.service("target")
        broken = copy.deepcopy(self.template)
        broken["protocol"]["inclusion_criteria"] = "Adults"
        unknown = copy.deepcopy(self.template)
        unknown["protocol"]["screening_policy"] = {}
        no_question = copy.deepcopy(self.template)
        no_question["protocol"]["research_question"] = " "
        cases = {"not a protocol template": {"records": []},
                 "schema version": {**self.template, "schema_version": 9},
                 "list of text": broken, "does not know: screening_policy": unknown,
                 "research_question is missing": no_question}
        for message, document in cases.items():
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                service.import_protocol(document)
        self.assertEqual(service.configuration()["research_question"], "placeholder")

    def test_a_new_review_starts_from_a_template_with_its_own_title(self):
        summary = self.reg.create({"title": "Replication", "version": 1,
                                   "human_approval_gates": ["criteria", "final"]}, "copy", self.template)
        self.assertEqual(summary["title"], "Replication")
        config = self.reg.service("copy").configuration()
        self.assertEqual(config["search_strategy"], STRATEGY)
        self.assertEqual(config["title"], "Replication")
        self.assertEqual(self.reg.service("copy")._state().get(StateKey.RECORDS) or {}, {})
        self.assertEqual(len(self.events("copy", "protocol_template_imported")), 1)

    def test_a_bad_template_leaves_no_half_made_review(self):
        with self.assertRaises(InvalidRequest):
            self.reg.create({"title": "x", "version": 1}, "nothing", {"kind": KIND, "schema_version": 1})
        self.assertNotIn("nothing", self.reg.ids())

    def test_text_is_kept_as_data(self):
        document = copy.deepcopy(self.template)
        document["protocol"]["title"] = "<script>alert(1)</script>"
        fields, _ = read_template(document)
        self.assertEqual(fields["title"], "<script>alert(1)</script>")


if __name__ == "__main__":
    unittest.main()
