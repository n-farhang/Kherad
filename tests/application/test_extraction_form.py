"""A model proposes the extraction form from the review's question; a reviewer saves it, or does not.

A review made in the workspace began with an empty form whatever its field, and a form
that fits one field -- an epidemiological parameter's class, a population's sex -- says
nothing a review of software or circuits needs. So the form is proposed for the review
in hand, held to the rules a saved form is held to, and changes nothing until it is saved.
"""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from kherad.agents.extraction.form import LLMFormProposer, checked_form
from kherad.application.policy import normalise_extraction_schema
from kherad.infrastructure.llm import LLMSettings

PROPOSED = {
    "rationale": "Each paper evaluates several models on several datasets.",
    "fields": [
        {"name": "Programming language", "definition": "The language of the code studied.", "group": None, "options": None},
        {"name": "Dataset", "definition": "The dataset a result is on.", "group": "Results", "options": []},
        {"name": "Metric", "definition": "The measure reported.", "group": "Results",
         "options": ["AUROC", "F1", "F1", "Not stated"]},
        {"name": "Value", "definition": "The number as printed.", "group": "Results"},
        {"name": "Validation", "definition": "How it was validated.", "group": "Design", "options": ["Cross", "Hold-out"]},
        {"name": "Dataset", "definition": "again"}, {"name": " "}, "not a field",
        {"name": "Open source", "options": ["Yes"]},
    ],
    "groups": [{"name": "Results", "row": "One row for each model on each dataset."},
               {"name": "Nothing", "row": "No field is in it."}],
}


class Client:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


class TheProposalIsHeldToWhatAFormCanBe(unittest.TestCase):
    def test_what_the_protocol_can_hold_is_kept_and_the_rest_is_dropped(self):
        form = checked_form(PROPOSED)
        self.assertEqual(form["fields"], ["Programming language", "Dataset", "Metric", "Value", "Validation", "Open source"])
        self.assertEqual(form["groups"], {"Results": ["Dataset", "Metric", "Value"], "Design": ["Validation"]})
        self.assertEqual(form["choices"], {"Metric": ["AUROC", "F1", "Not stated"]},
                         "one option is no choice; a group whose every field has options keeps none")
        self.assertEqual(form["definitions"]["Results"], "One row for each model on each dataset.")
        self.assertNotIn("Nothing", form["definitions"])
        self.assertEqual(normalise_extraction_schema(form), form, "a proposal can be saved as it is shown")

    def test_an_answer_that_names_no_field_is_no_proposal(self):
        for raw in ({}, {"fields": "Dataset"}, {"fields": [{"name": ""}]}, None):
            with self.subTest(raw=raw):
                self.assertIsNone(checked_form(raw))


class TheModelIsToldTheReviewAndNothingElse(unittest.TestCase):
    def test_the_question_and_criteria_are_sent_and_a_form_in_use_is_revised(self):
        client = Client(PROPOSED)
        proposer = LLMFormProposer(LLMSettings(model="m"), client)
        result = proposer(question="How well do models predict defects?", inclusion=["public dataset"], exclusion=[])
        system, user = client.sent[0]
        self.assertIn("How well do models predict defects?", user)
        self.assertIn("public dataset", user)
        self.assertIn("Take nothing from another discipline by habit", system)
        self.assertNotIn("already in use", system)
        self.assertEqual(result["rationale"], PROPOSED["rationale"])
        self.assertTrue(result["model_version"].endswith("/form-v1"), result["model_version"])
        proposer(question="q", current={"fields": ["Dataset"]})
        system, user = client.sent[1]
        self.assertIn("already in use", system)
        self.assertIn('Form in use: {"fields": ["Dataset"]}', user)

    def test_no_field_proposed_is_an_error_the_reviewer_is_told(self):
        with self.assertRaisesRegex(ValueError, "proposed no field"):
            LLMFormProposer(LLMSettings(model="m"), Client({"fields": []}))(question="q")


class TheServiceProposesAndSavesNothing(unittest.TestCase):
    def service(self, proposer):
        from contextlib import contextmanager

        from kherad.application.service import config
        events = []
        saved = {"research_question": "How well do models predict defects?", "inclusion_criteria": ["public dataset"],
                 "extraction_schema": {"fields": ["Dataset"]}}

        @contextmanager
        def exclusive():
            yield
        service = SimpleNamespace(
            orchestrator=SimpleNamespace(form_proposer=proposer), configuration=lambda: dict(saved),
            review_id="r", reviewer="ada", _event_id=lambda kind: f"{kind}-1", _exclusive=exclusive,
            store=SimpleNamespace(record_event=lambda review_id, **event: events.append(event)))
        return config, service, events, saved

    def test_the_proposal_is_returned_and_recorded_and_the_protocol_is_as_it_was(self):
        proposer = LLMFormProposer(LLMSettings(model="m"), Client(PROPOSED))
        config, service, events, saved = self.service(proposer)
        result = config.propose_extraction_form(service)
        self.assertEqual(result["form"]["groups"]["Results"], ["Dataset", "Metric", "Value"])
        self.assertEqual(saved["extraction_schema"], {"fields": ["Dataset"]})
        (event,) = events
        self.assertEqual((event["action"], event["agent"]), ("extraction_form_proposed", "extraction_form_proposer"))
        self.assertNotIn("state_update", event)
        self.assertEqual(event["human_review"], {"requested_by": "ada"})
        self.assertEqual(event["model_version"], result["model_version"])

    def test_without_a_model_it_says_so_and_a_failed_call_records_nothing(self):
        config, service, events, _ = self.service(None)
        with self.assertRaisesRegex(RuntimeError, "no model is configured"):
            config.propose_extraction_form(service)
        config, service, events, _ = self.service(LLMFormProposer(LLMSettings(model="m"), Client(RuntimeError("down"))))
        with self.assertRaisesRegex(RuntimeError, "down"):
            config.propose_extraction_form(service)
        self.assertEqual(events, [])


if __name__ == "__main__":
    unittest.main()
