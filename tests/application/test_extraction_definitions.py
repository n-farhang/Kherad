"""A protocol may say what an extraction field means, and the extractor is told.

A name was all the extractor saw. On the Lassa benchmark "Outbreak country" was
filled with the country a modelling or surveillance study was done in, so most
reports were flagged as reporting an outbreak, which few did.
"""
from __future__ import annotations

import unittest

from kherad.application.policy import FIELD_DEFINITION_MAX, normalise_extraction_schema

OUTBREAK = "The country of a concluded outbreak the report describes with its case counts."


class TheSchemaTakesDefinitions(unittest.TestCase):
    def test_a_definition_is_kept_with_its_whitespace_folded(self):
        schema = normalise_extraction_schema({"fields": ["Outbreak country", "Deaths"],
                                              "definitions": {"Outbreak country": "  The country\n of an outbreak. "}})
        self.assertEqual(schema["definitions"], {"Outbreak country": "The country of an outbreak."})

    def test_a_schema_without_definitions_has_none(self):
        self.assertNotIn("definitions", normalise_extraction_schema({"fields": ["Deaths"], "definitions": {}}))
        self.assertNotIn("definitions", normalise_extraction_schema(["Deaths"]))

    def test_a_definition_of_a_field_not_asked_for_is_refused(self):
        with self.assertRaisesRegex(ValueError, "does not ask for"):
            normalise_extraction_schema({"fields": ["Deaths"], "definitions": {"Outbreak country": OUTBREAK}})

    def test_an_empty_or_overlong_definition_is_refused(self):
        for text in ("  ", "x" * (FIELD_DEFINITION_MAX + 1), 3):
            with self.subTest(text=str(text)[:10]), self.assertRaises(ValueError):
                normalise_extraction_schema({"fields": ["Deaths"], "definitions": {"Deaths": text}})

    def test_definitions_must_be_a_mapping(self):
        with self.assertRaisesRegex(ValueError, "must map field names"):
            normalise_extraction_schema({"fields": ["Deaths"], "definitions": ["Deaths"]})


def state(definitions):
    form = {"fields": ["Outbreak country", "Deaths"], **({"definitions": definitions} if definitions else {})}
    return {"status": "running",
            "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                              "extraction_schema": form},
            "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
            "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
            "fulltext_eligibility": {"r1": {"full_text_available": True,
                                            "automated_final_decision": {"decision": "include", "automated": True}}}}


class TheRequestCarriesThem(unittest.TestCase):
    def test_the_agent_asks_with_the_definitions_of_its_own_fields(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        action = FullTextAgent(None, ["Lassa"], ["Outbreak country"]).choose_action(
            state({"Outbreak country": OUTBREAK, "Deaths": "Deaths in that outbreak."}))
        self.assertEqual(action.name, "extract_evidence", action)
        self.assertEqual(action.input["definitions"], {"Outbreak country": OUTBREAK})

    def test_without_definitions_the_request_is_unchanged(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        action = FullTextAgent(None, ["Lassa"], ["Outbreak country"]).choose_action(state(None))
        self.assertNotIn("definitions", action.input)

    def test_the_tool_passes_them_on_and_an_older_extractor_still_answers_without(self):
        from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
        from kherad.domain.contracts import Action
        seen = {}

        def extractor(text, schema, report_id, digest, outcomes=None, definitions=None):
            seen["definitions"] = definitions
            return ExtractionResult(report_id, [], digest, [])

        def older(text, schema, report_id, digest, outcomes=None):
            return ExtractionResult(report_id, [], digest, [])
        request = {"report_id": "r1", "document": "Lassa fever in Edo State.", "schema": ["Outbreak country"]}
        ExtractionTool(extractor).execute({}, Action("extract_evidence", "structured_extraction",
                                                     {**request, "definitions": {"Outbreak country": OUTBREAK}}))
        self.assertEqual(seen["definitions"], {"Outbreak country": OUTBREAK})
        observation = ExtractionTool(older).execute({}, Action("extract_evidence", "structured_extraction", request))
        self.assertTrue(observation.success, observation.message)


class TheModelIsTold(unittest.TestCase):
    def test_both_extractors_send_the_definitions_only_when_there_are_some(self):
        from kherad.agents.extraction.evaluator import LLMRelationalExtractor
        from kherad.infrastructure.llm import LLMSettings

        class Client:
            def __init__(self):
                self.sent = []

            def complete_json(self, system, user):
                self.sent.append((system, user))
                return {"fields": []} if len(self.sent) == 1 else {}
        for definitions, expected in (({"Outbreak country": OUTBREAK}, True), (None, False)):
            client = Client()
            LLMRelationalExtractor(LLMSettings(model="m"), client)(
                "Lassa fever in Edo State.", ["Outbreak country"], "r1", "h", definitions=definitions)
            system, user = client.sent[0]   # the field extractor's call; the relational form has no fields
            self.assertEqual("Field definitions:" in system, expected)
            self.assertEqual(OUTBREAK in user, expected)


if __name__ == "__main__":
    unittest.main()
