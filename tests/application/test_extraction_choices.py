"""A field may list the values it can take, and such a field is coded: given one of them, as written.

Free text never agrees with a codebook. Scored as AgentSLR scores field-level
extraction, Kherad's Lassa rows had population sex, group and sample type at F1
0.00, 0.03 and 0.07: the form asked for none of them from a list.
"""
from __future__ import annotations

import unittest

from kherad.agents.extraction.evaluator import LLMExtractor, LLMRelationalExtractor, code_rows
from kherad.agents.extraction.tool import ExtractedField, ExtractionResult, ExtractionTool
from kherad.agents.extraction.verification import check_row_quotes, option_of
from kherad.application.policy import normalise_extraction_schema
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import LLMSettings

FIELDS = ["Parameter type", "Parameter value", "Population group", "Country", "Study setting"]
GROUPS = {"Parameters": ["Parameter type", "Parameter value", "Population group"]}
CHOICES = {"Population group": ["General population", "Healthcare workers", "Unspecified"],
           "Study setting": ["Hospital based", "Community based"]}
PAPER = ("We tested 600 villagers of Bougouni District. Seroprevalence was 33.2%. "
         "Among 40 nurses of the district hospital it was 12.5%.")


class Client:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answers.pop(0) if self.answers else {}


def cell(value, span):
    return {"value": value, "units": None, "evidence_span": span}


class TheSchemaTakesOptions(unittest.TestCase):
    def test_options_are_kept_with_their_spacing_cleaned_and_a_schema_without_them_has_none(self):
        form = normalise_extraction_schema({"fields": FIELDS, "groups": GROUPS,
                                            "choices": {"Study setting": ["Hospital  based", " Community based "]}})
        self.assertEqual(form["choices"], {"Study setting": ["Hospital based", "Community based"]})
        self.assertNotIn("choices", normalise_extraction_schema({"fields": FIELDS, "choices": {}}))

    def test_options_that_cannot_be_chosen_between_are_refused(self):
        for choices, message in (({"Deaths": ["a", "b"]}, "does not ask for"), ({"Country": ["a"]}, "at least two"),
                                 ({"Country": ["a", "A"]}, "an option twice"), ({"Country": ["a", ""]}, "non-empty"),
                                 ({"Country": [str(n) for n in range(61)]}, "more than 60"), (["a"], "must map")):
            with self.subTest(choices=choices), self.assertRaisesRegex(ValueError, message):
                normalise_extraction_schema({"fields": FIELDS, "choices": choices})

    def test_a_group_keeps_one_field_the_report_states(self):
        with self.assertRaisesRegex(ValueError, "a row needs one field the report states"):
            normalise_extraction_schema({"fields": ["A", "B"], "groups": {"G": ["A", "B"]},
                                         "choices": {"A": ["x", "y"], "B": ["x", "y"]}})


class AnAnswerIsOneOfTheOptionsOrRefused(unittest.TestCase):
    def test_case_and_spacing_are_presentation_and_anything_else_is_another_answer(self):
        options = CHOICES["Population group"]
        self.assertEqual(option_of("general  POPULATION", options), "General population")
        self.assertIsNone(option_of("general public", options))
        self.assertIsNone(option_of(None, options))
        self.assertIsNone(option_of(["General population"], options))


class TheFieldExtractorIsToldTheOptions(unittest.TestCase):
    def test_the_options_are_sent_only_when_the_protocol_gave_any(self):
        client = Client({"fields": []}, {"fields": []})
        extractor = LLMExtractor(LLMSettings(model="m"), client)
        extractor(PAPER, FIELDS, "r1", "h", choices=CHOICES)
        extractor(PAPER, FIELDS, "r1", "h")
        self.assertIn("Field options:", client.sent[0][0])
        self.assertIn('"Study setting": ["Hospital based", "Community based"]', client.sent[0][1])
        self.assertNotIn("Field options:", client.sent[1][0])
        self.assertNotIn("The options of these fields", client.sent[1][1])

    def test_the_tool_writes_the_option_as_the_protocol_does_and_names_an_answer_outside_the_list(self):
        def extractor(text, schema, report_id, digest, outcomes=None, choices=None):
            return ExtractionResult(report_id, [ExtractedField("Study setting", "community BASED", "600 villagers"),
                                                ExtractedField("Population group", "villagers", "600 villagers")],
                                    digest, [])
        observation = ExtractionTool(extractor).execute({}, Action("extract_evidence", "structured_extraction", {
            "report_id": "r1", "document": PAPER, "schema": FIELDS, "choices": CHOICES}))
        payload = observation.result["state_update"]["extraction"]["r1"]
        self.assertEqual(payload["fields"][0]["value"], "Community based")
        self.assertEqual(payload["fields"][1]["value"], "villagers", "kept as given, for a person to code")
        self.assertIn("Population group: 'villagers' is not one of its options", payload["conflicts"])


class RowsAreFoundAndThenCoded(unittest.TestCase):
    FLAT = {"fields": [{"field": "Parameter type", "value": "seroprevalence", "evidence_span": "Seroprevalence was 33.2%"}]}
    ROWS = {"rows": [{"Parameter type": "seroprevalence", "Parameter value": 33.2,
                      "evidence_span": "Seroprevalence was 33.2%"},
                     {"Parameter type": "seroprevalence", "Parameter value": 12.5,
                      "evidence_span": "Among 40 nurses of the district hospital it was 12.5%"}]}

    def test_the_row_extractor_is_asked_for_what_the_report_states_and_the_coding_pass_for_the_rest(self):
        coded = {"rows": [{"row": 1, "Population group": "general population"},
                          {"row": 2, "Population group": "Healthcare workers"}]}
        client = Client(self.FLAT, self.ROWS, coded)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS, choices=CHOICES)
        self.assertEqual(len(client.sent), 3)
        self.assertIn("Fields of each row: Parameter type, Parameter value\n", client.sent[1][1] + "\n")
        self.assertIn('Fields to code, each with its options: {"Population group": ["General population"', client.sent[2][1])
        self.assertNotIn("Study setting", client.sent[2][1], "a field outside the group is not coded row by row")
        self.assertIn('{"row": 2, "Parameter type": "seroprevalence", "Parameter value": 12.5, '
                      '"quote": "Among 40 nurses of the district hospital it was 12.5%"}', client.sent[2][1])
        first, second = result.rows["Parameters"]
        self.assertEqual(first["Population group"], {"value": "General population", "coded": True})
        self.assertEqual(second["Population group"]["value"], "Healthcare workers")
        self.assertEqual(second["Parameter value"]["value"], 12.5)
        self.assertTrue(result.model_version.endswith("+rows-v2+coding-v1"), result.model_version)

    def test_an_answer_outside_the_options_is_not_kept_and_is_named(self):
        coded = {"rows": [{"row": 1, "Population group": "Villagers"}, {"row": 2, "Population group": None}]}
        client = Client(self.FLAT, self.ROWS, coded)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS, choices=CHOICES)
        self.assertTrue(all("Population group" not in row for row in result.rows["Parameters"]))
        self.assertIn("Parameters row 1, Population group: 'Villagers' is not one of its options", result.conflicts)

    def test_a_failed_coding_call_leaves_the_rows_as_they_were_found(self):
        client = Client(self.FLAT, self.ROWS, {"rows": []})
        result = LLMRelationalExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS,
                                                                        choices=CHOICES)
        self.assertEqual([row["Parameter value"]["value"] for row in result.rows["Parameters"]], [33.2, 12.5])
        self.assertTrue(any("rows of Parameters not coded" in note for note in result.conflicts), result.conflicts)
        self.assertIn("+rows-v2+coding-v1", result.model_version)

    def test_a_row_the_answer_leaves_out_is_left_uncoded(self):
        answers, refused = code_rows(Client({"rows": [{"row": "2", "Population group": {"value": "Unspecified"}}]}),
                                     PAPER, "Parameters", [{"Parameter value": cell(33.2, "33.2%")},
                                                           {"Parameter value": cell(12.5, "12.5%")}],
                                     {"Population group": CHOICES["Population group"]}, None)
        self.assertEqual(answers, [{}, {"Population group": {"value": "Unspecified", "coded": True}}])
        self.assertEqual(refused, [])

    def test_a_coded_value_has_no_quote_to_look_for(self):
        rows = {"Parameters": [{"Parameter value": cell(33.2, "Seroprevalence was 33.2%"),
                                "Population group": {"value": "General population", "coded": True}}]}
        self.assertEqual(check_row_quotes(rows, PAPER), [])
        self.assertNotIn("verification", rows["Parameters"][0]["Population group"])


class TheRequestCarriesThem(unittest.TestCase):
    def test_the_agent_asks_with_the_options_of_its_own_fields(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        form = {"fields": FIELDS, "groups": GROUPS, "choices": CHOICES}
        state = {"status": "running",
                 "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                                   "extraction_schema": form},
                 "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
                 "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
                 "fulltext_eligibility": {"r1": {"full_text_available": True,
                                                 "automated_final_decision": {"decision": "include", "automated": True}}}}
        action = FullTextAgent(None, ["Lassa"], ["Parameter value", "Population group"]).choose_action(state)
        self.assertEqual(action.name, "extract_evidence", action)
        self.assertEqual(action.input["choices"], {"Population group": CHOICES["Population group"]})


if __name__ == "__main__":
    unittest.main()
