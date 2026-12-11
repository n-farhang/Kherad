"""A protocol may say which fields repeat together, and every instance is extracted as its own row.

One value per field recorded one parameter of a Lassa paper that estimated six:
PERG's rows the run missed were mostly on papers with several parameters, and
their numbers were in the text the extractor read.
"""
from __future__ import annotations

import unittest

from kherad.agents.extraction.evaluator import LLMExtractor, LLMRelationalExtractor
from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
from kherad.application.policy import normalise_extraction_schema
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import LLMSettings

FIELDS = ["Parameter type", "Parameter value", "Outbreak country", "Deaths"]
GROUPS = {"Parameters": ["Parameter type", "Parameter value"], "Outbreaks": ["Outbreak country", "Deaths"]}
PAPER = ("The case fatality rate was 36% (95% CI 30-42). The median time from onset to death was 10 days. "
         "The outbreak in Edo State caused 12 deaths.")


class Client:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answers.pop(0) if self.answers else {}


def cell(value, span, units=None):
    return {"value": value, "units": units, "evidence_span": span}


class TheSchemaTakesGroups(unittest.TestCase):
    def test_groups_are_kept_and_a_schema_without_them_has_none(self):
        self.assertEqual(normalise_extraction_schema({"fields": FIELDS, "groups": GROUPS})["groups"], GROUPS)
        self.assertNotIn("groups", normalise_extraction_schema({"fields": FIELDS, "groups": {}}))

    def test_a_group_naming_a_field_not_asked_for_or_one_already_grouped_is_refused(self):
        for groups, message in (({"P": ["Parameter unit"]}, "does not ask for"),
                                ({"P": ["Deaths"], "O": ["Deaths"]}, "in two groups"),
                                ({"P": []}, "must list"), (["Deaths"], "must map")):
            with self.subTest(groups=groups), self.assertRaisesRegex(ValueError, message):
                normalise_extraction_schema({"fields": FIELDS, "groups": groups})


class TheExtractorListsEveryInstance(unittest.TestCase):
    def test_each_parameter_is_a_row_and_a_group_with_no_field_value_is_not_asked(self):
        rows = {"rows": [{"Parameter type": cell("case fatality rate", "The case fatality rate was 36%"),
                          "Parameter value": cell(36, "The case fatality rate was 36%", "%")},
                         {"Parameter type": cell("onset to death", "time from onset to death was 10 days"),
                          "Parameter value": cell(10, "time from onset to death was 10 days", "days"),
                          "Not a field": cell(1, "x")},
                         {"Parameter type": cell(None, None)}]}
        client = Client({"fields": [{"field": "Parameter type", "value": "case fatality rate",
                                     "evidence_span": "The case fatality rate was 36%"}]}, rows)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS)
        self.assertEqual(len(client.sent), 2, "Outbreaks had no value in the fields, so it is not asked")
        self.assertEqual([row["Parameter value"]["value"] for row in result.rows["Parameters"]], [36, 10])
        self.assertNotIn("Not a field", result.rows["Parameters"][1])
        self.assertEqual(result.rows["Outbreaks"], [])
        self.assertTrue(result.model_version.endswith("+rows-v2"), result.model_version)
        self.assertIn("Kind of row: Parameters", client.sent[1][1])

    def test_an_answer_that_says_the_report_does_not_say_is_no_value(self):
        """A converter review stored "Not stated" as a measurement method, with a quote no verifier found."""
        rows = {"rows": [{"Parameter type": cell("case fatality rate", "The case fatality rate was 36%"),
                          "Parameter value": cell("Not reported", "The case fatality rate was 36%")},
                         {"Parameter type": cell("N/A", None), "Parameter value": cell("not stated.", None)}]}
        client = Client({"fields": [{"field": "Parameter type", "value": "case fatality rate",
                                     "evidence_span": "The case fatality rate was 36%"},
                                    {"field": "Deaths", "value": "Not stated", "evidence_span": "x"},
                                    {"field": "Outbreak country", "value": "None", "evidence_span": "x"}]}, rows)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h",
                                                              groups={"Parameters": GROUPS["Parameters"]})
        self.assertEqual({field.field for field in result.fields}, {"Parameter type", "Outbreak country"},
                         "a bare None may be the answer; 'Not stated' is not one")
        self.assertIn("Deaths: not reported", result.conflicts)
        self.assertEqual(result.rows["Parameters"], [{"Parameter type": {
            "value": "case fatality rate", "units": None, "evidence_span": "The case fatality rate was 36%"}}])

    def test_not_stated_stays_an_answer_where_the_form_offers_it(self):
        client = Client({"fields": [{"field": "Deaths", "value": "Not stated", "evidence_span": "12 deaths"}]})
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h",
                                                              choices={"Deaths": ["Reported", "Not stated"]})
        self.assertEqual([(field.field, field.value) for field in result.fields], [("Deaths", "Not stated")])

    def test_a_row_of_bare_values_with_one_quote_is_read_with_that_quote(self):
        """Muse Glimmer wrote rows this way, and every one was dropped: 16 of PERG's 42 parameter papers had none."""
        rows = {"rows": [{"Parameter type": "case fatality rate", "Parameter value": 36,
                          "evidence_span": "The case fatality rate was 36%"},
                         {"Parameter type": cell("onset to death", "time from onset to death was 10 days"),
                          "Parameter value": 10, "evidence_span": "onset to death was 10 days"}]}
        client = Client({"fields": [{"field": "Parameter type", "value": "x", "evidence_span": "x"}]}, rows)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS)
        first, second = result.rows["Parameters"]
        self.assertEqual(first["Parameter value"], {"value": 36, "units": None,
                                                    "evidence_span": "The case fatality rate was 36%"})
        self.assertEqual(second["Parameter type"]["evidence_span"], "time from onset to death was 10 days")
        self.assertEqual(second["Parameter value"]["evidence_span"], "onset to death was 10 days")

    def test_rows_that_cannot_be_read_are_a_conflict_and_not_an_empty_group(self):
        rows = {"rows": [{"Parameter type": {"nested": "x"}, "Parameter value": [36]}]}
        client = Client({"fields": [{"field": "Parameter type", "value": "x", "evidence_span": "x"}]}, rows)
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS)
        self.assertNotIn("Parameters", result.rows)
        self.assertTrue(any("rows of Parameters not extracted" in note and "none could be read" in note
                            for note in result.conflicts), result.conflicts)

    def test_a_definition_of_the_group_says_what_one_row_is_and_only_the_row_extractor_is_told(self):
        rule = "The overall estimate; three or more subgroups are one row."
        form = normalise_extraction_schema({"fields": FIELDS, "groups": GROUPS,
                                            "definitions": {"Parameters": rule, "Deaths": "Deaths in the outbreak."}})
        client = Client({"fields": [{"field": "Parameter value", "value": 36, "evidence_span": "36%"}]}, {"rows": []})
        LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS,
                                                     definitions=form["definitions"])
        (flat_system, flat_user), (row_system, row_user) = client.sent
        self.assertNotIn(rule, flat_user)
        self.assertIn("Deaths in the outbreak.", flat_user)
        self.assertIn("Row definition:", row_system)
        self.assertIn(f"What one row is: {rule}", row_user)
        self.assertNotIn("Field definitions:", row_system, "no field of this group is defined")
        with self.assertRaisesRegex(ValueError, "has the name of a field"):
            normalise_extraction_schema({"fields": FIELDS, "groups": {"Deaths": ["Outbreak country"]}})

    def test_without_groups_nothing_more_is_asked(self):
        client = Client({"fields": []}, {})
        result = LLMRelationalExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h")
        self.assertIsNone(result.rows)
        self.assertEqual(len(client.sent), 2)

    def test_a_failed_row_call_leaves_the_fields_standing(self):
        class Failing(Client):
            def complete_json(self, system, user):
                if "Kind of row" in user:
                    raise RuntimeError("timed out")
                return super().complete_json(system, user)
        client = Failing({"fields": [{"field": "Deaths", "value": 12, "evidence_span": "caused 12 deaths"}]})
        result = LLMExtractor(LLMSettings(model="m"), client)(PAPER, FIELDS, "r1", "h", groups=GROUPS)
        self.assertEqual([field.field for field in result.fields], ["Deaths"])
        self.assertTrue(any("rows of Outbreaks not extracted" in note for note in result.conflicts))


class TheToolChecksEveryRowQuote(unittest.TestCase):
    def test_a_row_quote_not_in_the_paper_is_marked_and_named(self):
        rows = {"Parameters": [{"Parameter value": cell(36, "The case fatality rate was 36%")},
                               {"Parameter value": cell(50, "a fatality rate of 50%")}]}
        seen = {}

        def extractor(text, schema, report_id, digest, outcomes=None, definitions=None, groups=None):
            seen["groups"] = groups
            return ExtractionResult(report_id, [], digest, [], rows=rows)
        observation = ExtractionTool(extractor).execute({}, Action("extract_evidence", "structured_extraction", {
            "report_id": "r1", "document": PAPER, "schema": FIELDS, "groups": GROUPS}))
        payload = observation.result["state_update"]["extraction"]["r1"]
        self.assertEqual(seen["groups"], GROUPS)
        cells = [row["Parameter value"]["verification"]["valid"] for row in payload["rows"]["Parameters"]]
        self.assertEqual(cells, [True, False])
        self.assertIn("Parameters row 2, Parameter value: evidence span not found in document", payload["conflicts"])


class TheRequestCarriesThem(unittest.TestCase):
    def test_the_agent_asks_with_the_groups_of_its_own_fields(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        form = {"fields": FIELDS, "groups": GROUPS}
        state = {"status": "running",
                 "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                                   "extraction_schema": form},
                 "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
                 "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
                 "fulltext_eligibility": {"r1": {"full_text_available": True,
                                                 "automated_final_decision": {"decision": "include", "automated": True}}}}
        action = FullTextAgent(None, ["Lassa"], ["Parameter type", "Parameter value"]).choose_action(state)
        self.assertEqual(action.name, "extract_evidence", action)
        self.assertEqual(action.input["groups"], {"Parameters": ["Parameter type", "Parameter value"]})


class TheReviewCountsThem(unittest.TestCase):
    def stage(self, extraction):
        from kherad.domain.derivations import derive_workflow
        state = {"review_config": {"extraction_schema": {"fields": FIELDS, "groups": GROUPS}}, "extraction": extraction}
        return next(s for s in derive_workflow(state, [])["stages"] if s["key"] == "extraction")

    def test_rows_are_counted_and_a_form_with_groups_that_got_none_says_so(self):
        field = {"field": "Deaths", "value": 12, "evidence_span": "caused 12 deaths"}
        rows = {"Parameters": [{"Parameter value": cell(36, "x")}, {"Parameter value": cell(10, "y")}], "Outbreaks": []}
        found = self.stage({"r1": {"fields": [field], "rows": rows}, "r2": {"fields": [field]}})
        self.assertEqual((found["metrics"]["rows"], found["metrics"]["reports_with_rows"]), (2, 1))
        self.assertFalse(any("No rows" in w for w in found["warnings"]))
        none = self.stage({"r1": {"fields": [field], "rows": {"Parameters": []}}, "r2": {"fields": [field]}})
        self.assertTrue(any("No rows were extracted from 2 report(s)" in w and "Outbreaks, Parameters" in w
                            for w in none["warnings"]), none["warnings"])


if __name__ == "__main__":
    unittest.main()
