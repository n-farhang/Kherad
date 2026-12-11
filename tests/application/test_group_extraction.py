"""A review's extraction asked one analysis group at a time, and the synthesis placing each answer where it was asked."""
from __future__ import annotations

import unittest
from typing import Any

from kherad.agents.extraction.by_group import LLMGroupExtractor, merged, question
from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
from kherad.agents.synthesis import SynthesisTool
from kherad.agents.synthesis.harmonisation import LexicalHarmoniser
from kherad.agents.synthesis.results import relational_measures
from kherad.application.policy import normalise_synthesis_strategy
from kherad.domain.contracts import Action
from kherad.domain.declared_outcomes import asked_groups
from kherad.infrastructure.llm import LLMSettings

STRATEGY = normalise_synthesis_strategy({
    "outcome_selection": "reviewer", "group_by": ["comparison"], "allow_meta_analysis": True,
    "outcomes": [{"name": "Withdrawal", "definition": "Leaving the trial.", "data_type": "dichotomous"},
                 {"name": "Pain", "definition": "Pain score.", "data_type": "continuous", "time_window": "longest"}],
    "categories": {"comparison": ["Dienogest versus placebo", "Dienogest versus GnRH agonist"]},
    "category_definitions": {"comparison": {"Dienogest versus placebo": "Oral dienogest against a placebo pill."}}})
PAPER = ("Withdrawal due to adverse events: dienogest 2/102, placebo 1/96.\n"
         "Pain at 12 weeks: dienogest 2.1 (SD 1.0, n=100), placebo 3.4 (SD 1.2, n=95).")
WITHDRAWAL = {
    "arms": [{"arm_id": "a1", "label": "dienogest", "role": "intervention", "evidence_span": "dienogest 2/102"},
             {"arm_id": "a2", "label": "placebo", "role": "control", "evidence_span": "placebo 1/96"}],
    "outcomes": [{"outcome_id": "o1", "name": "Withdrawal due to adverse events", "kind": "binary",
                  "evidence_span": "Withdrawal due to adverse events: dienogest 2/102, placebo 1/96."}],
    "results": [{"outcome_id": "o1", "arm_id": "a1", "is_primary": True, "events": 2, "n": 102,
                 "evidence_span": "dienogest 2/102"},
                {"outcome_id": "o1", "arm_id": "a2", "is_primary": True, "events": 1, "n": 96,
                 "evidence_span": "placebo 1/96"}]}
EMPTY = {"arms": [], "outcomes": [], "results": []}


class Answers:
    """A client answering by the outcome and comparison named in the user message."""

    def __init__(self, answers: dict[tuple[str, str], dict[str, Any]]) -> None:
        self.answers, self.sent = answers, []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.sent.append(user)
        for (outcome, comparison), answer in self.answers.items():
            if f"Outcome: {outcome}\n" in user and f"Comparison: {comparison}" in user:
                return answer
        return EMPTY


class AskedGroupsTest(unittest.TestCase):
    def test_every_outcome_under_every_comparison_unless_the_analyses_are_planned(self) -> None:
        groups = asked_groups(STRATEGY)
        self.assertEqual(len(groups), 4)
        pain = next(g for g in groups if g["outcome"] == "Pain" and g["comparison"] == "Dienogest versus placebo")
        self.assertEqual((pain["kind"], pain["subgroup"], pain["comparison_meaning"]),
                         ("continuous", "longest follow-up", "Oral dienogest against a placebo pill."))
        planned = normalise_synthesis_strategy({**STRATEGY, "analyses": [
            {"outcome": "withdrawal", "comparison": "Dienogest versus placebo"},
            {"outcome": "Withdrawal", "comparison": "Dienogest versus placebo"}]})
        self.assertEqual([(g["outcome"], g["comparison"]) for g in asked_groups(planned)],
                         [("Withdrawal", "Dienogest versus placebo")])

    def test_a_group_that_cannot_be_asked_is_refused_by_name(self) -> None:
        for strategy, said in (({**STRATEGY, "outcomes": [{"name": "Pain"}]}, "'Pain' has none"),
                               ({**STRATEGY, "categories": {}, "category_definitions": {}}, "no comparison")):
            with self.subTest(said=said), self.assertRaisesRegex(ValueError, said):
                asked_groups(normalise_synthesis_strategy(strategy))
        for bad in ({"outcome": "Nausea", "comparison": "Dienogest versus placebo"},
                    {"outcome": "Pain", "comparison": "Dienogest versus surgery"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalise_synthesis_strategy({**STRATEGY, "analyses": [bad]})
        with self.assertRaises(ValueError):
            normalise_synthesis_strategy({**STRATEGY, "outcomes": [{"name": "Pain", "data_type": "time to event"}]})

    def test_the_comparison_is_asked_with_its_meaning(self) -> None:
        group = asked_groups(STRATEGY)[0]
        self.assertEqual(question(group)["comparison"], "Dienogest versus placebo. Oral dienogest against a placebo pill.")


class GroupExtractionTest(unittest.TestCase):
    def run_tool(self, client: Answers) -> dict[str, Any]:
        tool = ExtractionTool(LLMGroupExtractor(LLMSettings(model="m"), client))
        observation = tool.execute({}, Action("extract", "structured_extraction", {
            "report_id": "r1", "document": PAPER, "schema": [], "targets": asked_groups(STRATEGY)}))
        self.assertTrue(observation.success, observation.message)
        return observation.result["state_update"]["extraction"]["r1"]

    def test_each_group_is_asked_once_and_an_empty_answer_is_a_finding_not_a_conflict(self) -> None:
        client = Answers({("Withdrawal", "Dienogest versus placebo"): WITHDRAWAL})
        payload = self.run_tool(client)
        self.assertEqual(len(client.sent), 4)
        self.assertEqual(payload["conflicts"], [])
        structured = payload["structured"]
        self.assertEqual([g["results"] for g in structured["groups_asked"]], [2, 0, 0, 0])
        [outcome] = structured["outcomes"]
        self.assertEqual((outcome["outcome_id"], outcome["asked_outcome"], outcome["asked_comparison"]),
                         ("g1-o1", "Withdrawal", "Dienogest versus placebo"))
        self.assertEqual({r["arm_id"] for r in structured["results"]}, {"g1-a1", "g1-a2"})
        self.assertEqual(structured["verification"].get("ungrounded") or [], [])

    def test_answers_keep_apart_when_two_groups_reuse_one_id(self) -> None:
        both = merged([({"outcome": "A", "comparison": "X", "kind": "dichotomous"},
                        ExtractionResult("r", [], "", [], structured=WITHDRAWAL)),
                       ({"outcome": "B", "comparison": "X", "kind": "dichotomous"},
                        ExtractionResult("r", [], "", [], structured=WITHDRAWAL))])[0]
        self.assertEqual(len({o["outcome_id"] for o in both["outcomes"]}), 2)
        self.assertEqual(len({r["arm_id"] for r in both["results"]}), 4)


class PlacedTest(unittest.TestCase):
    def test_the_synthesis_places_an_answer_where_it_was_asked_and_never_harmonises_its_wording(self) -> None:
        asked: list[dict[str, Any]] = []

        def harmoniser(values: dict[str, list[Any]], **kw: Any) -> dict[str, Any]:
            asked.append(values)
            return LexicalHarmoniser()(values, **kw)

        structured, _ = merged([({"outcome": "Withdrawal", "comparison": "Dienogest versus placebo", "kind": "dichotomous"},
                                 ExtractionResult("r", [], "", [], structured=WITHDRAWAL))])
        measures = []
        for report in ("t1", "t2"):
            found, _ = relational_measures(structured, report)
            measures += [{**m, "measure_id": f"{report}#{i}", "study_id": report} for i, m in enumerate(found)]
        observation = SynthesisTool(harmoniser=harmoniser).execute({}, Action("synthesise", "synthesis", {
            "measures": measures, "strategy": STRATEGY, "allow_meta_analysis": True}))
        groups = observation.result["synthesis"]["groups"]
        pooled = [g for g in groups if g["comparable"]]
        self.assertTrue(pooled)     # one group per metric the arms give: odds ratio, risk ratio, difference
        self.assertEqual({(g["dimensions"]["outcome"], g["dimensions"]["comparison"]) for g in pooled},
                         {("Withdrawal", "Dienogest versus placebo")})
        self.assertFalse(any("Withdrawal due to adverse events" in v for values in asked for v in values.get("outcome", [])))
        self.assertFalse(any("dienogest vs placebo" in v for values in asked for v in values.get("comparison", [])))


if __name__ == "__main__":
    unittest.main()
