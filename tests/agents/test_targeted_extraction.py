"""The targeted extractor: one analysis group asked of one report, answered in the relational form."""
from __future__ import annotations

import unittest
from typing import Any

from kherad.agents.extraction.targeted import LLMTargetedExtractor, asked
from kherad.agents.extraction.tool import ExtractionTool
from kherad.domain.contracts import Action
from kherad.infrastructure.llm import LLMSettings

PAPER = ("# Results\nDiscontinuation due to adverse events: dienogest 2/102, placebo 1/96.\n"
         "Pain score at 12 weeks: dienogest 2.1 (SD 1.0, n=100), placebo 3.4 (SD 1.2, n=95).")
GROUP = {"outcome": "Adverse effects", "meaning": "Side effects of treatment.",
         "subgroup": "Study withdrawal due to side effects", "comparison": "Dienogest versus placebo",
         "kind": "dichotomous"}
ANSWER = {
    "arms": [{"arm_id": "a1", "label": "dienogest", "role": "intervention", "evidence_span": "dienogest 2/102"},
             {"arm_id": "a2", "label": "placebo", "role": "control", "evidence_span": "placebo 1/96"}],
    "outcomes": [{"outcome_id": "o1", "name": "Discontinuation due to adverse events", "kind": "binary",
                  "evidence_span": "Discontinuation due to adverse events: dienogest 2/102, placebo 1/96."}],
    "results": [{"outcome_id": "o1", "arm_id": "a1", "is_primary": True, "events": 2, "n": 102,
                 "evidence_span": "dienogest 2/102"},
                {"outcome_id": "o1", "arm_id": "a2", "is_primary": True, "events": 1, "n": 96,
                 "evidence_span": "placebo 1/96"}]}


class Answers:
    def __init__(self, *answers: dict[str, Any]) -> None:
        self.answers, self.sent = list(answers), []

    def complete_json(self, system: str, user: str) -> dict[str, Any]:
        self.sent.append({"system": system, "user": user})
        return self.answers.pop(0)


def run(client: Answers, target: dict[str, Any] = GROUP):
    tool = ExtractionTool(LLMTargetedExtractor(LLMSettings(model="m"), client))
    return tool.execute({}, Action("extract", "structured_extraction",
                                   {"report_id": "r1", "document": PAPER, "schema": [], "target": target}))


class TargetedExtractionTest(unittest.TestCase):
    def test_the_group_is_stated_line_by_line_and_only_what_it_has(self) -> None:
        lines = asked(GROUP)
        self.assertIn("Outcome: Adverse effects", lines)
        self.assertIn("Subgroup or time point: Study withdrawal due to side effects", lines)
        self.assertIn("Comparison: Dienogest versus placebo", lines)
        self.assertTrue(any("dichotomous" in line for line in lines))
        bare = asked({"outcome": "Pain", "comparison": "A versus B", "kind": "continuous"})
        self.assertFalse(any(line.startswith(("Subgroup", "What the outcome")) for line in bare))
        self.assertTrue(any("continuous" in line for line in bare))

    def test_a_group_without_its_comparison_or_data_type_is_refused(self) -> None:
        for missing in ("comparison", "kind"):
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                asked({key: value for key, value in GROUP.items() if key != missing})
        with self.assertRaises(ValueError):
            asked({**GROUP, "kind": "time to event"})

    def test_the_answer_is_a_checked_relational_extraction_of_the_one_result(self) -> None:
        client = Answers(ANSWER)
        observation = run(client)
        self.assertTrue(observation.success)
        payload = observation.result["state_update"]["extraction"]["r1"]
        self.assertEqual(payload["extraction_form"], "relational")
        self.assertEqual(payload["fields"], [])
        self.assertEqual([r["events"] for r in payload["structured"]["results"]], [2, 1])
        self.assertIn("targeted-v1", payload["model_version"])
        self.assertEqual(len(client.sent), 1)     # every quote is in the paper: nothing is re-asked
        self.assertIn("record it alone", client.sent[0]["system"])
        self.assertIn("Outcome: Adverse effects", client.sent[0]["user"])

    def test_a_report_without_the_result_says_so_and_records_nothing(self) -> None:
        observation = run(Answers({"arms": [], "outcomes": [], "results": []}))
        payload = observation.result["state_update"]["extraction"]["r1"]
        self.assertEqual(payload["structured"]["results"], [])
        self.assertIn("the report gives no result for the group asked", payload["conflicts"])

    def test_a_quote_not_in_the_paper_is_asked_for_again(self) -> None:
        wrong = {**ANSWER, "results": [{**ANSWER["results"][0], "evidence_span": "dienogest two of 102"},
                                       ANSWER["results"][1]]}
        client = Answers(wrong, {"quotes": [{"where": "result 1", "evidence_span": "dienogest 2/102"}]})
        run(client)
        self.assertEqual(len(client.sent), 2)


if __name__ == "__main__":
    unittest.main()
