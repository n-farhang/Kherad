"""Agents write a paragraph of the results, a second reads it, the first revises, and the checks decide.

What must hold whoever writes: every number and citation printed is the
ledger's, a draft that types a number or drops a fact is never printed, a
sentence the reviewer finds overstated goes back to the writer, and a paragraph
that still fails is the code's -- so the worst case is the report as it was.
"""
from __future__ import annotations

import re
import unittest

from kherad.agents.reporting import (
    Paragraphs,
    ReportingAgent,
    ReportWritingTool,
    narrative_report,
    report_paragraphs,
)
from kherad.agents.reporting.evaluator import verdicts
from kherad.agents.reporting.paragraphs import Paragraph
from kherad.agents.reporting.verification import KEPT_TERMS, Problem, check, sentences_of
from kherad.domain.contracts import Action
from kherad.domain.derivations.stages import reporting as reporting_stage
from kherad.domain.report_facts import Fact
from kherad.domain.state.keys import StateKey
from tests.support.report_review import review


def state() -> dict:
    made = review()
    made[StateKey.PRISMA_REPORT] = {"counts": {"records_identified": 40, "unique_records": 35, "records_screened": 35,
                                               "studies_included": 4, "reports_included": 4},
                                    "full_text_exclusion_reasons": {}}
    return made


def pooled(made: dict):
    return next(p for p in report_paragraphs(made) if p.key == "syntheses.group-1")


def draft_of(paragraph, extra: str = "") -> list[str]:
    """A draft that names every fact and study once, as a writer following the rules would."""
    facts = " ".join(f"[[{h}]]" for h in paragraph.fact_handles)
    studies = "; ".join(f"[[{h}]]" for h in paragraph.study_handles)
    kept = ", ".join(term for term, forms in KEPT_TERMS.items() if re.search(rf"\b(?:{forms})\b", paragraph.reference, re.I))
    said = f"The studies ({studies}) gave these values: {facts}" if studies else f"The values were {facts}"
    return [said + (f", in the terms {kept}." if kept else ".") + extra]


class Writer:
    """Answers with the drafts it was given, in order, and keeps what it was shown."""
    model, model_version = "writer-model", "writer-model/v"

    def __init__(self, *drafts):
        self.drafts, self.shown = list(drafts), []

    def write(self, paragraph):
        return {"sentences": self.drafts.pop(0)}

    def revise(self, paragraph, draft, problems):
        self.shown.append(problems)
        return {"sentences": self.drafts.pop(0)}


class Reviewer:
    model, model_version = "reviewer-model", "reviewer-model/v"

    def __init__(self, *findings):
        self.findings, self.read = list(findings), []

    def review(self, paragraph, sentences):
        self.read.append(sentences)
        return self.findings.pop(0) if self.findings else []


class ThePlan(unittest.TestCase):
    def test_the_writable_paragraphs_are_those_whose_numbers_are_facts(self):
        keys = [p.key for p in report_paragraphs(state())]
        self.assertEqual(keys, ["selection", "characteristics.overview", "bias.results", "syntheses.group-1", "syntheses.group-2"])

    def test_a_paragraph_is_given_the_facts_the_code_printed_and_the_studies_it_cited(self):
        paragraph = pooled(state())
        self.assertIn("group.group-1.pooled.estimate", [f.id for f in paragraph.facts])
        self.assertNotIn("group.group-1.excluding_assumed_se.estimate", [f.id for f in paragraph.facts])
        self.assertEqual([study for study, _ in paragraph.studies], ["10.1/a", "10.1/c", "10.1/b"], "by year")
        self.assertIn("the summary AUROC was", paragraph.reference)

    def test_what_the_code_prints_from_a_list_is_given_too(self):
        """The designs and the exclusion reasons are printed one by one; a writer not given them left them out."""
        made = state()
        made[StateKey.PRISMA_REPORT]["counts"].update(records_requiring_full_text=14, reports_assessed=14, reports_excluded=10)
        made[StateKey.PRISMA_REPORT]["full_text_exclusion_reasons"] = {"wrong_population": 6, "wrong_outcome": 4}
        given = {p.key: [f.id for f in p.facts] for p in report_paragraphs(made)}
        self.assertIn("studies.design.cross-sectional study", given["characteristics.overview"])
        self.assertIn("studies.design_unreported", given["characteristics.overview"])
        self.assertIn("selection.excluded.wrong_population", given["selection"])
        self.assertFalse([i for i in given["characteristics.overview"] if i.startswith("study.")], "the overview's own")

    def test_the_fingerprint_moves_with_a_fact_and_not_with_anything_else(self):
        first, moved = state(), state()
        moved["synthesis"]["groups"][0]["analysis"]["pooled"]["estimate_natural"] = 0.5
        self.assertEqual(pooled(first).fingerprint, pooled(state()).fingerprint)
        self.assertNotEqual(pooled(first).fingerprint, pooled(moved).fingerprint)


class RiskOfBias(unittest.TestCase):
    """How the studies were judged is writable: its counts are facts, and an instrument's name is the writer's to type."""

    def setUp(self):
        self.state = state()
        self.paragraph = next(p for p in report_paragraphs(self.state) if p.key == "bias.results")

    def test_the_paragraph_is_given_each_count_it_prints_and_the_instruments_names(self):
        self.assertEqual([f.id for f in self.paragraph.facts], [
            "bias.ai_prediction.studies", "bias.ai_prediction.overall.high", "bias.ai_prediction.overall.low",
            "bias.ai_prediction.domain.data_leakage", "bias.ai_prediction.domain.calibration",
            "bias.observational.studies", "bias.observational.overall.some_concerns",
            "bias.observational.domain.confounding"])
        self.assertEqual(self.paragraph.terms, ("PROBAST (adapted)", "ROBINS-I (adapted)"))
        self.assertEqual(self.paragraph.studies, ())

    def test_an_instruments_name_may_be_typed_and_no_other_number(self):
        named = Paragraph("bias.results", "Risk of bias in studies", self.paragraph.facts, (), "", ("RoB 2",))
        self.assertEqual(check(draft_of(named, " RoB 2 was applied."), named), [])
        self.assertEqual([p.kind for p in check(draft_of(named, " RoB 3 was applied."), named)], ["typed_number"])
        self.assertEqual([p.kind for p in check(draft_of(self.paragraph, " RoB 2 was applied."), self.paragraph)],
                         ["typed_number"], "a name the paragraph does not use is a number like any other")

    def test_the_agents_paragraph_stands_in_its_place_until_a_judgement_changes(self):
        stored = ReportWritingTool(Writer(draft_of(self.paragraph)), Reviewer()).write(self.paragraph)
        counts = self.state[StateKey.PRISMA_REPORT]["counts"]
        report = narrative_report(self.state, counts, {}, Paragraphs({"bias.results": stored}))
        bias = next(s for s in report["sections"] if s["key"] == "bias")
        self.assertEqual(report["agent_paragraphs"], ["bias.results"])
        self.assertEqual("".join(r["text"] for r in bias["paragraphs"][1]), "The values were 2 1 1 1 1 1 1 1, in the terms assessed.")
        self.assertTrue("".join(r["text"] for r in bias["paragraphs"][0]).startswith("Risk of bias was assessed in"))
        self.state["risk_of_bias"]["10.1/b"]["items"][0]["judgment"] = "high"   # an assessment moved on
        report = narrative_report(self.state, counts, {}, Paragraphs({"bias.results": stored}))
        bias = next(s for s in report["sections"] if s["key"] == "bias")
        self.assertNotIn("agent_paragraphs", report)
        self.assertEqual(bias["writing"][1]["state"], "stale")
        self.assertIn("Under PROBAST (adapted), of 2 studies assessed, 2 at high risk overall",
                      "".join(r["text"] for r in bias["paragraphs"][1]))


class TheChecks(unittest.TestCase):
    def setUp(self):
        self.paragraph = pooled(state())

    def kinds(self, sentences):
        return sorted({p.kind for p in check(sentences, self.paragraph)})

    def test_a_draft_that_names_every_fact_and_study_passes(self):
        self.assertEqual(check(draft_of(self.paragraph), self.paragraph), [])
        self.assertEqual(check(draft_of(self.paragraph, " The interval was a 95% CI (Figure 1)."), self.paragraph), [])

    def test_a_number_the_writer_typed_is_refused_in_digits_or_in_words(self):
        self.assertEqual(self.kinds(draft_of(self.paragraph, " The AUROC was 0.76.")), ["typed_number"])
        self.assertEqual(self.kinds(draft_of(self.paragraph, " Three studies agreed.")), ["typed_number"])
        self.assertEqual(self.kinds(draft_of(self.paragraph, " Rykov (2021) agreed.")), ["typed_number"])

    def test_a_sentence_that_would_open_with_a_number_is_refused(self):
        self.assertEqual(self.kinds(draft_of(self.paragraph) + ["[[f1]] studies were pooled."]), ["opens_with_handle"])

    def test_a_word_of_the_softwares_for_a_stage_or_a_statistic_is_kept_in_any_of_its_forms(self):
        counted = Paragraph("selection", "Study selection", (Fact("flow.screened", 74, "74", ()),), (),
                            "74 records were screened and are counted with the others, which were not retrieved.")
        found = lambda text: [(p.kind, p.detail) for p in check([text], counted)]
        self.assertEqual(found("Screening covered [[f1]] records, counted with the rest after retrieval."), [])
        self.assertEqual(found("Screening covered [[f1]] records, tallied with the rest after retrieval."),
                         [("term_missing", "counted")])
        self.assertEqual(found("In all, [[f1]] records were read and are included in each country's count."),
                         [("term_missing", "screened"), ("term_missing", "retrieved")],
                         "a word the software's paragraph does not use is not asked for")

    def test_a_pooled_estimate_keeps_the_softwares_name_for_it(self):
        self.assertIn("the summary AUROC", self.paragraph.reference)
        draft = draft_of(self.paragraph)
        self.assertEqual(check(draft, self.paragraph), [])
        renamed = [draft[0].replace("summary", "pooled estimate")]
        self.assertEqual([(p.kind, p.detail) for p in check(renamed, self.paragraph)], [("term_missing", "summary")])

    def test_a_handle_the_paragraph_does_not_have_is_refused(self):
        self.assertEqual(self.kinds(draft_of(self.paragraph, " It was [[f99]].")), ["unknown_handle"])
        self.assertEqual(self.kinds(draft_of(self.paragraph, " It was [[estimate]].")), ["unknown_handle"])

    def test_a_fact_or_a_study_left_out_is_refused(self):
        left_out = {p.kind for p in check(["The summary was [[f2]]."], self.paragraph)} - {"term_missing"}
        self.assertEqual(sorted(left_out), ["fact_missing", "study_missing"])

    def test_an_answer_that_is_not_sentences_is_refused(self):
        self.assertEqual(sentences_of({"sentences": "one string"}), None)
        self.assertEqual(sentences_of({"sentences": [""]}), None)
        self.assertEqual(sentences_of({"sentences": [{"text": " a  b "}]}), ["a b"])
        self.assertEqual(self.kinds(None), ["not_sentences"])

    def test_a_reviewer_must_judge_every_sentence_in_the_three_words(self):
        found = verdicts({"sentences": [{"n": 1, "verdict": "Supported"}, {"n": 2, "verdict": "overstated", "reason": "robust"},
                                        {"n": 3, "verdict": "fine"}]}, 4)
        self.assertEqual(found, [Problem("reviewer", 2, "overstated: robust"), Problem("not_reviewed", 3),
                                 Problem("not_reviewed", 4)])
        self.assertEqual([p.kind for p in verdicts("no", 1)], ["not_reviewed"])


class WriteReviewRevise(unittest.TestCase):
    def setUp(self):
        self.state = state()
        self.paragraph = pooled(self.state)
        self.good = draft_of(self.paragraph)

    def run_tool(self, writer, reviewer):
        tool = ReportWritingTool(writer, reviewer)
        observation = tool.execute(self.state, Action("write_report_paragraph", "report_writing",
                                                      {"paragraph": "syntheses.group-1"}))
        self.assertTrue(observation.success)
        update = observation.result["state_update"]
        self.assertEqual(list(update), [StateKey.REPORT_NARRATIVE], "one paragraph, one delta")
        return update[StateKey.REPORT_NARRATIVE]["syntheses.group-1"]

    def test_a_clean_draft_the_reviewer_supports_stands(self):
        written = self.run_tool(Writer(self.good), Reviewer())
        self.assertEqual((written["status"], written["sentences"], len(written["rounds"])), ("agents", self.good, 1))
        self.assertEqual((written["writer"], written["reviewer"], written["independent_review"]),
                         ("writer-model/v", "reviewer-model/v", True))

    def test_what_the_reviewer_finds_goes_back_to_the_writer_who_revises(self):
        overstated = draft_of(self.paragraph, " The effect was robust.")
        writer = Writer(overstated, self.good)
        written = self.run_tool(writer, Reviewer([Problem("reviewer", 1, "overstated: robust")]))
        self.assertEqual((written["status"], written["sentences"]), ("agents", self.good))
        self.assertEqual(writer.shown, [[Problem("reviewer", 1, "overstated: robust")]])
        self.assertEqual(written["rounds"][0]["sentences"], overstated, "the first draft is kept beside what was found")

    def test_a_draft_with_a_typed_number_is_never_read_by_the_reviewer_or_printed(self):
        typed = draft_of(self.paragraph, " It was 0.76.")
        reviewer = Reviewer()
        written = self.run_tool(Writer(typed, typed, typed), reviewer)
        self.assertEqual((written["status"], written["sentences"], len(written["rounds"])), ("code", [], 3))
        self.assertEqual(reviewer.read, [])
        self.assertIn("typed_number", written["reason"])

    def test_a_model_that_fails_leaves_the_codes_paragraph_and_says_so(self):
        class Down(Writer):
            def write(self, paragraph):
                raise RuntimeError("endpoint down")
        written = self.run_tool(Down(), Reviewer())
        self.assertEqual(written["status"], "code")
        self.assertIn("endpoint down", written["reason"])

    def test_an_answer_that_cannot_be_read_is_a_failed_draft_and_the_writer_writes_again(self):
        """On a real review one unparseable answer left the paragraph as the code's with no draft at all."""
        from kherad.infrastructure.llm import LLMOutputError

        class Garbled(Writer):
            def write(self, paragraph):
                try:
                    raise LLMOutputError("model output is not a JSON object")
                except LLMOutputError as last:
                    raise RuntimeError("LLM call failed after 3 attempts") from last
        writer = Garbled(self.good)
        written = self.run_tool(writer, Reviewer())
        self.assertEqual((written["status"], len(written["rounds"])), ("agents", 2))
        self.assertEqual([p.kind for p in writer.shown[0]], ["not_sentences"])

    def test_a_reviewer_whose_answer_cannot_be_read_has_reviewed_nothing(self):
        from kherad.infrastructure.llm import LLMOutputError

        class Garbled(Reviewer):
            def review(self, paragraph, sentences):
                raise LLMOutputError("not the schema")
        written = self.run_tool(Writer(self.good, self.good, self.good), Garbled())
        self.assertEqual((written["status"], len(written["rounds"])), ("code", 3))
        self.assertIn("not_reviewed", written["reason"])

    def test_the_same_model_reading_its_own_draft_is_said_to_be(self):
        reviewer = Reviewer()
        reviewer.model = "writer-model"
        self.assertFalse(self.run_tool(Writer(self.good), reviewer)["independent_review"])

    def test_a_paragraph_the_report_does_not_have_is_refused(self):
        observation = ReportWritingTool(Writer(), Reviewer()).execute(
            self.state, Action("write_report_paragraph", "report_writing", {"paragraph": "discussion"}))
        self.assertFalse(observation.success)


class TheNarrative(unittest.TestCase):
    def setUp(self):
        self.state = state()
        self.paragraph = pooled(self.state)
        counts = self.state[StateKey.PRISMA_REPORT]["counts"]
        self.render = lambda written: narrative_report(self.state, counts, {}, Paragraphs(written))
        opening = "Across [[f1]] studies ([[s1]]; [[s2]]; [[s3]]) the summary was [[f2]] (95% CI [[f3]])."
        # A first draft that leaves facts out, then one that states them all.
        self.stored = ReportWritingTool(Writer([opening], [opening] + draft_of(self.paragraph)),
                                        Reviewer()).write(self.paragraph)

    def test_the_agents_paragraph_is_printed_with_the_ledgers_numbers_and_the_reports_citations(self):
        report = self.render({"syntheses.group-1": self.stored})
        self.assertEqual(report["agent_paragraphs"], ["syntheses.group-1"])
        estimate = next(f.text for f in self.paragraph.facts if f.id.endswith("pooled.estimate"))
        self.assertIn(f"the summary was {estimate} (95% CI ", report["text"])
        self.assertRegex(report["markdown"], r"Across 3 studies \(\[Rykov et al\., 2021 \[\d\]\]\(https://doi\.org/10\.1/a\)")
        self.assertIn("written by a language model and read by a second one", report["note"])
        self.assertEqual(len(report["references"]), 4, "the same studies are cited, numbered once")

    def test_each_paragraph_agents_were_asked_for_carries_whose_text_it_is_and_its_drafts(self):
        report = self.render({"syntheses.group-1": self.stored,
                              "selection": {"status": "code", "fingerprint": "x"}})
        sections = {s["key"]: s for s in report["sections"]}
        self.assertEqual(sections["bias"]["writing"], [None, {"key": "bias.results", "state": "unwritten"}],
                         "how risk of bias was assessed is the code's; how the studies were judged is writable")
        self.assertNotIn("writing", sections["interpretation"], "no paragraph there is the agents' to write")
        self.assertEqual(sections["selection"]["writing"], [{"key": "selection", "state": "stale"}])
        intro, record = sections["syntheses"]["writing"][:2]
        self.assertIsNone(intro)
        self.assertEqual((record["key"], record["state"], record["independent_review"]), ("syntheses.group-1", "agents", True))
        estimate = next(f.text for f in self.paragraph.facts if f.id.endswith("pooled.estimate"))
        self.assertIn(f"the summary was {estimate}", record["drafts"][0]["text"], "a draft reads with its numbers in")
        self.assertRegex(record["drafts"][0]["found"][0], r"^left out: group\.group-1\.\S+ \(.+\)$")
        self.assertEqual(record["drafts"][-1]["found"], [])
        self.assertEqual(sections["syntheses"]["writing"][2]["state"], "unwritten")

    def test_a_review_with_nothing_stored_carries_no_writing_records(self):
        self.assertFalse(any("writing" in s for s in self.render({})["sections"]))

    def test_a_paragraph_whose_facts_moved_on_is_the_codes_again(self):
        self.state["synthesis"]["groups"][0]["analysis"]["pooled"]["estimate_natural"] = 0.5
        report = self.render({"syntheses.group-1": self.stored})
        self.assertNotIn("agent_paragraphs", report)
        self.assertIn("the summary AUROC was 0.5", report["text"])

    def test_a_paragraph_left_as_the_codes_is_the_codes(self):
        report = self.render({"syntheses.group-1": {**self.stored, "status": "code"}})
        self.assertNotIn("agent_paragraphs", report)

    def test_without_stored_paragraphs_the_report_is_as_it_was(self):
        counts = self.state[StateKey.PRISMA_REPORT]["counts"]
        self.assertEqual(self.render({}), narrative_report(self.state, counts, {}))


class TheAgent(unittest.TestCase):
    def test_it_asks_for_each_paragraph_once_then_for_the_reviewer(self):
        made, agent = state(), ReportingAgent(write_narrative=True)
        tool, asked = ReportWritingTool(Writer(), Reviewer()), []
        for _ in range(10):
            action = agent.choose_action(made)
            if action.requires_human:
                break
            asked.append(action.input["paragraph"])
            # No draft at all: every paragraph is left as the code's, and is still not asked for twice.
            update = tool.execute(made, action).result["state_update"][StateKey.REPORT_NARRATIVE]
            made[StateKey.REPORT_NARRATIVE] = {**made.get(StateKey.REPORT_NARRATIVE, {}), **update}
        self.assertEqual(asked, ["selection", "characteristics.overview", "bias.results", "syntheses.group-1", "syntheses.group-2"])
        self.assertEqual(action.name, "report_complete")

    def test_a_fact_that_moves_has_its_paragraph_written_again(self):
        made, agent = state(), ReportingAgent(write_narrative=True)
        made[StateKey.REPORT_NARRATIVE] = {p.key: {"fingerprint": p.fingerprint} for p in report_paragraphs(made)}
        self.assertTrue(agent.choose_action(made).requires_human)
        made["synthesis"]["groups"][0]["analysis"]["pooled"]["estimate_natural"] = 0.5
        self.assertEqual(agent.choose_action(made).input, {"paragraph": "syntheses.group-1"})

    def test_a_paragraph_withdrawn_by_a_reset_is_asked_for_again_and_no_longer_printed_or_warned_of(self):
        from types import SimpleNamespace

        from kherad.domain.execution import PHASE_RESETS
        self.assertIn(StateKey.REPORT_NARRATIVE, PHASE_RESETS["prisma"]["collections"])
        made, agent = state(), ReportingAgent(write_narrative=True)
        made[StateKey.REPORT_NARRATIVE] = {p.key: {"fingerprint": p.fingerprint, "status": "code", "reason": "no model"}
                                           for p in report_paragraphs(made)}
        self.assertTrue(agent.choose_action(made).requires_human)
        for written in made[StateKey.REPORT_NARRATIVE].values():   # as a reset of the phase leaves them
            written.update(withdrawn=True, reset=True)
        self.assertEqual(agent.choose_action(made).input, {"paragraph": "selection"})
        report = narrative_report(made, made[StateKey.PRISMA_REPORT]["counts"], {},
                                  Paragraphs(made[StateKey.REPORT_NARRATIVE]))
        self.assertFalse(any("writing" in section for section in report["sections"]))
        context = SimpleNamespace(state=made, pending_stages=[], failed_stage=None, status="running",
                                  report={"counts": {}}, failure_message=None)
        self.assertEqual(reporting_stage.build(context)["warnings"], [])

    def test_a_review_that_did_not_ask_for_agents_goes_straight_to_the_reviewer(self):
        self.assertTrue(ReportingAgent().choose_action(state()).requires_human)

    def test_the_stage_says_when_the_agents_paragraphs_did_not_stand(self):
        from types import SimpleNamespace
        made = state()
        made[StateKey.REPORT_NARRATIVE] = {"selection": {"status": "agents"}, "syntheses.group-1": {"status": "code"}}
        context = SimpleNamespace(state=made, pending_stages=[], failed_stage=None, status="running", report={"counts": {}},
                                  failure_message=None)
        warnings = reporting_stage.build(context)["warnings"]
        self.assertTrue(any("1 of 2 paragraph(s)" in w and "syntheses.group-1" in w for w in warnings), warnings)

if __name__ == "__main__":
    unittest.main()
