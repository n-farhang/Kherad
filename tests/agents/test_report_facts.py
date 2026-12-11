"""The numbers a report states are named facts, and the narrative prints the ledger's.

A writer that is not this code refers to a number by its identifier, so the
ledger has to hold every number the selection and synthesis sections print,
say which studies each rests on, and state nothing the analysis does not have.
"""
from __future__ import annotations

import re
import unittest

from kherad.agents.reporting import review_ledger
from kherad.agents.reporting.narrative import narrative_report
from kherad.domain.report_facts import (
    Fact,
    Judged,
    Ledger,
    at_high_risk,
    bias_facts,
    characteristics_facts,
    fmt,
    group_facts,
    interval,
    selection_facts,
)
from tests.support.report_review import COUNTS, review

REASONS = {"wrong_population": 6, "wrong_outcome": 4}
#: A number as a sentence prints one: 1,204 and 0.76 and 3e-05, without the full stop after it.
NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?(?:e-?\d+)?"


def ledger_of(state: dict) -> Ledger:
    return review_ledger(state, COUNTS, {"full_text_exclusion_reasons": REASONS})


class TheFlow(unittest.TestCase):
    def test_each_count_is_a_fact_with_its_source(self):
        facts = Ledger(selection_facts(COUNTS, REASONS))
        fact = facts["selection.records_identified"]
        self.assertEqual((fact.value, fact.text, fact.studies, fact.source), (40, "40", (), "prisma.counts.records_identified"))
        self.assertEqual(facts.value("selection.excluded.wrong_population"), 6)

    def test_no_record_no_fact(self):
        self.assertEqual(selection_facts({}, REASONS), [])
        self.assertEqual(selection_facts(None), [])

    def test_a_stage_not_reached_is_absent_and_a_count_not_recorded_is_zero(self):
        facts = Ledger(selection_facts({"records_identified": 12}))
        self.assertNotIn("selection.unique_records", facts, "not reached is not zero")
        self.assertNotIn("selection.studies_included", facts)
        self.assertEqual(facts.value("selection.reports_not_retrieved"), 0)


class AGroup(unittest.TestCase):
    def setUp(self):
        self.state = review()
        self.facts = ledger_of(self.state)
        self.groups = {g["dimensions"]["metric"]: g for g in self.state["synthesis"]["groups"]}

    def test_a_pooled_group_states_its_estimate_and_the_studies_it_rests_on(self):
        pooled = self.groups["auroc"]["analysis"]["pooled"]
        fact = self.facts["group.group-1.pooled.estimate"]
        self.assertEqual(fact.value, pooled["estimate_natural"])
        self.assertEqual(fact.text, fmt(pooled["estimate_natural"]))
        self.assertEqual(fact.studies, ("10.1/a", "10.1/b", "10.1/c"))
        self.assertEqual(fact.source, "synthesis.groups[group-1].analysis.pooled.estimate_natural")
        self.assertEqual(self.facts.text("group.group-1.pooled.ci"), interval(pooled["ci_natural"]))
        self.assertEqual(self.facts.value("group.group-1.k"), 3)
        self.assertIn("group.group-1.leave_one_out.min", self.facts)

    def test_a_fact_the_analysis_does_not_have_is_absent(self):
        self.assertNotIn("group.group-1.excluding_assumed_se.estimate", self.facts, "no standard error was assumed")
        self.assertNotIn("group.group-2.pooled.estimate", self.facts, "accuracy was described, not pooled")
        self.assertNotIn("group.group-2.single.value", self.facts, "two studies: no single value to state")
        self.assertEqual(self.facts.value("group.group-2.described.median"),
                         self.groups["accuracy"]["analysis"]["descriptive"]["median"])

    def test_a_study_with_no_number_states_none(self):
        self.assertFalse([f for f in self.facts if f.id.startswith("group.group-3.")])

    def test_a_group_of_one_states_what_that_study_reported(self):
        group = {"group_id": "g", "report_ids": ["r1"], "analysis": {
            "status": "described", "k_studies": 1, "forest": [{"study_id": "s1", "value": 0.8, "reported_interval": [0.7, 0.9]}]}}
        facts = Ledger(group_facts(group, {"r1": "s1"}))
        self.assertEqual((facts.text("group.g.single.value"), facts.text("group.g.single.interval")), ("0.8", "0.7 to 0.9"))
        self.assertEqual(facts["group.g.single.value"].studies, ("s1",), "the study, not its report")


class TheStudies(unittest.TestCase):
    def setUp(self):
        self.facts = ledger_of(review())

    def test_a_study_states_what_it_reported_and_where_that_was_read(self):
        fact = self.facts["study.10.1/b.size"]
        self.assertEqual((fact.value, fact.text, fact.studies), (101.0, "101", ("10.1/b",)))
        self.assertEqual(fact.source, "extraction[10.1/b].fields[sample_size]")
        self.assertEqual(self.facts.value("study.10.1/b.design"), "prospective cohort")
        self.assertEqual(self.facts.value("study.10.1/a.year"), "2021")

    def test_what_a_study_did_not_report_is_no_fact(self):
        self.assertNotIn("study.10.1/d.design", self.facts)
        self.assertNotIn("study.10.1/d.year", self.facts)
        self.assertNotIn("study.10.1/a.device", self.facts)

    def test_each_count_names_the_studies_counted(self):
        cross = self.facts["studies.design.cross-sectional study"]
        self.assertEqual((cross.value, set(cross.studies)), (2, {"10.1/a", "10.1/c"}))
        self.assertEqual(self.facts["studies.design_unreported"].studies, ("10.1/d",))
        self.assertEqual((self.facts.value("studies.count"), self.facts.value("studies.size_total")), (4, 406))
        self.assertEqual((self.facts.text("studies.year_first"), self.facts.text("studies.year_last")), ("2021", "2024"))

    def test_no_study_no_fact(self):
        self.assertEqual(characteristics_facts({}), [])


class RiskOfBias(unittest.TestCase):
    def setUp(self):
        self.facts = ledger_of(review())

    def test_each_instrument_states_its_studies_and_how_they_were_judged(self):
        self.assertEqual((self.facts.value("bias.ai_prediction.studies"), self.facts["bias.ai_prediction.studies"].studies),
                         (2, ("10.1/a", "10.1/b")))
        high = self.facts["bias.ai_prediction.overall.high"]
        self.assertEqual((high.value, high.studies), (1, ("10.1/a",)), "the reviewer's adjudication is the judgement")
        self.assertEqual(high.source, "risk_of_bias[].assessments.ai_prediction.overall_judgment")
        self.assertEqual(self.facts["bias.observational.overall.some_concerns"].studies, ("10.1/c",))
        self.assertEqual(self.facts.value("bias.ai_prediction.domain.calibration"), 1)

    def test_a_judgement_nobody_received_and_a_domain_rated_low_are_absent(self):
        self.assertNotIn("bias.ai_prediction.overall.some_concerns", self.facts)
        self.assertNotIn("bias.observational.domain.data_leakage", self.facts)
        self.assertEqual(bias_facts([]), [])

    def test_judgements_are_stated_worst_first_and_domains_most_often_first(self):
        facts = bias_facts([Judged("t", "s1", "low"), Judged("t", "s2", "high", ("a", "b")),
                            Judged("t", "s3", "some_concerns", ("b",)), Judged("t", "s3", None)])
        self.assertEqual([f.id for f in facts], ["bias.t.studies", "bias.t.overall.high", "bias.t.overall.some_concerns",
                                                 "bias.t.overall.low", "bias.t.domain.b", "bias.t.domain.a"])
        self.assertEqual(facts[0].value, 3, "a study assessed through two reports is one study")
        self.assertEqual(at_high_risk(facts), 1)

    def test_serious_and_critical_count_as_high(self):
        self.assertEqual(at_high_risk(bias_facts([Judged("r", "s1", "serious"), Judged("r", "s2", "critical"),
                                                  Judged("r", "s3", "moderate")])), 2)


class TheLedger(unittest.TestCase):
    def test_an_identifier_is_stated_once(self):
        with self.assertRaises(ValueError):
            Ledger([Fact("a", 1, "1"), Fact("a", 2, "2")])

    def test_it_is_a_pure_function_of_the_records(self):
        self.assertEqual(ledger_of(review()).as_dicts(), ledger_of(review()).as_dicts())


class TheNarrativePrintsTheLedger(unittest.TestCase):
    """Every number in these sections is a fact's text: none is typed beside the ledger."""

    #: Numbers that are the sentence's own and not a finding: the confidence level and the figure it points at.
    WORDS = ("95% CI", "95% prediction interval", "(Figure 1)")

    def numbers(self, text: str) -> list[str]:
        for words in self.WORDS:
            text = text.replace(words, "")
        text = re.sub(r"\[[^\]]*\d{4} \[\d+\]\]|[A-Z][^\[]{0,60}\d{4} \[\d+\]", "", text)   # citations
        return re.findall(NUMBER, text)

    def test_the_numbers_of_the_sections_on_the_ledger_are_all_facts(self):
        state = review()
        report = narrative_report(state, COUNTS, {"full_text_exclusion_reasons": REASONS})
        sections = {s["key"]: s for s in report["sections"]}
        known = {part for fact in ledger_of(state) for part in re.findall(NUMBER, fact.text)}
        for key in ("selection", "characteristics", "bias", "syntheses"):
            # A study is cited as a linked run; what is left is the sentence and its numbers.
            text = "".join(run["text"] for paragraph in sections[key]["paragraphs"] for run in paragraph
                           if not run.get("href"))
            if key == "bias":
                # How it was assessed counts reports and assessments itself, and cites each instrument.
                text = "".join(run["text"] for run in sections[key]["paragraphs"][1])
            if key == "syntheses":
                # The opening sentence counts comparisons and outcomes, which are not yet facts.
                text = text.split("guideline, with the reason each was not pooled.", 1)[1]
            with self.subTest(section=key):
                self.assertEqual([n for n in self.numbers(text) if n not in known], [])


if __name__ == "__main__":
    unittest.main()
