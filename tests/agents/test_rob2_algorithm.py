"""RoB 2 judged as the guidance judges it: signalling questions answered, the level derived.

The rows below are the guidance's own mapping tables (Higgins et al., RoB 2 full
guidance, 2019), one per path through each domain's algorithm, and the cases
the assessor misjudged on MedSR-Bench when it was asked for a level directly.
"""
import tempfile
import unittest
from pathlib import Path

from kherad.agents.risk_bias import RiskBiasTool, judge_rob2, rob2
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.risk_bias.tool import FRAMEWORKS_BY_NAME
from kherad.infrastructure.llm import LLMSettings

LOW, SOME, HIGH = "low", "some_concerns", "high"


def answers(text):
    """'1.1=Y 1.2=PY' as a mapping."""
    return dict(pair.split("=") for pair in text.split())


class TheGuidanceTables(unittest.TestCase):
    CASES = [
        ("randomization", "1.1=Y 1.2=Y 1.3=N", LOW),
        ("randomization", "1.1=NI 1.2=PY 1.3=NI", LOW),
        ("randomization", "1.1=Y 1.2=Y 1.3=PY", SOME),
        ("randomization", "1.1=PN 1.2=Y 1.3=N", SOME),
        ("randomization", "1.1=Y 1.2=NI 1.3=N", SOME),
        ("randomization", "1.1=Y 1.2=NI 1.3=Y", HIGH),
        ("randomization", "1.1=Y 1.2=N 1.3=N", HIGH),
        ("deviations", "2.1=N 2.2=N 2.3=NA 2.4=NA 2.5=NA 2.6=Y 2.7=NA", LOW),
        ("deviations", "2.1=Y 2.2=Y 2.3=PN 2.4=NA 2.5=NA 2.6=Y 2.7=NA", LOW),
        ("deviations", "2.1=Y 2.2=Y 2.3=NI 2.4=NA 2.5=NA 2.6=Y 2.7=NA", SOME),
        ("deviations", "2.1=Y 2.2=Y 2.3=Y 2.4=N 2.5=NA 2.6=Y 2.7=NA", SOME),
        ("deviations", "2.1=Y 2.2=Y 2.3=Y 2.4=Y 2.5=Y 2.6=Y 2.7=NA", SOME),
        ("deviations", "2.1=Y 2.2=Y 2.3=Y 2.4=PY 2.5=N 2.6=Y 2.7=NA", HIGH),
        ("deviations", "2.1=N 2.2=N 2.3=NA 2.4=NA 2.5=NA 2.6=N 2.7=PN", SOME),
        ("deviations", "2.1=N 2.2=N 2.3=NA 2.4=NA 2.5=NA 2.6=NI 2.7=NI", HIGH),
        ("missing_outcome", "3.1=Y 3.2=NA 3.3=NA 3.4=NA", LOW),
        ("missing_outcome", "3.1=N 3.2=PY 3.3=NA 3.4=NA", LOW),
        ("missing_outcome", "3.1=N 3.2=N 3.3=PN 3.4=NA", LOW),
        ("missing_outcome", "3.1=N 3.2=N 3.3=Y 3.4=PN", SOME),
        ("missing_outcome", "3.1=NI 3.2=N 3.3=NI 3.4=NI", HIGH),
        ("measurement", "4.1=PY 4.2=N 4.3=NA 4.4=NA 4.5=NA", HIGH),
        ("measurement", "4.1=N 4.2=Y 4.3=NA 4.4=NA 4.5=NA", HIGH),
        ("measurement", "4.1=N 4.2=N 4.3=N 4.4=NA 4.5=NA", LOW),
        ("measurement", "4.1=N 4.2=NI 4.3=N 4.4=NA 4.5=NA", SOME),
        ("measurement", "4.1=N 4.2=N 4.3=Y 4.4=PN 4.5=NA", LOW),
        ("measurement", "4.1=N 4.2=N 4.3=Y 4.4=Y 4.5=N", SOME),
        ("measurement", "4.1=N 4.2=N 4.3=Y 4.4=Y 4.5=PY", HIGH),
        ("reporting", "5.1=Y 5.2=N 5.3=PN", LOW),
        ("reporting", "5.1=NI 5.2=N 5.3=N", SOME),
        ("reporting", "5.1=Y 5.2=NI 5.3=N", SOME),
        ("reporting", "5.1=Y 5.2=Y 5.3=N", HIGH),
        ("reporting", "5.1=Y 5.2=N 5.3=PY", HIGH),
    ]

    def test_each_path_of_each_algorithm(self):
        for domain, given, level in self.CASES:
            with self.subTest(domain=domain, answers=given):
                self.assertEqual(judge_rob2(domain, answers(given)), level)

    def test_a_question_left_unanswered_is_no_information(self):
        self.assertEqual(judge_rob2("randomization", {"1.1": "Y"}), SOME)
        self.assertEqual(rob2.answer("probably yes"), "PY")
        self.assertEqual(rob2.answer("maybe"), "NI")


class Recording:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answer


PAPER = ("Participants were allocated by computer-generated random numbers in blocks. "
         "Allocation was concealed in sealed opaque envelopes. Baseline characteristics were similar. "
         "Of 198 randomised, 188 completed and were analysed; missing values were imputed by LOCF.")


def domain(name, given, rationale="r"):
    return {"domain": name, "answers": given, "rationale": rationale, "uncertainty": "low"}


class TheAssessorAnswersAndTheCodeJudges(unittest.TestCase):
    """The two MedSR-Bench cases the level-only assessor marked down: both are low under RoB 2."""

    def assess(self, domains):
        client = Recording({"domains": domains})
        framework = FRAMEWORKS_BY_NAME["randomized_trials"]
        return LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, framework, "r1", "h"), client

    def test_the_level_is_derived_from_the_answers(self):
        assessment, client = self.assess([
            domain("randomization", {"1.1": {"answer": "Y", "quote": "computer-generated random numbers"},
                                     "1.2": {"answer": "Y", "quote": "sealed opaque envelopes"},
                                     "1.3": {"answer": "N", "quote": "Baseline characteristics were similar"}}),
            domain("missing_outcome", [{"question": "3.1", "answer": "PY", "quote": "188 completed"},
                                       {"question": "3.2", "answer": "NA", "quote": None}]),
        ])
        by_domain = {item.domain: item for item in assessment.items}
        self.assertEqual(by_domain["randomization"].judgment, LOW)
        self.assertEqual(by_domain["missing_outcome"].judgment, LOW)
        self.assertEqual(by_domain["randomization"].signalling["1.2"],
                         {"answer": "Y", "quote": "sealed opaque envelopes"})
        self.assertEqual(by_domain["missing_outcome"].signalling["3.4"], {"answer": "NI", "quote": None})
        self.assertEqual(by_domain["measurement"].judgment, "unclear", "a domain the model did not answer")
        system, user = client.sent[0]
        self.assertIn("derived from your answers", system)
        self.assertIn("1.2 Was the allocation sequence concealed", user)

    def test_a_level_the_model_offers_is_not_read(self):
        assessment, _ = self.assess([dict(domain("randomization", {"1.1": "Y", "1.2": "N", "1.3": "N"}),
                                          judgment="low")])
        self.assertEqual(assessment.items[0].judgment, HIGH)

    def test_other_frameworks_are_still_asked_for_a_level(self):
        client = Recording({"domains": [{"domain": "confounding", "judgment": "low", "evidence_span": "similar"}]})
        assessment = LLMRiskBiasAssessor(LLMSettings(model="m"), client)(
            PAPER, FRAMEWORKS_BY_NAME["observational"], "r1", "h")
        self.assertEqual((assessment.items[0].judgment, assessment.items[0].signalling), ("low", None))
        self.assertNotIn("Signalling questions", client.sent[0][1])


def checked(given_by_domain, paper=PAPER, framework="randomized_trials", human_required=True):
    """Run the tool on the paper with an assessor that answers as given; return (items by domain, observation)."""
    if framework == "randomized_trials":
        reply = {"domains": [domain(name, given) for name, given in given_by_domain.items()]}
    else:
        reply = {"domains": [dict(item, domain=name) for name, item in given_by_domain.items()]}
    assessor = lambda text, fw, report_id, digest: LLMRiskBiasAssessor(  # noqa: E731
        LLMSettings(model="m"), Recording(reply))(text, fw, report_id, digest)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(paper, encoding="utf-8")
        observation = RiskBiasTool(assessor, human_required=human_required).execute(
            {"retrieval": {"r1": {"artifact_path": str(path)}}},
            type("Action", (), {"input": {"report_id": "r1", "frameworks": [framework]}})())
    return {item["domain"]: item for item in observation.result["assessment"]["items"]}, observation


class AnAnswerThePaperDoesNotBearOut(unittest.TestCase):
    def test_a_favourable_answer_on_a_quote_not_in_the_paper_is_read_as_no_information(self):
        items, observation = checked({"randomization": {
            "1.1": {"answer": "Y", "quote": "computer-generated random numbers"},
            "1.2": {"answer": "Y", "quote": "allocation was done by an independent pharmacist"},
            "1.3": {"answer": "N", "quote": "Baseline characteristics were similar"}}})
        item = items["randomization"]
        self.assertEqual(item["signalling"]["1.2"]["answer"], "Y", "the assessor's answer is kept as given")
        self.assertFalse(item["signalling"]["1.2"]["verified"])
        self.assertEqual(item["signalling"]["1.2"]["check"], "quote not found in the report")
        self.assertTrue(item["signalling"]["1.1"]["verified"])
        self.assertEqual(item["judgment"], SOME, "concealment not shown: some concerns, not low")
        self.assertEqual(item["evidence_span"], "computer-generated random numbers")
        self.assertFalse(item["verification"]["valid"])
        self.assertEqual(item["uncertainty"], "unverified evidence")
        self.assertTrue(observation.result["needs_human"])
        self.assertIn("randomized_trials:randomization 1.2", observation.uncertainty)

    def test_a_finding_of_bias_on_a_misquoted_passage_is_not_lowered(self):
        # The review's case: 4.1 = Y (an unvalidated questionnaire) with a quote two
        # words off. Read as No information it came out low, with nobody asked.
        paper = "The outcome was measured with an unvalidated ad hoc questionnaire in one arm only."
        items, observation = checked({"measurement": {
            "4.1": {"answer": "Y", "quote": "measured using an unvalidated, ad hoc questionnaire"},
            "4.2": {"answer": "N", "quote": None}, "4.3": {"answer": "NA", "quote": None},
            "4.4": {"answer": "NA", "quote": None}, "4.5": {"answer": "NA", "quote": None}}}, paper)
        self.assertEqual(items["measurement"]["judgment"], HIGH)
        self.assertTrue(observation.result["needs_human"])


class AFavourableAnswerWithNothingQuoted(unittest.TestCase):
    ALL_FAVOURABLE = {
        "randomization": {"1.1": "Y", "1.2": "Y", "1.3": "N"},
        "deviations": {"2.1": "N", "2.2": "N", "2.3": "NA", "2.4": "NA", "2.5": "NA", "2.6": "Y", "2.7": "NA"},
        "missing_outcome": {"3.1": "Y", "3.2": "NA", "3.3": "NA", "3.4": "NA"},
        "measurement": {"4.1": "N", "4.2": "N", "4.3": "N", "4.4": "NA", "4.5": "NA"},
        "reporting": {"5.1": "Y", "5.2": "N", "5.3": "N"}}

    def test_is_not_low_and_is_flagged(self):
        # Every answer favourable and nothing quoted, against a paper that says
        # 61 of 120 had outcome data: five lows, marked valid, nobody asked.
        paper = "Participants were randomised. Outcome data were available for 61 of 120 participants."
        given = {d: {n: {"answer": a, "quote": None} for n, a in qs.items()} for d, qs in self.ALL_FAVOURABLE.items()}
        items, observation = checked(given, paper)
        self.assertEqual({d: items[d]["judgment"] for d in items},
                         {"randomization": SOME, "deviations": HIGH, "missing_outcome": HIGH,
                          "measurement": HIGH, "reporting": SOME})
        # Deviations and measurement are high as the guidance reads silence: with
        # nothing shown on 2.6 or 4.3, the follow-up questions the assessor marked
        # not applicable are unanswered, and the algorithm's path ends at high.
        self.assertEqual(items["randomization"]["signalling"]["1.2"]["check"], "favourable answer not quoted")
        self.assertTrue(items["randomization"]["signalling"]["1.3"]["verified"],
                        "an absence (no baseline problem) has nothing to quote")
        self.assertTrue(observation.result["needs_human"])

    def test_an_unattended_run_still_records_it(self):
        given = {"randomization": {"1.1": {"answer": "Y", "quote": "computer-generated random numbers"},
                                   "1.2": {"answer": "Y", "quote": None}, "1.3": {"answer": "N", "quote": None}}}
        items, observation = checked(given, human_required=False)
        self.assertFalse(observation.result["needs_human"])
        self.assertEqual((items["randomization"]["judgment"], items["randomization"]["uncertainty"]),
                         (SOME, "unverified evidence"))

    def test_the_assessor_is_told_which_answers_must_be_quoted(self):
        client = Recording({"domains": []})
        LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, FRAMEWORKS_BY_NAME["randomized_trials"], "r", "h")
        self.assertIn("Y/PY to 1.1, 1.2, 2.6, 3.1, 5.1 and N/PN to 2.1, 2.2, 4.3", client.sent[0][0])


class APreSpecifiedPlanTheAssessorDidNotRead(unittest.TestCase):
    """5.1 asks whether the result matches a plan; with the report alone, the plan is not there to match."""

    REPORTING = {"5.1": {"answer": "Y", "quote": "Baseline characteristics were similar"},
                 "5.2": {"answer": "N", "quote": None}, "5.3": {"answer": "N", "quote": None}}

    def test_a_yes_on_a_cited_plan_is_no_information_and_is_flagged(self):
        items, observation = checked({"reporting": self.REPORTING})
        answer = items["reporting"]["signalling"]["5.1"]
        self.assertEqual((answer["answer"], answer["verified"]), ("Y", False))
        self.assertEqual(answer["check"], "no trial protocol or statistical analysis plan or trial registry record was among the sources read")
        self.assertEqual(items["reporting"]["judgment"], SOME)
        self.assertTrue(observation.result["needs_human"])

    def test_no_information_as_the_assessor_is_told_raises_nothing(self):
        items, _ = checked({"reporting": {**self.REPORTING, "5.1": {"answer": "NI", "quote": None}}})
        self.assertTrue(items["reporting"]["verification"]["valid"])
        self.assertEqual(items["reporting"]["judgment"], SOME)

    def test_the_assessment_records_what_it_read_and_whether_it_was_cut(self):
        _, observation = checked({"reporting": self.REPORTING})
        assessed = observation.result["assessment"]
        self.assertEqual((assessed["sources"], assessed["truncated"]), (["journal article"], False))
        long = LLMRiskBiasAssessor(LLMSettings(model="m"), Recording({"domains": []}))(
            PAPER * 2000, FRAMEWORKS_BY_NAME["randomized_trials"], "r1", "h")
        self.assertTrue(long.truncated)

    def test_the_assessor_is_told_it_has_the_report_only(self):
        client = Recording({"domains": []})
        LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, FRAMEWORKS_BY_NAME["randomized_trials"], "r", "h")
        self.assertIn("You are given the report only", client.sent[0][1])


class TheCheckNeverLowersALevel(unittest.TestCase):
    def test_over_every_answer_and_every_set_of_unsupported_answers(self):
        import itertools
        letters = ("Y", "PY", "PN", "N", "NI", "NA")
        for name, questions in rob2.QUESTIONS.items():
            # Every subset of unsupported answers where that is affordable; one at a
            # time for the seven questions of domain 2.
            subsets = ([set(c) for k in range(1, len(questions) + 1) for c in itertools.combinations(questions, k)]
                       if len(questions) <= 5 else [{q} for q in questions])
            order = (LOW, SOME, HIGH).index
            for combo in itertools.product(letters[:5] if len(questions) > 5 else letters, repeat=len(questions)):
                given = dict(zip(questions, combo))
                as_given = order(rob2.judge(name, given))
                for unsupported in subsets:
                    self.assertGreaterEqual(order(rob2.judge_checked(name, given, unsupported)), as_given,
                                            (name, given, unsupported))


class TheOtherFrameworks(unittest.TestCase):
    def test_a_high_judgement_on_a_quote_not_in_the_paper_stays_high_and_is_flagged(self):
        items, observation = checked({"confounding": {"judgment": "high", "evidence_span": "no adjustment at all"}},
                                     framework="observational")
        self.assertEqual((items["confounding"]["judgment"], items["confounding"]["uncertainty"]),
                         ("high", "ungrounded evidence"))
        self.assertTrue(observation.result["needs_human"])

    def test_a_low_judgement_on_a_quote_not_in_the_paper_is_unclear(self):
        items, _ = checked({"confounding": {"judgment": "low", "evidence_span": "fully adjusted"}},
                           framework="observational")
        self.assertEqual(items["confounding"]["judgment"], "unclear")

    def test_a_high_judgement_with_nothing_quoted_stays_high_and_uncertain(self):
        items, _ = checked({"confounding": {"judgment": "high", "evidence_span": None, "uncertainty": "low"}},
                           framework="observational")
        self.assertEqual((items["confounding"]["judgment"], items["confounding"]["uncertainty"]), ("high", "high"))


if __name__ == "__main__":
    unittest.main()
