"""Extraction shaped like a study, and the pooling it makes possible.

The flat form can record that a paper reported an odds ratio. It cannot say
which comparison the ratio is for, and it carries no interval, so a synthesis
can describe the study and never combine it. These tests are about the
arithmetic and the checks that make combining safe.
"""
from __future__ import annotations

import math
import unittest

from kherad.agents.extraction.relational import is_ratio, pooled_value, standard_error, summary, validate
from kherad.agents.synthesis.results import relational_measures


def measures(structured, report_id, **kw):
    return relational_measures(structured, report_id, **kw)[0]

RCT = {
    "design": "parallel_group_rct",
    "participants": {"n_analysed": 300, "population": "adults after elective surgery"},
    "arms": [{"arm_id": "a1", "label": "model-guided care", "n_randomised": 150, "n_analysed": 148,
              "evidence_span": "150 were randomised to model-guided care"},
             {"arm_id": "a2", "label": "usual care", "n_randomised": 150, "n_analysed": 149,
              "evidence_span": "150 were randomised to usual care"}],
    "outcomes": [{"outcome_id": "o1", "name": "30-day readmission", "kind": "binary", "measure": "OR",
                  "timepoint": "30 days", "evidence_span": "the primary outcome was readmission within 30 days"}],
    "results": [{"outcome_id": "o1", "arm_id": "a1", "n": 148, "events": 22,
                 "evidence_span": "22 of 148 were readmitted"},
                {"outcome_id": "o1", "arm_id": "a2", "n": 149, "events": 35,
                 "evidence_span": "35 of 149 were readmitted"},
                {"outcome_id": "o1", "timepoint": "30 days",
                 "effect": {"metric": "OR", "value": 0.58, "ci_low": 0.32, "ci_high": 1.04, "ci_level": 95},
                 "evidence_span": "odds ratio 0.58 (95% CI 0.32 to 1.04)"}],
}


class Uncertainty(unittest.TestCase):
    def test_a_ratio_is_combined_on_the_log_scale(self):
        self.assertTrue(is_ratio("OR") and is_ratio("hazard_ratio") and not is_ratio("MD"))
        se, how, assumptions = standard_error({"metric": "OR", "ci_low": 0.32, "ci_high": 1.04})
        self.assertAlmostEqual(se, (math.log(1.04) - math.log(0.32)) / (2 * 1.959964), places=9)
        self.assertIn("log scale", how); self.assertTrue(assumptions)
        self.assertAlmostEqual(pooled_value({"metric": "OR", "value": 0.58}), math.log(0.58), places=9)

    def test_a_difference_is_combined_as_reported(self):
        se, how, _ = standard_error({"metric": "MD", "ci_low": 1.0, "ci_high": 3.0})
        self.assertAlmostEqual(se, 2.0 / (2 * 1.959964), places=9)
        self.assertNotIn("log", how)
        self.assertEqual(pooled_value({"metric": "MD", "value": 2.0}), 2.0)

    def test_a_reported_standard_error_is_used_as_reported(self):
        se, how, assumptions = standard_error({"metric": "MD", "se": 0.25, "ci_low": 1.0, "ci_high": 3.0})
        self.assertEqual((se, how, assumptions), (0.25, "as reported", []))

    def test_an_interval_that_cannot_be_converted_yields_nothing(self):
        for effect in ({"metric": "OR", "ci_low": 0.0, "ci_high": 2.0},
                       {"metric": "OR", "value": 1.2},
                       {"metric": "MD", "ci_low": 3.0, "ci_high": 1.0},
                       {"metric": "OR", "ci_low": 1.0, "ci_high": 2.0, "ci_level": 73}):
            self.assertIsNone(standard_error(effect)[0], effect)

    def test_a_ninety_percent_interval_is_converted_with_its_own_z(self):
        se, how, _ = standard_error({"metric": "MD", "ci_low": 1.0, "ci_high": 3.0, "ci_level": 90})
        self.assertAlmostEqual(se, 2.0 / (2 * 1.644854), places=9)
        self.assertIn("90%", how)


class Checks(unittest.TestCase):
    def test_a_well_formed_extraction_has_nothing_to_report(self):
        self.assertEqual(validate(RCT), [])

    def test_arithmetic_that_cannot_be_true_is_caught(self):
        broken = {
            "participants": {"n_analysed": 100},
            "arms": [{"arm_id": "a1", "n_randomised": 50, "n_analysed": 60},
                     {"arm_id": "a2", "n_analysed": 80}],
            "outcomes": [{"outcome_id": "o1", "kind": "telepathy"}],
            "results": [{"outcome_id": "o1", "arm_id": "a1", "n": 50, "events": 60, "sd": -1,
                         "effect": {"metric": "OR", "value": 3.0, "ci_low": 1.1, "ci_high": 2.0, "p": 1.4}},
                        {"outcome_id": "ghost", "arm_id": "phantom", "effect": {"value": 1.0}}],
        }
        problems = validate(broken)
        for expected in ("60 analysed but 50 randomised", "60 events among 50 participants",
                         "standard deviation cannot be negative", "does not contain the estimate",
                         "p value 1.4 is outside 0 to 1", "outcome ghost", "arm phantom",
                         "unknown kind", "without saying what measure", "arms account for 140"):
            self.assertTrue(any(expected in p for p in problems), f"missing: {expected}\n{problems}")


class Pooling(unittest.TestCase):
    def test_a_reported_effect_is_read_on_its_own_scale_and_pooled_on_the_log(self):
        found = measures(RCT, "10.1/trial")
        self.assertEqual(len(found), 1, "arms without roles give no contrast: its direction would be a guess")
        measure = found[0]
        self.assertEqual((measure["report_id"], measure["original_metric"], measure["normalized_metric"]),
                         ("10.1/trial", "OR", "odds_ratio"))
        self.assertAlmostEqual(measure["normalized_value"], 0.58, places=9)
        self.assertAlmostEqual(measure["pooled_value"], math.log(0.58), places=9)
        self.assertEqual(measure["pooling_scale"], "log")
        self.assertAlmostEqual(measure["standard_error"], (math.log(1.04) - math.log(0.32)) / (2 * 1.959964), places=6)
        # The interval stays on the scale the paper printed it on, beside the estimate.
        self.assertEqual((measure["lower_ci"], measure["upper_ci"]), (0.32, 1.04))
        self.assertEqual(measure["reported_interval"], [0.32, 1.04])
        self.assertEqual(measure["labels"]["outcome"], "30-day readmission")
        self.assertIn("odds ratio 0.58", measure["evidence_span"])
        self.assertTrue(measure["quote_carries_value"])
        self.assertEqual(measure["exclusions"], [])
        self.assertEqual(summary(RCT), {"design": "parallel_group_rct", "arms": 2, "outcomes": 1,
                                        "results": 3, "poolable_results": 1})

    def test_an_arms_own_proportion_does_not_keep_it_out_of_the_contrast(self):
        own = [{**row, "effect": {"metric": "proportion", "value": row["events"] / row["n"]}} for row in RCT["results"][:2]]
        trial = {**RCT, "arms": [{**RCT["arms"][0], "role": "intervention"}, {**RCT["arms"][1], "role": "control"}],
                 "results": own}
        found = {m["normalized_metric"] for m in measures(trial, "r")}
        self.assertTrue({"odds_ratio", "risk_ratio", "risk_difference"} <= found, found)
        compared = [{**own[0], "effect": {"metric": "OR", "value": 0.6}}, own[1]]
        self.assertNotIn("risk_ratio", {m["normalized_metric"] for m in measures({**trial, "results": compared}, "r")},
                         "an arm whose row already holds a between-arm effect is not paired again")

    def test_arms_with_roles_become_an_odds_ratio_a_risk_ratio_and_a_risk_difference(self):
        trial = {**RCT, "arms": [{**RCT["arms"][0], "role": "intervention"}, {**RCT["arms"][1], "role": "control"}],
                 "results": RCT["results"][:2]}
        found = {m["normalized_metric"]: m for m in measures(trial, "r")}
        self.assertEqual(set(found), {"odds_ratio", "risk_ratio", "risk_difference"})
        a, b, c, d = 22, 126, 35, 114
        self.assertAlmostEqual(found["odds_ratio"]["pooled_value"], math.log(a * d / (b * c)))
        self.assertAlmostEqual(found["odds_ratio"]["standard_error"], math.sqrt(1 / a + 1 / b + 1 / c + 1 / d))
        self.assertAlmostEqual(found["risk_ratio"]["normalized_value"], (22 / 148) / (35 / 149))
        self.assertAlmostEqual(found["risk_difference"]["normalized_value"], 22 / 148 - 35 / 149)
        self.assertEqual(found["odds_ratio"]["labels"]["comparison"], "model-guided care vs usual care")
        self.assertEqual(found["odds_ratio"]["origin"], "computed:arms")

    def test_a_case_control_study_gives_only_an_odds_ratio(self):
        study = {**RCT, "design": "case_control",
                 "arms": [{**RCT["arms"][0], "role": "cases"}, {**RCT["arms"][1], "role": "controls"}],
                 "results": RCT["results"][:2]}
        self.assertEqual([m["normalized_metric"] for m in measures(study, "r")], ["odds_ratio"])

    def test_an_arms_printed_percentage_becomes_its_count_when_only_one_reading_fits(self):
        arms = [{"arm_id": "a1", "label": "NIPPV", "role": "intervention", "n_analysed": 144},
                {"arm_id": "a2", "label": "NCPAP", "role": "control", "n_analysed": 140}]
        rows = [{"outcome_id": "o1", "arm_id": "a1", "n": 144, "effect": {"metric": "reintubation rate", "value": 11.1}},
                {"outcome_id": "o1", "arm_id": "a2", "n": 140, "effect": {"metric": "reintubation rate", "value": 15}}]
        trial = {"arms": arms, "outcomes": [{"outcome_id": "o1", "name": "intubation", "kind": "binary"}], "results": rows}
        found = {m["normalized_metric"]: m for m in measures(trial, "r")}
        self.assertAlmostEqual(found["risk_ratio"]["normalized_value"], (16 / 144) / (21 / 140))
        self.assertTrue(any("16 events derived from the reported 11.1%" in a for a in found["risk_ratio"]["assumptions"]))
        unreadable = [{**rows[0], "effect": {"metric": "rate", "value": 11.3}}, rows[1]]
        self.assertNotIn("risk_ratio", {m["normalized_metric"] for m in measures({**trial, "results": unreadable}, "r")},
                         "a percentage no whole count prints is not turned into one")
        ratio = [{**rows[0], "effect": {"metric": "rate ratio", "value": 0.74}}, rows[1]]
        self.assertNotIn("risk_ratio", {m["normalized_metric"] for m in measures({**trial, "results": ratio}, "r")})

    def test_intervention_arms_are_combined_against_a_shared_control(self):
        arms = [{"arm_id": "a1", "label": "placebo", "role": "control"},
                {"arm_id": "a2", "label": "low dose", "role": "intervention"},
                {"arm_id": "a3", "label": "high dose", "role": "intervention"}]
        counts = [{"outcome_id": "o1", "arm_id": a, "n": n, "events": e} for a, n, e in (("a1", 4, 1), ("a2", 8, 3), ("a3", 8, 5))]
        trial = {"arms": arms, "outcomes": [{"outcome_id": "o1", "name": "adverse events", "kind": "binary"}], "results": counts}
        found = {m["normalized_metric"]: m for m in measures(trial, "r")}
        self.assertAlmostEqual(found["risk_ratio"]["normalized_value"], (8 / 16) / (1 / 4))
        self.assertEqual(found["risk_ratio"]["labels"]["comparison"], "low dose + high dose vs placebo")
        self.assertTrue(any("23.3.4" in a for a in found["risk_ratio"]["assumptions"]))
        means = [{"outcome_id": "o1", "arm_id": a, "n": n, "mean": m, "sd": s}
                 for a, n, m, s in (("a1", 10, 5.0, 2.0), ("a2", 10, 3.0, 1.0), ("a3", 20, 4.0, 2.0))]
        found = {m["normalized_metric"]: m for m in measures({**trial, "results": means}, "r")}
        # Cochrane Handbook Table 6.5.a: n 30, mean 11/3, SD from both arms' spread and their means' gap.
        sd = math.sqrt((9 * 1 + 19 * 4 + 10 * 20 / 30 * 1) / 29)
        self.assertAlmostEqual(found["mean_difference"]["normalized_value"], 11 / 3 - 5.0)
        self.assertAlmostEqual(found["mean_difference"]["standard_error"], math.sqrt(sd ** 2 / 30 + 4 / 10))
        mixed = [counts[0], counts[1], {**means[2], "outcome_id": "o1"}]
        _, notes = relational_measures({**trial, "results": mixed}, "r")
        self.assertTrue(any("more than two arms" in note for note in notes), "arms giving different numbers stay apart")

    def test_different_interventions_each_get_a_share_of_the_control_and_are_never_merged(self):
        """Cochrane Handbook 23.3.4: combine only relevant arms; otherwise split the shared group."""
        arms = [{"arm_id": "a1", "label": "Placebo", "role": "control"},
                {"arm_id": "a2", "label": "Drug A 10 mg", "role": "intervention"},
                {"arm_id": "a3", "label": "Unrelated drug C", "role": "intervention"}]
        rows = [{"outcome_id": "o1", "arm_id": a, "n": 50, "events": e} for a, e in (("a1", 10), ("a2", 2), ("a3", 20))]
        trial = {"arms": arms, "outcomes": [{"outcome_id": "o1", "name": "death", "kind": "binary"}], "results": rows}
        ratios = {m["labels"]["comparison"]: m for m in measures(trial, "r") if m["normalized_metric"] == "risk_ratio"}
        self.assertEqual(sorted(ratios), ["Drug A 10 mg vs Placebo", "Unrelated drug C vs Placebo"])
        self.assertAlmostEqual(ratios["Drug A 10 mg vs Placebo"]["normalized_value"], 0.2)
        self.assertEqual(ratios["Drug A 10 mg vs Placebo"]["n"], 75, "the 50 controls are counted once across both")
        self.assertTrue(any("split into 2 equal parts" in a for a in ratios["Unrelated drug C vs Placebo"]["assumptions"]))
        doses = [{**arms[1], "label": "Varenicline 1 mg"}, {**arms[2], "label": "varenicline 0.5 mg twice daily"}]
        merged = [m for m in measures({**trial, "arms": [arms[0], *doses]}, "r") if m["normalized_metric"] == "risk_ratio"]
        self.assertEqual(len(merged), 1, "two doses of one drug are one group")

    def test_arms_are_not_contrasted_at_baseline(self):
        arms = [{"arm_id": "a1", "label": "drug", "role": "intervention"}, {"arm_id": "a2", "label": "placebo", "role": "control"}]
        rows = [{"outcome_id": "o1", "arm_id": a, "n": 10, "mean": m, "sd": 2.0, "timepoint": t}
                for t, (m1, m2) in (("Baseline", (6.8, 6.5)), ("6 months", (3.4, 5.8))) for a, m in (("a1", m1), ("a2", m2))]
        study = {"arms": arms, "outcomes": [{"outcome_id": "o1", "name": "pain", "kind": "continuous"}], "results": rows}
        found = [m for m in measures(study, "r") if m["normalized_metric"] == "mean_difference"]
        self.assertEqual([round(m["normalized_value"], 6) for m in found], [-2.4])
        self.assertEqual(found[0]["labels"]["time_horizon"], "6 months")

    def test_arms_without_roles_are_said_not_to_have_been_combined(self):
        _, notes = relational_measures({**RCT, "results": RCT["results"][:2]}, "r")
        self.assertTrue(any("roles" in note for note in notes), notes)

    def test_a_confusion_matrix_becomes_every_accuracy_measure_it_determines(self):
        study = {"outcomes": [{"outcome_id": "o1", "name": "depression", "kind": "diagnostic"}],
                 "results": [{"outcome_id": "o1", "tp": 40, "fp": 10, "fn": 5, "tn": 45, "n": 100,
                              "evidence_span": "TP 40, FP 10, FN 5, TN 45"}]}
        found = {m["normalized_metric"]: m for m in measures(study, "r")}
        self.assertEqual(set(found), {"sensitivity", "specificity", "ppv", "npv", "accuracy", "diagnostic_odds_ratio"})
        self.assertAlmostEqual(found["sensitivity"]["normalized_value"], 40 / 45)
        self.assertAlmostEqual(found["sensitivity"]["standard_error"], math.sqrt(1 / 40 + 1 / 5))
        self.assertAlmostEqual(found["specificity"]["normalized_value"], 45 / 55)
        self.assertAlmostEqual(found["diagnostic_odds_ratio"]["normalized_value"], 40 * 45 / (10 * 5))

    def test_a_median_with_quartiles_in_two_arms_becomes_a_mean_difference(self):
        study = {"arms": [{"arm_id": "a1", "label": "drug", "role": "intervention"},
                          {"arm_id": "a2", "label": "placebo", "role": "placebo"}],
                 "outcomes": [{"outcome_id": "o1", "name": "pain", "kind": "continuous"}],
                 "results": [{"outcome_id": "o1", "arm_id": "a1", "n": 50, "median": 3, "q1": 2, "q3": 5},
                             {"outcome_id": "o1", "arm_id": "a2", "n": 50, "mean": 4.5, "sd": 2.0}]}
        found = {m["normalized_metric"]: m for m in measures(study, "r")}
        self.assertEqual(set(found), {"mean_difference", "standardised_mean_difference"})
        self.assertTrue(any("Luo 2018" in a for a in found["mean_difference"]["assumptions"]))
        self.assertLess(found["mean_difference"]["normalized_value"], 0)

    def test_an_outcome_can_be_selected_by_name(self):
        self.assertEqual(len(measures(RCT, "r", outcome_name="readmission")), 1)
        self.assertEqual(measures(RCT, "r", outcome_name="mortality"), [])


class ThroughTheTool(unittest.TestCase):
    """The tool checks the relational block exactly as it checks a flat field."""

    def _run(self, structured, document):
        import tempfile
        from pathlib import Path

        from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
        from kherad.domain.contracts import Action
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "paper.txt"; path.write_text(document, encoding="utf-8")
            def extractor(text, schema, report_id, digest, outcomes=None):
                return ExtractionResult(report_id, [], digest, [], structured=structured)
            tool = ExtractionTool(extractor)
            obs = tool.execute({"retrieval": {"r1": {"artifact_path": str(path)}}},
                               Action("extract_evidence", "structured_extraction",
                                      {"report_id": "r1", "artifact_path": str(path), "schema": ["n"]}))
        self.assertTrue(obs.success, obs.message)
        return obs.result["state_update"]["extraction"]["r1"]

    def test_quotes_are_checked_against_the_document(self):
        document = "The trial randomised 300 adults. Odds ratio 0.58 (95% CI 0.32 to 1.04) for readmission."
        entry = self._run({"outcomes": [{"outcome_id": "o1", "name": "readmission", "kind": "binary"}],
                           "results": [{"outcome_id": "o1", "effect": {"metric": "OR", "value": 0.58,
                                                                       "ci_low": 0.32, "ci_high": 1.04},
                                        "evidence_span": "Odds ratio 0.58 (95% CI 0.32 to 1.04)"}]}, document)
        self.assertTrue(entry["structured"]["verification"]["valid"])
        self.assertEqual(entry["conflicts"], [])
        self.assertEqual(entry["extraction_form"], "relational")
        self.assertEqual(entry["structured_summary"]["poolable_results"], 1)

    def test_a_quote_that_is_not_in_the_paper_is_a_conflict(self):
        entry = self._run({"outcomes": [{"outcome_id": "o1", "name": "readmission", "kind": "binary"}],
                           "results": [{"outcome_id": "o1", "effect": {"metric": "OR", "value": 0.58},
                                        "evidence_span": "a sentence the paper does not contain"}]},
                          "The trial randomised 300 adults.")
        self.assertFalse(entry["structured"]["verification"]["valid"])
        self.assertTrue(any("evidence span not found" in c for c in entry["conflicts"]))

    def test_a_flat_extraction_still_records_that_it_is_flat(self):
        import tempfile
        from pathlib import Path

        from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
        from kherad.domain.contracts import Action
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.txt"; path.write_text("n = 300 adults", encoding="utf-8")
            tool = ExtractionTool(lambda text, schema, report_id, digest, outcomes=None: ExtractionResult(report_id, [], digest, []))
            obs = tool.execute({"retrieval": {}}, Action("extract_evidence", "structured_extraction",
                                                         {"report_id": "r1", "artifact_path": str(path), "schema": []}))
        entry = obs.result["state_update"]["extraction"]["r1"]
        self.assertEqual(entry["extraction_form"], "fields")
        self.assertIsNone(entry["structured"])


class ReviewOutcomes(unittest.TestCase):
    """The extractor is told what the synthesis pools, not left to record the paper's headline.

    A trial that led with a symptom score had only that recorded; the adverse
    events the review pooled across trials were never extracted.
    """

    OUTCOMES = [{"name": "Ear barotrauma", "definition": "Middle-ear injury from pressure."}]

    def state(self, outcomes):
        return {"status": "running",
                "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                                  "synthesis_strategy": {"outcomes": outcomes}},
                "screening": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
                "retrieval": {"r1": {"available": True, "artifact_path": "x.txt"}},
                "fulltext_eligibility": {"r1": {"full_text_available": True,
                                                "automated_final_decision": {"decision": "include", "automated": True}}}}

    def test_the_agent_asks_for_the_declared_outcomes(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        action = FullTextAgent(None, ["adults"], ["n"]).choose_action(self.state(self.OUTCOMES))
        self.assertEqual(action.name, "extract_evidence", action)
        self.assertEqual(action.input["outcomes"], {"Ear barotrauma": "Middle-ear injury from pressure."})

    def test_without_declared_outcomes_the_request_is_unchanged(self):
        from kherad.agents.fulltext.agent import FullTextAgent
        action = FullTextAgent(None, ["adults"], ["n"]).choose_action(self.state([]))
        self.assertNotIn("outcomes", action.input)

    def test_the_tool_passes_them_on_and_records_what_was_sought(self):
        from kherad.agents.extraction.tool import ExtractionResult, ExtractionTool
        from kherad.domain.contracts import Action
        seen = {}

        def extractor(text, schema, report_id, digest, outcomes=None):
            seen["outcomes"] = outcomes
            return ExtractionResult(report_id, [], digest, [])
        obs = ExtractionTool(extractor).execute({}, Action("extract_evidence", "structured_extraction", {
            "report_id": "r1", "document": "n = 300 adults", "schema": [],
            "outcomes": {"Ear barotrauma": "Middle-ear injury from pressure."}}))
        self.assertEqual(seen["outcomes"], {"Ear barotrauma": "Middle-ear injury from pressure."})
        self.assertEqual(obs.result["state_update"]["extraction"]["r1"]["outcomes_sought"], ["Ear barotrauma"])

    def test_both_extractors_send_the_outcomes_only_when_there_are_some(self):
        from kherad.agents.extraction.evaluator import LLMRelationalExtractor
        from kherad.infrastructure.llm import LLMSettings

        class Client:
            def __init__(self):
                self.sent = []

            def complete_json(self, system, user):
                self.sent.append((system, user))
                return {"fields": []} if len(self.sent) == 1 else {}
        for outcomes, expected in (({"Ear barotrauma": "Middle-ear injury."}, True), (None, False)):
            client = Client()
            LLMRelationalExtractor(LLMSettings(model="m"), client)("A trial.", ["outcome"], "r1", "h", outcomes=outcomes)
            for system, user in client.sent:
                self.assertEqual("Review outcomes:" in system, expected)
                self.assertEqual("Ear barotrauma" in user, expected)


class Requote(unittest.TestCase):
    """A quote not in the report is asked for once more, and a new one must print the numbers.

    A sentence written with the arm sizes put in -- "drug (n=42) or placebo
    (n=45)" -- failed verification and stayed for a person to check by hand.
    """

    PAPER = ("Patients received the drug or placebo. Drug arm: 42 randomised.\n"
             "| Nausea | 3/40 | 1/41 |\n")

    def extraction(self, span="patients received the drug (n=42) or placebo"):
        return {"arms": [{"arm_id": "a1", "role": "intervention", "n_randomised": 42, "evidence_span": span}],
                "outcomes": [], "results": [{"outcome_id": "o1", "arm_id": "a1", "n": 40, "events": 3,
                                             "evidence_span": "Nausea 3/40"}]}

    class Client:
        def __init__(self, *answers):
            self.answers, self.sent = list(answers), []

        def complete_json(self, system, user):
            self.sent.append(user)
            return self.answers.pop(0)

    def requote(self, client, structured):
        from kherad.agents.extraction.requote import requote
        return requote(client, "system", "user", structured, self.PAPER, lambda quotes: f"fix {quotes}")

    def test_only_the_quotes_not_in_the_report_are_asked_for(self):
        from kherad.agents.extraction.requote import unfound
        self.assertEqual(set(unfound(self.extraction(), self.PAPER)), {"arm a1", "result 1"})
        client = self.Client({"quotes": []})
        self.requote(client, self.extraction(span="Drug arm: 42 randomised."))
        self.assertIn('"where": "result 1"', client.sent[0])
        self.assertNotIn("arm a1", client.sent[0])

    def test_a_new_quote_in_the_report_that_prints_the_numbers_replaces_the_old(self):
        client = self.Client({"quotes": [{"where": "arm a1", "evidence_span": "Drug arm: 42 randomised."},
                                         {"where": "result 1", "evidence_span": "| Nausea | 3/40 | 1/41 |"}]})
        structured = self.requote(client, self.extraction())
        self.assertEqual(structured["arms"][0]["evidence_span"], "Drug arm: 42 randomised.")
        self.assertEqual(structured["requoted"], ["arm a1", "result 1"])

    def test_a_number_the_report_never_printed_cannot_be_quoted_away(self):
        client = self.Client({"quotes": [{"where": "arm a1", "evidence_span": "Patients received the drug or placebo."},
                                         {"where": "result 1", "evidence_span": None}]})
        structured = self.requote(client, self.extraction())
        self.assertEqual(structured["arms"][0]["evidence_span"], "patients received the drug (n=42) or placebo")
        self.assertNotIn("requoted", structured)

    def test_a_quote_that_is_still_not_in_the_report_is_not_taken(self):
        client = self.Client({"quotes": [{"where": "arm a1", "evidence_span": "the drug arm had 42 (n=42)"}]})
        self.assertNotIn("requoted", self.requote(client, self.extraction()))

    def test_a_failed_question_leaves_the_extraction_as_it_was(self):
        class Failing:
            def complete_json(self, system, user):
                raise TimeoutError("slow")
        before = self.extraction()
        self.assertEqual(self.requote(Failing(), self.extraction()), before)

    def test_the_extractor_asks_and_the_tool_then_finds_the_quote(self):
        from kherad.agents.extraction.evaluator import LLMRelationalExtractor
        from kherad.infrastructure.llm import LLMSettings
        client = self.Client({"fields": []}, self.extraction(),
                             {"quotes": [{"where": "arm a1", "evidence_span": "Drug arm: 42 randomised."},
                                         {"where": "result 1", "evidence_span": "| Nausea | 3/40 | 1/41 |"}]})
        result = LLMRelationalExtractor(LLMSettings(model="m"), client)(self.PAPER, ["n"], "r1", "h")
        from kherad.agents.extraction.verification import check_relational_quotes
        self.assertTrue(check_relational_quotes(result.structured, self.PAPER)[0]["valid"])


class Synthesis(unittest.TestCase):
    """The point of the relational form: two studies that can be combined."""

    def state(self, allow=True):
        def report(rid, value, low, high):
            # A relational extraction still produces the flat fields: they are what
            # says whether two studies are comparable enough to combine at all.
            return {"fields": [{"field": "population", "value": "adults after elective surgery"},
                               {"field": "outcome", "value": "30-day readmission"},
                               {"field": "metric", "value": "OR"},
                               {"field": "time_horizon", "value": "30 days"}],
                    "structured": {
                "outcomes": [{"outcome_id": "o1", "name": "30-day readmission", "kind": "binary", "measure": "OR"}],
                "results": [{"outcome_id": "o1",
                             "effect": {"metric": "OR", "value": value, "ci_low": low, "ci_high": high},
                             "evidence_span": f"odds ratio {value}"}]}}
        return {
            "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                              "synthesis_strategy": {"allow_meta_analysis": allow}},
            "fulltext_eligibility": {
                rid: {"automated_final_decision": {"decision": "include", "automated": True}}
                for rid in ("10.1/one", "10.1/two")},
            "extraction": {"10.1/one": report("10.1/one", 0.58, 0.32, 1.04),
                           "10.1/two": report("10.1/two", 0.71, 0.55, 0.92)},
        }

    def synthesise(self, state):
        from kherad.agents.synthesis.tool import SynthesisTool
        from kherad.application.composition import StateSynthesisAgent
        strategy = state["review_config"]["synthesis_strategy"]
        action = StateSynthesisAgent(strategy).choose_action(state)
        self.assertEqual(action.name, "synthesize_evidence", action)
        observation = SynthesisTool().execute(state, action)
        self.assertTrue(observation.success, observation.message)
        return observation.result["state_update"]["synthesis"]

    def test_two_relational_studies_are_pooled_on_the_log_scale(self):
        synthesis = self.synthesise(self.state())
        self.assertEqual(synthesis["method"], "meta-analysis", synthesis)
        result = synthesis["result"]
        self.assertEqual(result["method"], "random_effects", "the pooling model, chosen by the strategy")
        self.assertEqual(len(result["source_reports"]), 2)
        estimate = result["pooled_estimate"]
        self.assertLess(estimate, 0, "both studies favour the intervention, so the pooled log odds is negative")
        self.assertGreater(estimate, math.log(0.32), "the pooled estimate lies inside the studies it came from")
        low, high = result["confidence_interval"]
        self.assertLess(low, estimate); self.assertLess(estimate, high)

    def test_without_authorisation_the_same_evidence_is_described_not_pooled(self):
        synthesis = self.synthesise(self.state(allow=False))
        self.assertEqual(synthesis["method"], "descriptive_quantitative")
        self.assertEqual(synthesis["result"]["n"], 2, "the same two estimates, described rather than combined")

    def test_two_reports_of_one_study_are_not_pooled_twice(self):
        state = self.state()
        state["report_study_links"] = {"10.1/two": "10.1/one"}
        synthesis = self.synthesise(state)
        issues = " ".join(synthesis.get("validation_issues") or [])
        self.assertIn("same study", issues)
        self.assertIn("10.1/two", issues)
        self.assertNotEqual(synthesis["method"], "meta-analysis",
                            "one trial published twice must not be pooled as two")


class ScaleDirection(unittest.TestCase):
    """Which way an outcome's scale runs is extracted as the report states it, and reaches the synthesis."""

    def trial(self, direction):
        arms = [{"arm_id": "a1", "label": "drug", "role": "intervention"}, {"arm_id": "a2", "label": "placebo", "role": "control"}]
        rows = [{"outcome_id": "o1", "arm_id": a, "n": 20, "mean": m, "sd": 10.0, "timepoint": "6 weeks"}
                for a, m in (("a1", 60.0), ("a2", 50.0))]
        return {"arms": arms, "outcomes": [{"outcome_id": "o1", "name": "KOOS pain", "kind": "continuous",
                                            "units": "0-100", "direction": direction}], "results": rows}

    def test_a_direction_is_one_of_two_or_said_to_be_wrong(self):
        self.assertFalse([p for p in validate(self.trial("higher_is_better")) if "direction" in p])
        self.assertFalse([p for p in validate(self.trial(None)) if "direction" in p])
        self.assertTrue([p for p in validate(self.trial("up")) if "direction" in p and "unstated" in p])

    def test_an_extracted_direction_turns_the_difference_to_the_reviews(self):
        from kherad.agents.extraction.relational import DIRECTIONS
        from kherad.agents.synthesis.orientation import BETTER, WORSE, orient
        self.assertEqual(set(DIRECTIONS), {BETTER, WORSE})
        [md] = [m for m in measures(self.trial("higher_is_better"), "r") if m["normalized_metric"] == "mean_difference"]
        self.assertTrue(orient(md, WORSE))
        self.assertAlmostEqual(md["normalized_value"], -10.0)
