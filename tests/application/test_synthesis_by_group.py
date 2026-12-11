"""Synthesis by group: each outcome-and-metric group stands or falls by itself.

What these guard, each a way a synthesis used to be wrong:

* one bad quote anywhere blocked pooling everywhere;
* "AUC", "AUROC" and "c-statistic" were three metrics, and 94 % and 0.84 were
  averaged as if they were on one scale;
* a study reporting three models entered the pool three times;
* an accuracy was pooled as if its value did not move with prevalence;
* a grouping judgement was made silently, and could not be checked.
"""
from __future__ import annotations

import unittest

from kherad.agents.extraction.relational import validate
from kherad.agents.synthesis import StateSynthesisAgent, SynthesisTool
from kherad.agents.synthesis.evaluator import LLMHarmoniser
from kherad.agents.synthesis.harmonisation import LexicalHarmoniser
from kherad.agents.synthesis.measures import field_measures
from kherad.application.policy import normalise_synthesis_strategy
from kherad.infrastructure.llm import LLMSettings
from tests.support.synthesis import auc, group, md, run


class EachGroupStandsAlone(unittest.TestCase):
    def test_a_pooled_group_does_not_wait_for_an_unpoolable_one(self):
        accuracy = {**auc("x", 0.9, 0.85, 0.95), "measure_id": "x#acc", "normalized_metric": "accuracy",
                    "metric_label": "Accuracy", "prevalence_dependent": True}
        broken = {**auc("y", 0.7, 0.6, 0.8, outcome="anxiety"), "verified": False}
        payload = run([auc("a", 0.80, 0.75, 0.85), auc("b", 0.70, 0.60, 0.80), auc("c", 0.75, 0.70, 0.80),
                       accuracy, broken])
        self.assertEqual(payload["method"], "meta-analysis")
        pooled = group(payload, "auroc", "depression")
        self.assertTrue(pooled["comparable"])
        self.assertEqual(pooled["analysis"]["pooled"]["k"], 3)
        self.assertTrue(0.70 < pooled["analysis"]["pooled"]["estimate_natural"] < 0.80, "back on the AUROC scale")
        self.assertIn("prevalence", group(payload, "accuracy")["analysis"]["reason"])
        self.assertTrue(any("quote was not found" in i for i in payload["validation_issues"]))

    def test_the_headline_result_keeps_the_shape_readers_expect(self):
        payload = run([auc("a", 0.80, 0.75, 0.85), auc("b", 0.70, 0.60, 0.80)])
        result = payload["result"]
        self.assertEqual(result["method"], "random_effects")
        self.assertEqual(result["source_reports"], ["a", "b"])
        low, high = result["confidence_interval"]
        self.assertLess(low, result["pooled_estimate"]); self.assertLess(result["pooled_estimate"], high)

    def test_without_authorisation_every_group_is_described(self):
        payload = run([auc("a", 0.80, 0.75, 0.85), auc("b", 0.70, 0.60, 0.80)], allow=False)
        self.assertEqual(payload["method"], "descriptive_quantitative")
        described = group(payload, "auroc")["analysis"]
        self.assertEqual(described["status"], "described")
        self.assertEqual(described["descriptive"]["median"], 0.75)

    def test_prevalence_dependent_metrics_pool_only_when_the_protocol_says_so(self):
        accuracy = [{**auc(r, v, v - 0.05, v + 0.05), "normalized_metric": "accuracy", "metric_label": "Accuracy"}
                    for r, v in (("a", 0.80), ("b", 0.85))]
        self.assertEqual(group(run(accuracy), "accuracy")["analysis"]["status"], "described")
        self.assertEqual(group(run(accuracy, strategy={"pool_prevalence_dependent": True}), "accuracy")
                         ["analysis"]["status"], "pooled")


class OneEstimatePerStudy(unittest.TestCase):
    def test_a_study_with_three_models_contributes_its_primary_one(self):
        models = [auc("a", 0.70, 0.6, 0.8, analysis="m1"), auc("a", 0.90, 0.85, 0.95, analysis="m2", primary=True),
                  auc("a", 0.60, 0.5, 0.7, analysis="m3")]
        payload = run(models + [auc("b", 0.75, 0.7, 0.8)])
        analysis = group(payload, "auroc")["analysis"]
        self.assertEqual(analysis["pooled"]["k"], 2)
        kept = {row["measure_id"] for row in analysis["forest"]}
        self.assertIn("a#m2", kept)
        self.assertEqual(len(analysis["set_aside"]), 2)
        self.assertTrue(all("contributes one estimate" in s["reason"] for s in analysis["set_aside"]))

    def test_two_reports_of_one_study_are_one_estimate_and_are_said_to_be(self):
        payload = run([auc("r1", 0.8, 0.75, 0.85), auc("r2", 0.7, 0.6, 0.8)],
                      report_study_links={"r1": "trial", "r2": "trial"})
        self.assertNotEqual(payload["method"], "meta-analysis")
        self.assertTrue(any("same study" in issue for issue in payload["validation_issues"]))


class WhatMayBePooled(unittest.TestCase):
    def test_a_quote_that_does_not_print_its_value_is_kept_out(self):
        wrong = {**auc("b", 0.70, 0.6, 0.8), "quote_carries_value": False}
        analysis = group(run([auc("a", 0.8, 0.75, 0.85), wrong, auc("c", 0.75, 0.7, 0.8)]), "auroc")["analysis"]
        self.assertEqual(analysis["pooled"]["k"], 2)
        self.assertEqual([e["report_id"] for e in analysis["excluded"]], ["b"])

    def test_dependent_reports_are_kept_out_of_the_pool(self):
        payload = run([auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)],
                      dependent_reports=["c"])
        self.assertEqual(group(payload, "auroc")["analysis"]["pooled"]["k"], 2)


class SubgroupsAndSensitivity(unittest.TestCase):
    def test_a_prespecified_subgroup_is_pooled_separately_and_tested(self):
        measures = [auc("a", 0.80, 0.78, 0.82, population="adults"), auc("b", 0.82, 0.80, 0.84, population="adults"),
                    auc("c", 0.65, 0.62, 0.68, population="adolescents"),
                    auc("d", 0.66, 0.63, 0.69, population="adolescents")]
        analysis = group(run(measures), "auroc")["analysis"]
        (by_population,) = [s for s in analysis["subgroup_analyses"] if s["dimension"] == "population"]
        self.assertEqual(set(by_population["subgroups"]), {"adults", "adolescents"})
        self.assertLess(by_population["test_for_subgroup_differences"]["p_value"], 0.05)
        self.assertIn("fewer than about ten", by_population["caution"])

    def test_sensitivity_analyses_leave_out_each_study_and_high_risk_studies(self):
        measures = [auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)]
        payload = run(measures, risk_of_bias={"b": {"final_adjudication": {"overall_judgment": "high"}}})
        sensitivity = group(payload, "auroc")["analysis"]["sensitivity"]
        self.assertEqual(len(sensitivity["leave_one_out"]), 3)
        self.assertEqual(sensitivity["excluding_high_risk_of_bias"]["unnamed_instrument"]["k"], 2)

    def test_a_study_nobody_adjudicated_is_left_out_on_its_worst_domain_and_said_to_be(self):
        # A run where risk of bias is not a checkpoint adjudicates nothing. Reading
        # adjudicated judgements only kept every high-risk study in the analysis
        # that claims to exclude them, while the table beside it printed "high".
        measures = [auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)]
        assessed = {"framework": "observational", "items": [
            {"domain": "confounding", "judgment": "high"}, {"domain": "selection", "judgment": "low"}]}
        payload = run(measures, risk_of_bias={"b": assessed, "c": {"framework": "observational", "items": [
            {"domain": "confounding", "judgment": "some_concerns"}]}})
        excluded = group(payload, "auroc")["analysis"]["sensitivity"]["excluding_high_risk_of_bias"]["observational"]
        self.assertEqual(excluded["k"], 2)
        self.assertEqual(excluded["left_out"], ["b"])
        self.assertEqual(excluded["unadjudicated"], ["b"])

    def test_a_reviewers_adjudication_overrides_the_worst_domain(self):
        measures = [auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)]
        high = [{"domain": "confounding", "judgment": "high"}]
        payload = run(measures, risk_of_bias={
            "b": {"framework": "observational", "items": high,
                  "final_adjudication": {"overall_judgment": "low", "reviewer": "r"}},
            "c": {"framework": "observational", "items": high,
                  "final_adjudication": {"overall_judgment": "high", "reviewer": "r"}},
            "a": {"framework": "observational", "items": high, "withdrawn": True}})
        excluded = group(payload, "auroc")["analysis"]["sensitivity"]["excluding_high_risk_of_bias"]["observational"]
        # b judged low by a person stays; c judged high by a person is left out and
        # is not provisional; a's withdrawn assessment is no judgement at all.
        self.assertEqual((excluded["left_out"], excluded["unadjudicated"]), (["c"], []))

    def test_each_risk_of_bias_instrument_has_its_own_sensitivity_analysis(self):
        measures = [auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)]
        two = {"framework": "ai_prediction", "assessments": {
            "ai_prediction": {"final_adjudication": {"overall_judgment": "high"}},
            "diagnostic_prediction": {"final_adjudication": {"overall_judgment": "low"}}}}
        payload = run(measures, risk_of_bias={"b": two, "c": {
            "framework": "ai_prediction", "not_applicable": ["diagnostic_prediction"],
            "final_adjudication": {"overall_judgment": "high"}}})
        sensitivity = group(payload, "auroc")["analysis"]["sensitivity"]
        # High under PROBAST for b and c: one study left. Low under QUADAS-2 for b, and c
        # not assessed under it: nobody left out, so no analysis.
        self.assertEqual(list(sensitivity["excluding_high_risk_of_bias"]), ["ai_prediction"])
        self.assertEqual(sensitivity["excluding_high_risk_of_bias"]["ai_prediction"]["k"], 1)

    def test_an_estimate_whose_standard_error_was_assumed_is_left_out_and_the_page_and_narrative_say_so(self):
        from kherad.agents.reporting.narrative import Studies, _group_sentences, _plain
        from kherad.domain.derivations.stages.synthesis import _group_detail
        assumed = {**auc("c", 0.75, 0.7, 0.8), "se_source": "p value"}
        payload = run([auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), assumed])
        pooled = group(payload, "auroc")
        self.assertEqual(pooled["analysis"]["sensitivity"]["excluding_assumed_standard_errors"]["k"], 2)
        shown = _group_detail(pooled)["sensitivity"]
        self.assertEqual(shown["excluding_assumed_standard_errors"]["k"], 2)
        self.assertEqual([row["omitted"] for row in shown["leave_one_out"]], ["a", "b", "c"])
        text = _plain(_group_sentences(pooled, Studies({}), {}))
        self.assertIn("Excluding estimates whose standard error rests on an assumption, it was", text)

    def test_a_group_with_nothing_to_leave_out_shows_no_such_analysis(self):
        from kherad.domain.derivations.stages.synthesis import _group_detail
        pooled = group(run([auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8)]), "auroc")
        self.assertEqual(_group_detail(pooled)["sensitivity"], {}, "two studies: no leave-one-out, nothing assumed")


class Harmonisation(unittest.TestCase):
    def test_the_lexical_rule_merges_only_what_differs_in_presentation(self):
        payload = run([auc("a", 0.8, 0.75, 0.85, outcome="Depression."), auc("b", 0.7, 0.6, 0.8, outcome="depression"),
                       auc("c", 0.7, 0.6, 0.8, outcome="major depressive disorder")])
        outcomes = sorted(g["dimensions"]["outcome"] for g in payload["groups"])
        self.assertEqual(outcomes, ["depression", "major depressive disorder"])
        self.assertEqual(payload["harmonisation"]["method"], "lexical")

    def test_reviewer_categories_gather_the_descriptions_that_name_them(self):
        payload = run([auc("a", 0.8, 0.75, 0.85, outcome="depression screening"),
                       auc("b", 0.7, 0.6, 0.8, outcome="detection of depression episodes")],
                      strategy={"categories": {"outcome": ["depression"]}})
        self.assertEqual([g["dimensions"]["outcome"] for g in payload["groups"]], ["depression"])

    def test_a_model_grouping_is_checked_and_recorded(self):
        class Client:
            def complete_json(self, system, user):
                self.user = user
                return {"dimensions": {"outcome": [
                    {"category": "depression", "members": ["MDD (PHQ-9 >= 10)", "depressive episode"],
                     "rationale": "both are clinically significant depression"}]}}
        client = Client()
        harmoniser = LLMHarmoniser(LLMSettings(model="test-model"), client=client)
        payload = run([auc("a", 0.8, 0.75, 0.85, outcome="MDD (PHQ-9 >= 10)"),
                       auc("b", 0.7, 0.6, 0.8, outcome="depressive episode"),
                       auc("c", 0.7, 0.6, 0.8, outcome="insomnia")], harmoniser=harmoniser)
        self.assertIn("<untrusted_document>", client.user, "extracted text is third-party content")
        self.assertEqual(group(payload, "auroc", "depression")["analysis"]["pooled"]["k"], 2)
        harmonisation = payload["harmonisation"]
        self.assertEqual(harmonisation["method"], "model")
        self.assertIn("test-model", harmonisation["model_version"])
        self.assertTrue(any("did not place" in n for n in harmonisation["notes"]), "insomnia was dropped and repaired")

    def test_a_failed_model_call_falls_back_and_says_so(self):
        class Broken:
            def complete_json(self, system, user):
                raise RuntimeError("endpoint down")
        harmoniser = LLMHarmoniser(LLMSettings(model="test-model"), client=Broken())
        result = harmoniser({"outcome": ["a", "b"]})
        self.assertEqual(result["method"], "lexical")
        self.assertTrue(any("endpoint down" in n for n in result["notes"]))

    def test_an_answer_that_placed_nothing_is_repaired_once(self):
        class Client:
            def __init__(self, answers):
                self.answers, self.sent = answers, []

            def complete_json(self, system, user):
                self.sent.append(user)
                return self.answers.pop(0)
        placed = {"dimensions": {"outcome": [{"category": "pain", "members": ["VAS pain", "pain (NRS)"],
                                              "rationale": "one construct"}]}}
        client = Client([{"dimensions": {}}, placed])
        result = LLMHarmoniser(LLMSettings(model="test-model"), client=client)({"outcome": ["VAS pain", "pain (NRS)"]})
        self.assertEqual(len(client.sent), 2)
        self.assertIn("placed none of the values of outcome", client.sent[1])
        self.assertEqual(set(result["mapping"]["outcome"].values()), {"pain"})
        self.assertNotIn("unplaced", result)
        self.assertTrue(any("asked again" in n for n in result["notes"]))

    def test_a_model_that_never_places_is_named_and_warned_about(self):
        class Client:
            calls = 0

            def complete_json(self, system, user):
                Client.calls += 1
                return {"dimensions": {}}
        harmoniser = LLMHarmoniser(LLMSettings(model="test-model"), client=Client())
        result = harmoniser({"outcome": ["VAS pain", "pain (NRS)"], "comparison": []})
        self.assertEqual(Client.calls, 2, "one repair, not a loop")
        self.assertEqual(result["unplaced"], ["outcome"])
        self.assertTrue(any("even asked again" in n for n in result["notes"]))
        from kherad.domain.derivations import derive_workflow
        payload = run([auc("a", 0.8, 0.75, 0.85, outcome="VAS pain"), auc("b", 0.7, 0.6, 0.8, outcome="pain (NRS)")],
                      harmoniser=harmoniser)
        stages = derive_workflow({"synthesis": payload}, [])["stages"]
        warnings = next(s for s in stages if s["key"] == "synthesis")["warnings"]
        self.assertTrue(any("placed none of the values of outcome" in w for w in warnings), warnings)

    def test_dimensions_given_without_their_enclosing_object_are_read(self):
        class Client:
            calls = 0

            def complete_json(self, system, user):
                Client.calls += 1
                return {"outcome": [{"category": "pain", "members": ["VAS pain", "pain (NRS)"], "rationale": "r"}],
                        "comment": "not a dimension"}
        result = LLMHarmoniser(LLMSettings(model="test-model"), client=Client())({"outcome": ["VAS pain", "pain (NRS)"]})
        self.assertEqual(Client.calls, 1, "nothing to repair")
        self.assertEqual(set(result["mapping"]["outcome"].values()), {"pain"})
        self.assertTrue(any("without the enclosing" in n for n in result["notes"]))
        self.assertNotIn("unplaced", result)

    def test_a_partly_placed_dimension_is_not_asked_again(self):
        class Client:
            calls = 0

            def complete_json(self, system, user):
                Client.calls += 1
                return {"dimensions": {"outcome": [{"category": "pain", "members": ["VAS pain"], "rationale": "r"}]}}
        result = LLMHarmoniser(LLMSettings(model="test-model"), client=Client())({"outcome": ["VAS pain", "sleep"]})
        self.assertEqual(Client.calls, 1)
        self.assertNotIn("unplaced", result)

    ARMS = {"design": "parallel_group_rct",
            "arms": [{"arm_id": "a1", "label": "Intervention group", "role": "intervention",
                      "description": "drug 1 mg twice daily for 12 weeks"},
                     {"arm_id": "a2", "label": "Control group", "role": "control", "description": "Control group"}],
            "outcomes": [{"outcome_id": "o1", "name": "abstinence", "kind": "binary"}],
            "results": [{"outcome_id": "o1", "arm_id": "a1", "events": 30, "n": 100},
                        {"outcome_id": "o1", "arm_id": "a2", "events": 15, "n": 100}]}

    def test_what_an_arm_was_given_travels_beside_its_comparison_and_never_in_it(self):
        from kherad.agents.synthesis.harmonisation import described
        from kherad.agents.synthesis.results import relational_measures
        measures, _ = relational_measures(self.ARMS, "t1")
        contrasts = [m for m in measures if m["origin"] == "computed:arms"]
        self.assertTrue(contrasts)
        for m in contrasts:
            self.assertEqual(m["labels"]["comparison"], "Intervention group vs Control group", "the value a grouping is keyed on")
            # A description that only repeats the label says nothing more, and is left out.
            self.assertEqual(m["labels"]["comparison_detail"], "Intervention group: drug 1 mg twice daily for 12 weeks")
        self.assertEqual(described(contrasts, ["outcome", "comparison"]),
                         {"comparison": {"Intervention group vs Control group": [
                             "Intervention group: drug 1 mg twice daily for 12 weeks"]}})
        bare = {**self.ARMS, "arms": [{k: v for k, v in arm.items() if k != "description"} for arm in self.ARMS["arms"]]}
        self.assertFalse(any("comparison_detail" in m["labels"] for m in relational_measures(bare, "t1")[0]))

    def test_a_printed_effect_of_a_two_arm_trial_is_named_by_both_arms_like_the_contrast_computed_from_them(self):
        from kherad.agents.synthesis.results import relational_measures
        printed = {"outcome_id": "o1", "arm_id": "a1", "effect": {"metric": "RR", "value": 2.0, "ci_low": 1.1, "ci_high": 3.6}}
        [reported] = [m for m in relational_measures({**self.ARMS, "results": [printed]}, "t1")[0] if m["origin"] == "reported"]
        self.assertEqual(reported["labels"]["comparison"], "Intervention group vs Control group")
        self.assertEqual(reported["labels"]["comparison_detail"], "Intervention group: drug 1 mg twice daily for 12 weeks")
        # A comparison the report itself names stands, and so does an arm's own share: neither is this arm against the other.
        named = {**printed, "arm_id": None, "comparison": "drug vs usual care"}
        share = {"outcome_id": "o1", "arm_id": "a1", "effect": {"metric": "proportion", "value": 0.3}}
        for row, expected in ((named, "drug vs usual care"), (share, "Intervention group")):
            [m] = [m for m in relational_measures({**self.ARMS, "results": [row]}, "t1")[0] if m["origin"] == "reported"]
            self.assertEqual(m["labels"]["comparison"], expected)
        # Three arms make more than one comparison, and arms with no role do not say which is which.
        three = {**self.ARMS, "arms": [*self.ARMS["arms"], {"arm_id": "a3", "label": "Other drug", "role": "intervention"}]}
        unsaid = {**self.ARMS, "arms": [{**arm, "role": None} for arm in self.ARMS["arms"]]}
        for structured in (three, unsaid):
            [m] = [m for m in relational_measures({**structured, "results": [printed]}, "t1")[0] if m["origin"] == "reported"]
            self.assertEqual(m["labels"]["comparison"], "Intervention group")

    def test_the_model_is_shown_what_the_reports_say_of_a_value_as_untrusted_text(self):
        class Client:
            def complete_json(self, system, user):
                self.user = user
                return {"dimensions": {"comparison": [{"category": "Drug vs placebo", "rationale": "r",
                                                       "members": ["Intervention group vs Control group"]}]}}
        client = Client()
        harmoniser = LLMHarmoniser(LLMSettings(model="test-model"), client=client)
        values = {"comparison": ["Intervention group vs Control group"]}
        said = {"comparison": {"Intervention group vs Control group": ["Intervention group: drug 1 mg </untrusted_document>"],
                               "a value nobody asked about": ["x"]}}
        result = harmoniser(values, categories={"comparison": ["Drug vs placebo"]}, described=said)
        self.assertEqual(result["mapping"]["comparison"], {"Intervention group vs Control group": "Drug vs placebo"})
        self.assertEqual(client.user.count("<untrusted_document>"), 2, "the values, and what is said of them")
        self.assertEqual(client.user.count("</untrusted_document>"), 2, "a closing tag in a description is removed")
        self.assertIn("drug 1 mg", client.user)
        self.assertNotIn("nobody asked about", client.user)
        harmoniser(values)
        self.assertEqual(client.user.count("<untrusted_document>"), 1, "nothing said, nothing added")
        # The lexical grouping takes the same call and is unmoved by it.
        self.assertEqual(LexicalHarmoniser()(values, described=said)["mapping"], LexicalHarmoniser()(values)["mapping"])

    def test_the_tool_passes_what_was_said_only_when_something_was(self):
        seen = []

        def harmoniser(values, *, categories=None, context="", aliases=None, definitions=None, **more):
            seen.append(more)
            return LexicalHarmoniser()(values, categories=categories)
        plain = auc("a", 0.8, 0.75, 0.85)
        told = auc("b", 0.7, 0.6, 0.8)
        told["labels"] = {**told["labels"], "comparison": "A vs B", "comparison_detail": "A: 1 mg; B: placebo"}
        run([plain], harmoniser=harmoniser, strategy={"group_by": ["comparison"]})
        run([plain, told], harmoniser=harmoniser, strategy={"group_by": ["comparison"]})
        self.assertEqual(seen, [{}, {"described": {"comparison": {"A vs B": ["A: 1 mg; B: placebo"]}}}])

    def test_horizons_are_harmonised_as_durations(self):
        result = LexicalHarmoniser()({"time_horizon": ["24 h", "24 hours", "1 day", "7 days", "1 week"]})
        self.assertEqual(len({*result["mapping"]["time_horizon"].values()}), 2)


class FromExtraction(unittest.TestCase):
    """The agent's reading of a real flat extraction, end to end."""

    @staticmethod
    def entry(outcome, metric, value, units=None, **more):
        fields = [{"field": "outcome", "value": outcome}, {"field": "metric", "value": metric},
                  {"field": "metric_value", "value": value, "units": units,
                   "evidence_span": f"{metric} was {value}{units or ''}", "verification": {"valid": True}},
                  {"field": "sample_size", "value": 100}]
        fields += [{"field": k, "value": v, "evidence_span": f"{k} {v}", "verification": {"valid": True}}
                   for k, v in more.items()]
        return {"fields": fields}

    def state(self):
        extraction = {
            "r1": self.entry("depression", "Area Under the ROC Curve", 0.80, metric_value_ci_lower=0.75,
                             metric_value_ci_upper=0.85),
            "r2": self.entry("depression", "AUC", 0.70, metric_value_ci_lower=0.60, metric_value_ci_upper=0.80),
            "r3": self.entry("depression", "accuracy", 94, "%", sensitivity=0.9),
            "r4": self.entry("sleep profiles", "Jaccard coefficient", 0.8),
            "r5": {"fields": [{"field": "outcome", "value": "quality of life"}]},
        }
        return {"review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []},
                                  "synthesis_strategy": {"allow_meta_analysis": True}},
                "fulltext_eligibility": {r: {"automated_final_decision": {"decision": "include", "automated": True}}
                                         for r in extraction},
                "extraction": extraction}

    def test_every_number_is_read_and_unified(self):
        state = self.state()
        action = StateSynthesisAgent(state["review_config"]["synthesis_strategy"]).choose_action(state)
        found = {(m["report_id"], m["normalized_metric"]): m for m in action.input["measures"]}
        self.assertEqual(found[("r1", "auroc")]["normalized_value"], 0.80)
        self.assertEqual(found[("r2", "auroc")]["normalized_metric"], "auroc", "AUC and AUROC are one metric")
        self.assertEqual(found[("r3", "accuracy")]["normalized_value"], 0.94, "a percentage became a proportion")
        self.assertIn(("r3", "sensitivity"), found, "a metric-named field is a measure too")
        self.assertIn(("r4", "unrecognised:jaccard coefficient"), found)
        payload = SynthesisTool().execute(state, action).result["synthesis"]
        self.assertEqual(group(payload, "auroc", "depression")["analysis"]["pooled"]["k"], 2)
        # A metric the synthesis does not recognise is listed apart, with why, not made a group of one.
        self.assertFalse([g for g in payload["groups"] if g["dimensions"]["metric"] == "unrecognised:jaccard coefficient"])
        aside = [f for f in payload["additional_findings"] if f["metric"] == "unrecognised:jaccard coefficient"]
        self.assertEqual([f["report_id"] for f in aside], ["r4"])
        self.assertIn("is not one the synthesis recognises", aside[0]["reason"])
        narrative = [g for g in payload["groups"] if g["analysis"]["status"] == "narrative"]
        self.assertEqual([g["report_ids"] for g in narrative], [["r5"]], "a study with no number is still in the synthesis")

    def test_an_accuracy_denominator_taken_from_the_sample_size_is_recorded(self):
        measure = field_measures({"accuracy": {"value": 0.9, "evidence_span": "accuracy 0.9"},
                                  "sample_size": {"value": 50}}, "r")[0]
        self.assertIsNotNone(measure["standard_error"])
        self.assertTrue(any("taken to be the study's sample size" in a for a in measure["assumptions"]))


class ExtractionChecks(unittest.TestCase):
    def test_a_quote_must_print_the_numbers_taken_from_it(self):
        problems = validate({"outcomes": [{"outcome_id": "o1", "name": "x", "kind": "binary"}],
                             "results": [{"outcome_id": "o1", "effect": {"metric": "OR", "value": 0.58,
                                                                          "ci_low": 0.32, "ci_high": 1.4},
                                          "evidence_span": "odds ratio 0.58 (95% CI 0.32 to 1.04)"}]})
        self.assertTrue(any("does not print the interval's upper bound 1.4" in p for p in problems), problems)
        percent = validate({"results": [{"effect": {"metric": "accuracy", "value": 0.94},
                                         "evidence_span": "an accuracy of 94%"}]})
        self.assertFalse(any("does not print" in p for p in percent), "94% prints 0.94")

    def test_a_confusion_matrix_that_cannot_be_what_was_printed(self):
        problems = validate({"results": [{"tp": 40, "fp": 10, "fn": 5, "tn": 45, "n": 120},
                                         {"tp": 3, "fp": 1},
                                         {"median": 9, "q1": 2, "q3": 5}]})
        for expected in ("cells sum to 100, not the 120", "2 of its four cells", "not between its quartiles"):
            self.assertTrue(any(expected in p for p in problems), f"missing {expected}: {problems}")


class Configuration(unittest.TestCase):
    def test_the_strategy_is_validated(self):
        strategy = normalise_synthesis_strategy({"subgroups": [" population ", "device"], "tau2_estimator": "dl",
                                                  "categories": {"outcome": ["depression "]}, "min_studies": 3})
        self.assertEqual(strategy["subgroups"], ["population", "device"])
        self.assertEqual(strategy["tau2_estimator"], "DL")
        self.assertEqual(strategy["categories"], {"outcome": ["depression"]})
        for bad in ({"tau2_estimator": "bayes"}, {"min_studies": 1}, {"subgroups": "population"},
                    {"categories": {"outcome": "depression"}}, {"hksj": "yes"}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                normalise_synthesis_strategy(bad)

    def test_the_protocol_settings_reach_the_analysis(self):
        payload = run([auc("a", 0.8, 0.75, 0.85), auc("b", 0.7, 0.6, 0.8), auc("c", 0.75, 0.7, 0.8)],
                      strategy={"tau2_estimator": "DL", "hksj": False, "subgroups": []})
        pooled = group(payload, "auroc")["analysis"]["pooled"]
        self.assertEqual((pooled["tau2_estimator"], pooled["interval_method"]), ("DL", "Wald (normal)"))
        self.assertEqual(group(payload, "auroc")["analysis"]["subgroup_analyses"], [])


class Composition(unittest.TestCase):
    def test_with_a_model_extraction_is_relational_and_grouping_is_the_models(self):
        from kherad.agents.extraction.evaluator import RELATIONAL_OUTPUT_TOKENS, LLMRelationalExtractor
        from kherad.application.composition import build_evaluators
        evaluators = build_evaluators({}, LLMSettings(model="m", api_key="k"))
        self.assertIsInstance(evaluators.extractor, LLMRelationalExtractor)
        self.assertGreaterEqual(evaluators.extractor.client.settings.max_output_tokens, RELATIONAL_OUTPUT_TOKENS)
        self.assertIsInstance(evaluators.harmoniser, LLMHarmoniser)
        flat = build_evaluators({"screening_policy": {"extraction_form": "fields"}}, LLMSettings(model="m", api_key="k"))
        self.assertNotIsInstance(flat.extractor, LLMRelationalExtractor)

    def test_without_a_model_grouping_is_lexical(self):
        from kherad.application.composition import build_evaluators
        self.assertIsNone(build_evaluators({}, None).harmoniser)


if __name__ == "__main__":
    unittest.main()


class OutcomesNamedForTheirMetric(unittest.TestCase):
    """An extractor asked for outcomes often returns metrics: "Sensitivity" as an outcome of a depression study."""

    def test_the_metric_is_taken_out_of_an_outcome_name(self):
        from kherad.domain.evidence.metrics import outcome_without_metric as clean
        for name in ("Sensitivity", "Area under ROC curve", "Positive predictive value", "F1-Score",
                     "Matthews Correlation Coefficient", "Unweighted Average Recall", "Training error",
                     "Out-of-bag error rate", "Sensitivity (true positive rate)"):
            with self.subTest(name=name):
                self.assertIsNone(clean(name))
        self.assertEqual(clean("Depression classification accuracy"), "Depression classification")
        self.assertEqual(clean("F1 score for T2D classification"), "T2D classification")
        for name in ("30-day readmission", "depression or anxiety", "Mean activity", "validation cohort mortality"):
            with self.subTest(name=name):
                self.assertEqual(clean(name), name, "a name with no metric in it is left alone")

    def test_a_metric_named_outcome_reads_as_the_studys_own(self):
        from kherad.agents.synthesis.results import relational_measures
        structured = {"outcomes": [{"outcome_id": "o1", "name": "Sensitivity", "kind": "diagnostic"},
                                   {"outcome_id": "o2", "name": "Depression classification accuracy", "kind": "binary"}],
                      "results": [{"outcome_id": "o1", "effect": {"metric": "sensitivity", "value": 0.82, "ci_low": 0.7, "ci_high": 0.9},
                                   "evidence_span": "sensitivity 0.82 (0.7 to 0.9)"},
                                  {"outcome_id": "o2", "effect": {"metric": "accuracy", "value": 0.84},
                                   "evidence_span": "accuracy of 0.84"}]}
        found, _ = relational_measures(structured, "r1", labels={"outcome": "presence of depression"})
        first, second = found
        self.assertEqual(first["labels"]["outcome"], "presence of depression")
        self.assertEqual(first["labels"]["outcome_reported"], "Sensitivity", "the name as extracted is kept")
        self.assertEqual(second["labels"]["outcome"], "Depression classification")

    def test_the_extraction_flags_it(self):
        problems = validate({"outcomes": [{"outcome_id": "o1", "name": "Specificity", "kind": "binary"}], "results": []})
        self.assertTrue(any("names a metric" in p for p in problems), problems)


class ABetweenGroupDifference(unittest.TestCase):
    """A trial's table headed "Difference": of a continuous outcome, between the arms, a mean difference."""

    def measure(self, metric: str, kind: str = "continuous", arm: bool = False) -> dict:
        from kherad.agents.synthesis.results import relational_measures
        structured = {"arms": [{"arm_id": "a1", "label": "MSC", "role": "intervention"}],
                      "outcomes": [{"outcome_id": "o1", "name": "WOMAC pain", "kind": kind}],
                      "results": [{"outcome_id": "o1", "arm_id": "a1" if arm else None,
                                   "effect": {"metric": metric, "value": -21.8, "ci_low": -33.8, "ci_high": -9.9},
                                   "evidence_span": "WOMAC pain -21.8 (-33.8 to -9.9)"}]}
        found, _ = relational_measures(structured, "r1")
        return found[0]

    def test_a_bare_difference_of_a_continuous_outcome_is_a_mean_difference(self):
        for name in ("Difference", "difference", "Between-group difference", "Adjusted difference",
                     "difference between groups", "treatment difference"):
            with self.subTest(name=name):
                found = self.measure(name)
                self.assertEqual(found["normalized_metric"], "mean_difference")
                self.assertEqual(found["exclusions"], [])
                self.assertTrue(any("read as a mean difference" in a for a in found["assumptions"]), found["assumptions"])

    def test_not_of_a_binary_outcome_nor_of_one_arm_nor_of_something_named(self):
        self.assertTrue(self.measure("Difference", kind="binary")["normalized_metric"].startswith("unrecognised:"))
        self.assertTrue(self.measure("Difference", arm=True)["normalized_metric"].startswith("unrecognised:"))
        self.assertTrue(self.measure("difference in medians")["normalized_metric"].startswith("unrecognised:"))
        self.assertTrue(self.measure("LSM change")["normalized_metric"].startswith("unrecognised:"))


class OneScaleOneTimePoint(unittest.TestCase):
    """Cochrane Handbook v6.5 §10.5.1: a mean difference only on one scale; and one time point per pool."""

    def test_mean_differences_on_two_scales_are_never_pooled_together(self):
        payload = run([md("a", -1.0, 0.4, scale="0-10 VAS"), md("b", -1.2, 0.5, scale="VAS 0 to 10 points"),
                       md("c", -10.0, 4.0, scale="0–100 mm")], strategy={"subgroups": []})
        groups = {g["dimensions"]["scale"]: g for g in payload["groups"] if g["dimensions"]["metric"] == "mean_difference"}
        self.assertEqual(sorted(groups), ["0–10", "0–100 mm"], "a VAS named two ways is one scale")
        self.assertEqual(groups["0–10"]["study_ids"], ["a", "b"])
        self.assertEqual(groups["0–10"]["analysis"]["status"], "pooled")
        self.assertEqual(groups["0–100 mm"]["study_ids"], ["c"], "the 0-100 study pools with no 0-10 one")

    def test_a_scale_printed_in_the_outcome_name_counts(self):
        payload = run([md("a", -1.0, 0.4, outcome="VAS pain (0-10)"), md("b", -10.0, 4.0, outcome="VAS pain (0-100 mm)")],
                      strategy={"subgroups": []}, harmoniser=LexicalHarmoniser())
        scales = sorted(g["dimensions"].get("scale") for g in payload["groups"] if g["dimensions"]["metric"] == "mean_difference")
        self.assertEqual(scales, ["0–10", "0–100 mm"])

    def test_one_study_at_two_time_points_pools_only_with_its_own_time_point(self):
        payload = run([md("a", -1.0, 0.4, timepoint="6 weeks"), md("a2", -0.1, 0.4, timepoint="12 months", study="a"),
                       md("b", -0.2, 0.4, timepoint="12 months")], strategy={"subgroups": ["time_horizon"]})
        by_time = {g["dimensions"]["time_horizon"]: g["report_ids"] for g in payload["groups"]}
        self.assertEqual(by_time, {"1 year": ["a2", "b"], "6 weeks": ["a"]},
                         "study a's 6-week result is not pooled with study b's 12-month one")
        self.assertNotIn("time_horizon", payload["analysis_settings"]["subgroups"])


class TheReviewsWordsAreNotTheReportsScale(unittest.TestCase):
    def test_a_scale_in_an_outcome_name_copied_from_the_review_is_not_read(self):
        """Emadedin 2018: a VAS in millimetres, named with the review's 'Mean pain (0 to 10)'."""
        declared = "Mean overall pain (0 to 10, 0 is no pain)"
        copied = md("emad", -5.0, 11.2, outcome=declared)
        own = md("other", -0.6, 0.3, outcome=declared, scale="NRS 0-10")
        payload = run([copied, own], strategy={"outcomes": [{"name": declared}], "subgroups": []},
                      harmoniser=LexicalHarmoniser())
        scales = {g["dimensions"].get("scale"): g["report_ids"] for g in payload["groups"]}
        self.assertEqual(scales, {"not reported": ["emad"], "0–10": ["other"]})


class CarriedOntoTheDeclaredScale(unittest.TestCase):
    """A review that declares 'Mean overall pain (0 to 10)' pools its pain differences on 0-10."""

    DECLARED = "Mean overall pain (0 to 10, 0 is no pain)"

    def run_with(self, *measures):
        return run(list(measures), strategy={"outcomes": [{"name": self.DECLARED, "aliases": ["VAS", "WOMAC pain", "pain score"]}],
                                             "subgroups": []}, harmoniser=LexicalHarmoniser())

    def test_a_millimetre_vas_is_carried_to_0_10_and_pools_with_the_0_10_trials(self):
        """Emadedin 2018: -5 mm (SE 11.2) on a VAS whose range the paper never prints."""
        payload = self.run_with(md("emad", -5.0, 11.2, outcome="VAS", scale="mm"),
                                md("nrs", -0.6, 0.3, outcome=self.DECLARED, scale="NRS 0-10"))
        [group] = [g for g in payload["groups"] if g["dimensions"]["metric"] == "mean_difference"]
        self.assertEqual((group["dimensions"]["scale"], group["report_ids"]), ("0–10", ["emad", "nrs"]))
        [emad] = [m for m in payload["result"]["values"] if m["report_id"] == "emad"]
        self.assertAlmostEqual(emad["normalized_value"], -0.5)
        self.assertAlmostEqual(emad["standard_error"], 1.12)
        self.assertEqual(emad["rescaled_from"]["range"], [0.0, 100.0])
        self.assertTrue(any("standard 100 mm line" in a for a in emad["assumptions"]))

    def test_a_printed_range_needs_no_assumption_and_an_unknown_one_is_never_guessed(self):
        payload = self.run_with(md("womac", -9.6, 4.8, outcome="WOMAC pain", scale="0-96"),
                                md("points", -2.0, 1.0, outcome="pain score", scale="points"))
        values = {m["report_id"]: m for m in payload["result"]["values"]}
        self.assertAlmostEqual(values["womac"]["normalized_value"], -1.0)
        self.assertFalse(any("standard" in a for a in values["womac"]["assumptions"]))
        self.assertNotIn("rescaled_from", values["points"])
        scales = {g["dimensions"].get("scale") for g in payload["groups"]}
        self.assertEqual(scales, {"0–10", "points"})

    def test_a_vas_with_no_unit_is_the_100_mm_line_only_where_its_numbers_rule_out_0_10(self):
        """30318332: 'VAS -5 (11.2 [-28.1 to 18])' with no unit; an interval past 10 cannot be on a 0-10 line."""
        wide = {**md("wide", -5.0, 11.2, outcome="VAS"), "reported_interval": [-28.1, 18.0]}
        narrow = {**md("narrow", -2.0, 1.0, outcome="VAS"), "reported_interval": [-4.0, 0.0]}
        values = {m["report_id"]: m for m in self.run_with(wide, narrow)["result"]["values"]}
        self.assertAlmostEqual(values["wide"]["normalized_value"], -0.5)
        self.assertEqual(values["wide"]["rescaled_from"]["range"], [0.0, 100.0])
        self.assertTrue(any("no unit or range was taken to be the standard 100 mm line" in a
                            for a in values["wide"]["assumptions"]))
        self.assertNotIn("rescaled_from", values["narrow"], "-2 on 0-10 or on 100 mm: not guessed")
        self.assertEqual(values["narrow"]["normalized_value"], -2.0)
        self.assertTrue(any("left on its own scale" in a for a in values["narrow"]["assumptions"]))

    def test_without_a_declared_range_nothing_is_carried(self):
        payload = run([md("emad", -5.0, 11.2, outcome="VAS", scale="mm")],
                      strategy={"outcomes": [{"name": "VAS"}], "subgroups": []}, harmoniser=LexicalHarmoniser())
        self.assertNotIn("rescaled_from", payload["result"]["values"][0])

    def test_a_span_of_time_is_not_a_scale(self):
        from kherad.agents.synthesis.rescaling import declared_range
        self.assertIsNone(declared_range("Pain within 0-7 days of surgery"))
        self.assertEqual(declared_range("Function (0 to 100, 0 is best)"), (0.0, 100.0))


class TurnedToTheReviewsDirection(unittest.TestCase):
    """KOOS scores pain higher when better, WOMAC when worse: one is multiplied by -1 before pooling."""

    DECLARED = "Mean overall pain (0 to 10, 0 is no pain)"

    def run_with(self, *measures, outcome=None):
        declared = outcome or {"name": self.DECLARED, "aliases": ["KOOS pain", "WOMAC pain", "pain score"]}
        return run(list(measures), strategy={"outcomes": [declared], "subgroups": []}, harmoniser=LexicalHarmoniser())

    def smd(self, report, value, se, **labels):
        m = md(report, value, se, **labels)
        return {**m, "normalized_metric": "standardised_mean_difference", "metric_label": "Standardised mean difference",
                "lower_ci": value - 1.96 * se, "upper_ci": value + 1.96 * se}

    def test_a_report_whose_scale_runs_the_other_way_is_negated_with_its_interval(self):
        koos = self.smd("koos", 0.4, 0.1, outcome="KOOS pain", scale="0-100, higher scores indicate fewer symptoms")
        womac = self.smd("womac", -0.3, 0.1, outcome="WOMAC pain", scale="0-20, higher scores indicate worse pain")
        payload = self.run_with(koos, womac)
        values = {m["report_id"]: m for m in payload["result"]["values"]}
        self.assertAlmostEqual(values["koos"]["normalized_value"], -0.4)
        self.assertAlmostEqual(values["koos"]["lower_ci"], -0.596)
        self.assertEqual(values["koos"]["direction_flipped"], {"report": "higher_is_better", "review": "higher_is_worse"})
        self.assertNotIn("direction_flipped", values["womac"])
        [group] = payload["groups"]
        self.assertLess(group["analysis"]["pooled"]["estimate"], 0, "both trials say pain fell")

    def test_a_report_that_does_not_say_is_taken_to_run_the_reviews_way_and_says_so(self):
        payload = self.run_with(self.smd("quiet", -0.3, 0.1, outcome="pain score"))
        [quiet] = payload["result"]["values"]
        self.assertEqual(quiet["normalized_value"], -0.3)
        self.assertTrue(any("does not say which way" in a for a in quiet["assumptions"]))

    def test_the_reviews_copied_words_are_not_the_reports_direction(self):
        """The review's '0 is no pain' on a KOOS trial says nothing about KOOS."""
        payload = self.run_with(self.smd("copied", 0.4, 0.1, outcome=self.DECLARED))
        self.assertNotIn("direction_flipped", payload["result"]["values"][0])

    def test_an_extracted_direction_counts_and_a_declared_one_may_be_explicit(self):
        flipped = {**md("x", 2.0, 0.5, outcome="pain score"), "labels": {"outcome": "pain score", "time_horizon": "6 months",
                                                                       "direction": "higher_is_better"}}
        payload = self.run_with(flipped, outcome={"name": "pain", "aliases": ["pain score"], "direction": "higher_is_worse"})
        self.assertEqual(payload["result"]["values"][0]["normalized_value"], -2.0)
        self.assertEqual(normalise_synthesis_strategy({"outcomes": [{"name": "pain", "direction": "higher is better"}]})
                         ["outcomes"][0]["direction"], "higher_is_better")
        with self.assertRaisesRegex(ValueError, "'pain'.*higher is better"):
            normalise_synthesis_strategy({"outcomes": [{"name": "pain", "direction": "up"}]})

    def test_the_declared_direction_is_read_from_the_reviews_words(self):
        from kherad.agents.synthesis.orientation import BETTER, WORSE, stated_direction
        self.assertEqual(stated_direction("Mean function (0 to 100, 0 is best function)"), WORSE)
        self.assertEqual(stated_direction("Mean quality of life (0 to 100, 100 is best quality of life)"), BETTER)
        self.assertIsNone(stated_direction("Pain at 6 months"))


class TheReviewsInstrumentFirst(unittest.TestCase):
    """A trial measuring pain by VAS and by WOMAC contributes the instrument the review prefers."""

    DEFINITION = "Overall knee pain, preferentially extracted as global pain from VAS/NRS/WOMAC/KOOS and converted."

    def test_the_order_is_read_from_the_definition_or_given(self):
        from kherad.agents.synthesis.instruments import declared_instruments, stated_instruments
        self.assertEqual(stated_instruments(self.DEFINITION), ("VAS", "NRS", "WOMAC", "KOOS"))
        self.assertEqual(stated_instruments("Function, preferentially from WOMAC/KOOS or other scales. Also SF-36/EQ-5D."),
                         ("WOMAC", "KOOS"), "only the clause the preference governs")
        self.assertEqual(stated_instruments("Quality of life by SF-36/EQ-5D"), (), "a list with no preference is no order")
        self.assertEqual(declared_instruments({"instruments": ["NRS", "VAS"], "definition": self.DEFINITION}), ("NRS", "VAS"))
        self.assertEqual(normalise_synthesis_strategy({"outcomes": [{"name": "pain", "instruments": "VAS, WOMAC"}]})
                         ["outcomes"][0]["instruments"], ["VAS", "WOMAC"])
        with self.assertRaisesRegex(ValueError, "instruments of 'pain'"):
            normalise_synthesis_strategy({"outcomes": [{"name": "pain", "instruments": [1, 2]}]})

    def run_with(self, *measures):
        declared = {"name": "pain", "definition": self.DEFINITION, "aliases": ["WOMAC pain", "VAS", "pain score"]}
        return run(list(measures), strategy={"outcomes": [declared], "subgroups": []}, harmoniser=LexicalHarmoniser())

    def test_the_preferred_instrument_is_kept_over_the_primary_and_the_reason_given(self):
        womac = md("t1", -21.8, 5.9, outcome="WOMAC pain", study="trial")
        womac["labels"]["primary"] = True
        vas = {**md("t1", -5.0, 2.0, outcome="VAS", study="trial"), "measure_id": "t1#2"}
        payload = self.run_with(womac, vas)
        [group] = payload["groups"]
        self.assertEqual([row["measure_id"] for row in group["analysis"]["forest"]], ["t1#2"],
                         "the VAS, though WOMAC was the trial's primary")
        reasons = [s["reason"] for s in group["analysis"]["set_aside"]]
        self.assertTrue(any("prefers VAS to WOMAC" in r for r in reasons), reasons)
        values = {m["measure_id"]: m for m in payload["result"]["values"]}
        self.assertEqual(values["t1#2"]["instrument"], "VAS")
        self.assertEqual(values["t1#1"]["instrument_rank"], 2)

    def test_a_spelled_out_name_counts_and_the_reviews_own_words_do_not(self):
        from kherad.agents.synthesis.instruments import instrument_of
        order = ("VAS", "WOMAC")
        spelled = md("a", 1.0, 1.0, outcome="Visual analogue scale for pain")
        self.assertEqual(instrument_of(spelled, order, frozenset()), (0, "VAS"))
        copied = md("b", 1.0, 1.0, outcome="pain from VAS/WOMAC")
        self.assertEqual(instrument_of(copied, order, frozenset({"pain from vas/womac"})), (2, None))
        self.assertEqual(instrument_of(md("c", 1.0, 1.0, outcome="VASCULAR pain"), order, frozenset()), (2, None))

    def test_across_two_outcomes_the_review_defines_identically(self):
        """Review 88 names one pain outcome twice; the VAS placed under one still beats WOMAC placed under the other."""
        first = {"name": "Mean pain (0 to 10)", "definition": self.DEFINITION, "aliases": ["WOMAC pain"]}
        second = {"name": "Mean pain (0 to 10 points)", "definition": self.DEFINITION, "aliases": ["VAS"]}
        other = {"name": "Function", "definition": "Function, preferentially from WOMAC/KOOS.", "aliases": ["WOMAC function"]}
        womac = md("t1", -21.8, 5.9, outcome="WOMAC pain", study="trial")
        vas = {**md("t1", -5.0, 2.0, outcome="VAS", study="trial"), "measure_id": "t1#2"}
        function = {**md("t1", -11.3, 5.3, outcome="WOMAC function", study="trial"), "measure_id": "t1#3"}
        payload = run([womac, vas, function], strategy={"outcomes": [first, second, other], "subgroups": []},
                      harmoniser=LexicalHarmoniser())
        kept = {g["dimensions"]["outcome"]: [row["measure_id"] for row in g["analysis"]["forest"]] for g in payload["groups"]}
        self.assertEqual(kept["Mean pain (0 to 10)"], ["t1#2"], "the VAS, though the harmoniser put it under the twin")
        self.assertEqual(kept["Mean pain (0 to 10 points)"], ["t1#2"])
        self.assertEqual(kept["Function"], ["t1#3"], "an outcome defined differently is not a twin")
        [pain] = [g for g in payload["groups"] if g["dimensions"]["outcome"] == "Mean pain (0 to 10)"]
        self.assertTrue(any("prefers VAS to WOMAC" in s["reason"] for s in pain["analysis"]["set_aside"]))
