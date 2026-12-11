"""The MedSR-Bench evaluation: the draw, the pool, what the review is told, and how a run is scored.

Both conditions are run for real, through the service and the orchestrator, on
the rule-based stand-ins: no model and no network, and nothing here reads a
downloaded file.
"""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.support.evaluation_scripts import load

dataset = load("medsr_dataset")
runner = load("medsr_run")
scorer = load("medsr_score")
trials = load("medsr_trials")
agreement = load("medsr_agreement")
prompt_test = load("medsr_rob_prompt")
copilot = load("medsr_copilot")


def group(number: str = "1.1", label: str | None = "not significant", subgroup: str = "", measure: str = "Risk Ratio") -> dict:
    return {"group num": number, "outcome": "Death. Details: Death at any time.",
            "study arm": "Drug versus placebo. Details: Any dose.", "Subgroup": subgroup,
            "Data type": "Dichotomous", "Effect measure": measure, "data_studies": "Ada 2001,Obi 2002", "gt conclusion": label}


def review(trials: int = 2, groups: list | None = None) -> dict:
    return {"PICO": {"P": "Adults", "I": "Drug", "C": "Placebo", "O": "Death", "S": "RCTs",
                     "Details": {"P Details": "INCLUSION: Adults with the disease; EXCLUSION: Children",
                                 "I Details": "INCLUSION: The drug against placebo",
                                 "O Details": "INCLUSION: Death reported"}},
            "trials": [{"pmid": str(100 + n), "study name": name, "relation_type": "include", "has_rob": "True"}
                       for n, name in zip(range(trials), ["Ada 2001", "Obi 2002", "Lee 2003", "Kim 2004", "Roy 2005"])],
            "study group": [group()] if groups is None else groups, "date": "2022/12",
            "Ada 2001": [{"group num": "1.1", "Subgroup": "", "Mean": "1.5", "CI start": "1.1", "CI end": "2.0"}],
            "Obi 2002": [{"group num": "1.1", "Subgroup": "", "Mean": "1.2", "CI start": "0.9", "CI end": "1.6"}]}


def medline(pmids: list[str]) -> str:
    return "\n\n".join(f"PMID- {pmid}\nTI  - Trial of the drug {pmid}\nAB  - Adults took the drug or placebo in trial {pmid}.\n"
                       f"DP  - 2010\nJT  - J Trials\nFAU - Obi, Ada" for pmid in pmids) + "\n"


class Draw(unittest.TestCase):
    def test_size_and_groups_decide_who_may_be_drawn(self) -> None:
        self.assertTrue(dataset.is_eligible(review(5, [group(), group(), group()])))
        self.assertFalse(dataset.is_eligible(review(4, [group(), group(), group()])))
        self.assertFalse(dataset.is_eligible(review(5, [group(), group(), group(label=None)])))

    def test_the_same_seed_draws_the_same_reviews_and_closed_ones_are_passed_over(self) -> None:
        share = lambda number: 0.0 if number == 3 else 1.0  # noqa: E731
        first, second = (dataset.draw_reviews(list(range(1, 21)), share) for _ in range(2))
        self.assertEqual(first, second)
        self.assertNotIn(3, [*first["sample"], first["smoke"]])
        self.assertEqual(len(first["sample"]), dataset.SAMPLED_REVIEWS)
        self.assertNotIn(first["smoke"], first["sample"])

    def test_exactly_half_open_is_not_more_than_half(self) -> None:
        with self.assertRaises(SystemExit):
            dataset.draw_reviews(list(range(1, 21)), lambda number: 0.5)


class Pool(unittest.TestCase):
    def test_the_redraw_takes_reviews_whose_groups_are_mostly_reachable(self) -> None:
        self.assertTrue(dataset.mostly_reachable(3, 5))
        self.assertFalse(dataset.mostly_reachable(2, 3), "three reachable groups at least")
        self.assertFalse(dataset.mostly_reachable(3, 6), "exactly half is not more than half")

    def test_the_redraw_keeps_the_order_and_asks_only_about_reviews_it_reaches(self) -> None:
        asked = []

        def reachable(number):
            asked.append(number)
            return (4, 5) if number % 2 else (1, 5)
        drawn = dataset.redraw_reviews(list(range(1, 31)), reachable, seed=3)
        self.assertEqual(len(drawn["sample"]), 5)
        self.assertTrue(all(number % 2 for number in drawn["sample"]))
        self.assertEqual(asked[-1], drawn["sample"][-1], "nothing after the fifth is checked")
        self.assertEqual(drawn, dataset.redraw_reviews(list(range(1, 31)), reachable, seed=3))
        with self.assertRaises(SystemExit):
            dataset.redraw_reviews(list(range(1, 31)), lambda number: (1, 5))

    def test_the_sample_is_the_five_with_most_judged_trials_then_rows_then_the_order(self) -> None:
        measures = {1: (8, 15), 2: (7, 42), 3: (7, 28), 4: (6, 111), 5: (6, 52), 6: (6, 52), 7: (9, 0),
                    8: (0, 500)}
        drawn = dataset.rank_reviews(list(measures), measures.__getitem__, seed=3)
        self.assertEqual(drawn["sample"], [7, 1, 2, 3, 4])
        order = list(range(1, 9))
        dataset.random.Random(3).shuffle(order)
        self.assertEqual(dataset.rank_reviews(list(range(1, 9)), lambda number: (1, 0), seed=3)["sample"], order[:5],
                         "a full tie falls to the seeded order")
        self.assertEqual(set(drawn["trials_and_rows"]), set(measures), "every review is measured")

    def test_no_review_without_a_judged_retrieved_trial_is_drawn(self) -> None:
        with self.assertRaises(SystemExit):
            dataset.rank_reviews(list(range(1, 9)), lambda number: (int(number < 4), 10))

    def test_judged_trials_and_rows_are_counted_from_the_bench(self) -> None:
        bench = review()
        bench["Ada 2001"].append({"RoB": "1.0", "Domain1：Random sequence generation (selection bias)": "Low"})
        self.assertEqual(dataset.judged_trials(bench), {"100"})
        self.assertEqual((dataset.retrieved_rows(bench, {"100"}), dataset.retrieved_rows(bench, {"100", "101"})), (1, 2))

    def test_a_group_is_reachable_only_with_every_trial_its_label_stands_on(self) -> None:
        bench = review()
        self.assertEqual(dataset.reachable_groups(bench, {"100", "101"}), 1)
        self.assertEqual(dataset.reachable_groups(bench, {"100"}), 0)

    def test_every_included_trial_is_in_and_the_rest_are_weighted_back(self) -> None:
        retrieved = [str(n) for n in range(1000, 1400)] + ["101"]
        pool = dataset.build_pool(retrieved, 9000, ["101", "102"], 7)
        by = {record["pmid"]: record for record in pool["records"]}
        self.assertEqual(len(pool["records"]), dataset.POOL_SIZE)
        self.assertTrue(by["101"]["retrieved"])
        self.assertFalse(by["102"]["retrieved"], "the search missed it, and it is still screened")
        self.assertEqual(pool["included_retrieved"], 1)
        self.assertEqual(pool["design"][dataset.OTHER], {"population": 400, "sampled": 198, "weight": round(400 / 198, 4)})
        self.assertTrue(pool["capped"])

    def test_the_same_seed_builds_the_same_pool(self) -> None:
        retrieved = [str(n) for n in range(1000, 1400)]
        self.assertEqual(dataset.build_pool(retrieved, 400, ["101"], 7), dataset.build_pool(retrieved, 400, ["101"], 7))

    def test_a_medline_export_is_split_by_record(self) -> None:
        blocks = dataset.medline_blocks(medline(["11", "12"]))
        self.assertEqual(sorted(blocks), ["11", "12"])
        self.assertEqual(dataset.published_year(blocks["11"]), 2010)

    def test_the_date_limit_wraps_the_whole_query(self) -> None:
        self.assertEqual(dataset.with_date_limit("a OR b", "2022/12"), '(a OR b) AND ("1800/01/01"[dp] : "2022/12"[dp])')


class Protocol(unittest.TestCase):
    def test_the_criteria_are_read_by_one_rule(self) -> None:
        inclusion, exclusion, later = runner.criteria_of(review()["PICO"])
        self.assertEqual(inclusion[0], "Population: Adults with the disease")
        self.assertEqual(exclusion, ["Population: Children"])
        self.assertEqual(later, ["Outcomes: Death reported"])
        self.assertIn("Study design: RCTs", inclusion)

    def test_the_groups_are_declared_and_pooled_by_the_rule_behind_the_labels(self) -> None:
        strategy = runner.synthesis_strategy(review(groups=[group(), group("1.2", subgroup="Men. Details: Only men."), group("1.3", label=None)]))
        self.assertEqual(strategy["outcomes"], [{"name": "Death", "definition": "Death at any time.", "time_window": "longest"}])
        self.assertEqual(strategy["categories"], {"comparison": ["Drug versus placebo"]}, "the bench's subgroup is not grouped by")
        self.assertEqual((strategy["tau2_estimator"], strategy["hksj"]), ("DL", False))
        self.assertEqual(strategy["group_by"], ["comparison"])

    def test_an_outcomes_time_window_is_read_from_its_own_words_by_one_rule(self) -> None:
        self.assertEqual(runner.time_window_of("IQ at preschool age. Details: IQ at 3 to <5 years, Stanford-Binet"),
                         "3 to <5 years")
        self.assertEqual(runner.time_window_of("Abstinence at longest follow-up. Details: at least 6 months"), "longest")
        self.assertEqual(runner.time_window_of("SAEs. Details: participants with SAEs at the end of follow-up"), "longest")
        self.assertIsNone(runner.time_window_of("CLD. Details: oxygen at 36 weeks' postmenstrual age"))
        aged = [{**group(), "outcome": "IQ. Details: IQ at 3 to <5 years."}]
        strategy = runner.synthesis_strategy(review(groups=aged))
        self.assertEqual(strategy["outcomes"][0]["time_window"], "3 to <5 years")
        from kherad.application.policy import normalise_synthesis_strategy
        self.assertEqual(normalise_synthesis_strategy(strategy)["outcomes"][0]["time_window"]["label"], "3 to <5 years")

    def test_an_outcome_that_states_no_time_is_declared_at_the_longest_follow_up(self) -> None:
        timeless = [{**group(), "outcome": "CLD. Details: oxygen at 36 weeks' postmenstrual age"}]
        strategy = runner.synthesis_strategy(review(groups=timeless))
        self.assertEqual(strategy["outcomes"][0]["time_window"], "longest")
        from kherad.application.policy import normalise_synthesis_strategy
        self.assertEqual(normalise_synthesis_strategy(strategy)["outcomes"][0]["time_window"]["select"], "longest")

    def test_an_arm_named_for_its_outcome_separates_nothing(self) -> None:
        self.assertEqual(runner.comparison_name("Drug versus placebo. Details: Any dose."), "Drug versus placebo")
        self.assertEqual(runner.comparison_name("Death. Details: Intervention: drug; Control: placebo."), runner.THE_COMPARISON)
        self.assertEqual(runner.comparison_name("Adverse events. Details: Intervention: drug."), runner.THE_COMPARISON)

    def test_an_analysis_split_by_subgroups_is_declared_as_the_analysis_it_splits(self) -> None:
        self.assertEqual(runner.outcome_name("Mean pain by cell origin (0 to 10, 0 is no pain). Details: x"),
                         "Mean pain (0 to 10, 0 is no pain)")
        self.assertEqual(runner.outcome_name("Function by cell origin"), "Function")
        self.assertEqual(runner.outcome_name("Mortality by day 28"), "Mortality by day 28")
        self.assertEqual(runner.comparison_name("NIPPV versus NCPAP (by device). Details: x"), "NIPPV versus NCPAP")
        self.assertEqual(runner.comparison_name("Drug (vs placebo) in older adults"), "Drug (vs placebo) in older adults")
        split = [{**group("1.1"), "outcome": "Pain by sex. Details: Pain."}, {**group("1.2"), "outcome": "Pain. Details: Pain."}]
        self.assertEqual([o["name"] for o in runner.synthesis_strategy(review(groups=split))["outcomes"]], ["Pain"])

    def test_a_subgroup_that_is_the_measure_is_declared_with_the_outcome(self) -> None:
        kinds = [group("1.1", subgroup="Headache. Details: Any headache."), group("1.2", subgroup="Weight gain"), group("1.3")]
        plain, marked = review(groups=kinds), runner.by_measure(review(groups=kinds))
        self.assertEqual([o["name"] for o in runner.synthesis_strategy(plain)["outcomes"]], ["Death"])
        declared = runner.synthesis_strategy(marked)["outcomes"]
        self.assertEqual([o["name"] for o in declared], ["Death: Headache", "Death: Weight gain", "Death"])
        self.assertEqual(declared[0]["definition"], "Here: Headache. Death at any time.")
        self.assertEqual(declared[2]["definition"], "Death at any time.", "a group with no subgroup is the outcome itself")
        self.assertEqual(scorer.group_key(runner.group_names(marked["study group"][0]), "risk_ratio")[0],
                         scorer._text("Death: Headache"), "the scorer looks for the group under the name it was declared by")
        self.assertNotIn(runner.BY_MEASURE, plain["study group"][0], "marking a review leaves the one it was read from alone")

    def test_a_run_is_scored_by_the_names_it_was_given(self) -> None:
        kinds = review(groups=[group("1.1", subgroup="Headache"), group("1.2", subgroup="Weight gain")])
        def state(of: dict) -> dict:
            return {"review_config": {"synthesis_strategy": runner.synthesis_strategy(of)}}
        self.assertTrue(runner.declared_by_measure(kinds, state(runner.by_measure(kinds))))
        self.assertFalse(runner.declared_by_measure(kinds, state(kinds)), "a run made before the declaration keeps its names")
        self.assertFalse(runner.declared_by_measure(kinds, {}))
        cased = review(groups=[group("1.1", subgroup="Breast Pain"), group("1.2", subgroup="Breast pain")])
        self.assertTrue(runner.declared_by_measure(cased, state(runner.by_measure(cased))),
                        "two spellings of one name are declared once, and the run is still recognised")
        self.assertEqual(runner.SUBGROUP_NAMES_THE_MEASURE, frozenset({36}), "a declaration by review, never a rule for every review")

    def test_the_configuration_accepts_the_strategy(self) -> None:
        from kherad.application.policy import normalise_synthesis_strategy
        strategy = normalise_synthesis_strategy(runner.synthesis_strategy(review()))
        self.assertEqual(strategy["outcome_selection"], "reviewer")
        self.assertEqual(strategy["category_definitions"], {"comparison": {"Drug versus placebo": "Any dose."}},
                         "what the bench says a comparison is reaches the harmoniser")

    def test_only_the_gold_condition_stops_for_a_decision(self) -> None:
        self.assertEqual(runner.policy_for("ai")["human_checkpoints"], [])
        self.assertEqual(runner.policy_for("gold")["human_checkpoints"], ["screening", "eligibility"])

    def test_a_report_nobody_could_read_is_not_retrieved_whatever_the_bench_says(self) -> None:
        self.assertEqual(runner.gold_decision("101", {"101"}, "eligibility", retrieved=False), ("not_retrieved", None))
        self.assertEqual(runner.gold_decision("101", {"101"}, "screening"), ("include", None))
        self.assertEqual(runner.gold_decision("999", {"101"}, "screening"), ("exclude", runner.GOLD_EXCLUSION_REASON))


class Scoring(unittest.TestCase):
    def test_the_conclusion_rule_is_direction_and_nothing_about_benefit(self) -> None:
        self.assertEqual(scorer.conclusion([1.1, 1.5], 1.3, 1.0), scorer.ABOVE)
        self.assertEqual(scorer.conclusion([0.5, 0.9], 0.7, 1.0), scorer.BELOW)
        self.assertEqual(scorer.conclusion([0.9, 1.2], 1.0, 1.0), scorer.NOT_SIGNIFICANT)
        self.assertEqual(scorer.conclusion(None, None, 1.0), scorer.NO_CONCLUSION)

    def test_no_conclusion_is_wrong_and_is_never_not_significant(self) -> None:
        row = {"label": scorer.NOT_SIGNIFICANT, "said": scorer.NO_CONCLUSION}
        self.assertEqual(scorer.macro_f1([row]), 0.0)
        self.assertGreater(scorer.macro_f1([row], scorer.NOT_SIGNIFICANT), 0.0)

    def test_arms_the_other_way_round_are_named_apart_from_a_wrong_number(self) -> None:
        self.assertTrue(scorer.swapped(0.5, 2.0, "risk_ratio"))
        self.assertTrue(scorer.swapped(-3.0, 3.0, "mean_difference"))
        self.assertFalse(scorer.swapped(2.0, 2.0, "risk_ratio"))
        self.assertTrue(scorer.close(1.009, 1.0))
        self.assertFalse(scorer.close(1.02, 1.0))

    def test_a_turned_number_is_scored_as_a_right_or_a_wrong_flip(self) -> None:
        right = scorer.adjustments({"found": -10.0, "wanted": -10.0, "flipped": True}, "mean_difference")
        wrong = scorer.adjustments({"found": -10.0, "wanted": 10.0, "flipped": True}, "mean_difference")
        roles = scorer.adjustments({"found": -10.0, "wanted": 10.0, "flipped": False}, "mean_difference")
        self.assertEqual((right["flips_right"], right["flips_wrong"]), (1, 0))
        self.assertEqual((wrong["flips_right"], wrong["flips_wrong"]), (0, 1))
        self.assertEqual(roles["numbers_flipped"], 0, "an unturned swapped number is the arms' roles")
        rescaled = scorer.adjustments({"found": -0.5, "wanted": -0.5, "rescaled": True}, "mean_difference")
        self.assertEqual((rescaled["numbers_rescaled"], rescaled["rescales_right"]), (1, 1))

    def state(self, *groups: dict, retrieved: tuple = ("a", "b")) -> dict:
        return {"records": {"a": {"pmid": "100"}, "b": {"pmid": "101"}, "c": {"pmid": "102"}},
                "retrieval": {key: {"available": True} for key in retrieved}, "synthesis": {"groups": list(groups)}}

    def produced(self, subgroup: str = "not reported", status: str = "pooled", metric: str = "risk_ratio",
                 reports: tuple = ("a", "b"), outcome: str = "death") -> dict:
        forest = {"a": {"report_id": "a", "value": 1.5, "interval": [1.2, 1.9]},
                  "b": {"report_id": "b", "value": 1.3, "interval": [1.1, 1.55]},
                  "c": {"report_id": "c", "value": 0.5, "interval": [0.3, 0.8]}}
        return {"dimensions": {"outcome": outcome, "metric": metric, "comparison": "Drug versus placebo", "subgroup": subgroup},
                "report_ids": list(reports),
                "analysis": {"status": status, "forest": [forest[key] for key in reports]}}

    def test_the_gate_finds_a_group_by_all_its_names_and_says_nothing_of_its_label(self) -> None:
        report = scorer.gate(review(), self.state(self.produced()))
        self.assertEqual((report["matched"], report["pooled"], report["trials_wanted"], report["trials_read"]), (1, 1, 2, 2))
        self.assertFalse(any("right" in key or "accuracy" in key for key in report))

    def test_a_subgroup_no_review_could_be_told_does_not_keep_a_group_apart(self) -> None:
        self.assertEqual(scorer.gate(review(), self.state(self.produced(subgroup="men")))["matched"], 1)

    def test_the_gate_names_what_did_not_line_up(self) -> None:
        report = scorer.gate(review(), self.state(self.produced(outcome="stroke")))
        self.assertEqual(report["matched"], 0)
        self.assertEqual(len(report["unmatched"]), 1)
        self.assertEqual(len(report["produced_not_matched"]), 1)

    def test_a_group_of_the_wrong_metric_or_none_of_the_trials_is_not_the_group(self) -> None:
        self.assertEqual(scorer.gate(review(), self.state(self.produced(metric="odds_ratio")))["matched"], 0)
        self.assertEqual(scorer.gate(review(), self.state(self.produced(reports=("c",)), retrieved=("a", "b", "c")))["matched"], 0)

    def test_a_group_whose_papers_were_not_retrieved_is_not_scored(self) -> None:
        state = self.state(self.produced(), retrieved=("a",))
        self.assertEqual(scorer.gate(review(), state)["fetchable_groups"], 0)
        self.assertEqual(scorer.score_conclusions(review(), state), [])

    def test_a_conclusion_is_pooled_from_the_reviews_numbers_for_the_bench_trials(self) -> None:
        rows = scorer.score_conclusions(review(), self.state(self.produced()))
        self.assertEqual(rows[0]["said"], scorer.ABOVE)
        self.assertFalse(rows[0]["right"])
        self.assertTrue(rows[0]["same_trials"])
        self.assertEqual((rows[0]["trials_read"], rows[0]["numbers_right"]), (2, 1))

    def test_what_the_synthesis_did_to_a_number_is_read_from_its_measure(self) -> None:
        produced = self.produced()
        produced["analysis"]["forest"][0]["measure_id"] = "a#1"
        state = self.state(produced)
        state["synthesis"]["result"] = {"values": [{"measure_id": "a#1", "direction_flipped": {"report": "higher_is_better",
                                                                                              "review": "higher_is_worse"}}]}
        [row] = scorer.score_conclusions(review(), state)
        self.assertEqual((row["numbers_flipped"], row["flips_right"], row["flips_wrong"]), (1, 1, 0))

    def test_a_trial_of_another_subgroup_in_the_same_group_is_left_out(self) -> None:
        state = self.state(self.produced(reports=("a", "b", "c")), retrieved=("a", "b", "c"))
        [row] = scorer.score_conclusions(review(), state)
        self.assertEqual(row["said"], scorer.ABOVE, "the third trial, below the null, is not the bench group's")
        self.assertFalse(row["same_trials"])

    def test_a_group_nothing_produced_or_read_once_has_no_conclusion(self) -> None:
        self.assertEqual(scorer.score_conclusions(review(), self.state())[0]["said"], scorer.NO_CONCLUSION)
        self.assertEqual(scorer.score_conclusions(review(), self.state(self.produced(reports=("a",))))[0]["said"],
                         scorer.NO_CONCLUSION)


def arm_rows(intervention: tuple, control: tuple) -> dict:
    return {"group num": "1.1", "Subgroup": "", "Mean": "1.5", "Experimental cases": str(intervention[0]),
            "Experimental N": str(intervention[1]), "Control cases": str(control[0]), "Control N": str(control[1])}


def extraction(*results: tuple) -> dict:
    """One extraction: (role, events, n) per result, all of one outcome unless a fourth item names another."""
    return {"structured": {"arms": [{"arm_id": "i", "role": "intervention"}, {"arm_id": "c", "role": "control"}],
                           "results": [{"outcome_id": item[3] if len(item) > 3 else "o1", "arm_id": item[0][0],
                                        "events": item[1], "n": item[2]} for item in results],
                           "verification": {"spans": 4, "ungrounded": ["arm i"]}}}


class PerTrial(unittest.TestCase):
    """Extraction and risk of bias, one retrieved trial at a time."""

    def bench(self, ada: tuple = ((3, 38), (0, 20)), rob: dict | None = None) -> dict:
        data = review()
        data["Ada 2001"] = [arm_rows(*ada)] + ([{"RoB": "1.0", **rob}] if rob else [])
        data["Obi 2002"] = [arm_rows((1, 10), (2, 10))]
        return data

    def state(self, extracted: dict | None = None, retrieved: tuple = ("a",), assessed: dict | None = None) -> dict:
        return {"records": {"a": {"pmid": "100"}, "b": {"pmid": "101"}},
                "retrieval": {key: {"available": True} for key in retrieved},
                "extraction": {"a": extracted} if extracted else {}, "risk_of_bias": assessed or {}}

    def score(self, extracted: dict | None, **kwargs) -> dict:
        return scorer.score_trials(self.bench(), self.state(extracted, **kwargs))["extraction"]

    def test_a_trial_is_scored_though_the_other_trial_of_its_group_was_not_retrieved(self) -> None:
        report = self.score(extraction(("i", 3, 38), ("c", 0, 20)))
        self.assertEqual((report["rows"], report["by_status"], report["found_rate"]), (1, {"found": 1}, 1.0))
        self.assertEqual((report["quotes"], report["quotes_unverified"]), (4, 1))

    def test_each_way_a_number_can_be_missed_is_named(self) -> None:
        cases = {"arms_swapped": extraction(("c", 3, 38), ("i", 0, 20)),
                 "one_arm": extraction(("i", 3, 38)),
                 "not_found": extraction(("i", 3, 5), ("c", 1, 20))}
        for status, extracted in cases.items():
            with self.subTest(status):
                self.assertEqual(self.score(extracted)["by_status"], {status: 1})
        self.assertEqual(self.score(None)["by_status"], {"not_extracted": 1})

    def test_both_arms_must_come_from_one_outcome(self) -> None:
        self.assertEqual(self.score(extraction(("i", 3, 38), ("c", 0, 20, "o2")))["by_status"], {"one_arm": 1})

    def test_right_events_over_the_wrong_totals_are_counted(self) -> None:
        report = self.score(extraction(("i", 3, 5), ("c", 0, 4)))
        self.assertEqual((report["by_status"], report["events_right_totals_wrong"]), ({"not_found": 1}, 1))

    def test_a_continuous_row_needs_means_and_totals_and_reports_the_sd_apart(self) -> None:
        row = {"group num": "1.1", "Subgroup": "", "Experimental mean": "5.0", "Experimental SD": "2.0",
               "Experimental N": "30", "Control mean": "4.0", "Control SD": "2.0", "Control N": "31"}
        kind, arms = trials.bench_arms(row)
        cell = [{"intervention": {"mean": 5.0, "sd": 1.0, "n": 30}, "control": {"mean": 4.0, "sd": 2.0, "n": 31}}]
        self.assertEqual(trials.compare_row(kind, arms, cell), {"status": "found", "sd_right": False})

    def rob(self, assessed: dict, **bench: str) -> dict:
        state = self.state(assessed={"a": {"assessments": {"randomized_trials": {"items": [
            {"domain": domain, "judgment": judgment} for domain, judgment in assessed.items()]}}}})
        return scorer.score_trials(self.bench(rob=bench), state)["risk_of_bias"]

    def test_risk_of_bias_is_mapped_onto_rob2_and_the_most_severe_judgement_stands(self) -> None:
        report = self.rob({"randomization": "some_concerns", "deviations": "some_concerns", "measurement": "low"}, **{
            "Domain1：Random sequence generation (selection bias)": "Low",
            "Domain2：Allocation concealment (selection bias)": "Unclear",
            "Domain4：Blinding (performance bias and detection bias) All outcomes": "High",
            "Domain4：Blinding of outcome assessment (detection bias) All outcomes": "Low",
            "Domain1：Random sequence generation (selection bias) Support for judgement": "High",
            "Domain7：Other bias": "High"})
        pairs = {pair["domain"]: (pair["bench"], pair["said"]) for pair in report["detail"]}
        self.assertEqual(pairs, {"randomization": ("some_concerns", "some_concerns"),
                                 "deviations": ("high", "some_concerns"), "measurement": ("low", "low")})
        self.assertEqual((report["agreement"], report["milder_than_bench"], report["stricter_than_bench"]),
                         (round(2 / 3, 3), 1, 0))

    def test_a_trial_without_an_assessment_is_named_and_not_scored(self) -> None:
        state = self.state()
        report = scorer.score_trials(self.bench(rob={"Domain6：Selective reporting (reporting bias)": "Low"}),
                                     state)["risk_of_bias"]
        self.assertEqual((report["not_assessed"], report["domains"]), (["100"], 0))


    def test_an_unclear_judgement_is_a_judgement_in_the_reliability_reading(self) -> None:
        report = self.rob({"randomization": "unclear", "reporting": "high"}, **{
            "Domain1：Random sequence generation (selection bias)": "Unclear",
            "Domain6：Selective reporting (reporting bias)": "Low"})
        self.assertEqual(report["domains_judged"], 1)  # the first reading still leaves "unclear" out
        whole = report["reliability"]["all"]
        self.assertEqual((whole["judgements"], whole["same"], whole["stricter"], whole["two_levels_apart"]), (2, 1, 1, 1))
        self.assertEqual(report["reliability"]["backend_unclear"], 1)


class CopilotMeasures(unittest.TestCase):
    """The same runs by MedSR-Copilot's published rules: every group, group-study pairs, RoB 1.0 accuracy."""

    def test_a_group_the_review_could_not_fetch_is_scored_and_wrong(self) -> None:
        state = Scoring().state(Scoring().produced(), retrieved=("a",))
        self.assertEqual(scorer.score_conclusions(review(), state), [])
        rows = scorer.score_conclusions(review(), state, every=True)
        self.assertEqual(len(rows), 1)
        report = copilot.conclusions([{**rows[0], "said": scorer.NO_CONCLUSION, "right": False}])
        self.assertEqual((report["accuracy"], report["no_conclusion"], report["always_not_significant"]), (0.0, 1, 1.0))

    def test_an_arm_printed_as_a_percentage_is_counted_only_when_shares_are_read(self) -> None:
        arms = {"intervention": {"events": 21.0, "n": 140.0}, "control": {"events": 16.0, "n": 144.0}}
        share = lambda arm, n, value: {"outcome_id": "o1", "arm_id": arm, "n": n,  # noqa: E731
                                       "effect": {"metric": "reintubation rate", "units": "%", "value": value}}
        printed = {"structured": {"arms": [{"arm_id": "i", "role": "intervention"}, {"arm_id": "c", "role": "control"}],
                                  "outcomes": [{"outcome_id": "o1", "name": "Need for intubation"}],
                                  "results": [share("i", 140, 15), share("c", 144, 11.1)]}}
        self.assertEqual(trials.compare_row("binary", arms, trials.extracted_cells(printed))["status"], "not_found")
        self.assertEqual(trials.compare_row("binary", arms, trials.extracted_cells(printed, shares=True))["status"], "found")
        row = {"Experimental cases": 21, "Experimental N": 140, "Control cases": 16, "Control N": 144}
        self.assertEqual((scorer.fate_of(row, printed, None), scorer.fate_of(row, printed, None, shares=True)),
                         ("absent", "extracted"))
        self.assertIsNone(printed["structured"]["results"][0].get("events"))

    def test_a_pairs_numbers_are_counted_in_the_outcome_that_gives_the_most(self) -> None:
        arms = {"intervention": {"events": 3.0, "n": 38.0}, "control": {"events": 0.0, "n": 20.0}}
        cells = trials.extracted_cells(extraction(("i", 3, 38), ("c", 1, 20), ("i", 9, 9, "o2")))
        self.assertEqual(copilot.item_hits("binary", arms, cells), (3, 4))
        self.assertEqual(copilot.item_hits("binary", arms, []), (0, 4))
        pairs = [{"items": 4, "items_right": 3, "identified": True}, {"items": 4, "items_right": 0, "identified": False}]
        report = copilot.extraction(pairs)
        self.assertEqual((report["group_recall"], report["data_item_accuracy"], report["data_item_accuracy_identified"]),
                         (0.5, 0.375, 0.75))

    def test_the_five_domains_are_read_with_the_most_severe_and_blinding_as_a_whole_only_where_alone(self) -> None:
        bench = review()
        bench["Ada 2001"] = [{"RoB": "1.0",
                              "Domain1：Random sequence generation (selection bias)": "Low risk",
                              "Domain2：Allocation concealment (selection bias)": "Unclear risk",
                              "Domain3：Blinding (performance bias and detection bias) all outcomes": "High risk",
                              "Domain4：Blinding of outcome assessment (detection bias) objective": "Low risk",
                              "Domain4：Blinding of outcome assessment (detection bias) subjective": "Unclear risk",
                              "Domain6：Selective reporting (reporting bias)": "High risk",
                              "Domain5：Support for judgement": "Low risk"}]
        self.assertEqual(copilot.bench_five(bench, "Ada 2001"),
                         {"sequence_generation": "low", "allocation_concealment": "unclear",
                          "blinding_participants": "high", "blinding_assessment": "unclear"})
        self.assertEqual(copilot.bench_five(bench, "Obi 2002"), {})

    def test_a_trials_score_is_the_mean_over_its_domains_and_the_result_the_mean_over_trials(self) -> None:
        first = ({"sequence_generation": "low", "allocation_concealment": "unclear", "blinding_assessment": "high",
                  "incomplete_outcome": "low"},
                 {"randomization": "low", "measurement": "high", "missing_outcome": "some_concerns"})
        second = ({"incomplete_outcome": "unclear"}, {"missing_outcome": "unclear"})
        report = copilot.rob([first, second])
        self.assertEqual(report["five"], {"trials": 2, "accuracy": 0.75, "always_low": 0.25})
        self.assertEqual(report["shared"], {"trials": 2, "accuracy": 0.75, "always_low": 0.25})
        self.assertEqual(report["by_domain"]["allocation_concealment"], {"judged": 1, "right": 0})
        self.assertIsNone(copilot.rob_trial({}, {}, copilot.SHARED))


class Agreement(unittest.TestCase):
    """The reliability statistics, on tables small enough to work by hand."""

    def test_identical_judgements_agree_fully_and_one_category_has_no_kappa(self) -> None:
        self.assertEqual(agreement.weighted_kappa([(0, 0), (1, 1), (2, 2)]), 1.0)
        self.assertEqual(agreement.gwet_ac2([(0, 0), (1, 1), (2, 2)]), 1.0)
        self.assertIsNone(agreement.weighted_kappa([(0, 0), (0, 0)]))

    def test_a_neighbouring_level_is_half_an_agreement(self) -> None:
        pairs = [(0, 0), (0, 1), (2, 0), (1, 1)]
        self.assertEqual((agreement.exact(pairs), agreement.observed(pairs)), (0.5, 0.625))
        self.assertEqual(agreement.shift(pairs), -0.25)

    def test_kappa_falls_and_ac1_holds_where_one_category_holds_most_judgements(self) -> None:
        pairs = [(0, 0)] * 90 + [(0, 1)] * 5 + [(1, 0)] * 5
        self.assertAlmostEqual(agreement.weighted_kappa(pairs, 2), (0.9 - 0.905) / 0.095)
        self.assertAlmostEqual(agreement.gwet_ac2(pairs, 2), (0.9 - 0.095) / 0.905)

    def test_low_against_not_low_does_not_tell_the_middle_from_the_top(self) -> None:
        pairs = [(2, 1), (1, 2), (0, 0), (0, 2)]
        self.assertEqual(agreement.STATISTICS["low_agreement"](pairs), 0.75)
        self.assertEqual((agreement.sensitivity(pairs), agreement.specificity(pairs)), (1.0, 0.5))

    def test_intervals_draw_whole_trials_and_repeat(self) -> None:
        rows = [{"trial": trial, "pair": pair} for trial, pairs in
                {"a": [(0, 0), (1, 1)], "b": [(0, 1), (2, 2)], "c": [(1, 0), (0, 0)]}.items() for pair in pairs]
        first, second = agreement.summary(rows, draws=200), agreement.summary(rows, draws=200)
        self.assertEqual(first, second)
        low, high = first["intervals"]["exact"]
        self.assertTrue(0 <= low <= first["values"]["exact"] <= high <= 1)
        # Every draw is whole trials, so the share of identical judgements moves in steps of one trial's two.
        self.assertIn(low, {0.0, round(1 / 6, 3), round(1 / 3, 3), 0.5})
        self.assertIsNone(agreement.summary(rows[:2], draws=200)["intervals"]["exact"])  # one trial: nothing to draw

    def test_the_total_is_also_given_without_the_domain_whose_question_changed(self) -> None:
        pairs = [{"pmid": "1", "domain": "deviations", "bench": "high", "said": "some_concerns"},
                 {"pmid": "1", "domain": "randomization", "bench": "low", "said": "low"},
                 {"pmid": "2", "domain": "randomization", "bench": "low", "said": None}]
        report = agreement.report(pairs, ("randomization", "deviations"), draws=0)
        self.assertEqual((report["all"]["judgements"], report["without_changed_construct"]["judgements"]), (2, 1))
        self.assertEqual(report["domains"]["deviations"]["milder"], 1)


class PromptTest(unittest.TestCase):
    """The test of one prompt piece on held-out trials: what it counts."""

    def row(self, pmid: str, prompt: str, bench: str, said: str, other: str = "low") -> dict:
        return {"review": 1, "pmid": pmid, "prompt": prompt, "bench": {"reporting": bench, "randomization": "low"},
                "items": {"reporting": {"judgment": said}, "randomization": {"judgment": other}}}

    def test_the_fault_and_its_cost_are_counted_over_trials_both_prompts_judged(self) -> None:
        before, after = prompt_test.WITHOUT, prompt_test.WITH
        rows = [self.row("1", before, "high", "low"), self.row("1", after, "high", "unclear"),
                self.row("2", before, "low", "low"), self.row("2", after, "low", "unclear", other="some_concerns"),
                self.row("3", before, "high", "low"),  # the second prompt never judged it: not compared
                self.row("4", before, "high", "low"), self.row("4", after, "high", "low"),  # not drawn
                {"review": 1, "pmid": "5", "prompt": after, "error": "timeout"}]
        report = prompt_test.score(rows, {(1, "1"), (1, "2"), (1, "3"), (1, "5")}, draws=0)
        self.assertEqual(report["trials"], 2)
        self.assertEqual(report[before]["called_low_where_bench_has_a_concern"], [1, 1])
        self.assertEqual(report[after]["called_low_where_bench_has_a_concern"], [0, 1])
        self.assertEqual(report[after]["called_low_where_bench_says_low"], [0, 1])
        self.assertEqual(report["kept_its_level"], {"reporting": [0, 2], "randomization": [1, 2]})


class WholeRuns(unittest.TestCase):
    """Both conditions, through the real service, on the rule-based stand-ins."""

    def run_condition(self, condition: str) -> tuple[dict, dict, dict]:
        from kherad.application.composition import build_default_orchestrator
        from kherad.application.registry import ReviewRegistry
        bench = review(2)
        pmids = ["100", "101", *[str(n) for n in range(200, 206)]]
        pool = {**dataset.build_pool(pmids, len(pmids), ["100", "101"], 7), "query_with_date": "drug", "seed": 7}
        kept = {key: value for key, value in os.environ.items() if not key.startswith("KHERAD_")}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, kept, clear=True):
            reviews = ReviewRegistry(data_dir=Path(folder), reviewer=runner.REVIEWER, adapters={},
                                     orchestrator_builder=lambda name, store: build_default_orchestrator(name, store))
            protocol, later = runner.protocol_for(bench, condition, 1)
            protocol["screening_policy"] = {key: value for key, value in protocol["screening_policy"].items()
                                            if key not in {"models", "eligibility_models", "extraction_model",
                                                           "risk_bias_model", "synthesis_model"}}
            with mock.patch.object(runner, "protocol_for", return_value=(protocol, later)):
                service = runner.create(reviews, "test-run", 1, bench, condition, medline(pmids), pool)
            outcome = runner.drive(service, {"100", "101"}, condition, say=lambda message: None)
            state = service.store.get_state("test-run")
            service.store.close()
        return pool, outcome, state

    def test_the_automated_condition_screens_every_record_without_a_person(self) -> None:
        pool, outcome, state = self.run_condition("ai")
        self.assertEqual(outcome["gold_decisions_submitted"], 0)
        self.assertEqual(scorer.score_screening(pool, state)["unanswered"], 0)

    def test_the_bench_decisions_reach_the_decision_of_record_and_leave_the_votes_alone(self) -> None:
        pool, outcome, state = self.run_condition("gold")
        self.assertGreater(outcome["gold_decisions_submitted"], 0)
        for key, entry in state["screening"].items():
            wanted = "include" if state["records"][key]["pmid"] in {"100", "101"} else "exclude"
            self.assertEqual(entry["human_final_decision"]["decision"], wanted)
            self.assertEqual(entry["human_final_decision"]["reviewer"], runner.REVIEWER)
            self.assertIsNotNone(entry["agent_decision_a"])
        self.assertEqual(scorer.score_screening(pool, state)["included"], 2)

    def test_the_review_is_never_told_what_the_bench_decided(self) -> None:
        export = medline(["100", "200"])
        for leak in ("included", "stratum", "gt conclusion", "retrieved"):
            self.assertNotIn(leak, export)


if __name__ == "__main__":
    unittest.main()
