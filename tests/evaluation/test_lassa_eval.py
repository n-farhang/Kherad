"""The Lassa evaluation: the sample, what the review is told, and how a run is scored.

The two conditions are run for real, through the service and the orchestrator,
on the rule-based stand-ins: no model and no network, and nothing here reads a
downloaded file.
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.support.evaluation_scripts import load

dataset = load("lassa_dataset")
runner = load("lassa_run")
scorer = load("lassa_score")


def record(n: int, abstract: str = "EXCLUDE", fulltext: str = "EXCLUDE") -> dict:
    return {"doi": f"10.1000/lassa.{n}", "title": f"Lassa fever study {n}", "authors": "Ada Obi; Sam Eze",
            "journal": "J Lassa", "year": 2020.0, "abstract": f"Seroprevalence of Lassa virus in study {n}.",
            "query": "Lassa", "perg_abstract_result": abstract, "perg_fulltext_result": fulltext}


CORPUS = ([record(n, "INCLUDE", "INCLUDE") for n in range(4)] + [record(n, "INCLUDE") for n in range(4, 10)]
          + [record(n) for n in range(10, 40)])
SIZES = {dataset.FULLTEXT_INCLUDED: None, dataset.ABSTRACT_ONLY: None, dataset.EXCLUDED: 10}


def sample_of(sizes: dict = SIZES) -> dict:
    chosen, design = dataset.draw(CORPUS, sizes)
    return {"sample": "test", "seed": dataset.SEED, "design": design, "records": chosen}


class Sample(unittest.TestCase):
    def test_every_included_record_is_taken_and_the_rest_are_weighted_back(self) -> None:
        _, design = dataset.draw(CORPUS, SIZES)
        self.assertEqual(design[dataset.FULLTEXT_INCLUDED], {"population": 4, "sampled": 4, "weight": 1.0})
        self.assertEqual(design[dataset.EXCLUDED], {"population": 30, "sampled": 10, "weight": 3.0})

    def test_the_same_seed_gives_the_same_sample(self) -> None:
        self.assertEqual(dataset.draw(CORPUS, SIZES)[0], dataset.draw(CORPUS, SIZES)[0])

    def test_a_smaller_sample_is_inside_a_larger_one(self) -> None:
        smaller, _ = dataset.draw(CORPUS, {**SIZES, dataset.EXCLUDED: 5})
        larger, _ = dataset.draw(CORPUS, SIZES)
        self.assertLessEqual({r["doi"] for r in smaller}, {r["doi"] for r in larger})

    def test_the_review_is_never_told_what_perg_decided(self) -> None:
        ris = dataset.to_ris(sample_of()["records"])
        self.assertIn("TI  - Lassa fever study", ris)
        for leak in ("INCLUDE", "EXCLUDE", "perg", "stratum", "S1_"):
            self.assertNotIn(leak, ris)

    def test_the_two_tables_write_an_article_id_differently(self) -> None:
        self.assertEqual(dataset.covidence_key("#18"), dataset.covidence_key(18))


class Protocol(unittest.TestCase):
    def test_every_full_text_only_criterion_is_one_of_the_criteria(self) -> None:
        protocol = json.loads(runner.PROTOCOL.read_text(encoding="utf-8"))
        stated = protocol["inclusion_criteria"] + protocol["exclusion_criteria"]
        self.assertLessEqual(set(protocol["fulltext_only_criteria"]), set(stated))

    def test_an_unattended_run_can_pass_a_report_of_unread_design(self) -> None:
        _, later = runner.protocol_for("ai")
        self.assertEqual(later["risk_of_bias_policy"], {"default": "observational"})

    def test_only_the_perg_condition_stops_for_a_decision(self) -> None:
        self.assertEqual(runner.policy_for("ai"), {"mode": "automated", "human_checkpoints": []})
        self.assertEqual(runner.policy_for("perg")["human_checkpoints"], ["screening", "eligibility"])

    def test_the_direct_condition_also_leaves_full_text_unsigned(self) -> None:
        self.assertEqual(runner.policy_for("direct")["human_checkpoints"], ["screening", "eligibility", "extraction"])
        protocol, later = runner.protocol_for("direct", ["a", "a", "a"])
        self.assertTrue(protocol["screening_policy"]["human_required"])
        self.assertEqual(protocol["reviewers"], [runner.DIRECT_REVIEWER])
        # A paper's details are read by a later role before it is assessed, so those roles take the model too.
        self.assertEqual({later[role] for role in runner.LATER_ROLES}, {"a"})
        self.assertNotIn("default_model", runner.protocol_for("perg", ["a", "a", "a"])[1])

    def test_three_models_replace_both_panels(self) -> None:
        protocol, _ = runner.protocol_for("ai", ["a", "b", "c"])
        self.assertEqual(protocol["screening_policy"]["models"], ["a", "b", "c"])
        self.assertEqual(protocol["screening_policy"]["eligibility_models"], ["a", "b", "c"])

    def test_a_report_nobody_could_read_is_not_retrieved_whatever_perg_decided(self) -> None:
        labelled = record(1, "INCLUDE", "INCLUDE")
        self.assertEqual(runner.perg_decision(labelled, "eligibility", retrieved=False), ("not_retrieved", None))
        self.assertEqual(runner.perg_decision(labelled, "eligibility"), ("include", None))
        self.assertEqual(runner.perg_decision(record(2), "screening"), ("exclude", runner.PERG_EXCLUSION_REASON))


class Measures(unittest.TestCase):
    def test_macro_averages_the_two_classes(self) -> None:
        scores = scorer.macro({"tp": 8.0, "fn": 2.0, "fp": 10.0, "tn": 80.0})
        self.assertEqual(scores["macro_recall"], 0.844)  # (8/10 + 80/90) / 2
        self.assertEqual(scores["macro_precision"], 0.71)  # (8/18 + 80/82) / 2
        self.assertEqual(scores["macro_f1"], 0.751)

    def test_a_table_with_one_label_is_scored_on_that_label_as_scikit_learn_does(self) -> None:
        # AgentSLR's code calls precision_recall_fscore_support(average='macro'), which averages over the
        # labels present: no PERG positive and no flag is perfect agreement, not half of it.
        self.assertEqual(scorer.macro({"tp": 0.0, "fn": 0.0, "fp": 0.0, "tn": 11.0})["macro_f1"], 1.0)
        self.assertEqual(scorer.macro({"tp": 3.0, "fn": 0.0, "fp": 0.0, "tn": 0.0})["macro_recall"], 1.0)
        self.assertEqual(scorer.macro({"tp": 0.0, "fn": 0.0, "fp": 1.0, "tn": 10.0})["macro_f1"], 0.476)

    def test_an_empty_table_has_no_score_rather_than_zero(self) -> None:
        self.assertIsNone(scorer.macro({"tp": 0.0, "fn": 0.0, "fp": 0.0, "tn": 0.0})["macro_f1"])

    def test_the_agents_are_read_apart_from_the_decision_of_record(self) -> None:
        entry = {"agent_decision_a": {"decision": "exclude"}, "automated_consensus": {"recommendation": "exclude"},
                 "human_final_decision": {"decision": "include"}}
        self.assertIs(scorer.agents_forward(entry), False)

    def test_an_uncertain_record_goes_on_but_is_not_included_at_full_text(self) -> None:
        entry = {"agent_decision_a": {"decision": "uncertain"}, "automated_consensus": {"recommendation": "no consensus"}}
        self.assertIs(scorer.agents_forward(entry), True)
        self.assertIs(scorer.agents_include(entry), False)

    def test_uncertain_at_title_and_abstract_is_scored_as_an_include(self) -> None:
        votes = {"agent_decision_a": {"decision": "uncertain"}, "agent_decision_b": {"decision": "uncertain"},
                 "agent_decision_c": {"decision": "exclude"}}
        # Where the run decides for itself the backend records the include; where a rule or PERG decides, the
        # agents' own recommendation is what is scored. Either way "uncertain" is a record sent on.
        unattended = {**votes, "automated_consensus": {"recommendation": "uncertain"},
                      "automated_final_decision": {"decision": "include"}}
        gated = {**votes, "automated_consensus": {"recommendation": "uncertain"},
                 "human_final_decision": {"decision": "exclude", "reviewer": "perg-reference"}}
        self.assertIs(scorer.agents_forward(unattended), True)
        self.assertIs(scorer.agents_forward(gated), True)
        sample = {"design": {"S": {"population": 2}},
                  "records": [{"doi": "10.1/a", "title": "a", "stratum": "S", "perg_abstract_result": "included"},
                              {"doi": "10.1/b", "title": "b", "stratum": "S", "perg_abstract_result": "included"}]}
        rows = scorer._rows(sample, {"10.1/a": scorer.agents_forward(gated), "10.1/b": False}, lambda record: True)
        self.assertEqual(scorer.assess(rows)["table"], {"tp": 1.0, "fn": 1.0, "fp": 0.0, "tn": 0.0})

    def test_nothing_assessed_is_no_answer_not_an_exclusion(self) -> None:
        entry = {"agent_decision_a": None, "automated_consensus": {"recommendation": "no consensus"}}
        self.assertIsNone(scorer.agents_forward(entry))
        self.assertIsNone(scorer.agents_include(entry))

    def test_a_refusal_during_the_argument_is_no_answer_though_all_three_voted(self) -> None:
        entry = {"agent_decision_a": {"decision": "exclude"}, "automated_final_decision": {"decision": "exclude"},
                 "deliberation": {"positions": [{"deliberation_error": "LLMRefusedError: m declined to answer (bio)"}]}}
        self.assertIsNone(scorer.agents_forward(entry))
        entry["deliberation"]["positions"][0]["deliberation_error"] = "TimeoutError: slow"
        self.assertIs(scorer.agents_forward(entry), False, "a model that was slow in the argument still voted")

    def test_a_record_with_no_doi_is_scored_under_the_key_the_sample_gives_it(self) -> None:
        vote = {"automated_consensus": {"recommendation": "exclude"}, "agent_decision_a": {"decision": "exclude"}}
        state = {"records": {"bib:1": {"doi": None, "title": "No DOI"}, "bib:2": {"doi": "10.1000/X"}},
                 "screening": {"bib:1": vote, "bib:2": vote}}
        keyed = scorer.by_doi(state, "screening")
        self.assertEqual(set(keyed), {dataset.normalise_doi(None), "10.1000/x"})
        self.assertEqual(dataset.NO_DOI, dataset.normalise_doi(None))

    def test_two_records_with_no_doi_are_refused_not_dropped(self) -> None:
        state = {"records": {"bib:1": {"doi": None}, "bib:2": {"doi": ""}}, "screening": {"bib:1": {}, "bib:2": {}}}
        with self.assertRaisesRegex(ValueError, "2 records have no DOI"):
            scorer.by_doi(state, "screening")

    def test_repeatability_counts_records_both_runs_answered(self) -> None:
        def go(decision: str) -> dict:
            return {"automated_final_decision": {"decision": decision}}
        first = {"a": go("include"), "b": go("exclude"), "c": go("include")}
        second = {"a": go("include"), "b": go("include")}
        self.assertEqual(scorer.repeatability(first, second), {"compared": 2, "same": 1, "share": 0.5})


class Extraction(unittest.TestCase):
    def test_a_number_in_a_quotation_is_not_a_reported_number(self) -> None:
        self.assertEqual(scorer.reported_numbers({"value": "3/13", "evidence_span": "of 99 patients"}), [3.0, 13.0])

    def test_rows_are_found_by_their_numbers_within_rounding(self) -> None:
        state = {"records": {"k": {"doi": "10.1/a"}},
                 "extraction": {"k": {"fields": [{"field": "Parameter value", "value": 50.2}],
                                      "structured": {"results": [{"value": 3}, {"value": "13"}]}}}}
        labels = {"parameter": [{"doi": "10.1/a", "parameter_value": 50.16},
                                {"doi": "10.1/a", "parameter_value": 7.0},
                                {"doi": "10.1/a", "cfr_ifr_numerator": 3.0, "cfr_ifr_denominator": 13.0},
                                {"doi": "10.1/a", "parameter_type": "Risk factors"},
                                {"doi": "10.1/not-extracted", "parameter_value": 1.0}]}
        scores = scorer.score_extraction(state, labels)["parameter"]
        self.assertEqual((scores["rows_with_numbers"], scores["numbers_found"], scores["rows_without_numbers"]), (3, 2, 1))

    def test_flagging_asks_of_each_extracted_report_whether_it_holds_the_data_type(self) -> None:
        def report(*fields: str) -> dict:
            return {"fields": [{"field": name, "value": "stated"} for name in fields]}
        state = {"records": {key: {"doi": f"10.1/{key}"} for key in "abcd"},
                 "extraction": {"a": report("Transmission model type", "Parameter type"), "b": report("Parameter type"),
                                "c": report("Transmission model type"), "d": report("Study design")}}
        sample = {"design": {"S": {"weight": 1.0}},
                  "records": [{"doi": f"10.1/{key}", "title": key, "stratum": "S"} for key in "abcde"]}
        labels = {"model": [{"doi": "10.1/a"}, {"doi": "10.1/a"}, {"doi": "10.1/b"}, {"doi": "10.1/e"}]}
        rows = scorer.flagging_rows(state, sample, labels, "model")
        # e was never extracted, so it is not asked about; c was flagged though PERG extracted no model from it.
        self.assertEqual([(row["record_key"], row["positive"], row["forwarded"]) for row in rows],
                         [("10.1/a", True, True), ("10.1/b", True, False), ("10.1/c", False, True),
                          ("10.1/d", False, False)])
        scores = scorer.score_flagging(state, sample, labels)
        self.assertEqual(scores["model"]["table"], {"tp": 1.0, "fp": 1.0, "fn": 1.0, "tn": 1.0})
        self.assertEqual(scores["model"]["macro_f1"], 0.5)
        self.assertEqual(scores["parameter"]["positives"], 0)

    def test_a_flag_needs_a_value_in_the_field_that_names_the_type(self) -> None:
        state = {"records": {"a": {"doi": "10.1/a"}},
                 "extraction": {"a": {"fields": [{"field": "Outbreak country", "value": ""},
                                                 {"field": "Confirmed cases", "value": 12}]}}}
        sample = {"design": {"S": {"weight": 1.0}}, "records": [{"doi": "10.1/a", "title": "a", "stratum": "S"}]}
        self.assertFalse(scorer.flagging_rows(state, sample, {}, "outbreak")[0]["forwarded"])

    def test_flagging_as_agentslr_scores_it(self) -> None:
        """Models over PERG's full-text includes the run read; parameters per class, positive-class F1."""
        def report(**fields: str) -> dict:
            return {"fields": [{"field": name, "value": value} for name, value in fields.items()]}
        assessed = {"automated_final_decision": {"decision": "include"}}
        state = {"records": {key: {"doi": f"10.1/{key}"} for key in "abcd"},
                 "retrieval": {key: {"available": key != "c"} for key in "abcd"},
                 "fulltext_eligibility": {key: assessed for key in "abcd"},
                 "extraction": {"a": {"fields": [{"field": "Transmission model type", "value": "SEIR"},
                                                 {"field": "Parameter type", "value": "case fatality rate"}]},
                                "b": report(**{"Parameter type": "risk factors"}),
                                "d": report(**{"Transmission model type": "SIR"})}}
        sample = {"design": {"S": {"weight": 5.0}},
                  "records": [{"doi": f"10.1/{key}", "title": key, "stratum": "S",
                               "perg_fulltext_result": "EXCLUDE" if key == "d" else "INCLUDE"} for key in "abcd"]}
        labels = {"model": [{"doi": "10.1/a"}, {"doi": "10.1/b"}],
                  "parameter": [{"doi": "10.1/a", "parameter_class": "Severity"},
                                {"doi": "10.1/b", "parameter_class": "Seroprevalence"},
                                {"doi": "10.1/b", "parameter_class": "Risk factors"}]}
        scores = scorer.score_flagging_agentslr(state, sample, labels)
        # c was not retrieved and d was excluded by PERG, so neither is scored; d's false flag costs nothing.
        self.assertEqual(scores["model"]["table"], {"tp": 1.0, "fp": 0.0, "fn": 1.0, "tn": 0.0})
        self.assertEqual((scores["parameter"]["reports"], scores["parameter"]["positives"]), (3, 2))
        self.assertEqual(scores["parameter"]["table"]["tp"], 1)
        self.assertEqual((scores["parameter"]["precision"], scores["parameter"]["recall"]), (1.0, 0.5))
        self.assertEqual(scores["parameter"]["values_in_no_class"], {"risk factors": 1})
        # Over every report PERG included: c, never read, is a report flagged for nothing, and d is not scored at all.
        every = scorer.score_flagging_agentslr(state, sample, labels, every_include=True)
        self.assertEqual(every["model"]["table"], {"tp": 1.0, "fp": 0.0, "fn": 1.0, "tn": 1.0})
        self.assertEqual((every["parameter"]["reports"], every["parameter"]["rows"], every["parameter"]["positives"]), (3, 24, 2))
        self.assertEqual((every["parameter"]["precision"], every["parameter"]["recall"]), (1.0, 0.5))

    def test_a_row_of_a_repeating_group_is_a_flag(self) -> None:
        """A report's second parameter, held only as a row, flags its class."""
        cell = {"value": "seroprevalence", "units": None, "evidence_span": "seroprevalence"}
        state = {"records": {"a": {"doi": "10.1/a"}},
                 "extraction": {"a": {"fields": [{"field": "Parameter type", "value": "case fatality rate"}],
                                      "rows": {"Parameters": [{"Parameter type": cell}], "Outbreaks": []}}}}
        sample = {"design": {"S": {"weight": 1.0}}, "records": [{"doi": "10.1/a", "title": "a", "stratum": "S",
                                                                 "perg_fulltext_result": "INCLUDE"}]}
        labels = {"parameter": [{"doi": "10.1/a", "parameter_class": "Severity"},
                                {"doi": "10.1/a", "parameter_class": "Seroprevalence"}]}
        scores = scorer.score_flagging_agentslr(state, sample, labels)
        self.assertEqual((scores["parameter"]["table"]["tp"], scores["parameter"]["recall"]), (2, 1.0))
        self.assertFalse(scorer.flagging_rows(state, sample, {}, "outbreak")[0]["forwarded"])

    def test_two_runs_are_scored_on_the_records_named(self) -> None:
        """Comparing two models on the same records: a report outside ``only`` is not scored."""
        state = {"records": {key: {"doi": f"10.1/{key}"} for key in "ab"},
                 "extraction": {key: {"fields": [{"field": "Outbreak country", "value": "Nigeria"}]} for key in "ab"}}
        sample = {"design": {"S": {"weight": 1.0}},
                  "records": [{"doi": f"10.1/{key}", "title": key, "stratum": "S"} for key in "ab"]}
        rows = scorer.flagging_rows(state, sample, {}, "outbreak", {"10.1/a"})
        self.assertEqual([row["record_key"] for row in rows], ["10.1/a"])
        self.assertEqual(scorer.score_extraction(state, {}, {"10.1/b"})["reports_extracted"], 1)

    def test_parameter_types_are_read_into_agentslrs_classes_by_their_words(self) -> None:
        self.assertEqual(scorer.parameter_classes("Severity (case fatality ratio)"), {"severity"})
        self.assertEqual(scorer.parameter_classes("incubation period"), {"human_delay"})
        self.assertEqual(scorer.parameter_classes("another transmission parameter"), set())

    def test_an_exponent_is_part_of_the_value(self) -> None:
        self.assertEqual(scorer._row_targets("parameter", {"parameter_value": 2.0, "exponent": -3.0}), [0.002])

    def test_nan_counts_as_nothing_reported(self) -> None:
        self.assertEqual(scorer._row_targets("parameter", {"parameter_value": float("nan"), "cfr_ifr_numerator": 1.0}), [1.0])


class Rest(unittest.TestCase):
    """What ``full`` adds to ``small``, and the score over both."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(dataset.SIZES, {"small": SIZES})
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def whole() -> dict:
        chosen, design = dataset.draw(CORPUS, {name: None for name in SIZES})
        return {"sample": "full", "seed": dataset.SEED, "design": design, "records": chosen}

    @staticmethod
    def state_of(records: list, decision: str) -> dict:
        return {"records": {r["doi"]: {"doi": r["doi"]} for r in records},
                "screening": {r["doi"]: {"automated_final_decision": {"decision": decision}} for r in records}}

    def test_the_rest_is_exactly_what_the_small_sample_leaves_out(self) -> None:
        small = {dataset.normalise_doi(r["doi"]) for r in dataset.draw(CORPUS, dataset.SIZES["small"])[0]}
        rest, design = dataset.rest_of(CORPUS)
        keys = {dataset.normalise_doi(r["doi"]) for r in rest}
        self.assertEqual(len(rest), 20, "30 exclusions, 10 of them in the small sample")
        self.assertFalse(small & keys)
        self.assertEqual(small | keys, {dataset.normalise_doi(r["doi"]) for r in CORPUS})
        self.assertEqual(design[dataset.FULLTEXT_INCLUDED]["population"], 0, "every included record is in the small sample")
        self.assertEqual(design[dataset.EXCLUDED]["sampled"], len(rest))

    def test_joined_screening_is_a_count_over_every_record(self) -> None:
        whole = self.whole()
        rest = dataset.rest_of(CORPUS)[0]
        rest_keys = {r["doi"] for r in rest}
        held = [r for r in whole["records"] if r["doi"] not in rest_keys]
        report = scorer.screening_with_rest(self.state_of(held, "include"), self.state_of(rest, "exclude"), whole)
        self.assertEqual(report["scored"], len(CORPUS))
        table = report["table"]
        self.assertEqual(table["fp"], sum(1 for r in held if r["perg_abstract_result"] != "INCLUDE"))
        self.assertEqual(table["tn"], len(rest))
        self.assertEqual(table["fn"], 0)

    def test_a_record_in_both_takes_the_runs_answer(self) -> None:
        whole = self.whole()
        records = whole["records"]
        report = scorer.screening_with_rest(self.state_of(records, "include"), self.state_of(records, "exclude"), whole)
        self.assertEqual(report["table"]["tn"], 0)

    def test_an_included_record_refused_is_named_and_not_counted_as_excluded(self) -> None:
        whole = self.whole()
        state = self.state_of(whole["records"], "include")
        positive = next(r for r in whole["records"] if r["perg_abstract_result"] == "INCLUDE")
        state["screening"][positive["doi"]] = {"assessment_set_aside": "m declined to answer (bio)", "agent_decision_a": None,
                                               "automated_consensus": {"recommendation": "no consensus"}}
        report = scorer.score_stages(state, whole, "ai")
        positives = sum(r["perg_abstract_result"] == "INCLUDE" for r in whole["records"])
        self.assertEqual(report["screening"]["table"]["fn"], 0, "not a miss, and not an exclusion")
        self.assertEqual(report["screening"]["positives"], positives - 1, "over those answered")
        self.assertEqual((report["screening"]["recall_of_all_included"]["found"],
                          report["screening"]["recall_of_all_included"]["of"]), (positives - 1, positives))
        self.assertEqual(report["unanswered"]["records"], 1)
        self.assertEqual(report["unanswered"]["included_by_perg"][0]["why"], "m declined to answer (bio)")


class TwoStageOverAll(unittest.TestCase):
    """The two stages over every record, as AgentSLR's code scores them, and the records that score must read."""

    def setUp(self) -> None:
        patcher = mock.patch.dict(dataset.SIZES, {"small": SIZES})
        patcher.start()
        self.addCleanup(patcher.stop)
        chosen, design = dataset.draw(CORPUS, {name: None for name in SIZES})
        self.whole = {"sample": "full", "seed": dataset.SEED, "design": design, "records": chosen}

    @staticmethod
    def screened(records: list, decision: str) -> dict:
        return {"records": {r["doi"]: {"doi": r["doi"]} for r in records},
                "screening": {r["doi"]: {"automated_final_decision": {"decision": decision}} for r in records}}

    @staticmethod
    def read(records: list, decision: str, available: bool = True) -> dict:
        return {"records": {r["doi"]: {"doi": r["doi"]} for r in records},
                "retrieval": {r["doi"]: {"available": available} for r in records},
                "fulltext_eligibility": {r["doi"]: {"automated_final_decision": {"decision": decision}} for r in records}}

    def test_forwarded_is_what_was_sent_on_outside_small_and_not_yet_read(self) -> None:
        small = {dataset.normalise_doi(r["doi"]) for r in dataset.draw(CORPUS, dataset.SIZES["small"])[0]}
        outside = [dataset.normalise_doi(r["doi"]) for r in CORPUS if dataset.normalise_doi(r["doi"]) not in small]
        inside = sorted(small)
        sent_on = set(outside[:6]) | set(inside[:3])
        picked, design = dataset.forwarded_of(CORPUS, sent_on, read={outside[0]})
        keys = {dataset.normalise_doi(r["doi"]) for r in picked}
        self.assertEqual(keys, set(outside[1:6]), "outside small, sent on, and not read")
        self.assertEqual(sum(row["sampled"] for row in design.values()), 5)
        self.assertTrue(all(row["weight"] in (1.0, None) for row in design.values()))

    def test_an_abstract_exclusion_is_final_and_uncertain_goes_on(self) -> None:
        records = self.whole["records"]
        excluded, sent = records[:20], records[20:]
        screened = self.screened(excluded, "exclude")
        screened["screening"].update(self.screened(sent, "include")["screening"])
        screened["records"].update(self.screened(sent, "include")["records"])
        report = scorer.two_stage_over_all([screened], [self.read(records, "include")], self.whole)
        self.assertEqual(report["scored"], len(CORPUS), "every record, weights all one")
        self.assertEqual(report["sent_on"], len(sent))
        positives = {r["doi"] for r in records if r["perg_fulltext_result"] == "INCLUDE"}
        table = report["table"]
        self.assertEqual(table["tp"] + table["fp"], len(sent), "only records sent on can be included")
        self.assertEqual(table["fn"], sum(1 for r in excluded if r["doi"] in positives))

    def test_the_first_reading_stands_and_an_unread_paper_is_not_included(self) -> None:
        records = self.whole["records"]
        first, later = records[:10], records[10:]
        report = scorer.two_stage_over_all([self.screened(records, "include")],
                                           [self.read(first, "include", available=False), self.read(records, "include")],
                                           self.whole)
        self.assertEqual(report["table"]["tp"] + report["table"]["fp"], len(later),
                         "a paper the first run could not retrieve is not included, though a later run read it")
        self.assertEqual(report["sent_on_unread"], [])

    def test_a_supplied_copy_reads_a_paper_none_retrieved(self) -> None:
        records = self.whole["records"]
        missing = records[:4]
        report = scorer.two_stage_over_all([self.screened(records, "include")],
                                           [self.read(missing, "include", available=False), self.read(records[4:], "exclude")],
                                           self.whole, copies=[self.read(missing, "include")])
        self.assertEqual(sorted(report["read_from_a_supplied_copy"]), sorted(r["doi"] for r in missing))
        self.assertEqual(report["table"]["tp"] + report["table"]["fp"], len(missing))

    def test_a_record_sent_on_and_read_by_no_run_is_named(self) -> None:
        records = self.whole["records"]
        report = scorer.two_stage_over_all([self.screened(records, "include")], [self.read(records[1:], "include")],
                                           self.whole)
        self.assertEqual(report["sent_on_unread"], [records[0]["doi"]])

    def test_as_agentslr_a_paper_with_no_full_text_is_left_out_and_not_stood_in_for(self) -> None:
        """AgentSLR's code drops a row with no full text; the rest keep their weight of one."""
        records = self.whole["records"]
        unread = records[:10]
        report = scorer.two_stage_over_all([self.screened(records, "include")],
                                           [self.read(unread, "include", available=False), self.read(records[10:], "include")],
                                           self.whole, drop_unread=True)
        self.assertEqual(sorted(report["left_out_with_no_full_text"]), sorted(r["doi"] for r in unread))
        self.assertEqual(report["scored"], len(records) - len(unread))
        self.assertEqual(sum(report["table"].values()), len(records) - len(unread), "no weight is raised to fill the gap")

    def test_on_a_sample_the_records_sent_on_are_weighted_back_by_their_stratum(self) -> None:
        """Scored on ``small``, each of its excluded records stands for its share of the stratum."""
        small = sample_of()
        records = small["records"]
        report = scorer.two_stage_over_all([self.screened(records, "include")], [self.read(records, "include")], small)
        self.assertEqual(report["scored"], len(records))
        self.assertEqual(report["table"]["fp"], len(records) - 4, "the table counts the records scored")
        self.assertEqual(report["precision"], round(4 / (4 + 6 + 30), 3), "the 10 excluded records stand for all 30")

    def test_a_sample_the_two_stages_are_scored_on_can_be_named(self) -> None:
        source = Path(scorer.__file__).read_text(encoding="utf-8")
        self.assertIn("--two-stage-sample", source)
        self.assertIn('f"sample-{args.two_stage_sample}.json"', source)


class Without(unittest.TestCase):
    def test_leaving_out_a_sample_shrinks_what_it_stands_for(self) -> None:
        sample, smaller = sample_of(), sample_of({**SIZES, dataset.EXCLUDED: 5})
        left = scorer.without(sample, smaller)
        self.assertEqual(len(left["records"]), 5)
        self.assertEqual(left["design"][dataset.EXCLUDED], {"population": 25, "sampled": 5, "weight": 3.0})


class WholeRuns(unittest.TestCase):
    """Both conditions, through the real service, on the rule-based stand-ins."""

    def run_condition(self, condition: str, sample: dict | None = None, until_screened: bool = False,
                      then_continue: bool = False) -> tuple[dict, dict, dict]:
        from kherad.application.composition import build_default_orchestrator
        from kherad.application.registry import ReviewRegistry
        sample = sample or sample_of()
        kept = {key: value for key, value in os.environ.items() if not key.startswith("KHERAD_")}
        with tempfile.TemporaryDirectory() as folder, mock.patch.dict(os.environ, kept, clear=True):
            reviews = ReviewRegistry(data_dir=Path(folder), reviewer=runner.reviewer_for(condition), adapters={},
                                     orchestrator_builder=lambda name, store: build_default_orchestrator(name, store))
            protocol, later = runner.protocol_for(condition, until_screened=until_screened)
            protocol["screening_policy"] = {key: value for key, value in protocol["screening_policy"].items()
                                            if key not in {"models", "eligibility_models", "extraction_model",
                                                           "risk_bias_model", "synthesis_model"}}
            with mock.patch.object(runner, "protocol_for", return_value=(protocol, later)):
                service = runner.create(reviews, "test-run", sample, condition, None)
            outcome = runner.drive(service, sample, condition, say=lambda message: None)
            if then_continue:
                runner.continue_past_screening(service)
                outcome = runner.drive(service, sample, condition, say=lambda message: None, decide_refusals=True)
            state = service.store.get_state("test-run")
            prisma = service.prisma()["counts"]
            service.store.close()
        return sample, outcome, {"state": state, "prisma": prisma}

    def test_the_automated_condition_screens_every_record_without_a_person(self) -> None:
        sample, outcome, held = self.run_condition("ai")
        self.assertEqual(outcome["perg_decisions_submitted"], 0)
        report = scorer.score_stages(held["state"], sample, "ai")
        self.assertEqual(report["screened"], len(sample["records"]))
        self.assertEqual(held["prisma"]["records_screened"], len(sample["records"]))
        self.assertIn("two_stage", report)

    def test_perg_decisions_reach_the_decision_of_record_and_leave_the_votes_alone(self) -> None:
        sample, outcome, held = self.run_condition("perg")
        state = held["state"]
        self.assertGreater(outcome["perg_decisions_submitted"], 0)
        labels = {r["doi"]: r["perg_abstract_result"].lower() for r in sample["records"]}
        for key, entry in state["screening"].items():
            self.assertEqual(entry["human_final_decision"]["decision"], labels[state["records"][key]["doi"]])
            self.assertEqual(entry["human_final_decision"]["reviewer"], runner.REVIEWER)
            self.assertIsNotNone(entry["agent_decision_a"])
        # Screening stood on PERG's decisions: the records it sent on, and no others.
        self.assertEqual(held["prisma"]["title_abstract_excluded"], 10)
        self.assertEqual(held["prisma"]["records_requiring_full_text"], 10)
        # Nothing could be retrieved here, and that is not counted as an exclusion.
        self.assertEqual(held["prisma"]["reports_not_retrieved"], 10)
        self.assertEqual(held["prisma"]["reports_excluded"], 0)
        report = scorer.score_stages(state, sample, "perg")
        self.assertEqual(report["retrieval"], {"sought": 10, "retrieved": 0, "share": 0.0,
                                               "reasons_not_retrieved": report["retrieval"]["reasons_not_retrieved"]})
        self.assertEqual(report["fulltext_on_expert_abstracts"]["scored"], 0)

    def test_the_direct_condition_sends_every_record_on_and_includes_none(self) -> None:
        sample, outcome, held = self.run_condition("direct")
        state = held["state"]
        self.assertEqual(outcome["perg_decisions_submitted"], 0)
        for entry in state["screening"].values():
            self.assertEqual(entry["human_final_decision"]["decision"], "include")
            self.assertEqual(entry["human_final_decision"]["reviewer"], runner.DIRECT_REVIEWER)
            self.assertIsNotNone(entry["agent_decision_a"], "the agents still said what they thought of the abstract")
        # Every record was sought, whatever PERG or the agents made of its abstract.
        self.assertEqual(held["prisma"]["title_abstract_excluded"], 0)
        self.assertEqual(held["prisma"]["records_requiring_full_text"], len(sample["records"]))
        self.assertEqual(len(state["fulltext_eligibility"]), len(sample["records"]))
        # Nothing could be retrieved here, which is not an exclusion; and nothing was extracted.
        self.assertEqual(held["prisma"]["reports_not_retrieved"], len(sample["records"]))
        self.assertFalse(state.get("extraction"))
        # The run ends with full text unsigned, not with a finished review.
        self.assertEqual(outcome["stopped_at"], "fulltext_extraction_complete")
        self.assertNotEqual(state["status"], "completed")
        # One set of full-text votes gives both scores: every record, and those PERG sent on.
        report = scorer.score_stages(state, sample, "direct")
        self.assertIn("direct_fulltext", report)
        self.assertEqual(report["fulltext_on_expert_abstracts"]["scored"], 0)
        self.assertNotIn("two_stage", report)

    def test_the_rest_is_decided_by_the_agents_and_the_run_stops_at_screening(self) -> None:
        with mock.patch.dict(dataset.SIZES, {"small": SIZES}):
            rest, design = dataset.rest_of(CORPUS)
        sample = {"sample": dataset.REST, "seed": dataset.SEED, "design": design, "records": rest}
        _, outcome, held = self.run_condition("ai", sample, until_screened=True)
        self.assertEqual(outcome["stopped_at"], "screening_complete")
        state = held["state"]
        self.assertEqual(len(state["screening"]), len(rest))
        for entry in state["screening"].values():
            self.assertIsNotNone(entry["automated_final_decision"])
            self.assertIsNone(entry.get("human_final_decision"))
        self.assertFalse(state.get("retrieval"), "nothing past screening ran")

    def test_a_review_stopped_at_screening_runs_on_unattended(self) -> None:
        sample, outcome, held = self.run_condition("ai", until_screened=True, then_continue=True)
        state = held["state"]
        self.assertNotEqual(outcome["stopped_at"], "screening_complete")
        self.assertEqual(state["review_config"]["execution_policy"]["human_checkpoints"], [])
        self.assertTrue(state.get("retrieval"), "the records screening sent on were sought")
        self.assertIn("two_stage", scorer.score_stages(state, sample, "ai"))


class TheRefusalRule(unittest.TestCase):
    """A record a model refused is settled by the protocol's rule, in its own name, and nothing else is."""

    def service(self, target: str, entry: dict) -> mock.Mock:
        service = mock.Mock(review_id="r")
        service.store.get_state.return_value = {"pending_gate": "evidence_human_review", target: {"k": entry}}
        return service

    def decide(self, target: str, entry: dict) -> tuple[bool, mock.Mock]:
        service = self.service(target, entry)
        with mock.patch("kherad.application.automation.open_gate_input",
                        return_value={"target": target, "target_id": "k"}):
            return runner._decide_refused(service, lambda message: None), service

    def test_an_abstract_nobody_judged_goes_on_to_full_text(self) -> None:
        decided, service = self.decide("screening", {"assessment_set_aside": "declined (bio)"})
        self.assertTrue(decided)
        service.submit.assert_called_once_with("k", "include", None, note=runner.RULE_NOTES["screening"])

    def test_a_paper_nobody_judged_is_not_included(self) -> None:
        decided, service = self.decide("fulltext_eligibility", {"assessment_set_aside": "declined (bio)"})
        self.assertTrue(decided)
        service.submit.assert_called_once_with("k", "exclude", "other", note=runner.RULE_NOTES["eligibility"])

    def test_a_record_no_model_refused_is_left_to_a_person(self) -> None:
        decided, service = self.decide("screening", {"agent_decision_a": {"decision": "uncertain"}})
        self.assertFalse(decided)
        service.submit.assert_not_called()

    def test_the_rule_is_never_recorded_as_a_person_or_as_perg(self) -> None:
        self.assertNotEqual(runner.RULE_REVIEWER, runner.REVIEWER)
        self.assertTrue(all("not a judgment" in note for note in runner.RULE_NOTES.values()))


class TheDirectRule(unittest.TestCase):
    """Under the direct condition every abstract goes on and no paper is included, in the rule's own name."""

    def submit(self, target: str, entry: dict) -> mock.Mock:
        service = mock.Mock(review_id="r")
        service.store.get_state.return_value = {"pending_gate": "evidence_human_review", target: {"k": entry}}
        with mock.patch("kherad.application.automation.open_gate_input",
                        return_value={"target": target, "target_id": "k"}):
            self.assertTrue(runner._submit_direct(service))
        return service

    def test_an_abstract_goes_on_whatever_the_agents_said(self) -> None:
        service = self.submit("screening", {"agent_decision_a": {"decision": "exclude"}})
        service.submit.assert_called_once_with("k", "include", None, note=runner.DIRECT_NOTES["screening"])

    def test_a_paper_read_is_not_recorded_as_included(self) -> None:
        service = self.submit("fulltext_eligibility", {"full_text_available": True})
        service.submit.assert_called_once_with("k", "exclude", "other", note=runner.DIRECT_NOTES["eligibility"])

    def test_a_paper_nobody_could_read_is_not_retrieved(self) -> None:
        service = self.submit("fulltext_eligibility", {"full_text_available": False})
        service.submit.assert_called_once_with("k", "not_retrieved", None, note=runner.DIRECT_NOTES["eligibility"])

    def test_the_rule_has_its_own_name(self) -> None:
        self.assertNotIn(runner.DIRECT_REVIEWER, {runner.REVIEWER, runner.RULE_REVIEWER})
        self.assertTrue(all("not a judgment" in note for note in runner.DIRECT_NOTES.values()))


if __name__ == "__main__":
    unittest.main()
