"""The Marburg evaluation is the Lassa one pointed at another split: what differs, and that nothing else does.

No model, no network, and nothing here reads a downloaded file.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests.support.evaluation_scripts import load

ROOT = Path(__file__).resolve().parents[2]


marburg = load("marburg_eval")
lassa_runner = load("lassa_run")
dataset = marburg.dataset
LASSA = json.loads((ROOT / "examples" / "lassa_eval_protocol.json").read_text(encoding="utf-8"))
MARBURG = json.loads(marburg.PROTOCOL.read_text(encoding="utf-8"))
#: What a review of another pathogen is told in its own words: its title, its question, and where the rest came from.
OWN_WORDS = {"title", "research_question", "_source"}


class Criteria(unittest.TestCase):
    def test_the_criteria_are_the_lassa_ones_with_the_pathogen_renamed(self) -> None:
        self.assertEqual(list(MARBURG), list(LASSA))
        for key in LASSA:
            if key in OWN_WORDS:
                continue
            renamed = json.dumps(LASSA[key]).replace("Lassa fever or Lassa virus", "Marburg virus")
            self.assertEqual(json.dumps(MARBURG[key]), renamed, key)

    def test_nothing_the_review_is_told_names_the_other_pathogen(self) -> None:
        told = {key: value for key, value in MARBURG.items() if key != "_source"}
        self.assertNotIn("Lassa", json.dumps(told))
        self.assertIn("Marburg virus", MARBURG["inclusion_criteria"][0])
        self.assertIn("Marburg virus", MARBURG["exclusion_criteria"][0])

    def test_every_model_slot_is_the_local_model(self) -> None:
        policy = MARBURG["screening_policy"]
        named = [*policy["models"], *policy["eligibility_models"], policy["extraction_model"],
                 policy["risk_bias_model"], policy["synthesis_model"]]
        self.assertEqual(set(named), {"muse-glimmer-spec:latest"})


class Place(unittest.TestCase):
    def test_nothing_is_kept_where_the_lassa_evaluation_keeps_it(self) -> None:
        lassa_out = lassa_runner.dataset.OUT
        self.assertNotEqual(marburg.OUT, lassa_out)
        self.assertEqual(marburg.PLACE["OUT"], marburg.OUT)
        self.assertEqual(marburg.PLACE["SUPPLIED"].parent, marburg.OUT)
        self.assertNotEqual(marburg.PROTOCOL, lassa_runner.PROTOCOL)

    def test_no_extraction_table_is_fetched_because_the_dataset_has_none(self) -> None:
        self.assertEqual(marburg.PLACE["SPLIT"], "marburg")
        self.assertEqual(marburg.PLACE["EXTRACTIONS"], {})

    def test_the_three_scripts_are_pointed_at_the_marburg_evaluation_together(self) -> None:
        dataset = marburg.dataset
        from agentslr import lassa_run, lassa_score
        before = {name: getattr(dataset, name) for name in marburg.PLACE}
        with mock.patch.multiple(dataset, **before), \
                mock.patch.multiple(lassa_run, REVIEWS=lassa_run.REVIEWS, PROTOCOL=lassa_run.PROTOCOL), \
                mock.patch.multiple(lassa_score, REVIEWS=lassa_score.REVIEWS, RUNS=lassa_score.RUNS,
                                    PUBLISHED=lassa_score.PUBLISHED):
            scripts = marburg.point_at_marburg()
            self.assertEqual(sorted(scripts), sorted(marburg.COMMANDS))
            self.assertEqual(dataset.SPLIT, "marburg")
            self.assertEqual(scripts["run"].REVIEWS, marburg.OUT / "reviews")
            self.assertEqual(scripts["score"].REVIEWS, scripts["run"].REVIEWS)
            self.assertEqual(scripts["score"].RUNS, marburg.OUT / "runs")
            self.assertEqual(scripts["run"].PROTOCOL, marburg.PROTOCOL)
            self.assertEqual(scripts["score"].PUBLISHED, marburg.PUBLISHED)
        self.assertEqual({name: getattr(dataset, name) for name in marburg.PLACE}, before)

    def test_an_import_says_which_split_it_came_from(self) -> None:
        record = {"doi": "10.1000/marburg.1", "title": "Marburg virus disease in a mining town", "authors": "Ada Obi",
                  "journal": "J Filoviruses", "year": 2001.0, "abstract": "An outbreak of Marburg virus disease.",
                  "query": "", "perg_abstract_result": "INCLUDE", "perg_fulltext_result": "INCLUDE"}
        sample = {"sample": "test", "seed": 1, "design": {}, "records": [record]}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lassa_runner.dataset, "SPLIT", "marburg"), \
                mock.patch.object(lassa_runner, "PROTOCOL", marburg.PROTOCOL):
            service = lassa_runner.create(lassa_runner.registry(Path(folder)), "named", sample, "ai", None)
            state = service.store.get_state(service.review_id)
        imported = json.dumps(state)
        self.assertIn("AgentSLR Marburg split", imported)
        self.assertNotIn("Lassa", imported)


class SuppliedCopies(unittest.TestCase):
    """A run scored with the reviewer's copies: only what it sought and did not get is read from the other run."""

    RUN = {"screening": {"a": {"x": 1}, "b": {"x": 1}, "c": {"x": 1}, "d": {"x": 1}},
           "retrieval": {"a": {"available": True}, "b": {"available": False}, "d": {"available": False}},
           "fulltext_eligibility": {"a": {"who": "run"}, "b": {"who": "run, not retrieved"}}}
    COPIES = {"retrieval": {"a": {"available": True, "from": "copy"}, "b": {"available": True, "from": "copy"},
                            "c": {"available": True, "from": "copy"}, "d": {"available": False}},
              "fulltext_eligibility": {"a": {"who": "copy"}, "b": {"who": "copy"}, "c": {"who": "copy"}}}

    def test_a_report_sought_and_not_obtained_takes_the_reading_of_its_copy(self) -> None:
        merged, given = marburg.with_copies(self.RUN, self.COPIES)
        self.assertEqual(given, ["b"])
        self.assertEqual(merged["retrieval"]["b"], {"available": True, "from": "copy"})
        self.assertEqual(merged["fulltext_eligibility"]["b"], {"who": "copy"})

    def test_a_report_the_run_read_keeps_its_own_reading(self) -> None:
        merged, _ = marburg.with_copies(self.RUN, self.COPIES)
        self.assertEqual(merged["fulltext_eligibility"]["a"], {"who": "run"})
        self.assertEqual(merged["retrieval"]["a"], {"available": True})

    def test_a_record_the_run_did_not_send_on_is_not_given_a_reading(self) -> None:
        merged, _ = marburg.with_copies(self.RUN, self.COPIES)
        self.assertNotIn("c", merged["retrieval"])
        self.assertNotIn("c", merged["fulltext_eligibility"])

    def test_a_report_with_no_copy_stays_not_retrieved_and_the_run_is_not_written(self) -> None:
        before = json.dumps(self.RUN, sort_keys=True)
        merged, _ = marburg.with_copies(self.RUN, self.COPIES)
        self.assertEqual(merged["retrieval"]["d"], {"available": False})
        self.assertEqual(json.dumps(self.RUN, sort_keys=True), before)

    def test_a_copy_that_is_another_paper_gives_no_reading(self) -> None:
        copies = {"retrieval": {"b": {"available": True, "identity": {"status": "mismatch"}},
                                "d": {"available": True, "identity": {"status": "confirmed"}}},
                  "fulltext_eligibility": {"b": {"who": "copy"}, "d": {"who": "copy"}}}
        merged, given = marburg.with_copies(self.RUN, copies)
        self.assertEqual(given, ["d"])
        self.assertEqual(merged["retrieval"]["b"], {"available": False})
        self.assertEqual(merged["fulltext_eligibility"]["b"], {"who": "run, not retrieved"})

    def test_two_runs_that_read_copies_are_read_as_one(self) -> None:
        other = {"retrieval": {"d": {"available": True, "from": "second"}}, "fulltext_eligibility": {"d": {"who": "second"}}}
        merged, given = marburg.with_copies(self.RUN, marburg.together([self.COPIES, other]))
        self.assertEqual(given, ["b", "d"])
        self.assertEqual(merged["fulltext_eligibility"]["d"], {"who": "second"})
        self.assertEqual(merged["fulltext_eligibility"]["b"], {"who": "copy"})

    def test_the_copies_of_records_excluded_at_abstract_are_a_sample_of_their_own(self) -> None:
        records = [{"doi": f"10.1/{stratum}", "stratum": stratum, "title": stratum}
                   for stratum in (dataset.FULLTEXT_INCLUDED, dataset.ABSTRACT_ONLY, dataset.EXCLUDED)]
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(dataset, "SUPPLIED", Path(folder)), \
                mock.patch.object(dataset, "draw", lambda rows, sizes, seed: (rows, {})):
            for record in records:
                (Path(folder) / f"{dataset.supplied_name(record['doi'])}.pdf").write_bytes(b"")
            included, _ = dataset.with_copy_of(records)
            excluded, design = dataset.with_copy_of(records, excluded=True)
        self.assertEqual([r["stratum"] for r in included], [dataset.FULLTEXT_INCLUDED, dataset.ABSTRACT_ONLY])
        self.assertEqual([r["stratum"] for r in excluded], [dataset.EXCLUDED])
        self.assertEqual(design, {dataset.EXCLUDED: {"population": 1, "sampled": 1, "weight": 1.0}})


class Published(unittest.TestCase):
    def test_each_strategy_has_the_score_it_is_read_against(self) -> None:
        self.assertEqual(set(marburg.PUBLISHED), {"screening", "fulltext_expert_conditioned", "two_stage",
                                                  "direct_fulltext"})
        for scores in marburg.PUBLISHED.values():
            self.assertIn("gpt-oss-120b", scores)
            self.assertTrue(all(0.0 < value < 1.0 for value in scores.values()))


if __name__ == "__main__":
    unittest.main()
