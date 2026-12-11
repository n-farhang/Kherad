"""The screening reference set: one paper once, sampled reproducibly, labelled blind, exported with its weights."""
from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from tests.support.evaluation_scripts import load

reference = load("screening_reference")


def entry(title: str, votes: tuple[str, str, str], decision: str | None, abstract: str = "An abstract.",
          doi: str | None = None) -> dict:
    return {"record_snapshot": {"title": title, "abstract": abstract, "doi": doi},
            **{slot: {"decision": vote} for slot, vote in zip(reference.SLOTS, votes)},
            "automated_final_decision": {"decision": decision} if decision else None}


STATES = {
    "review-b": {"screening": {
        "10.1/a": entry("Paper A", ("uncertain",) * 3, "include", doi="10.1/A"),
        "k-split": entry("Split paper", ("exclude", "uncertain", "uncertain"), "include"),
        "k-noabs": entry("No abstract", ("uncertain",) * 3, "include", abstract=""),
        **{f"k-ex{n}": entry(f"Excluded {n}", ("exclude",) * 3, "exclude") for n in range(6)}},
        "fulltext_eligibility": {"10.1/a": {"automated_final_decision": {"decision": "include"}}}},
    "review-a": {"screening": {
        "k-dup": entry("Paper  A", ("exclude",) * 3, "exclude", doi="10.1/a"),
        "k-mixed": entry("Mixed paper", ("exclude", "exclude", "uncertain"), "exclude")}},
}


class TheFrameAndTheDraw(unittest.TestCase):
    def test_one_paper_once_with_what_every_review_did_and_no_record_without_an_abstract(self):
        papers = reference.frame(STATES)
        self.assertNotIn("title:no abstract", papers)
        paper = papers["doi:10.1/a"]
        self.assertEqual([seen["review"] for seen in paper["seen"]], ["review-a", "review-b"])
        self.assertEqual(reference.stratum(paper), "S1_fulltext_included")
        self.assertEqual(reference.stratum(papers["title:split paper"]), "S2_passed_screening")
        self.assertEqual(reference.stratum(papers["title:mixed paper"]), "S3_split_vote")
        self.assertEqual(reference.stratum(papers["title:excluded 0"]), "S4_excluded_unanimously")

    def test_the_draw_is_reproducible_takes_every_full_text_include_and_says_its_weights(self):
        sizes = {"S1_fulltext_included": None, "S2_passed_screening": 5, "S3_split_vote": 5,
                 "S4_excluded_unanimously": 2}
        first, design = reference.draw(reference.frame(STATES), sizes, seed=7)
        again, _ = reference.draw(reference.frame(STATES), sizes, seed=7)
        self.assertEqual([item["identity"] for item in first], [item["identity"] for item in again])
        self.assertEqual(design["S4_excluded_unanimously"], {"population": 6, "sampled": 2, "weight": 3.0})
        self.assertEqual(design["S1_fulltext_included"]["sampled"], 1)
        self.assertEqual(len(first), 1 + 1 + 1 + 2)


class BuiltLabelledExported(unittest.TestCase):
    """Through the workspace: the labeller sees no agent, votes, and the export has the vote and its weight."""

    def test_a_vote_cast_in_the_blind_reference_review_is_exported_with_its_stratum(self):
        from kherad.application.registry import ReviewRegistry
        from kherad.application.service import reviewers
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reviews, out = root / "reviews", root / "reference"
            sources, protocol_from = ("review-1", "review-2", "review-3"), "review-3"
            source = reviews / protocol_from
            source.mkdir(parents=True)
            protocol = {"review_config": {"research_question": "q", "search_sources": ["pubmed"]},
                        "inclusion_criteria": ["Adults"], "exclusion_criteria": ["Animals"]}
            # The two test reviews stand in for the first two sources, in the same order.
            named = dict(zip(sources, (STATES["review-a"], STATES["review-b"])))
            states = {name: {**named.get(name, {}), **protocol} for name in sources}
            for name, state in states.items():
                (reviews / name).mkdir(parents=True, exist_ok=True)
                with sqlite3.connect(reviews / name / "review.sqlite3") as db:
                    db.execute("CREATE TABLE reviews (state_json TEXT)")
                    db.execute("INSERT INTO reviews VALUES (?)", (json.dumps(state),))
            saved = reference.REVIEWS, reference.OUT, reference.SIZES, reference.SOURCES, reference.PROTOCOL_FROM
            reference.REVIEWS, reference.OUT = reviews, out
            reference.SOURCES, reference.PROTOCOL_FROM = sources, protocol_from
            reference.SIZES = {"S1_fulltext_included": None, "S2_passed_screening": None,
                               "S3_split_vote": None, "S4_excluded_unanimously": 3}
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    reference.build("labeller")
                service = ReviewRegistry(data_dir=reviews, reviewer="labeller").service(reference.REFERENCE_ID)
                queue = service.queue("screening")
                self.assertTrue(queue["multi_reviewer"])
                self.assertEqual(len(queue["items"]), 6)
                self.assertTrue(all(item["review"]["agent_decision_a"] is None for item in queue["items"]))
                self.assertNotIn("stratum", json.dumps(queue["items"]))
                reviewers.vote(service, "k-dup", "include", note="clearly in")
                with contextlib.redirect_stdout(io.StringIO()):
                    reference.export()
                labels = json.loads((out / "labels.json").read_text())
                row = next(item for item in labels["items"] if item["record_key"] == "k-dup")
                self.assertEqual((row["stratum"], row["labels"]["labeller"]["decision"]),
                                 ("S1_fulltext_included", "include"))
                # One labeller's vote is not yet a reference label.
                self.assertIsNone(row["reference"])
                self.assertEqual(json.loads((out / "known_relevant.json").read_text()), [])
                # The decision of record, as the vote path writes it once both agree.
                entry = dict(service._state()["screening"]["k-dup"])
                entry["human_final_decision"] = {"decision": "include", "how": "reviewer_consensus",
                                                 "reviewer": "labeller, reviewer-2"}
                service.store.record_event(reference.REFERENCE_ID, event_id="agreed", action="human_decision_applied",
                                           state_update={"screening": {"k-dup": entry}})
                with contextlib.redirect_stdout(io.StringIO()):
                    reference.export()
                labels = json.loads((out / "labels.json").read_text())
                row = next(item for item in labels["items"] if item["record_key"] == "k-dup")
                self.assertEqual(row["reference"], {"decision": "include", "how": "reviewer_consensus", "reason": None})
                self.assertEqual(list(row["labels"]), ["labeller"])
                # The copy kept is the first review's, in review-id order.
                self.assertEqual(json.loads((out / "known_relevant.json").read_text())[0]["doi"], "10.1/a")
                with self.assertRaises(SystemExit):
                    reference.build("labeller")
            finally:
                reference.REVIEWS, reference.OUT, reference.SIZES, reference.SOURCES, reference.PROTOCOL_FROM = saved


if __name__ == "__main__":
    unittest.main()
