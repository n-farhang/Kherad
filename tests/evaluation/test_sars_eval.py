"""The SARS evaluation is the Marburg script pointed at a fourth split, with the Lassa criteria renamed."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from tests.support.evaluation_scripts import load

ROOT = Path(__file__).resolve().parents[2]


sars = load("sars_eval")
LASSA = json.loads((ROOT / "examples" / "lassa_eval_protocol.json").read_text(encoding="utf-8"))
SARS = json.loads(sars.PROTOCOL.read_text(encoding="utf-8"))
#: What a review of another pathogen is told in its own words: its title, its question, and where the rest came from.
OWN_WORDS = {"title", "research_question", "_source"}
NAME = "Severe acute respiratory syndrome coronavirus (SARS-CoV, SARS-CoV-1)"


class Criteria(unittest.TestCase):
    def test_the_criteria_are_the_lassa_ones_with_the_pathogen_renamed(self) -> None:
        self.assertEqual(list(SARS), list(LASSA))
        for key in LASSA:
            if key in OWN_WORDS:
                continue
            renamed = json.dumps(LASSA[key]).replace("Lassa fever or Lassa virus", NAME)
            self.assertEqual(json.dumps(SARS[key]), renamed, key)

    def test_nothing_the_review_is_told_names_another_pathogen(self) -> None:
        told = json.dumps({key: value for key, value in SARS.items() if key != "_source"})
        self.assertNotIn("Lassa", told)
        self.assertNotIn("Marburg", told)
        self.assertNotIn("Nipah", told)
        self.assertIn(NAME, SARS["inclusion_criteria"][0])
        self.assertIn(NAME, SARS["exclusion_criteria"][0])


class Place(unittest.TestCase):
    def test_nothing_is_kept_where_another_evaluation_keeps_it(self) -> None:
        base = sars.base
        self.assertNotIn(sars.OUT, {base.OUT, base.dataset.OUT})
        self.assertEqual(sars.PLACE["OUT"], sars.OUT)
        self.assertEqual(sars.PLACE["SUPPLIED"].parent, sars.OUT)
        self.assertNotEqual(sars.PROTOCOL, base.PROTOCOL)
        self.assertEqual(sars.PLACE["SPLIT"], "sars")
        self.assertEqual(sorted(sars.PLACE["EXTRACTIONS"]), ["model", "parameter"])
        self.assertTrue(all("SARS" in config for config in sars.PLACE["EXTRACTIONS"].values()))

    def test_the_marburg_script_is_pointed_at_sars(self) -> None:
        base = sars.base
        with mock.patch.multiple(base, OUT=base.OUT, PROTOCOL=base.PROTOCOL, PLACE=base.PLACE, PUBLISHED=base.PUBLISHED):
            sars.point_at_sars()
            self.assertEqual((base.OUT, base.PROTOCOL, base.PLACE), (sars.OUT, sars.PROTOCOL, sars.PLACE))
            self.assertEqual(base.PUBLISHED["two_stage"]["gpt-oss-120b"], 0.76)
        self.assertNotEqual(base.OUT, sars.OUT)

    def test_the_published_scores_cover_the_four_conditions(self) -> None:
        self.assertEqual(sorted(sars.PUBLISHED), sorted(sars.base.PUBLISHED))


if __name__ == "__main__":
    unittest.main()
