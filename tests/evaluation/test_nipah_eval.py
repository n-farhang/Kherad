"""The Nipah evaluation is the Marburg script pointed at a third split, with the Lassa criteria renamed."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest import mock

from tests.support.evaluation_scripts import load

ROOT = Path(__file__).resolve().parents[2]


nipah = load("nipah_eval")
LASSA = json.loads((ROOT / "examples" / "lassa_eval_protocol.json").read_text(encoding="utf-8"))
NIPAH = json.loads(nipah.PROTOCOL.read_text(encoding="utf-8"))
#: What a review of another pathogen is told in its own words: its title, its question, and where the rest came from.
OWN_WORDS = {"title", "research_question", "_source"}
NAME = "Nipah virus or Hendra virus (henipaviruses)"


class Criteria(unittest.TestCase):
    def test_the_criteria_are_the_lassa_ones_with_the_pathogen_renamed(self) -> None:
        self.assertEqual(list(NIPAH), list(LASSA))
        for key in LASSA:
            if key in OWN_WORDS:
                continue
            renamed = json.dumps(LASSA[key]).replace("Lassa fever or Lassa virus", NAME)
            self.assertEqual(json.dumps(NIPAH[key]), renamed, key)

    def test_nothing_the_review_is_told_names_another_pathogen(self) -> None:
        told = json.dumps({key: value for key, value in NIPAH.items() if key != "_source"})
        self.assertNotIn("Lassa", told)
        self.assertNotIn("Marburg", told)
        self.assertIn(NAME, NIPAH["inclusion_criteria"][0])
        self.assertIn(NAME, NIPAH["exclusion_criteria"][0])


class Place(unittest.TestCase):
    def test_nothing_is_kept_where_another_evaluation_keeps_it(self) -> None:
        base = nipah.base
        self.assertNotIn(nipah.OUT, {base.OUT, base.dataset.OUT})
        self.assertEqual(nipah.PLACE["OUT"], nipah.OUT)
        self.assertEqual(nipah.PLACE["SUPPLIED"].parent, nipah.OUT)
        self.assertNotEqual(nipah.PROTOCOL, base.PROTOCOL)
        self.assertEqual(nipah.PLACE["SPLIT"], "nipah")
        self.assertEqual(nipah.PLACE["EXTRACTIONS"], {})

    def test_the_marburg_script_is_pointed_at_nipah(self) -> None:
        base = nipah.base
        with mock.patch.multiple(base, OUT=base.OUT, PROTOCOL=base.PROTOCOL, PLACE=base.PLACE, PUBLISHED=base.PUBLISHED):
            nipah.point_at_nipah()
            self.assertEqual((base.OUT, base.PROTOCOL, base.PLACE), (nipah.OUT, nipah.PROTOCOL, nipah.PLACE))
            self.assertEqual(base.PUBLISHED["two_stage"]["gpt-oss-120b"], 0.85)
        self.assertNotEqual(base.OUT, nipah.OUT)

    def test_the_published_scores_cover_the_four_conditions(self) -> None:
        self.assertEqual(sorted(nipah.PUBLISHED), sorted(nipah.base.PUBLISHED))


if __name__ == "__main__":
    unittest.main()
