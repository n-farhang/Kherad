"""Dates as databases write them, read before they are compared."""
import unittest

from kherad.domain.publication_dates import normalise, outside


class Normalising(unittest.TestCase):
    def test_the_forms_databases_use(self):
        cases = {"2026 Jan 5": "2026-01-05", "2026 Jan": "2026-01", "2026 Jan-Feb": "2026-01",
                 "2025 Winter": "2025", "2026": "2026", "2026-01-05": "2026-01-05", "2026/1/5": "2026-01-05",
                 "2026-03": "2026-03", "2026 Sept 9": "2026-09-09"}
        for raw, expected in cases.items():
            self.assertEqual(normalise(raw), expected, raw)

    def test_no_year_is_no_date(self):
        for raw in (None, "", "in press", "Jan 2026"):
            self.assertIsNone(normalise(raw), raw)


class Outside(unittest.TestCase):
    def test_compared_at_the_coarser_precision(self):
        self.assertFalse(outside("2026 Jan 5", "2026-01-05", "2026-09-04"))
        self.assertTrue(outside("2026 Jan 4", "2026-01-05"))
        self.assertTrue(outside("2026 Sep 5", None, "2026-09-04"))
        self.assertFalse(outside("2026", "2026-01-05", "2026-09-04"))  # the year overlaps the window
        self.assertFalse(outside("2026 Jan", "2026-01-05"))
        self.assertTrue(outside("2025", "2026-01-05"))

    def test_an_unreadable_date_is_kept(self):
        self.assertFalse(outside("in press", "2026"))
        self.assertFalse(outside(None, "2026", "2026"))


if __name__ == "__main__":
    unittest.main()
