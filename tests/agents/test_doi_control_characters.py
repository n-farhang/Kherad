"""A control character is never part of a DOI, and never part of a record's key.

Traced on a stored review: a record made from an uploaded PDF was keyed
"10.1161/jaha.121.025148\\x08". The PDF's text had a backspace after the DOI;
the DOI patterns stopped only at whitespace and a few marks, so it was read as
part of the DOI, and the record's key carried an invisible character into
every phase, the search tables and the ledger.
"""
from __future__ import annotations

import unittest

from kherad.agents.fulltext.details import document_details, normalise_doi
from kherad.agents.search.identifiers import parse_identifier
from kherad.agents.search.models import BibliographicRecord
from kherad.agents.search.repository import normalize_doi, record_key

DOI = "10.1161/jaha.121.025148"


class AControlCharacterIsNotPartOfADoi(unittest.TestCase):
    def test_a_doi_read_from_document_text_ends_at_a_control_character(self):
        for text in (f"https://doi.org/{DOI}\x08 Journal of the American Heart Association",
                     f"DOI: {DOI}\x08\x0c", f"{DOI}\x00"):
            with self.subTest(text=repr(text)):
                self.assertEqual(document_details(b"", text)["doi"], DOI)

    def test_normalising_a_doi_removes_control_characters(self):
        self.assertEqual(normalise_doi(DOI + "\x08"), DOI)
        self.assertEqual(normalize_doi(DOI + "\x08"), DOI)
        self.assertIsNone(normalize_doi("\x08"))

    def test_a_record_is_never_keyed_with_a_control_character(self):
        record = BibliographicRecord(source="other_method", title="Workers' activity profiles", doi=DOI + "\x08")
        self.assertEqual(record_key(record), DOI)

    def test_a_pasted_identifier_ends_at_a_control_character(self):
        self.assertEqual(parse_identifier(DOI + "\x08"), ("doi", DOI))


if __name__ == "__main__":
    unittest.main()
