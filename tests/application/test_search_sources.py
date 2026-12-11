"""Per-database queries, export import, and honest handling of unreachable databases."""
import json
import unittest
from pathlib import Path

from kherad.agents.search.adapters import (
    AcmDigitalLibraryAdapter,
    IeeeXploreAdapter,
    WebOfScienceAdapter,
    source_status,
)
from kherad.agents.search.importers import detect_format, parse_records
from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.agents.search.planner import build_search_plan
from kherad.application import HumanReviewService
from kherad.infrastructure.store import ReviewStateStore

RIS = """TY  - JOUR
TI  - Machine learning of accelerometer data for chronic disease
AU  - Alvarez, M
AU  - Chen, L
AB  - We applied gradient boosting to wrist accelerometer data
     in 41000 adults.
JO  - Journal of Digital Health
PY  - 2023
DO  - https://doi.org/10.1000/ris.1
ER  -

TY  - JOUR
TI  - Sleep profiles and cardiometabolic risk
AU  - Okafor, B
PY  - 2022
DO  - 10.1000/ris.2
ER  -
"""

BIBTEX = """@article{alvarez2023,
  title = {Machine learning of accelerometer data for chronic disease},
  author = {Alvarez, M and Chen, L},
  journal = {Journal of Digital Health},
  year = {2023},
  doi = {10.1000/ris.1},
  abstract = {Gradient boosting on wrist accelerometer data.}
}
"""

SCOPUS_CSV = (
    'Authors,Title,Year,Source title,DOI,Abstract,EID\n'
    '"Alvarez M., Chen L.","Machine learning of accelerometer data for chronic disease",2023,'
    '"Journal of Digital Health",10.1000/ris.1,"Gradient boosting on wrist accelerometer data.",2-s2.0-1\n'
    '"Singh R.","Actigraphy in mice",2021,"Lab Animal Science",10.1000/csv.2,"Animal study.",2-s2.0-2\n'
)

#: Repository files the suite reads, anchored to this file rather than to
#: the working directory, so the suite runs from anywhere.
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


class ImporterTests(unittest.TestCase):
    def test_ris_including_wrapped_lines_and_doi_normalisation(self):
        records, fmt = parse_records(RIS, "web_of_science")
        self.assertEqual(fmt, "ris")
        self.assertEqual(len(records), 2)
        first = records[0]
        self.assertEqual(first.doi, "10.1000/ris.1")
        self.assertEqual(first.authors, ["Alvarez, M", "Chen, L"])
        self.assertEqual(first.publication_date, "2023")
        self.assertIn("41000 adults", first.abstract)  # continuation line was joined
        self.assertEqual(first.source, "web_of_science")

    def test_bibtex_and_csv_produce_the_same_identity(self):
        bib, _ = parse_records(BIBTEX, "acm_dl")
        csv_records, fmt = parse_records(SCOPUS_CSV, "scopus")
        self.assertEqual(fmt, "delimited")
        self.assertEqual(bib[0].doi, csv_records[0].doi)
        self.assertEqual(csv_records[0].identifiers["accession"], "2-s2.0-1")
        self.assertEqual(len(csv_records), 2)

    def test_bibtex_entries_on_a_single_line_are_read(self):
        one_line = ('@inproceedings{smith2023, title = {Deep learning on wrist accelerometry}, '
                    'author = {Smith, A and Patel, R}, booktitle = {ACM IMWUT}, year = {2023}, '
                    'doi = {10.1145/3579990}, abstract = {Deep models on actigraphy.} }')
        records, fmt = parse_records(one_line, "acm_dl")
        self.assertEqual(fmt, "bibtex")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].doi, "10.1145/3579990")
        self.assertEqual(records[0].authors, ["Smith, A", "Patel, R"])
        self.assertEqual(records[0].journal, "ACM IMWUT")

    def test_an_exports_markup_is_taken_out_and_its_entities_resolved(self):
        # As IEEE and Scopus write them: entities in a title, an abstract in <p>, <sup> and <sub>.
        csv_text = ('Document Title,Abstract,Publication Title,DOI\n'
                    '"Monitoring &#x2013; AI&#x2010;Powered Sensors","<p>CO<sub>2</sub> fell by 10<sup>3</sup>; '
                    'p < 0.05 &amp; AUC 0.9.</p>","Health &amp; Care",10.1/x\n')
        (record,), _ = parse_records(csv_text, "ieee_xplore", "csv")
        self.assertEqual(record.title, "Monitoring – AI‐Powered Sensors")
        self.assertEqual(record.abstract, "CO2 fell by 103; p < 0.05 & AUC 0.9.", "a '<' that is not a tag stays")
        self.assertEqual(record.journal, "Health & Care")

    def test_bibtex_escapes_are_read_as_the_characters_they_stand_for(self):
        bib = '@article{k, title={Sleep {and} mood}, abstract={Accuracy was 95\\% at \\$10 \\& more}, doi={10.1/y}}'
        (record,), _ = parse_records(bib, "acm_dl")
        self.assertEqual(record.abstract, "Accuracy was 95% at $10 & more")

    def test_format_detection_and_empty_input(self):
        self.assertEqual(detect_format(RIS), "ris")
        self.assertEqual(detect_format(BIBTEX), "bibtex")
        self.assertEqual(detect_format(SCOPUS_CSV), "delimited")
        self.assertEqual(detect_format("anything", "export.bib"), "bibtex")
        with self.assertRaises(ValueError):
            parse_records("   ", "acm_dl")
        with self.assertRaises(ValueError):
            parse_records("nothing parseable here", "acm_dl", "ris")


class SourceReachabilityTests(unittest.TestCase):
    def test_databases_without_an_api_say_so_and_point_to_import(self):
        for adapter in (AcmDigitalLibraryAdapter(), WebOfScienceAdapter()):
            with self.assertRaises(RuntimeError) as caught:
                adapter.search("anything")
            self.assertIn("import", str(caught.exception))
        with self.assertRaises(RuntimeError) as caught:
            IeeeXploreAdapter(api_key=None).search("anything")
        self.assertIn("IEEE_API_KEY", str(caught.exception))

    def test_status_reports_readiness_not_optimism(self):
        self.assertTrue(source_status("pubmed")["ready"])
        self.assertFalse(source_status("acm_dl")["ready"])
        self.assertFalse(source_status("acm_dl")["live"])
        ieee = source_status("ieee_xplore")
        self.assertTrue(ieee["live"])
        self.assertEqual(ieee["ready"], bool(__import__("os").environ.get("IEEE_API_KEY")))


class PerDatabaseQueryTests(unittest.TestCase):
    def test_each_database_keeps_its_own_verbatim_query(self):
        strategy = {"database_queries": {"pubmed": '"a"[Title/Abstract]', "scopus": 'TITLE-ABS("a")'}}
        plan = build_search_plan("q", strategy, ["pubmed", "scopus"])
        self.assertEqual(plan.query_for("pubmed"), '"a"[Title/Abstract]')
        self.assertEqual(plan.query_for("scopus"), 'TITLE-ABS("a")')
        self.assertIn("verbatim", plan.rationale)

    def test_sources_without_an_explicit_query_fall_back_to_concepts(self):
        plan = build_search_plan("q", {"concepts": {"a": ["x"], "b": ["y"]},
                                       "database_queries": {"pubmed": "P"}}, ["pubmed", "openalex"])
        self.assertEqual(plan.query_for("pubmed"), "P")
        self.assertEqual(plan.query_for("openalex"), "(x) AND (y)")

    def test_shipped_protocol_queries_are_wired_per_database(self):
        config = json.loads((EXAMPLES / "readmission_ml_review.json").read_text())
        plan = build_search_plan(config["research_question"], config["search_strategy"], config["search_sources"])
        for source in config["search_sources"]:
            self.assertEqual(plan.query_for(source), config["search_strategy"]["database_queries"][source])
        self.assertIn("[Title/Abstract]", plan.query_for("pubmed"))
        self.assertNotIn("[", plan.query_for("openalex"))  # OpenAlex has no field tags
        self.assertEqual(len({plan.query_for(s) for s in config["search_sources"]}), 2)


class FlakyAdapter:
    name = "openalex"

    def search(self, query, *, page=1, page_size=100):
        raise RuntimeError("service unavailable")


class WorkingAdapter:
    name = "pubmed"

    def search(self, query, *, page=1, page_size=100):
        return SearchPage([BibliographicRecord("A live record", "pubmed", doi="10.1000/live.1")], 1, page, page_size, None)


class ImportServiceTests(unittest.TestCase):
    def setUp(self):
        self.store = ReviewStateStore(":memory:")
        self.store.create("imp", 1, {
            "status": "running", "records": {}, "prisma": {},
            "review_config": {"search_sources": ["acm_dl", "pubmed"], "research_question": "q",
                              "search_strategy": {"database_queries": {"acm_dl": 'Title:("x")', "pubmed": "x[tiab]"},
                                                  "searched_on": {"acm_dl": "2024-12-17"}}},
        })
        self.service = HumanReviewService(self.store, "imp", "reviewer",
                                          adapters={"pubmed": WorkingAdapter(), "openalex": FlakyAdapter()})

    def test_import_records_the_query_source_and_date(self):
        result = self.service.import_records({"source": "acm_dl", "content": RIS, "filename": "acm.ris",
                                              "searched_at": "2024-12-17"})
        self.assertEqual(result["parsed"], 2)
        self.assertEqual(result["new_records"], 2)
        state = self.store.get_state("imp")
        self.assertEqual(len(state["records"]), 2)
        self.assertEqual(state["prisma"]["records_identified"], 2)
        entry = state["search_history"][-1]
        self.assertEqual(entry["method"], "file_import")
        self.assertEqual(entry["source"], "acm_dl")
        self.assertEqual(entry["query"], 'Title:("x")')  # taken from the protocol
        self.assertEqual(entry["searched_at"], "2024-12-17")
        event = self.store.events("imp")[-1]
        self.assertEqual(event["action"], "records_imported")
        self.assertIn("acm_dl", event["source_references_json"])

    def test_import_refuses_when_no_query_is_known(self):
        with self.assertRaises(ValueError):
            self.service.import_records({"source": "embase", "content": RIS})

    def test_import_is_deduplicated_against_searched_records(self):
        self.service.import_records({"source": "acm_dl", "content": RIS})
        again = self.service.import_records({"source": "web_of_science", "content": RIS, "query": "TS=(x)"})
        self.assertEqual(again["parsed"], 2)
        self.assertEqual(again["new_records"], 0)  # same DOIs, already held
        state = self.store.get_state("imp")
        self.assertEqual(state["prisma"]["unique_records"], 2)
        self.assertEqual(state["prisma"]["records_identified"], 4)
        self.assertEqual(state["prisma"]["duplicate_occurrences"], 2)

    def test_one_unreachable_database_does_not_discard_the_others(self):
        result = self.service.search_metadata({"sources": ["pubmed", "openalex"], "query": "x"})
        self.assertEqual([item["source"] for item in result["per_source"]], ["pubmed"])
        self.assertEqual(result["failures"][0]["source"], "openalex")
        self.assertEqual(result["new_records"], 1)
        state = self.store.get_state("imp")
        self.assertEqual(state["searched_sources"], ["pubmed"])  # openalex is not claimed as searched

    def test_search_uses_the_protocol_query_for_each_database(self):
        self.service.search_metadata({"sources": ["pubmed"]})
        self.assertEqual(self.store.get_state("imp")["search_history"][-1]["query"], "x[tiab]")

    def test_sources_view_exposes_query_and_reachability(self):
        rows = {row["name"]: row for row in self.service.sources()["sources"]}
        self.assertEqual(rows["acm_dl"]["query"], 'Title:("x")')
        self.assertFalse(rows["acm_dl"]["live"])
        self.assertTrue(rows["pubmed"]["ready"])
        self.assertEqual(rows["acm_dl"]["protocol_date"], "2024-12-17")


if __name__ == "__main__":
    unittest.main()


class PubMedIdentifierTests(unittest.TestCase):
    """A PubMed hit must carry the identifier the rest of the system dedupes on."""

    ESUMMARY = {
        "title": "Accelerometer-derived sleep and incident type 2 diabetes",
        "fulljournalname": "The Analyst",
        "pubdate": "2026 Aug 29",
        "elocationid": "doi: 10.1039/d5an90058a",
        "authors": [{"name": "Kamel AH", "authtype": "Author"},
                    {"name": "Abd-Rabboh HSM", "authtype": "Author"}],
        "articleids": [{"idtype": "pubmed", "value": "40889167"},
                       {"idtype": "doi", "value": "10.1039/d5an90058a"},
                       {"idtype": "pmc", "value": "PMC123456"}],
    }

    def test_it_extracts_the_doi_authors_and_pmcid(self):
        from kherad.agents.search.adapters import pubmed_record
        record = pubmed_record("40889167", self.ESUMMARY)
        self.assertEqual(record.doi, "10.1039/d5an90058a")
        self.assertEqual(record.pmid, "40889167")
        self.assertEqual(record.identifiers["pmcid"], "PMC123456")
        self.assertEqual(len(record.authors), 2)
        self.assertEqual(record.journal, "The Analyst")

    def test_the_same_paper_from_two_databases_collapses(self):
        from kherad.agents.search.adapters import pubmed_record
        from kherad.agents.search.repository import record_key
        from_pubmed = pubmed_record("40889167", self.ESUMMARY)
        from_export = BibliographicRecord(title="Accelerometer-derived sleep and incident type 2 diabetes",
                                          source="web_of_science", doi="https://doi.org/10.1039/D5AN90058A")
        self.assertEqual(record_key(from_pubmed), record_key(from_export),
                         "the same study would be identified, counted and screened twice")

    def test_a_record_with_no_doi_still_keys_on_its_pmid(self):
        from kherad.agents.search.adapters import pubmed_record
        from kherad.agents.search.repository import record_key
        record = pubmed_record("40889167", {"title": "No DOI here",
                                            "articleids": [{"idtype": "pubmed", "value": "40889167"}]})
        self.assertIsNone(record.doi)
        self.assertIn("40889167", record_key(record))


class UnreachableDatabaseTests(unittest.TestCase):
    """A database that cannot be searched here must not be able to stop a review."""

    def _tool(self):
        from kherad.agents.search.adapters import ScopusAdapter
        from kherad.agents.search.repository import SearchRepository
        from kherad.agents.search.tool import ScholarlySearchTool
        from kherad.infrastructure.store import ReviewStateStore
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        return ScholarlySearchTool({"scopus": ScopusAdapter(api_key=None)}, SearchRepository(store.connection))

    def test_a_key_gated_source_is_skipped_not_failed(self):
        from kherad.domain.contracts import Action
        observation = self._tool().execute({}, Action("search", "scholarly_search",
                                                      {"source": "scopus", "query": "x"}))
        self.assertTrue(observation.success, "an absent API key blocked the review")
        self.assertTrue(observation.result["skipped"])
        self.assertIn("scopus", observation.result["state_update"]["search_unavailable"])
        self.assertIn("import", observation.uncertainty)

    def test_it_is_not_recorded_as_a_database_that_was_searched(self):
        from kherad.domain.contracts import Action
        update = self._tool().execute({}, Action("search", "scholarly_search",
                                                 {"source": "scopus", "query": "x"})).result["state_update"]
        self.assertNotIn("searched_sources", update,
                         "an unsearched database would be disclosed as searched")

    def test_an_injected_adapter_is_trusted_rather_than_second_guessed(self):
        from kherad.agents.search.repository import SearchRepository
        from kherad.agents.search.tool import ScholarlySearchTool
        from kherad.domain.contracts import Action
        from kherad.infrastructure.store import ReviewStateStore

        class Offline:
            name = "scopus"

            def search(self, query, *, page=1, page_size=100):
                return SearchPage([BibliographicRecord("A paper", "scopus", doi="10.1/x")], 1, page, page_size)

        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        tool = ScholarlySearchTool({"scopus": Offline()}, SearchRepository(store.connection))
        result = tool.execute({}, Action("search", "scholarly_search", {"source": "scopus", "query": "x"})).result
        self.assertEqual(result["retrieved"], 1, "a deliberately injected adapter was skipped")

    def test_the_planner_only_selects_databases_it_can_reach(self):
        import json

        from kherad.application.composition import build_default_orchestrator
        from kherad.infrastructure.store import ReviewStateStore
        config = json.loads((EXAMPLES / "readmission_ml_review.json").read_text())
        config["search_sources"] += ["scopus", "acm_dl"]  # listed, but import-only or keyless here
        store = ReviewStateStore(":memory:")
        self.addCleanup(store.close)
        store.create("r", 1, {"status": "running", "records": {}, "review_config": config})
        orchestrator = build_default_orchestrator("r", store)
        agent = orchestrator.planner.delegates.get("search")
        if agent is not None:  # only wired when at least one source is reachable
            self.assertNotIn("scopus", agent.plan.selected_sources)
            self.assertNotIn("acm_dl", agent.plan.selected_sources)
            self.assertIn("pubmed", agent.plan.selected_sources)
