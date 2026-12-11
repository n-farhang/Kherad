"""The results section written from the review's own records.

Guards what a reviewer would copy into a manuscript: every study cited and
linked to its paper, every number the one the synthesis holds, the reasons a
group was not pooled said as a methods section says them (not as a setting to
change), and the risk-of-bias paragraph naming its instruments and its counts.
"""
from __future__ import annotations

import unittest

from kherad.agents.reporting.narrative import narrative_report
from kherad.domain import citation
from kherad.domain.derivations.stages.synthesis import _group_detail
from tests.support.report_review import COUNTS, RECORDS, review


class TheResultsSection(unittest.TestCase):
    def setUp(self):
        self.report = narrative_report(review(), COUNTS, {"full_text_exclusion_reasons": {"wrong_population": 6,
                                                                                            "wrong_outcome": 4}})
        self.sections = {s["key"]: s for s in self.report["sections"]}

    def text(self, key: str) -> str:
        return " ".join("".join(r["text"] for r in p) for p in self.sections[key]["paragraphs"])

    def test_it_follows_the_prisma_order(self):
        self.assertEqual([s["key"] for s in self.report["sections"]],
                         ["selection", "characteristics", "bias", "syntheses", "interpretation"])

    def test_the_selection_paragraph_reads_the_flow(self):
        text = self.text("selection")
        for expected in ("identified 40 records (30 from databases and 10 by other methods)", "5 duplicates",
                         "1 could not be retrieved", "wrong population (6)", "4 studies (4 reports)"):
            self.assertIn(expected, text)
        # The figure draws one path, and the text says why a reader finds no second column.
        self.assertIn("are counted with them at every later stage of the flow diagram", text)

    def test_every_study_is_cited_and_linked_to_its_paper(self):
        links = {r["text"]: r.get("href") for s in self.report["sections"] for p in s["paragraphs"] for r in p
                 if r.get("href")}
        rykov = next(text for text in links if text.startswith("Rykov et al., 2021 ["))
        self.assertEqual(links[rykov], "https://doi.org/10.1/a")
        self.assertTrue(any(h == "https://pubmed.ncbi.nlm.nih.gov/123/" for h in links.values()), "no DOI: PubMed")
        self.assertFalse(any(str(h).startswith("javascript") for h in links.values()), "never a non-web link")
        self.assertEqual(len(self.report["references"]), 4)
        self.assertIn("Machado, 2023", self.text("characteristics"), "a degree is not a surname")

    def test_a_pooled_group_reports_its_estimate_intervals_and_heterogeneity(self):
        text = self.text("syntheses")
        pooled = next(g for g in review()["synthesis"]["groups"] if g["dimensions"]["metric"] == "auroc")["analysis"]["pooled"]
        self.assertIn(f"the summary AUROC was {pooled['estimate_natural']:.3g}", text)
        self.assertIn("95% CI", text)
        self.assertIn("prediction interval", text)
        self.assertIn("I² =", text)
        self.assertIn("Hartung-Knapp-Sidik-Jonkman", text)

    def test_a_group_not_pooled_says_why_as_a_manuscript_would(self):
        text = self.text("syntheses")
        self.assertIn("accuracy depends on the prevalence of the condition", text)
        self.assertNotIn("pool_prevalence_dependent", self.report["markdown"], "a setting is not a reason")
        self.assertIn("contributes to the synthesis narratively", text, "a study with no number is still reported")

    def test_the_risk_of_bias_paragraph_names_instruments_counts_and_who_decided(self):
        text = self.text("bias")
        self.assertIn("PROBAST", text)
        self.assertIn("ROBINS-I", text)
        # Asked for a level per domain name, neither is the published tool, and
        # the write-up must not say it applied one.
        self.assertIn("PROBAST (adapted)", text)
        self.assertIn("ROBINS-I (adapted)", text)
        self.assertIn("The adapted instruments are not the published tools", text)
        self.assertIn("not on ROBINS-I's scale of low, moderate, serious and critical", text)
        self.assertIn("domains adapted from ROBINS-I (Sterne JA", text)
        self.assertNotIn("with ROBINS-I (", text)
        self.assertIn("A reviewer adjudicated 1 assessment", text)
        self.assertIn("1 at high risk", text)
        self.assertIn("data leakage", text)

    def test_rob2_is_named_as_itself_because_it_is_applied_as_published(self):
        state = review()
        state["risk_of_bias"] = {"10.1/a": {"framework": "randomized_trials", "items": [
            {"domain": "randomization", "judgment": "low"}]}}
        report = narrative_report(state, COUNTS, {})
        bias = next(s for s in report["sections"] if s["key"] == "bias")
        text = " ".join("".join(r["text"] for r in p) for p in bias["paragraphs"])
        self.assertIn("with RoB 2 (Sterne JAC", text)
        self.assertIn("derived from the answers by the published algorithm", text)
        self.assertIn("no protocol, analysis plan or registry record was consulted", text)
        self.assertNotIn("opening part only", text, "no report was cut")
        self.assertNotIn("adapted", text)

    def test_the_interpretation_states_its_limits(self):
        text = self.text("interpretation")
        self.assertIn("not graded (GRADE)", text)
        self.assertIn("language models", text)

    def test_markdown_and_text_are_the_same_words(self):
        md, plain = self.report["markdown"], self.report["text"]
        self.assertRegex(md, r"\[Rykov et al\., 2021 \[\d\]\]\(https://doi\.org/10\.1/a\)")
        self.assertNotIn("](https://", plain, "plain text carries no Markdown")
        self.assertIn("https://doi.org/10.1/a", plain, "the reference list keeps the links")
        self.assertIn("## Risk of bias in studies", md)

    def test_it_is_a_pure_function_of_the_state(self):
        self.assertEqual(narrative_report(review(), COUNTS), narrative_report(review(), COUNTS))

    def test_an_early_review_says_what_has_not_happened_yet(self):
        report = narrative_report({"records": {}}, {})
        text = report["text"]
        self.assertIn("not yet identified any records", text)
        self.assertIn("has not been run yet", text)


class Citations(unittest.TestCase):
    def test_surnames_from_every_shape_an_export_uses(self):
        for author, expected in (("Price, George D", "Price"), ("Rykov Y", "Rykov"), ("Maisa Niemelä", "Niemelä"),
                                 ("M. M. Misgar", "Misgar"), ("Adriana Kramer Fiala Machado PhD", "Machado"),
                                 ("American Medical Association", "American Medical Association"),
                                 ("Nguyen,\xa0Duc-Khanh", "Nguyen")):
            with self.subTest(author=author):
                self.assertEqual(citation.surname(author), expected)

    def test_a_label_without_authors_starts_from_the_title(self):
        self.assertEqual(citation.short_label({"title": "Physical Behavior Proﬁles Among Older Adults And More"}),
                         "Physical Behavior Profiles Among Older Adults…")


class PlotRows(unittest.TestCase):
    def test_each_kept_study_is_a_named_linked_row(self):
        group = next(g for g in review()["synthesis"]["groups"] if g["dimensions"]["metric"] == "auroc")
        detail = _group_detail(group, RECORDS)
        self.assertEqual(len(detail["rows"]), 3)
        row = next(r for r in detail["rows"] if r["study_id"] == "10.1/a")
        self.assertEqual((row["label"], row["url"]), ("Rykov et al., 2021", "https://doi.org/10.1/a"))
        self.assertIsNotNone(row["weight"])
        self.assertEqual((detail["null"], detail["pooling_scale"]), (0.5, "logit"))


class AReviewOutsideHealthIsNotWrittenUpAsATrial(unittest.TestCase):
    """A random forest was a randomised trial, a dataset was that many participants, and every circuit had an unreported population."""

    def test_designs_are_read_by_the_word_and_not_by_a_fragment(self):
        from kherad.agents.reporting.narrative import _design_class
        for design, expected in (("random forest classifier", "random forest classifier"),
                                 ("randomised, double-blind", "randomised controlled trial"),
                                 ("RCT", "randomised controlled trial"), ("non-randomised study", "non-randomised study"),
                                 ("literature survey", "literature survey"), ("survey of clinicians", "cross-sectional study"),
                                 ("hardware prototype", "hardware prototype")):
            with self.subTest(design=design):
                self.assertEqual(_design_class(design), expected)

    def test_a_sample_that_is_not_people_is_not_called_participants(self):
        from kherad.agents.reporting.narrative import Studies, _characteristics
        def state(extra):
            fields = [{"field": "sample_size", "value": 100000}, *extra]
            return {"records": {"r1": {"title": "T", "authors": ["Ada Lovelace"], "publication_date": "2024"}},
                    "fulltext_eligibility": {"r1": {"automated_final_decision": {"decision": "include", "automated": True}}},
                    "review_config": {"execution_policy": {"mode": "automated", "human_checkpoints": []}},
                    "extraction": {"r1": {"fields": fields}}}
        def text(extra):
            made = state(extra)
            return " ".join(run["text"] for paragraph in _characteristics(Studies(made)) for run in paragraph)
        code = text([])
        self.assertIn("sample sizes sum to 100,000", code)
        self.assertNotIn("participant", code)
        self.assertNotIn("unreported population", code)
        self.assertIn("reported a sample of 100,000", code)
        people = text([{"field": "population", "value": "adults with diabetes"}])
        self.assertIn("100,000 participants", people)
        self.assertIn("studied Adults with diabetes (n = 100,000)", people.replace("adults with", "Adults with"))


if __name__ == "__main__":
    unittest.main()
