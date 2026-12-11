"""RoB 2's question 5.1 answered against the trial's registry record, where the report prints its number.

No test touches the network: the fetcher is given a session that answers as
ClinicalTrials.gov's API does (``api/v2/studies/{nct}``, read on 2026-11-13).
"""
import tempfile
import unittest
from pathlib import Path

import requests

from kherad.agents.reporting.narrative import narrative_report
from kherad.agents.risk_bias import RiskBiasTool
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.agents.risk_bias.registry import ctgov_registration, fetch_ctgov, record_from
from kherad.infrastructure.llm import LLMSettings
from tests.support.report_review import COUNTS, review

STUDY = {
    "protocolSection": {
        "identificationModule": {"nctId": "NCT01234567", "officialTitle": "A trial of drug X for pain"},
        "statusModule": {"studyFirstSubmitDate": "2019-01-10", "studyFirstPostDateStruct": {"date": "2019-01-15"},
                         "startDateStruct": {"date": "2019-03-01"},
                         "primaryCompletionDateStruct": {"date": "2021-06-30"},
                         "lastUpdatePostDateStruct": {"date": "2021-01-20"}},
        "outcomesModule": {"primaryOutcomes": [{"measure": "Pain score (VAS)", "timeFrame": "12 weeks"}],
                           "secondaryOutcomes": [{"measure": "Quality of life (EQ-5D)", "timeFrame": "12 weeks"}]}},
    "documentSection": {"largeDocumentModule": {"largeDocs": [{"label": "Statistical Analysis Plan",
                                                                "date": "2019-02-01"}]}}}
PAPER = ("This randomised trial was registered at ClinicalTrials.gov (NCT01234567). The primary outcome, pain on a "
         "visual analogue scale at 12 weeks, was 3.1 versus 4.6.")


class Answering:
    def __init__(self, status=200, body=STUDY, error=None):
        self.status, self.body, self.error, self.asked = status, body, error, []

    def get(self, url, **kwargs):
        self.asked.append(url)
        if self.error:
            raise self.error
        response = requests.Response()
        response.status_code = self.status
        response.json = lambda: self.body
        return response


class TheRecord(unittest.TestCase):
    def test_its_dates_say_how_much_it_is_worth(self):
        record = record_from(STUDY, "NCT01234567", "u", "2026-11-13")
        self.assertTrue(record.prospective, "first posted before the study started")
        self.assertFalse(record.updated_after_completion)
        self.assertEqual(record.primary_outcomes, ["Pain score (VAS) [time frame: 12 weeks]"])
        self.assertIn("Statistical Analysis Plan (2019-02-01)", record.text())
        self.assertIn("first posted: 2019-01-15; study start: 2019-03-01", record.text())

    def test_a_record_posted_late_or_edited_after_completion_says_so(self):
        late = {"protocolSection": {"statusModule": {
            "studyFirstPostDateStruct": {"date": "2019-05-01"}, "startDateStruct": {"date": "2019-03-01"},
            "primaryCompletionDateStruct": {"date": "2021-06-30"}, "lastUpdatePostDateStruct": {"date": "2022-01-01"}}}}
        record = record_from(late, "NCT0", "u", "d")
        self.assertEqual((record.prospective, record.updated_after_completion), (False, True))

    def test_the_number_read_is_one_the_report_prints_exactly_once(self):
        self.assertEqual(ctgov_registration(PAPER), "NCT01234567")
        self.assertIsNone(ctgov_registration("NCT01234567 and its extension NCT07654321"))
        self.assertIsNone(ctgov_registration("ISRCTN12345678"))


class TheFetcher(unittest.TestCase):
    def test_it_reads_the_configured_address(self):
        session = Answering()
        record = fetch_ctgov("NCT01234567", session=session)
        self.assertEqual(session.asked, ["https://clinicaltrials.gov/api/v2/studies/NCT01234567"])
        self.assertEqual(record.title, "A trial of drug X for pain")

    def test_a_record_not_had_is_none(self):
        self.assertIsNone(fetch_ctgov("NCT01234567", session=Answering(status=404)))
        self.assertIsNone(fetch_ctgov("NCT01234567", session=Answering(error=requests.ConnectionError("down"))))


class Recording:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answer


def assess(registry):
    reply = {"reported": True, "outcome": "Pain", "result": "3.1 versus 4.6", "domains": [{
        "domain": "reporting", "uncertainty": "low", "rationale": "r", "answers": {
            "5.1": {"answer": "Y", "quote": "Pain score (VAS) [time frame: 12 weeks]"},
            "5.2": {"answer": "N", "quote": None}, "5.3": {"answer": "N", "quote": None}}}]}
    client = Recording(reply)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "paper.txt"
        path.write_text(PAPER, encoding="utf-8")
        observation = RiskBiasTool(LLMRiskBiasAssessor(LLMSettings(model="m"), client), registry=registry).execute(
            {"retrieval": {"r1": {"artifact_path": str(path)}}},
            type("Action", (), {"input": {"report_id": "r1", "frameworks": ["randomized_trials"]}})())
    return observation.result["assessment"], client.sent[0]


class TheAssessorReadsIt(unittest.TestCase):
    def test_a_yes_quoting_the_record_stands_and_domain_5_can_be_low(self):
        asked = []
        assessed, (system, user) = assess(lambda nct: asked.append(nct) or record_from(STUDY, nct, "u", "d"))
        self.assertEqual(asked, ["NCT01234567"])
        self.assertIn("The trial's registry record (current version):", user)
        self.assertIn("You are also given the trial's registry record", user)
        reporting = next(i for i in assessed["items"] if i["domain"] == "reporting")
        self.assertTrue(reporting["signalling"]["5.1"]["verified"], "a quote from the record is checked in the record")
        self.assertEqual(reporting["judgment"], "low")
        self.assertEqual(assessed["sources"], ["journal article", "trial registry record"])
        self.assertEqual((assessed["registry"]["registration"], assessed["registry"]["prospective"]),
                         ("NCT01234567", True))

    def test_without_a_record_the_report_alone_is_read_and_5_1_is_no_information(self):
        assessed, (_, user) = assess(lambda nct: None)
        self.assertIn("You are given the report only", user)
        reporting = next(i for i in assessed["items"] if i["domain"] == "reporting")
        self.assertEqual((reporting["judgment"], assessed["sources"]), ("some_concerns", ["journal article"]))
        self.assertNotIn("registry", assessed)


class TheMethodsSaySo(unittest.TestCase):
    def text(self, entries):
        state = review()
        state["risk_of_bias"] = entries
        bias = next(s for s in narrative_report(state, COUNTS, {})["sections"] if s["key"] == "bias")
        return " ".join("".join(r["text"] for r in p) for p in bias["paragraphs"])

    def test_which_trials_had_their_record_read(self):
        item = [{"domain": "randomization", "judgment": "low"}]
        text = self.text({"10.1/a": {"framework": "randomized_trials", "items": item, "registry": {"registration": "N"}},
                          "10.1/b": {"framework": "randomized_trials", "items": item}})
        self.assertIn("For 1 trial its ClinicalTrials.gov record was read beside the report", text)
        self.assertIn("for the other 1, which printed no single ClinicalTrials.gov number", text)


if __name__ == "__main__":
    unittest.main()
