"""Title/abstract screening judges criteria one at a time, and only the ones an abstract can settle.

Before this, a screener gave one decision against every criterion, including
"published in a peer-reviewed journal" and "results reported separately for
the actigraphy-only model". No abstract settles those, and eligibility needs
every inclusion criterion met, so "include" was unreachable: across five
reviews 211 of the 217 records that went on to full text got there on
"uncertain" votes, strong candidates and unrelated papers alike.
"""
from __future__ import annotations

import json
import unittest

from kherad.agents.screening.evaluator import SCREENING_PROMPT_VERSION, LLMScreeningEvaluator, screening_block
from kherad.agents.screening.protocol import screening_protocol
from kherad.agents.screening.tool import ScreeningTool
from kherad.application.policy import PROTOCOL_FIELDS, normalise_core_criteria, normalise_fulltext_only_criteria
from kherad.domain.contracts import Action
from kherad.domain.eligibility import (
    aggregate_screening,
    deferred_criteria,
    structure_criteria,
    unmatched_fulltext_only,
)
from kherad.domain.protocol_template import read_template
from kherad.infrastructure.llm import LLMSettings, OpenAICompatibleClient, three_settings

INCLUSION = ["Adults with type 2 diabetes", "A wearable accelerometer was used",
             "Published in a peer-reviewed journal"]
EXCLUSION = ["Animal studies"]
STRUCTURED = structure_criteria(INCLUSION, EXCLUSION)


def judged(**items: tuple[str, bool | None]) -> list[dict]:
    return [{"id": key, "judgement": value, "grounded": grounded} for key, (value, grounded) in items.items()]


def state(fulltext_only: list[str] | None = None) -> dict:
    return {"review_config": {"research_question": "Do accelerometers predict diabetes?",
                              "inclusion_criteria": INCLUSION, "exclusion_criteria": EXCLUSION,
                              "fulltext_only_criteria": fulltext_only or []},
            "inclusion_criteria": INCLUSION, "exclusion_criteria": EXCLUSION}


def scripted(settings: LLMSettings, responses: list[str]) -> OpenAICompatibleClient:
    calls: list = []

    def transport(messages, cfg):
        calls.append(messages)
        return responses.pop(0)

    client = OpenAICompatibleClient(settings, transport=transport)
    client.calls = calls  # type: ignore[attr-defined]
    return client


def answer(*criteria: tuple[str, str, str | None], reason: str | None = None) -> str:
    return json.dumps({"criteria": [{"id": key, "judgement": value, "quote": quote} for key, value, quote in criteria],
                       "exclusion_reason": reason, "rationale": "r", "uncertainty": "low"})


class TheScreeningRule(unittest.TestCase):
    def test_every_criterion_asked_met_includes_though_a_deferred_one_is_not(self):
        outcome = aggregate_screening(judged(I1=("met", True), I2=("met", True), I3=("not_met", True),
                                             E1=("not_met", None)), STRUCTURED, ["I3"])
        self.assertEqual(outcome["decision"], "include")

    def test_one_grounded_exclusion_excludes_and_names_the_first_in_protocol_order(self):
        outcome = aggregate_screening(judged(I1=("met", True), I2=("not_met", True), E1=("met", True)), STRUCTURED)
        self.assertEqual((outcome["decision"], outcome["deciding_criterion"]), ("exclude", "I2"))

    def test_a_claim_whose_quote_was_not_found_neither_includes_nor_excludes(self):
        outcome = aggregate_screening(judged(I1=("met", True), I2=("not_met", False), E1=("met", False)),
                                      STRUCTURED, ["I3"])
        self.assertEqual((outcome["decision"], outcome["not_established"]), ("uncertain", ["I2"]))

    def test_silence_never_excludes_and_is_recorded_as_such(self):
        outcome = aggregate_screening(judged(I1=("met", True), I2=("absent", None), I3=("unclear", None)), STRUCTURED)
        self.assertEqual(outcome["decision"], "uncertain")
        self.assertEqual(outcome["absent"], ["I2"])
        self.assertEqual(outcome["not_established"], ["I2", "I3"])

    def test_a_protocol_that_defers_every_inclusion_criterion_does_not_include_on_nothing(self):
        outcome = aggregate_screening(judged(E1=("not_met", None)), STRUCTURED, ["I1", "I2", "I3"])
        self.assertEqual(outcome["decision"], "uncertain")

    def test_an_unknown_judgement_is_read_as_unclear(self):
        outcome = aggregate_screening(judged(I1=("probably", True), I2=("met", True)), STRUCTURED, ["I3"])
        self.assertEqual(outcome["not_established"], ["I1"])


class WhichCriteriaWait(unittest.TestCase):
    def test_a_tag_follows_its_criterion_by_text_whatever_the_spacing(self):
        self.assertEqual(deferred_criteria(STRUCTURED, ["Published  in a peer-reviewed\njournal"]), ["I3"])
        self.assertEqual(deferred_criteria(STRUCTURED, None), [])

    def test_a_tag_naming_no_criterion_is_refused_when_the_protocol_is_saved(self):
        self.assertEqual(unmatched_fulltext_only(["Written in Latin"], INCLUSION, EXCLUSION), ["Written in Latin"])
        with self.assertRaises(ValueError):
            normalise_fulltext_only_criteria(["Written in Latin"], INCLUSION, EXCLUSION)
        self.assertEqual(normalise_fulltext_only_criteria([INCLUSION[2], INCLUSION[2] + " "], INCLUSION, EXCLUSION),
                         [INCLUSION[2]])

    def test_the_tags_freeze_with_the_criteria_and_travel_in_a_template(self):
        self.assertIn("fulltext_only_criteria", PROTOCOL_FIELDS)
        protocol, _ = read_template({"kind": "kherad.protocol_template", "schema_version": 1, "protocol": {
            "research_question": "q", "search_sources": ["pubmed"], "inclusion_criteria": INCLUSION,
            "fulltext_only_criteria": [INCLUSION[2]]}})
        self.assertEqual(protocol["fulltext_only_criteria"], [INCLUSION[2]])

    def test_the_screener_is_shown_what_waits_for_the_full_text_apart_from_what_it_judges(self):
        block = screening_block(screening_protocol(state([INCLUSION[2]])))
        now, later = block.split("Settled at full text")
        self.assertIn("I1. Adults", now); self.assertIn("E1. Animal", now)
        self.assertNotIn("peer-reviewed", now)
        self.assertIn("I3. Published in a peer-reviewed journal", later)


class TheScreener(unittest.TestCase):
    settings = LLMSettings(model="test-model", api_key="k", max_retries=0)

    def test_its_judgements_decide_and_its_prompt_has_its_own_version(self):
        client = scripted(self.settings, [answer(("I1", "met", "adults with type 2 diabetes"),
                                                 ("I2", "met", "wrist accelerometer"), ("E1", "not_met", None))])
        decision = LLMScreeningEvaluator(self.settings, client)(
            {"record_key": "r", "title": "T", "abstract": "In adults with type 2 diabetes a wrist accelerometer ..."},
            state([INCLUSION[2]]))
        self.assertEqual(decision.decision, "include")
        self.assertTrue(decision.model_version.endswith(SCREENING_PROMPT_VERSION))
        self.assertEqual(decision.criteria_evaluated, ["I1", "I2", "E1"])

    def test_an_answer_without_judgements_is_asked_again_with_what_was_wrong(self):
        holistic = json.dumps({"decision": "include", "evidence_span": "adults", "rationale": "", "uncertainty": "low"})
        client = scripted(self.settings, [holistic, answer(("I1", "met", "adults"), ("I2", "unclear", None))])
        decision = LLMScreeningEvaluator(self.settings, client)(
            {"record_key": "r", "title": "T", "abstract": "adults"}, state([INCLUSION[2]]))
        self.assertIn("could not be used", client.calls[1][1]["content"])
        # The repaired answer left criteria out; they are asked for once more.
        self.assertEqual(len(client.calls), 3)
        self.assertIn("left these out", client.calls[2][1]["content"])
        self.assertEqual(decision.not_established, ["I2"])


class TheToolChecksEveryQuote(unittest.TestCase):
    record = {"record_key": "r", "title": "Accelerometry and diabetes",
              "abstract": "We studied adults with type 2 diabetes wearing a wrist accelerometer for seven days."}

    def run_tool(self, answers: list[str], fulltext_only: list[str]) -> dict:
        settings = three_settings(LLMSettings(model="m", api_key="k", max_retries=0))
        tool = ScreeningTool([LLMScreeningEvaluator(item, scripted(item, [text])) for item, text in zip(settings, answers)],
                             deliberate=False)
        observation = tool.execute(state(fulltext_only), Action("s", "t", {"record_key": "r", "record": self.record}))
        return observation.result["decision"]

    def test_an_exclusion_on_a_quote_not_in_the_record_does_not_stand(self):
        genuine = answer(("I1", "met", "adults with type 2 diabetes"), ("I2", "met", "wrist accelerometer"),
                         ("E1", "not_met", None))
        invented = answer(("I1", "met", "adults with type 2 diabetes"), ("I2", "met", "wrist accelerometer"),
                          ("E1", "met", "a mouse model of diabetes"), reason="wrong_population")
        entry = self.run_tool([genuine, genuine, invented], [INCLUSION[2]])
        votes = [entry[f"agent_decision_{slot}"]["decision"] for slot in "abc"]
        self.assertEqual(votes, ["include", "include", "include"])
        self.assertEqual(entry["automated_consensus"]["recommendation"], "include")
        voided = entry["agent_decision_c"]
        self.assertIsNone(voided["exclusion_reason"])
        self.assertFalse(next(j for j in voided["criterion_judgements"] if j["id"] == "E1")["grounded"])
        self.assertIn("not found", voided["verification"]["reason"])
        self.assertEqual(entry["criteria_snapshot"]["fulltext_only"], [INCLUSION[2]])

    def test_without_the_tag_the_same_answers_cannot_include(self):
        """What screening did before: the peer-review criterion asked of an abstract."""
        genuine = answer(("I1", "met", "adults with type 2 diabetes"), ("I2", "met", "wrist accelerometer"),
                         ("I3", "absent", None), ("E1", "not_met", None))
        entry = self.run_tool([genuine] * 3, [])
        self.assertEqual(entry["agent_decision_a"]["decision"], "uncertain")
        self.assertEqual(entry["agent_decision_a"]["not_established"], ["I3"])


CORE = [{"criterion": INCLUSION[1], "terms": ["accelerometer", "actigraph", "wearable"], "reason": "wrong_data_source"}]


def core_state() -> dict:
    base = state([INCLUSION[2]])
    base["review_config"]["core_criteria"] = CORE
    return base


class ACoreConceptNeverMentioned(unittest.TestCase):
    """Excluded at screening only when a screener says so *and* the abstract holds none of its terms."""

    def test_terms_are_found_at_the_start_of_a_word_whatever_the_spelling_around_them(self):
        from kherad.domain.grounding import terms_present
        text = "Wrist-worn ACTIGRAPHY in adults; acceleration was modelled."
        self.assertEqual(terms_present(["actigraph", "wrist worn", "accelerometer", "graph", "accel*"], text),
                         ["actigraph", "wrist worn", "accel*"])

    def test_a_confirmed_absence_of_a_core_criterion_excludes_and_says_so(self):
        judgements = [{"id": "I1", "judgement": "met", "grounded": True},
                      {"id": "I2", "judgement": "absent", "absence_confirmed": True}]
        outcome = aggregate_screening(judgements, STRUCTURED, ["I3"], ["I2"])
        self.assertEqual((outcome["decision"], outcome["deciding_criterion"], outcome["unmentioned"]),
                         ("exclude", "I2", True))

    def test_neither_the_screener_alone_nor_the_search_alone_excludes(self):
        said_only = [{"id": "I2", "judgement": "absent", "absence_confirmed": False}]
        searched_only = [{"id": "I2", "judgement": "unclear", "absence_confirmed": True}]
        not_core = [{"id": "I2", "judgement": "absent", "absence_confirmed": True}]
        self.assertEqual(aggregate_screening(said_only, STRUCTURED, ["I3"], ["I2"])["decision"], "uncertain")
        self.assertEqual(aggregate_screening(searched_only, STRUCTURED, ["I3"], ["I2"])["decision"], "uncertain")
        self.assertEqual(aggregate_screening(not_core, STRUCTURED, ["I3"], [])["decision"], "uncertain")

    def run_tool(self, record: dict, judgement: str = "absent", *, title_only: bool = False) -> dict:
        settings = three_settings(LLMSettings(model="m", api_key="k", max_retries=0))
        vote = answer(("I1", "met", "adults with type 2 diabetes"), ("I2", judgement, None), ("E1", "not_met", None))
        tool = ScreeningTool([LLMScreeningEvaluator(item, scripted(item, [vote]), title_only=title_only)
                              for item in settings], deliberate=False, human_required=False)
        return tool.execute(core_state(), Action("s", "t", {"record_key": "r", "record": record})).result["decision"]

    def test_the_tool_excludes_a_record_whose_abstract_never_touches_the_concept(self):
        entry = self.run_tool({"record_key": "r", "title": "Glucose in adults with type 2 diabetes",
                               "abstract": "Oxidative balance scores in adults with type 2 diabetes predicted mortality."})
        vote = entry["agent_decision_a"]
        self.assertEqual((vote["decision"], vote["deciding_criterion"], vote["absence_exclusion"]), ("exclude", "I2", True))
        self.assertEqual(vote["exclusion_reason"], "wrong_data_source")
        self.assertIsNone(vote["evidence_span"])
        self.assertTrue(vote["verification"]["valid"])
        self.assertEqual(entry["automated_final_decision"]["decision"], "exclude")
        self.assertEqual(entry["criteria_snapshot"]["core"], CORE)

    def test_a_record_that_uses_a_term_is_not_excluded_whatever_the_screeners_said(self):
        entry = self.run_tool({"record_key": "r", "title": "Wearable data in adults with type 2 diabetes",
                               "abstract": "We followed adults with type 2 diabetes for a year."})
        vote = entry["agent_decision_a"]
        self.assertEqual(vote["decision"], "uncertain")
        judgement = next(j for j in vote["criterion_judgements"] if j["id"] == "I2")
        self.assertEqual((judgement["absence_confirmed"], judgement["terms_found"]), (False, ["wearable"]))
        self.assertEqual(entry["automated_final_decision"]["decision"], "include")

    def test_a_title_alone_never_confirms_an_absence(self):
        entry = self.run_tool({"record_key": "r", "title": "Glucose in adults with type 2 diabetes", "abstract": ""},
                              title_only=True)
        self.assertEqual(entry["agent_decision_a"]["decision"], "uncertain")

    def test_the_protocol_refuses_a_core_concept_it_could_never_apply(self):
        def check(core):
            return normalise_core_criteria(core, INCLUSION, EXCLUSION, [INCLUSION[2]])
        self.assertEqual(check([{"criterion": INCLUSION[1], "terms": " actigraph, wearable ,"}]),
                         [{"criterion": INCLUSION[1], "terms": ["actigraph", "wearable"], "reason": None}])
        for bad, why in (([{"criterion": EXCLUSION[0], "terms": ["mice"]}], "not an inclusion criterion"),
                         ([{"criterion": INCLUSION[2], "terms": ["journal"]}], "settled only by the full text"),
                         ([{"criterion": INCLUSION[1], "terms": []}], "at least one term"),
                         ([{"criterion": INCLUSION[1], "terms": ["x"], "reason": "made_up"}], "reason must be")):
            with self.assertRaisesRegex(ValueError, why):
                check(bad)
        self.assertIn("core_criteria", PROTOCOL_FIELDS)


class TheAnalysisComesFirst(unittest.TestCase):
    """Each judgement follows a one-line analysis of how the text relates to the criterion."""

    settings = LLMSettings(model="m", api_key="k", max_retries=0)

    def test_both_evaluators_state_one_rule_and_ask_for_the_analysis_before_the_judgement(self):
        from kherad.agents.fulltext.evaluator import ELIGIBILITY_PROMPT_VERSION, LLMEligibilityEvaluator
        from kherad.infrastructure.llm import REASONING_RULE
        screening = scripted(self.settings, [answer(("I1", "met", "adults"))])
        LLMScreeningEvaluator(self.settings, screening)({"record_key": "r", "title": "T", "abstract": "adults"},
                                                        state([INCLUSION[2]]))
        fulltext = scripted(self.settings, [answer(("I1", "met", "adults"))])
        decision = LLMEligibilityEvaluator(self.settings, fulltext)(
            "adults", {"inclusion": INCLUSION, "exclusion": EXCLUSION}, "r", "h")
        for client in (screening, fulltext):
            system = client.calls[0][0]["content"]
            self.assertIn(REASONING_RULE, system)
            self.assertLess(system.index('"analysis"'), system.index('"judgement"'))
        self.assertTrue(decision.model_version.endswith(ELIGIBILITY_PROMPT_VERSION))
        self.assertEqual((SCREENING_PROMPT_VERSION, ELIGIBILITY_PROMPT_VERSION),
                         ("screening-criteria-v4", "fulltext-eligibility-v7"))

    def test_a_screener_is_told_an_abstract_about_another_subject_fails_a_subject_criterion(self):
        # An off-topic abstract judged "absent" on the review's subject criterion passed on three
        # uncertain votes; the subject an abstract states is evidence, unlike a detail it omits.
        screening = scripted(self.settings, [answer(("I1", "met", "adults"))])
        LLMScreeningEvaluator(self.settings, screening)({"record_key": "r", "title": "T", "abstract": "adults"},
                                                        state([INCLUSION[2]]))
        system = " ".join(screening.calls[0][0]["content"].split())
        rule = system[system.index("One exception:"):]
        self.assertIn("names the subject the study must be about", rule)
        self.assertIn('state a different subject or objective, it is "not_met"', rule)
        self.assertIn("does not cover details of the study", rule)
        self.assertLess(system.index("never for what it does not mention"), system.index("One exception:"))

    def test_the_analysis_is_kept_on_the_judgement_through_the_quote_check_and_shown_to_peers(self):
        vote = json.dumps({"criteria": [
            {"id": "I1", "analysis": "'adults with type 2 diabetes': the population named.", "judgement": "met",
             "quote": "adults with type 2 diabetes"},
            {"id": "I2", "analysis": "'wrist   accelerometer': a wearable accelerometer, the device named.",
             "judgement": "met", "quote": "wrist accelerometer"}], "rationale": "r", "uncertainty": "low"})
        settings = three_settings(self.settings)
        tool = ScreeningTool([LLMScreeningEvaluator(item, scripted(item, [vote])) for item in settings], deliberate=False)
        record = {"record_key": "r", "title": "T",
                  "abstract": "In adults with type 2 diabetes a wrist accelerometer was worn."}
        entry = tool.execute(state([INCLUSION[2]]), Action("s", "t", {"record_key": "r", "record": record})).result["decision"]
        judged_i2 = next(j for j in entry["agent_decision_a"]["criterion_judgements"] if j["id"] == "I2")
        self.assertEqual(judged_i2["analysis"], "'wrist accelerometer': a wearable accelerometer, the device named.")
        self.assertEqual(entry["agent_decision_a"]["decision"], "include")
        from kherad.agents.screening.deliberation import peer_briefs
        client = scripted(self.settings, [vote])
        LLMScreeningEvaluator(self.settings, client).deliberate(
            record, state([INCLUSION[2]]), entry["agent_decision_a"],
            peer_briefs([entry[f"agent_decision_{slot}"] for slot in "abc"], 0))
        self.assertIn("('wrist accelerometer': a wearable accelerometer, the device named.)",
                      client.calls[0][1]["content"])


class TheFullTextAssessorIsToldWhatCounts(unittest.TestCase):
    """An outcome must be reported, not named; a review is not the report of the studies it cites."""

    def test_both_rules_reach_the_assessor_in_the_independent_round_and_in_deliberation(self):
        from kherad.agents.fulltext.evaluator import PUBLICATION_TYPE_RULE, RESULTS_RULE, LLMEligibilityEvaluator
        settings = LLMSettings(model="m", api_key="k", max_retries=0)
        # Each call's answer leaves criteria out, so each is followed by one asking for them.
        client = scripted(settings, [answer(("I1", "met", "adults"))] * 4)
        evaluator = LLMEligibilityEvaluator(settings, client)
        protocol = {"inclusion": INCLUSION, "exclusion": EXCLUSION}
        evaluator("adults", protocol, "r", "h")
        evaluator.deliberate("adults", protocol, "r", "h", {"decision": "include"}, [])
        for call in client.calls:
            self.assertIn(RESULTS_RULE, call[0]["content"])
            self.assertIn(PUBLICATION_TYPE_RULE, call[0]["content"])
        self.assertIn("REPORTS results", RESULTS_RULE)
        self.assertIn("citation marker", PUBLICATION_TYPE_RULE)


class TheReviewKeepsTheTags(unittest.TestCase):
    """Through the service: saved, refused when stale, frozen once approved, replaced by a template."""

    PROTOCOL = {"title": "t", "research_question": "q", "search_sources": ["pubmed"], "version": 1,
                "inclusion_criteria": INCLUSION, "exclusion_criteria": EXCLUSION,
                "human_approval_gates": ["criteria", "search", "screening", "final"]}

    def setUp(self):
        import tempfile
        from pathlib import Path

        from kherad.application.registry import ReviewRegistry
        self.tmp = tempfile.TemporaryDirectory()
        self.reg = ReviewRegistry(data_dir=Path(self.tmp.name), reviewer="me")
        self.reg.create(self.PROTOCOL, "r")
        self.service = self.reg.service("r")

    def tearDown(self):
        self.tmp.cleanup()

    def test_saved_with_the_criteria_and_refused_once_the_criterion_is_reworded(self):
        self.service.update_configuration({"fulltext_only_criteria": [INCLUSION[2]]})
        self.assertEqual(self.service.configuration()["fulltext_only_criteria"], [INCLUSION[2]])
        self.assertEqual(screening_protocol(self.service._state())["deferred"], ["I3"])
        with self.assertRaisesRegex(ValueError, "not a criterion"):
            self.service.update_configuration({"inclusion_criteria": INCLUSION[:2] + ["Published in a journal"]})

    def test_frozen_once_the_criteria_are_approved_and_an_empty_resend_is_no_change(self):
        from kherad.domain.state.keys import StateKey
        self.service.store.record_event("r", event_id="approve", action="approve_criteria",
                                        state_update={StateKey.CRITERIA_APPROVED: True})
        with self.assertRaisesRegex(RuntimeError, "fulltext_only_criteria"):
            self.service.update_configuration({"fulltext_only_criteria": [INCLUSION[2]]})
        made = self.service.new_configuration_version({"fulltext_only_criteria": []}, note="resave")
        self.assertFalse(made["criteria_reapproval_required"])

    def test_a_template_replaces_the_tags_with_the_criteria(self):
        self.service.update_configuration({"fulltext_only_criteria": [INCLUSION[2]], "core_criteria": CORE})
        self.assertEqual(screening_protocol(self.service._state())["core"],
                         {"I2": {"terms": CORE[0]["terms"], "reason": "wrong_data_source"}})
        self.service.import_protocol({"kind": "kherad.protocol_template", "schema_version": 1, "protocol": {
            "research_question": "q2", "search_sources": ["pubmed"], "inclusion_criteria": ["Children"]}})
        self.assertEqual(self.service.configuration()["fulltext_only_criteria"], [])
        self.assertEqual(self.service.configuration()["core_criteria"], [])


if __name__ == "__main__":
    unittest.main()
