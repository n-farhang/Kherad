"""The search agent's loop: observe, reason, probe, propose, re-search, stop.

The reasoning step is driven by a scripted client so the loop itself is tested
deterministically. What matters here is that the agent acts on what the search
actually returned, never changes the protocol on its own authority, and stops.
"""
import json
import unittest

from kherad.agents.search.agent import AgenticSearchAgent
from kherad.agents.search.diagnostics import build_diagnostics, validate_query
from kherad.agents.search.models import BibliographicRecord, SearchPage
from kherad.agents.search.planner import build_search_plan
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.strategist import SearchStrategyTool
from kherad.agents.search.tool import ScholarlySearchTool
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Action, HumanDecision
from kherad.infrastructure.store import ReviewStateStore

PUBMED_Q = '("a"[Title/Abstract] OR "b"[Title/Abstract]) AND ("c"[Title/Abstract])'
BROADER_Q = '("a"[Title/Abstract] OR "b"[Title/Abstract] OR "d"[Title/Abstract]) AND ("c"[Title/Abstract])'


def plan_for(sources=("pubmed",), queries=None):
    queries = queries or {source: PUBMED_Q for source in sources}
    return build_search_plan("q", {"database_queries": queries}, list(sources))


class ScriptedClient:
    """Stands in for the model; records what it was asked."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def complete_json(self, system, user):
        self.prompts.append(user)
        if not self.replies:
            raise AssertionError("the strategist was asked more times than the test scripted")
        return self.replies.pop(0)


class QueryValidationTests(unittest.TestCase):
    def test_rejects_malformed_and_protocol_breaking_proposals(self):
        self.assertEqual(validate_query("pubmed", PUBMED_Q, previous=PUBMED_Q), [])
        self.assertIn("unbalanced parentheses or quotes", validate_query("pubmed", '("a"[tiab]'))
        self.assertTrue(validate_query("pubmed", ""))
        # dropping a concept block silently widens the question
        problems = validate_query("pubmed", '("a"[Title/Abstract])', previous=PUBMED_Q)
        self.assertTrue(any("concept blocks" in p for p in problems))
        # losing the field tags changes what is searched
        problems = validate_query("pubmed", '("a" OR "b") AND ("c")', previous=PUBMED_Q)
        self.assertTrue(any("field tags" in p for p in problems))
        # typographic quotes are rejected outright
        self.assertTrue(any("typographic" in p for p in validate_query("scopus", 'TITLE-ABS(“a”)')))


class DiagnosticsTests(unittest.TestCase):
    def test_reports_what_each_database_returned(self):
        state = {"unique_records": 4, "search_history": [
            {"source": "pubmed", "retrieved": 4, "new_records": 4, "total_available": 4, "truncated": False, "query": PUBMED_Q},
            {"source": "scopus", "retrieved": 0, "new_records": 0, "total_available": 0, "truncated": False, "query": "x"},
        ]}
        d = build_diagnostics(state, ["pubmed", "scopus", "acm_dl"])
        self.assertEqual(d.rounds, 2)
        self.assertEqual(d.marginal_yield, 0)
        self.assertEqual(d.unsearched, ["acm_dl"])
        self.assertEqual(d.zero_yield_sources, ["scopus"])
        self.assertTrue(d.sources["scopus"].exhausted)
        self.assertIn("returned nothing at all: scopus", d.summary())
        self.assertFalse(d.saturated)  # acm_dl has not been searched yet

    def test_saturation_needs_every_database_searched(self):
        state = {"unique_records": 4, "search_history": [
            {"source": "pubmed", "retrieved": 4, "new_records": 0, "query": PUBMED_Q}]}
        self.assertTrue(build_diagnostics(state, ["pubmed"]).saturated)

    def test_a_rejected_revision_is_visible_to_the_agent(self):
        state = {"human_review_queue": [{"gate": "approve_search_revision", "status": "rejected",
                                         "note": "too broad", "input": {"source": "pubmed"}}]}
        d = build_diagnostics(state, ["pubmed"])
        self.assertEqual(d.rejected_revisions[0]["source"], "pubmed")
        self.assertIn("REJECTED", d.summary())


class StrategistTests(unittest.TestCase):
    def _run(self, replies, state=None, sources=("pubmed",)):
        tool = SearchStrategyTool(ScriptedClient(replies), sources=list(sources), model_version="test-model")
        action = Action("plan", "search_strategy", {"sources": list(sources), "queries": {"pubmed": PUBMED_Q}})
        return tool.execute(state or {"search_history": [{"source": "pubmed", "retrieved": 1, "new_records": 1, "query": PUBMED_Q}]}, action)

    def test_a_valid_revision_is_proposed_not_applied(self):
        obs = self._run([{"action": "revise", "source": "pubmed", "proposed_query": BROADER_Q,
                          "concept_block": "method", "change": "broaden",
                          "expected_effect": "more records", "rationale": "one synonym is missing"}])
        pending = obs.result["state_update"]["pending_revision"]
        self.assertEqual(pending["proposed_query"], BROADER_Q)
        self.assertEqual(pending["change"], "broaden")
        self.assertEqual(pending["model_version"], "test-model")
        # nothing about the live query changed
        self.assertNotIn("active_queries", obs.result["state_update"])

    def test_a_malformed_revision_is_discarded_not_shown(self):
        obs = self._run([{"action": "revise", "source": "pubmed", "proposed_query": '("a"[Title/Abstract]',
                          "rationale": "broaden"}])
        self.assertIsNone(obs.result["state_update"]["pending_revision"])
        self.assertIn("unbalanced", obs.result["proposal"]["rationale"])
        self.assertTrue(obs.uncertainty)

    def test_a_revision_that_drops_a_concept_block_is_discarded(self):
        obs = self._run([{"action": "revise", "source": "pubmed",
                          "proposed_query": '("a"[Title/Abstract])', "rationale": "widen"}])
        self.assertIsNone(obs.result["state_update"]["pending_revision"])

    def test_it_will_not_re_propose_for_a_database_the_reviewer_refused(self):
        state = {"search_history": [{"source": "pubmed", "retrieved": 1, "new_records": 0, "query": PUBMED_Q}],
                 "human_review_queue": [{"gate": "approve_search_revision", "status": "rejected",
                                         "note": "too broad", "input": {"source": "pubmed"}}]}
        obs = self._run([{"action": "revise", "source": "pubmed", "proposed_query": BROADER_Q, "rationale": "x"}], state)
        self.assertIsNone(obs.result["state_update"]["pending_revision"])
        self.assertIn("already rejected", obs.result["proposal"]["rationale"])

    def test_it_refuses_a_database_outside_the_protocol(self):
        obs = self._run([{"action": "revise", "source": "embase", "proposed_query": BROADER_Q, "rationale": "x"}])
        self.assertFalse(obs.success)
        self.assertIn("not in the review", obs.message)

    def test_without_a_model_it_says_so_rather_than_pretending(self):
        tool = SearchStrategyTool(None, sources=["pubmed"])
        obs = tool.execute({}, Action("plan", "search_strategy", {"sources": ["pubmed"], "queries": {}}))
        self.assertIsNone(obs.result["state_update"]["pending_revision"])
        self.assertIn("No language model is configured", obs.result["proposal"]["rationale"])

    def test_the_revision_budget_is_bounded(self):
        tool = SearchStrategyTool(ScriptedClient([]), sources=["pubmed"], max_revisions=1)
        obs = tool.execute({"query_revisions": [{"source": "pubmed"}]},
                           Action("plan", "search_strategy", {"sources": ["pubmed"], "queries": {}}))
        self.assertIn("limit on query revisions", obs.result["proposal"]["rationale"])

    def test_the_model_is_shown_what_the_search_returned(self):
        client = ScriptedClient([{"action": "conclude", "rationale": "done"}])
        tool = SearchStrategyTool(client, sources=["pubmed"])
        tool.execute({"search_history": [{"source": "pubmed", "retrieved": 7, "new_records": 0, "query": PUBMED_Q}]},
                     Action("plan", "search_strategy", {"sources": ["pubmed"], "queries": {"pubmed": PUBMED_Q}}))
        prompt = client.prompts[0]
        self.assertIn("7 retrieved", prompt)
        self.assertIn(PUBMED_Q, prompt)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.agent = AgenticSearchAgent(plan_for(("pubmed", "scopus")), maximum_rounds=4)

    def test_it_searches_databases_it_has_not_searched(self):
        action = self.agent.choose_action({"status": "running"})
        self.assertEqual((action.name, action.tool, action.input["source"]), ("search", "scholarly_search", "pubmed"))

    def test_it_reasons_once_every_database_has_been_searched(self):
        state = {"status": "running", "search_history": [
            {"source": "pubmed", "new_records": 1, "query": PUBMED_Q},
            {"source": "scopus", "new_records": 0, "query": PUBMED_Q}]}
        self.assertEqual(self.agent.choose_action(state).tool, "search_strategy")

    def test_a_proposal_is_probed_before_the_reviewer_sees_it(self):
        state = {"status": "running", "pending_revision": {"source": "pubmed", "proposed_query": BROADER_Q},
                 "search_history": [{"source": "pubmed", "new_records": 1, "query": PUBMED_Q},
                                    {"source": "scopus", "new_records": 0, "query": PUBMED_Q}]}
        action = self.agent.choose_action(state)
        self.assertEqual(action.name, "probe_search_revision")
        self.assertTrue(action.input["probe"])
        self.assertEqual(action.input["query"], BROADER_Q)

    def test_a_probed_proposal_goes_to_a_human_gate_and_is_not_self_applied(self):
        state = {"status": "running", "active_queries": {"pubmed": PUBMED_Q},
                 "pending_revision": {"source": "pubmed", "proposed_query": BROADER_Q,
                                      "rationale": "missing synonym", "probe": {"total_available": 120}},
                 "search_history": [{"source": "pubmed", "new_records": 1, "query": PUBMED_Q},
                                    {"source": "scopus", "new_records": 0, "query": PUBMED_Q}]}
        action = self.agent.choose_action(state)
        self.assertEqual(action.name, "approve_search_revision")
        self.assertTrue(action.requires_human)
        self.assertEqual(action.input["previous_query"], PUBMED_Q)
        self.assertEqual(action.input["probe"]["total_available"], 120)
        # the change only exists as something to be applied on approval
        self.assertEqual(action.input["human_state_update"]["active_queries"], {"pubmed": BROADER_Q})

    def test_an_approved_revision_causes_the_database_to_be_searched_again(self):
        state = {"status": "running", "active_queries": {"pubmed": BROADER_Q},
                 "search_history": [{"source": "pubmed", "new_records": 1, "query": PUBMED_Q},
                                    {"source": "scopus", "new_records": 0, "query": PUBMED_Q}]}
        action = self.agent.choose_action(state)
        self.assertEqual((action.name, action.input["source"], action.input["query"]), ("search", "pubmed", BROADER_Q))

    def test_it_stops_when_the_strategist_concluded(self):
        state = {"status": "running", "search_strategy_conclusion": "nothing further to gain",
                 "search_history": [{"source": "pubmed", "new_records": 0, "query": PUBMED_Q},
                                    {"source": "scopus", "new_records": 0, "query": PUBMED_Q}]}
        action = self.agent.choose_action(state)
        self.assertEqual(action.name, "search_complete")
        self.assertTrue(action.requires_human)

    def test_the_round_budget_escalates_rather_than_looping(self):
        history = [{"source": "pubmed", "new_records": 0, "query": PUBMED_Q} for _ in range(4)]
        action = self.agent.choose_action({"status": "running", "search_history": history})
        self.assertEqual(action.name, "search_sufficiency_escalation")
        self.assertTrue(action.requires_human)

    def test_it_yields_while_a_human_decision_is_open(self):
        self.assertIsNone(self.agent.choose_action({"status": "awaiting_human_screening"}))
        self.assertIsNone(self.agent.choose_action({"status": "blocked"}))


class Adapter:
    """Returns more records once the query is broadened, so replanning is observable."""

    name = "pubmed"

    def __init__(self):
        self.queries = []

    def search(self, query, *, page=1, page_size=100):
        self.queries.append((query, page_size))
        count = 3 if query == BROADER_Q else 1
        records = [BibliographicRecord(f"paper {i}", "pubmed", doi=f"10.1/{i}") for i in range(count)]
        return SearchPage(records, count, page, page_size, None)


class LoopTests(unittest.TestCase):
    def test_the_agent_searches_reasons_probes_revises_and_stops(self):
        store = ReviewStateStore(":memory:")
        store.create("s", 1, {"status": "running", "records": {}, "prisma": {},
                              "minimum_unique_records": 50})
        repository = SearchRepository(store.connection)
        adapter = Adapter()
        strategist = SearchStrategyTool(ScriptedClient([
            {"action": "revise", "source": "pubmed", "proposed_query": BROADER_Q, "concept_block": "method",
             "change": "broaden", "expected_effect": "more records", "rationale": "a synonym is missing"},
            {"action": "conclude", "rationale": "the last round added nothing new"},
        ]), sources=["pubmed"], model_version="test-model")
        agent = AgenticSearchAgent(plan_for(("pubmed",)))
        runner = Orchestrator("s", store, agent, {
            "scholarly_search": ScholarlySearchTool({"pubmed": adapter}, repository),
            "search_strategy": strategist,
        }, max_steps=40)

        # round one, then reasoning, then a probe, then the reviewer is asked
        state = runner.run()
        self.assertEqual(state["pending_gate"], "approve_search_revision")
        self.assertEqual(state["status"], "awaiting_human")
        self.assertEqual(repository.count_records(), 1)
        self.assertEqual(adapter.queries[0][0], PUBMED_Q)
        self.assertEqual(adapter.queries[1], (BROADER_Q, 1))  # the probe: one page, one record
        self.assertEqual(state["pending_revision"]["probe"]["total_available"], 3)

        runner.approve_human(HumanDecision(True, "reviewer", "the synonym is in scope", decision=None))
        state = runner.run()
        self.assertEqual(state["pending_gate"], "search_complete")
        self.assertEqual(state["active_queries"], {"pubmed": BROADER_Q})
        self.assertEqual(state["query_revisions"][0]["proposed_query"], BROADER_Q)
        self.assertEqual(repository.count_records(), 3)  # the approved query found more
        self.assertEqual(state["search_strategy_conclusion"], "the last round added nothing new")

        # the reviewer confirms the search, which is the only way to leave this stage
        runner.approve_human(HumanDecision(True, "reviewer", "coverage is adequate"))
        final = store.get_state("s")
        self.assertTrue(final["search_approved"])
        self.assertEqual(final["search_sufficiency_basis"], "human_approval")

        actions = [event["action"] for event in store.events("s")]
        for expected in ("search", "plan_search_revision", "probe_search_revision",
                         "approve_search_revision", "human_decision_applied", "search_complete"):
            self.assertIn(expected, actions)
        # every reasoning step is its own provenance event
        planning = [e for e in store.events("s") if e["action"] == "plan_search_revision"]
        self.assertEqual(len(planning), 2)
        self.assertIn("proposal", json.loads(planning[0]["output_json"])["result"])

    def test_a_rejected_revision_blocks_rather_than_being_applied(self):
        store = ReviewStateStore(":memory:")
        store.create("r", 1, {"status": "running", "records": {}, "prisma": {},
                              "minimum_unique_records": 50})
        repository = SearchRepository(store.connection)
        strategist = SearchStrategyTool(ScriptedClient([
            {"action": "revise", "source": "pubmed", "proposed_query": BROADER_Q,
             "change": "broaden", "rationale": "a synonym is missing"}]), sources=["pubmed"])
        runner = Orchestrator("r", store, AgenticSearchAgent(plan_for(("pubmed",))), {
            "scholarly_search": ScholarlySearchTool({"pubmed": Adapter()}, repository),
            "search_strategy": strategist}, max_steps=40)
        runner.run()
        runner.approve_human(HumanDecision(False, "reviewer", "that widens the question"))
        state = store.get_state("r")
        self.assertEqual(state["status"], "blocked")
        self.assertNotIn("pubmed", state.get("active_queries") or {})  # never applied
        self.assertIn("that widens the question", state["last_error"])


if __name__ == "__main__":
    unittest.main()
