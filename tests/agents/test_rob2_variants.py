"""RoB 2's variants for cluster-randomized and crossover trials, as their 2021 cribsheets give them.

The flowcharts are transcribed a second time below as walks along their
arrows, written apart from ``rob2`` and checked against it on every answer.
Sources: RoB 2 CRT, version of 18 March 2021 (Eldridge et al.); RoB 2 for
crossover trials, preliminary version of 18 March 2021 (Higgins, Li, Sterne).
"""
import itertools
import tempfile
import unittest
from pathlib import Path

from kherad.agents.reporting.narrative import narrative_report
from kherad.agents.risk_bias import RiskBiasTool, rob2
from kherad.agents.risk_bias.evaluator import LLMRiskBiasAssessor
from kherad.infrastructure.llm import LLMSettings
from tests.support.report_review import COUNTS, review

L, S, H = "low", "some_concerns", "high"
Y, N = {"Y", "PY"}, {"N", "PN"}


def walk_1b(a):
    if a["1b.1"] in Y:
        return L
    if a["1b.2"] in Y:
        return H
    if a["1b.2"] in N:
        return S if a["1b.3"] in Y else L
    return H if a["1b.3"] in Y else S        # 1b.2 NI: the lower 1b.3 box


def walk_2_cluster(a):
    if a["2.1a"] in N:
        part1 = L if a["2.2"] in N else None
    else:
        part1 = L if a["2.1b"] in N and a["2.2"] in N else None
    if part1 is None:
        if a["2.3"] in N:
            part1 = L
        elif a["2.3"] not in Y:
            part1 = S
        elif a["2.4"] in N:
            part1 = S
        else:
            part1 = S if a["2.5"] in Y else H
    part2 = L if a["2.6"] in Y else S if a["2.7"] in N else H
    return H if H in (part1, part2) else S if S in (part1, part2) else L


def walk_3_cluster(a):
    if a["3.1a"] in Y and a["3.1b"] in Y:
        return L
    if a["3.2"] in Y or a["3.3"] in N:
        return L
    return S if a["3.4"] in N else H


def walk_4_cluster(a):
    if a["4.1"] in Y or a["4.2"] in Y:
        return H
    upper = a["4.2"] in N                    # N/PN to 4.2 is the upper track, NI the lower
    end = L if upper else S
    if a["4.3a"] in N or a["4.3b"] in N or a["4.4"] in N:
        return end
    return S if a["4.5"] in N else H


def walk_s(a):
    if a["S.3"] in N:
        return H
    if a["S.3"] not in Y:
        return S
    return L if a["S.1"] in Y or a["S.2"] in Y else S


def walk_5_crossover(a):
    chosen = [a["5.2"], a["5.3"], a["5.4"]]
    if any(x in Y for x in chosen):
        return H
    if all(x in N for x in chosen):
        return L if a["5.1"] in Y else S
    return S


CASES = [(rob2.CLUSTER, "recruitment", walk_1b), (rob2.CLUSTER, "deviations", walk_2_cluster),
         (rob2.CLUSTER, "missing_outcome", walk_3_cluster), (rob2.CLUSTER, "measurement", walk_4_cluster),
         (rob2.CROSSOVER, "period_carryover", walk_s), (rob2.CROSSOVER, "reporting", walk_5_crossover)]


class TheAlgorithms(unittest.TestCase):
    def test_every_answer_to_every_new_or_changed_domain(self):
        for variant, domain, walk in CASES:
            asked = rob2.questions(variant)[domain]
            with self.subTest(variant=variant, domain=domain):
                for combo in itertools.product(("Y", "PY", "PN", "N", "NI"), repeat=len(asked)):
                    given = dict(zip(asked, combo))
                    self.assertEqual(rob2.judge(domain, given, variant), walk(given), given)

    def test_the_domains_each_variant_leaves_alone_are_the_main_tools(self):
        main = rob2.questions()
        self.assertEqual(rob2.questions(rob2.CROSSOVER)["deviations"], main["deviations"])
        self.assertEqual(rob2.questions(rob2.CLUSTER)["reporting"], main["reporting"])
        given = {"1a.1": "Y", "1a.2": "NI", "1a.3": "Y"}
        self.assertEqual(rob2.judge("randomization", given, rob2.CLUSTER),
                         rob2.judge("randomization", {"1.1": "Y", "1.2": "NI", "1.3": "Y"}))

    def test_each_variant_asks_its_own_domains_in_order(self):
        self.assertEqual(list(rob2.questions(rob2.CLUSTER)), ["randomization", "recruitment", "deviations",
                                                              "missing_outcome", "measurement", "reporting"])
        self.assertEqual(list(rob2.questions(rob2.CROSSOVER)), ["randomization", "period_carryover", "deviations",
                                                                "missing_outcome", "measurement", "reporting"])


class WhichVariant(unittest.TestCase):
    def test_from_the_design(self):
        for design, variant in (("cluster randomised controlled trial", "cluster"), ("stepped-wedge trial", "cluster"),
                                ("randomised crossover trial", "crossover"), ("randomized cross-over study", "crossover"),
                                ("randomised controlled trial", "parallel"), (None, "parallel"),
                                ("cluster randomised crossover trial", "cluster")):
            self.assertEqual(rob2.variant_for(design), variant, design)


PAPER = "Twelve practices were randomised by computer. All patients were registered before randomisation."


class Recording:
    def __init__(self, answer):
        self.answer, self.sent = answer, []

    def complete_json(self, system, user):
        self.sent.append((system, user))
        return self.answer


class AClusterTrialIsAssessedWithItsVariant(unittest.TestCase):
    def test_end_to_end(self):
        client = Recording({"reported": True, "outcome": "x", "result": None, "domains": [
            {"domain": "recruitment", "uncertainty": "low", "rationale": "r", "answers": {
                "1b.1": {"answer": "Y", "quote": "All patients were registered before randomisation"},
                "1b.2": {"answer": "NA", "quote": None}, "1b.3": {"answer": "N", "quote": None}}}]})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "paper.txt"
            path.write_text(PAPER, encoding="utf-8")
            observation = RiskBiasTool(LLMRiskBiasAssessor(LLMSettings(model="m"), client)).execute(
                {"retrieval": {"r1": {"artifact_path": str(path)}}},
                type("Action", (), {"input": {"report_id": "r1", "frameworks": ["randomized_trials"],
                                              "study_design": "cluster randomised trial"}})())
        assessed = observation.result["assessment"]
        system, user = client.sent[0]
        self.assertIn("RoB 2 for cluster-randomized trials", user)
        self.assertIn('Domain "recruitment"', user)
        self.assertIn("Y/PY to 2.6, 5.1, 1a.1, 1a.2, 1b.1, 3.1a, 3.1b", system)
        self.assertEqual(assessed["variant"], "cluster")
        items = {i["domain"]: i for i in assessed["items"]}
        self.assertEqual(list(items), ["randomization", "recruitment", "deviations", "missing_outcome",
                                       "measurement", "reporting"])
        self.assertEqual(items["recruitment"]["judgment"], "low")
        self.assertTrue(items["recruitment"]["signalling"]["1b.1"]["verified"])

    def test_a_parallel_trial_is_asked_as_before(self):
        client = Recording({"reported": True, "domains": []})
        LLMRiskBiasAssessor(LLMSettings(model="m"), client)(PAPER, rob2_framework(), "r1", "h")
        self.assertIn("Signalling questions (RoB 2, effect of assignment to intervention):", client.sent[0][1])
        self.assertNotIn("recruitment", client.sent[0][1])


def rob2_framework():
    from kherad.agents.risk_bias import FRAMEWORKS_BY_NAME
    return FRAMEWORKS_BY_NAME["randomized_trials"]


class TheMethodsNameTheVariant(unittest.TestCase):
    def test_cluster_and_crossover(self):
        state = review()
        item = [{"domain": "randomization", "judgment": "low"}]
        state["risk_of_bias"] = {"10.1/a": {"framework": "randomized_trials", "variant": "cluster", "items": item},
                                 "10.1/b": {"framework": "randomized_trials", "variant": "crossover", "items": item}}
        bias = next(s for s in narrative_report(state, COUNTS, {})["sections"] if s["key"] == "bias")
        text = " ".join("".join(r["text"] for r in p) for p in bias["paragraphs"])
        self.assertIn("Cluster-randomized trials were assessed with RoB 2's variant for them (Eldridge S", text)
        self.assertIn("Crossover trials were assessed with RoB 2's preliminary variant", text)


if __name__ == "__main__":
    unittest.main()
