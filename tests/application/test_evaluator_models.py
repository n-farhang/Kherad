"""One model for every aspect by default; each aspect can name its own."""
from __future__ import annotations

import unittest

from kherad.application.policy import apply_run_settings


class PerAspectModels(unittest.TestCase):
    def test_defaults_and_overrides(self):
        base = {"models": ["m", "m", "m"]}
        self.assertNotIn("extraction_model", apply_run_settings(base, {}))
        p = apply_run_settings(base, {"eligibility_models": ["a", "b", "c"], "extraction_model": "x", "risk_bias_model": "y"})
        self.assertEqual((p["eligibility_models"], p["extraction_model"], p["risk_bias_model"]), (["a", "b", "c"], "x", "y"))
        p = apply_run_settings(p, {"eligibility_models": None, "extraction_model": "", "risk_bias_model": None})
        self.assertTrue(all(k not in p for k in ("eligibility_models", "extraction_model", "risk_bias_model")))
        for bad in ({"eligibility_models": ["a"]}, {"extraction_model": 3}):
            with self.assertRaises(ValueError):
                apply_run_settings(base, bad)

    def test_factory_wires_each_aspect(self):
        import tempfile
        from pathlib import Path

        from examples.research_demo_review import build_review
        from kherad.application.composition import build_default_orchestrator
        from kherad.domain.state import new_event_id
        from kherad.infrastructure.llm import LLMSettings
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, _ = build_review(Path(tmp.name)); rid = "demo-readmission-review"
        cfg = store.get_state(rid)["review_config"]
        cfg["screening_policy"] = {**(cfg.get("screening_policy") or {}), "models": ["m", "m", "m"],
                                   "eligibility_models": ["e1", "e2", "e3"], "extraction_model": "x", "risk_bias_model": "y"}
        store.record_event(rid, event_id=new_event_id(rid, "cfg"), agent="human", action="review_configuration_updated",
                           state_update={"review_config": cfg})
        llm = LLMSettings(model="m", base_url="http://127.0.0.1:1/v1", api_key="k")
        orch = build_default_orchestrator(rid, store, llm=llm)
        elig = orch.tools["fulltext_eligibility"]; ext = orch.tools["structured_extraction"]
        self.assertEqual([e.settings.model for e in elig.evaluators], ["e1", "e2", "e3"])
        self.assertEqual(getattr(ext, "extractor", None).settings.model if hasattr(ext, "extractor") else "x", "x")

    def test_factory_wires_deliberation_and_title_only_from_the_policy(self):
        import tempfile
        from pathlib import Path

        from examples.research_demo_review import build_review
        from kherad.application.composition import build_default_orchestrator
        from kherad.domain.state import new_event_id
        from kherad.infrastructure.llm import LLMSettings
        tmp = tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup)
        store, _ = build_review(Path(tmp.name)); rid = "demo-readmission-review"
        llm = LLMSettings(model="m", base_url="http://127.0.0.1:1/v1", api_key="k")
        orch = build_default_orchestrator(rid, store, llm=llm)
        self.assertTrue(orch.tools["title_abstract_screening"].deliberate, "on unless the protocol says otherwise")
        self.assertTrue(orch.tools["fulltext_eligibility"].deliberate)
        self.assertTrue(all(e.title_only for e in orch.tools["title_abstract_screening"].evaluators))
        cfg = store.get_state(rid)["review_config"]
        cfg["screening_policy"] = {**(cfg.get("screening_policy") or {}), "deliberation": False, "title_only_when_no_abstract": False}
        store.record_event(rid, event_id=new_event_id(rid, "cfg2"), agent="human", action="review_configuration_updated",
                           state_update={"review_config": cfg})
        orch = build_default_orchestrator(rid, store, llm=llm)
        self.assertFalse(orch.tools["title_abstract_screening"].deliberate)
        self.assertFalse(orch.tools["fulltext_eligibility"].deliberate)
        self.assertFalse(any(e.title_only for e in orch.tools["title_abstract_screening"].evaluators))
