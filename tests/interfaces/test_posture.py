"""The authority and exposure posture of what ships, read from the files that ship it.

Each test states a sentence from a README that other code leans
on: a person decides every record, the workspace is reachable only from this
machine, no document leaves it unless the reviewer said so, and an agent cannot
reach what its phase may not see. Spread across the suites that exercise the
mechanisms, those sentences are prose; a default flipped in a shipped protocol,
the compose file or the CLI would pass every one of them. Here it is a red build.
"""
from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from kherad.application.agentic.capabilities import OA_ROUTES, capabilities
from kherad.application.automation import HUMAN_ONLY_GATES
from kherad.application.policy import apply_execution_policy
from kherad.domain.execution import ExecutionPolicy
from kherad.domain.state.keys import Phase
from kherad.infrastructure import ocr

ROOT = Path(__file__).resolve().parents[2]
SHIPPED_PROTOCOLS = sorted((ROOT / "examples").glob("*.json"))
LOOPBACK = ("127.0.0.1:", "localhost:", "[::1]:")

#: Retrieval routes that need a subscription or a publisher entitlement. The
#: agent may choose among open-access routes only (application/agentic/README.md).
SUBSCRIPTION_ROUTES = {"elsevier_api", "wiley_tdm"}


class ARecordDecisionIsAPersons(unittest.TestCase):
    def test_protocols_are_shipped(self):
        # Without this, a moved examples/ directory would make every loop below vacuous.
        self.assertGreaterEqual(len(SHIPPED_PROTOCOLS), 2)

    def test_every_shipped_protocol_puts_a_person_on_every_record(self):
        for path in SHIPPED_PROTOCOLS:
            with self.subTest(protocol=path.name):
                config = json.loads(path.read_text())
                policy = ExecutionPolicy.from_config(config)
                self.assertFalse(policy.automated)
                self.assertEqual(policy.decides_records("screening"), "human")
                self.assertEqual(policy.decides_records("fulltext_eligibility"), "human")
                self.assertTrue(policy.requires_human("final"))
                self.assertFalse(policy.allow_heuristic_evaluators)
                # Three independent recommendations, then a person.
                self.assertEqual(config["screening_policy"]["number_of_agents"], 3)

    def test_a_protocol_that_says_nothing_waits_for_a_person(self):
        policy = ExecutionPolicy.from_config({})
        self.assertEqual(policy.mode, "human_in_loop")
        self.assertEqual(policy.human_checkpoints, {"screening", "eligibility", "risk_bias", "final"})
        self.assertFalse(policy.allow_heuristic_evaluators)

    def test_choosing_human_in_the_loop_without_ticking_boxes_means_the_protocol_default(self):
        """The form and the protocol kept separate defaults, and the form's lacked risk_bias:
        the runner then adjudicated risk of bias for a reviewer who had asked to be in the loop."""
        expected = ExecutionPolicy.from_config({}).human_checkpoints
        for mode in ("human_in_loop", "step_by_step"):
            with self.subTest(mode=mode):
                stored = apply_execution_policy(None, {"mode": mode})
                self.assertEqual(set(stored["human_checkpoints"]), expected)
                self.assertEqual(ExecutionPolicy.from_config({"execution_policy": stored}).human_checkpoints,
                                 expected)
        form = (ROOT / "ui" / "js" / "pages" / "protocol.js").read_text()
        fallback = form[form.index("const xcps"):].split("\n", 1)[0]
        self.assertEqual(set(re.findall(r'"(\w+)"', fallback.split(": [", 1)[1])), expected)

    def test_a_gate_nobody_classified_waits_even_in_an_automated_review(self):
        automated = ExecutionPolicy.from_config({"execution_policy": {"mode": "automated"}})
        self.assertTrue(automated.automated)
        self.assertTrue(automated.gate_requires_human("a_gate_added_later"))

    def test_the_unattended_runner_never_takes_a_record_decision_or_signs_off(self):
        self.assertLessEqual({"evidence_human_review", "complete_review"}, HUMAN_ONLY_GATES)


class NothingThatServesAGateImportsAModelClient(unittest.TestCase):
    """What a reviewer answers is built from what is persisted, never from a model call in the request.

    This checks direct imports, which is what an import can tell: importing
    ``kherad`` loads every model client, so a check of what is loaded would
    flag every file. It stops a new direct dependency; it cannot see a call made
    through an object the path already holds, such as the service's orchestrator.
    """

    SERVING = ["src/kherad/domain/derivations", "src/kherad/interfaces/http",
               "src/kherad/application/service/queue.py", "src/kherad/application/service/decisions.py",
               "src/kherad/application/service/views.py", "src/kherad/application/service/records.py"]
    MODEL_CLIENTS = ("kherad.infrastructure.llm", "kherad.infrastructure.tool_chat",
                     "kherad.infrastructure.vision", "kherad.infrastructure.anthropic_messages",
                     "kherad.infrastructure.ocr", "kherad.application.agentic",
                     "kherad.agents.planning.llm_planner", "openai", "anthropic")

    def imports(self, path):
        package = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts[:-1])
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                # ``from ..infrastructure import llm`` names its module relative to this file's package.
                base = ".".join(package.split(".")[:len(package.split(".")) - node.level + 1]) if node.level else ""
                module = ".".join(part for part in (base, node.module or "") if part)
                yield module
                yield from (f"{module}.{alias.name}" for alias in node.names)

    def test_a_relative_import_is_resolved_before_it_is_judged(self):
        path = ROOT / "src" / "kherad" / "domain" / "derivations" / "pending.py"
        with patch.object(Path, "read_text", lambda self, *a, **k: "from ...infrastructure import llm\n"):
            self.assertIn("kherad.infrastructure.llm", list(self.imports(path)))

    def test_nothing_that_serves_a_gate_imports_a_model_client(self):
        files = [p for entry in self.SERVING for p in
                 ((ROOT / entry).rglob("*.py") if (ROOT / entry).is_dir() else [ROOT / entry])]
        self.assertGreater(len(files), 10)
        for path in files:
            for name in self.imports(path):
                with self.subTest(module=str(path.relative_to(ROOT)), imports=name):
                    self.assertFalse(name.startswith(self.MODEL_CLIENTS) or name.endswith(".evaluator"),
                                     f"{path.name} imports {name}")


class OnlyThisMachineCanReachTheWorkspace(unittest.TestCase):
    def test_the_cli_binds_loopback_unless_told_otherwise(self):
        # main() loads this machine's .env into os.environ; left in place, a later
        # test finds a real model endpoint and waits on the network.
        with patch("kherad.interfaces.cli.serve.cmd_serve") as serve, \
                patch("kherad.interfaces.cli.load_env"), patch.dict(os.environ), \
                patch("logging.basicConfig"), patch.object(sys, "argv", ["kherad", "serve", "some-review"]):
            from kherad.interfaces.cli import main
            main()
        args = serve.call_args.args[0]
        self.assertEqual(args.host, "127.0.0.1")
        self.assertFalse(args.insecure_allow_remote)
        self.assertIsNone(args.tls_cert)

    def test_the_launcher_adds_no_bind_or_remote_flags(self):
        launcher = (ROOT / "run-workspace.sh").read_text()
        # The invocation, the last mention: the script also starts 9router, bound
        # to loopback with its own --host, and names this command in a message.
        command = launcher[launcher.rindex("kherad.interfaces.cli serve"):]
        self.assertNotIn("--host", command)
        self.assertNotIn("--insecure-allow-remote", command)

    def run_entrypoint(self, **env):
        """Run the container entrypoint with ``kherad`` stubbed to print the arguments it was given."""
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "bin" / "kherad"
            stub.parent.mkdir()
            stub.write_text('#!/bin/sh\necho "$@"\n')
            stub.chmod(0o755)
            (Path(tmp) / "reviews" / "some-review").mkdir(parents=True)
            done = subprocess.run(["sh", str(ROOT / "docker" / "entrypoint.sh")], capture_output=True, text=True,
                                  timeout=30, env={"PATH": f"{stub.parent}:/usr/bin:/bin",
                                                   "KHERAD_DATA_DIR": str(Path(tmp) / "reviews"), **env})
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip().splitlines()[-1].split()

    def test_the_container_binds_loopback_unless_the_deployment_says_otherwise(self):
        default = self.run_entrypoint()
        self.assertEqual(default[default.index("--host") + 1], "127.0.0.1")
        self.assertNotIn("--insecure-allow-remote", default)
        # The bridged form has to ask for every interface, and then says it is insecure.
        bridged = self.run_entrypoint(KHERAD_HOST="0.0.0.0")
        self.assertEqual(bridged[bridged.index("--host") + 1], "0.0.0.0")
        self.assertIn("--insecure-allow-remote", bridged)

    def test_compose_publishes_nothing_beyond_loopback(self):
        compose = yaml.safe_load((ROOT / "compose.yaml").read_text())
        workspace = compose["services"]["workspace"]
        # Bridged, so it works on Docker Desktop too: the server binds every
        # interface of the container and the publication is what keeps it
        # private, so there must be one and it must be loopback's.
        self.assertEqual(workspace["environment"]["KHERAD_HOST"], "0.0.0.0")
        self.assertNotIn("network_mode", workspace)
        self.assertTrue(workspace["ports"])
        for name, service in compose["services"].items():
            for port in service.get("ports", []):
                with self.subTest(service=name, port=port):
                    self.assertTrue(str(port).startswith(LOOPBACK), f"{name} publishes {port} beyond loopback")

    def test_the_host_network_override_binds_loopback(self):
        # With the host's network there is no publication to keep it private:
        # the bind address is the whole of it.
        text = (ROOT / "compose.host.yaml").read_text().replace("!reset", "")
        workspace = yaml.safe_load(text)["services"]["workspace"]
        self.assertEqual(workspace["network_mode"], "host")
        self.assertEqual(workspace["environment"]["KHERAD_HOST"], "127.0.0.1")

    def test_the_container_reaches_a_model_on_the_host_by_the_hosts_name(self):
        # 127.0.0.1 inside a bridged container is the container; the stub prints
        # nothing of the environment, so read what the entrypoint says it did.
        with tempfile.TemporaryDirectory() as tmp:
            stub = Path(tmp) / "bin" / "kherad"
            stub.parent.mkdir()
            stub.write_text('#!/bin/sh\n[ "$1" = serve ] && echo "url=$KHERAD_LLM_BASE_URL"\nexit 0\n')
            stub.chmod(0o755)
            (Path(tmp) / "reviews" / "some-review").mkdir(parents=True)
            env = {"PATH": f"{stub.parent}:/usr/bin:/bin", "KHERAD_DATA_DIR": str(Path(tmp) / "reviews"),
                   "KHERAD_LLM_BASE_URL": "http://127.0.0.1:11434/v1"}
            entrypoint = ["sh", str(ROOT / "docker" / "entrypoint.sh")]
            bridged = subprocess.run(entrypoint, capture_output=True, text=True, timeout=30,
                                     env={**env, "KHERAD_HOST": "0.0.0.0"})
            shared = subprocess.run(entrypoint, capture_output=True, text=True, timeout=30, env=env)
        self.assertEqual(bridged.stdout.strip().splitlines()[-1], "url=http://host.docker.internal:11434/v1")
        self.assertEqual(shared.stdout.strip().splitlines()[-1], "url=http://127.0.0.1:11434/v1")


class NothingLeavesTheMachineUnlessAsked(unittest.TestCase):
    def test_no_ocr_backend_is_chosen_for_the_reviewer(self):
        environment = {k: v for k, v in os.environ.items() if k != "KHERAD_OCR"}
        with patch.dict(os.environ, environment, clear=True):
            self.assertIsNone(ocr.configured_backend())

    def test_an_agent_cannot_choose_a_subscription_route(self):
        self.assertFalse(OA_ROUTES & SUBSCRIPTION_ROUTES)
        every_route = SimpleNamespace(routes=[SimpleNamespace(name=name)
                                              for name in sorted(OA_ROUTES | SUBSCRIPTION_ROUTES)])
        offered = next(s["function"]["parameters"]["properties"]["route"]["enum"]
                       for s in capabilities(Phase.RETRIEVAL, every_route)
                       if s["function"]["name"] == "try_retrieval_route")
        self.assertTrue(offered)
        self.assertFalse(set(offered) & SUBSCRIPTION_ROUTES)

    def test_a_screening_agent_has_no_route_to_a_paper_or_the_network(self):
        names = {s["function"]["name"] for s in capabilities(Phase.SCREENING, SimpleNamespace(routes=[]))}
        self.assertEqual(names, {"finish_unresolved", "run_assessment", "inspect_evidence"})


if __name__ == "__main__":
    unittest.main()
