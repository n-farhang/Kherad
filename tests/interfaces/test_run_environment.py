"""A review can say which build and which model settings produced its automated steps."""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from kherad.agents.reporting.tool import build_prisma_report
from kherad.application.orchestrator import Orchestrator
from kherad.domain.contracts import Action, Observation
from kherad.domain.run_environment import RECORDED, disclosure_gaps, environment_update, environments_used
from kherad.domain.state.keys import StateKey
from kherad.infrastructure import environment
from kherad.infrastructure.llm import LLMSettings
from kherad.infrastructure.store import ReviewStateStore


def scratch_repo(root: Path) -> None:
    """Commit ``root`` as a new repository of its own, whatever git variables are exported.

    A git hook exports GIT_DIR, and in a linked worktree it is absolute: these
    commands inherited it, re-initialised the real repository as bare and
    committed this scratch tree over the branch being pushed.
    """
    local = subprocess.run(["git", "rev-parse", "--local-env-vars"], capture_output=True, text=True,
                           check=True).stdout.split()
    clean = {k: v for k, v in os.environ.items() if k not in local}
    for args in (["init", "-q"], ["add", "."],
                 ["-c", "user.email=a@b", "-c", "user.name=a", "commit", "-qm", "m"]):
        subprocess.run(["git", "-C", str(root), *args], check=True, env=clean)


def env(commit="abc", dirty=False, model="qwen3:32b", provider="local"):
    return {"code": {"kherad_version": "0.4.0", "git_commit": commit, "git_dirty": dirty,
                     "python": "3.12", "platform": "Linux-x86_64"},
            "models": [{"ref": model, "provider": provider}], "heuristic_evaluators": False,
            "switches": {"agentic": False}}


class Waiting:
    """A planner for a review waiting on a person: run() returns before choosing anything."""
    name = "production_review_orchestrator"

    def choose_action(self, state):
        raise AssertionError("not reached")


class OneStep:
    """Runs one tool action, which leaves the review waiting on a person."""
    name = "production_review_orchestrator"

    def choose_action(self, state):
        return Action("screen", "echo", {})


class Echo:
    name = "echo"

    def execute(self, state, action):
        return Observation(True, result={"state_update": {"status": "awaiting_human"}})


def orchestrator(store, environment_, planner=None):
    runner = Orchestrator("r", store, planner or OneStep(), {"echo": Echo()})
    runner.environment = environment_
    return runner


def step(store, environment_):
    """Let the waiting review run again, and take one automated step under ``environment_``."""
    store.record_event("r", event_id=f"resume-{len(store.events('r'))}", action="review_resumed",
                       agent="human", state_update={"status": "running"})
    orchestrator(store, environment_).run()


def recorded(store, review="r"):
    return [e for e in store.events(review) if e["action"] == RECORDED]


def recorded_event(environment_):
    return {"action": RECORDED, "output": {"state_update": {StateKey.RUN_ENVIRONMENT: {
        "fingerprint": str(environment_["code"]["git_commit"]), "environment": environment_}}}}


TOOL_STEP = {"tool": "t", "agent": "a"}


class Capture(unittest.TestCase):
    def test_a_model_is_identified_without_its_key_or_credentials(self):
        settings = LLMSettings(model="m", base_url="https://user:secret@llm.example:8443/v1?key=k",
                               api_key="sk-live", provider="local", temperature=0.2,
                               extra={"extra": {"extra_body": {"top_p": 0.9, "api_key": "sk-body"}}})
        identity = environment.model_identity(settings)
        self.assertEqual(identity["endpoint"], "https://llm.example:8443")
        for secret in ("secret", "sk-live", "sk-body"):
            self.assertNotIn(secret, json.dumps(identity))
        self.assertEqual((identity["ref"], identity["temperature"]), ("m", 0.2))

    def test_sampling_parameters_passed_through_to_the_server_are_part_of_the_identity(self):
        plain = environment.model_identity(LLMSettings(model="m"))
        nucleus = environment.model_identity(LLMSettings(model="m", extra={"extra": {"extra_body": {"top_p": 0.1}}}))
        self.assertNotEqual(plain, nucleus)
        self.assertEqual(nucleus["extra_body"], {"top_p": 0.1})

    def test_equal_environments_capture_equal_whatever_the_order_of_the_roles(self):
        a, b = LLMSettings(model="a"), LLMSettings(model="b")
        with patch.object(environment, "code_identity", lambda: {"git_commit": "x"}):
            self.assertEqual(environment.capture_environment([a, b, None, a]),
                             environment.capture_environment([b, a]))

    def test_a_kernel_update_is_not_a_new_environment(self):
        environment.code_identity.cache_clear()
        self.addCleanup(environment.code_identity.cache_clear)
        with patch("platform.release", return_value="9.9.9-other"):
            self.assertNotIn("9.9.9", environment.code_identity()["platform"])

    def test_a_commit_is_named_only_for_this_packages_own_checkout(self):
        """An enclosing repository would otherwise lend its commit to code it does not contain."""
        environment.code_identity.cache_clear()
        self.addCleanup(environment.code_identity.cache_clear)
        with patch.object(environment, "_git", side_effect=lambda *a: "/somewhere/else" if "--show-toplevel" in a
                          else "deadbeef"):
            code = environment.code_identity()
        self.assertIsNone(code["git_commit"])
        self.assertIsNone(code["git_dirty"])

    def test_a_new_untracked_module_in_the_package_is_uncommitted_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "src").mkdir()
            (root / "src" / "a.py").write_text("x = 1\n")
            scratch_repo(root)
            (root / "notes.md").write_text("not code\n")
            environment.code_identity.cache_clear()
            self.addCleanup(environment.code_identity.cache_clear)
            with patch.object(environment, "_PACKAGE_ROOT", root):
                self.assertFalse(environment.code_identity()["git_dirty"])
                (root / "src" / "new_module.py").write_text("y = 2\n")
                environment.code_identity.cache_clear()
                self.assertTrue(environment.code_identity()["git_dirty"])

    def test_a_scratch_repository_leaves_the_one_a_hook_names_alone(self):
        with tempfile.TemporaryDirectory() as outer, tempfile.TemporaryDirectory() as tmp:
            real = Path(outer).resolve()
            (real / "keep.txt").write_text("kept\n")
            scratch_repo(real)
            head = subprocess.run(["git", "-C", outer, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
            (Path(tmp) / "a.py").write_text("x = 1\n")
            with patch.dict(os.environ, {"GIT_DIR": str(real / ".git")}):   # what a worktree's hook exports
                scratch_repo(Path(tmp))
            after = subprocess.run(["git", "-C", outer, "rev-parse", "HEAD"], capture_output=True, text=True).stdout
            bare = subprocess.run(["git", "-C", outer, "config", "core.bare"], capture_output=True, text=True).stdout
            self.assertEqual(after, head, "the scratch commit landed on the repository the hook named")
            self.assertEqual(bare.strip(), "false")
            self.assertTrue((Path(tmp) / ".git").is_dir())

    def test_the_agent_controller_is_recorded_with_the_settings_it_is_called_with(self):
        from kherad.application.agentic.composition import enable_phase_agents
        runner = Orchestrator("r", ReviewStateStore(":memory:"), OneStep(), {})
        runner.prompt_version = "p"
        with patch.dict("os.environ", {"KHERAD_AGENTIC": "1", "KHERAD_AGENTIC_TEMPERATURE": "1.0"}):
            used = enable_phase_agents(runner, LLMSettings(model="m", temperature=0.0, max_output_tokens=9000))
        self.assertEqual((used.temperature, used.max_output_tokens), (1.0, 4000))
        with patch.dict("os.environ", {"KHERAD_AGENTIC": "0"}):
            self.assertIsNone(enable_phase_agents(runner, LLMSettings(model="m")))


class Digests(unittest.TestCase):
    """Which weights a local tag meant, from the endpoint's own listing."""

    def setUp(self):
        environment._digests.clear()
        self.addCleanup(environment._digests.clear)

    def test_the_listing_is_read_beside_the_openai_compatible_path(self):
        from kherad.infrastructure.providers import local_model_digests
        seen = []
        def get(url, headers, timeout):
            seen.append(url)
            return type("R", (), {"status_code": 200, "json": lambda self: {"models": [
                {"name": "qwen3:latest", "digest": "abc123"}, {"name": "no-digest"}]}})()
        self.assertEqual(local_model_digests("http://127.0.0.1:11434/v1/", get=get), {"qwen3:latest": "abc123"})
        self.assertEqual(seen, ["http://127.0.0.1:11434/api/tags"])

    def test_an_endpoint_that_cannot_say_is_unknown(self):
        from kherad.infrastructure.providers import local_model_digests
        missing = type("R", (), {"status_code": 404, "json": lambda self: {}})()
        self.assertIsNone(local_model_digests("http://vllm:8000/v1", get=lambda *a, **k: missing))
        self.assertIsNone(local_model_digests("http://x/v1", get=lambda *a, **k: (_ for _ in ()).throw(OSError())))
        self.assertIsNone(local_model_digests(None))

    def served(self, settings, listing, calls=None):
        def lookup(base_url, api_key=None):
            if calls is not None:
                calls.append(base_url)
            return listing
        with patch.dict("os.environ", {"KHERAD_RECORD_MODEL_DIGESTS": "1"}), \
                patch("kherad.infrastructure.providers.local_model_digests", lookup):
            return environment.served_digest(settings)

    def test_an_untagged_name_means_latest(self):
        local = LLMSettings(model="qwen3", base_url="http://127.0.0.1:11434/v1")
        self.assertEqual(self.served(local, {"qwen3:latest": "d1"}), "d1")
        self.assertIsNone(self.served(LLMSettings(model="qwen3:32b", base_url="http://h/v1"), {"qwen3:latest": "d1"}))

    def test_nothing_is_asked_unless_the_command_line_asked_for_it(self):
        with patch.dict("os.environ", {"KHERAD_RECORD_MODEL_DIGESTS": "0"}), \
                patch("kherad.infrastructure.providers.local_model_digests",
                      side_effect=AssertionError("asked")):
            self.assertIsNone(environment.served_digest(LLMSettings(model="m", base_url="http://h/v1")))
        hosted = LLMSettings(model="gpt-5", provider="openai", base_url="https://api.openai.com/v1")
        self.assertIsNone(self.served(hosted, {"gpt-5": "x"}))

    def test_the_listing_is_asked_at_most_once_a_minute_per_endpoint(self):
        calls = []
        local = LLMSettings(model="qwen3:latest", base_url="http://127.0.0.1:11434/v1")
        for _ in range(3):
            self.served(local, {"qwen3:latest": "d1"}, calls)
        self.assertEqual(len(calls), 1)
        with patch.object(environment, "DIGEST_TTL_SECONDS", -1):
            self.served(local, {"qwen3:latest": "d2"}, calls)
        self.assertEqual(len(calls), 2)

    def test_every_command_the_cli_runs_records_digests(self):
        seen = {}
        def serve(args):
            import os
            seen["flag"] = os.environ.get("KHERAD_RECORD_MODEL_DIGESTS")
        with patch("kherad.interfaces.cli.serve.cmd_serve", serve), patch("kherad.interfaces.cli.load_env"), \
                patch.dict("os.environ", {}, clear=False), patch("logging.basicConfig"), \
                patch("sys.argv", ["kherad", "serve", "some-review"]):
            import os
            os.environ.pop("KHERAD_RECORD_MODEL_DIGESTS", None)
            from kherad.interfaces.cli import main
            main()
        self.assertEqual(seen["flag"], "1")

    def test_a_model_pulled_while_the_workspace_runs_is_a_new_environment(self):
        store = ReviewStateStore(":memory:")
        store.create("r", 1, {"status": "running"})
        digest = {"value": "old"}
        local = LLMSettings(model="qwen3:latest", base_url="http://127.0.0.1:11434/v1")
        runner = orchestrator(store, None)
        runner.environment_source = lambda: environment.capture_environment(
            [local], digest=lambda settings: digest["value"])
        runner.run()
        digest["value"] = "new"
        store.record_event("r", event_id="resume", action="review_resumed", agent="human",
                           state_update={"status": "running"})
        runner.run()
        used = environments_used(store.events("r"))
        self.assertEqual([u["environment"]["models"][0]["digest"] for u in used], ["old", "new"])
        # A digest pins the tag, so the report does not ask for one.
        self.assertFalse([g for g in disclosure_gaps(store.events("r")) if "digest" in g])


class Recording(unittest.TestCase):
    def setUp(self):
        self.store = ReviewStateStore(":memory:")
        self.store.create("r", 1, {"status": "running"})

    def test_an_environment_is_recorded_before_the_first_step_it_runs_and_again_when_it_changes(self):
        orchestrator(self.store, env()).run()
        step(self.store, env())
        self.assertEqual(len(recorded(self.store)), 1)
        step(self.store, env(commit="def"))
        self.assertEqual(len(recorded(self.store)), 2)
        state = self.store.get_state("r")
        self.assertEqual(state[StateKey.RUN_ENVIRONMENT]["environment"]["code"]["git_commit"], "def")
        # The ledger alone reproduces it.
        self.assertEqual(self.store.reconstruct_state("r")[StateKey.RUN_ENVIRONMENT],
                         state[StateKey.RUN_ENVIRONMENT])
        # Each record sits immediately before the step that ran under it.
        actions = [e["action"] for e in self.store.events("r")]
        for index, action in enumerate(actions):
            if action == RECORDED:
                self.assertEqual(actions[index + 1], "screen")

    def test_a_review_waiting_on_a_person_records_nothing_however_often_it_is_run(self):
        """The supervisor calls run() on every tick; restarts on other builds used to add environments."""
        self.store.create("waiting", 1, {"status": "awaiting_human"})
        for commit in ("A", "B", "A", "B"):
            runner = Orchestrator("waiting", self.store, Waiting(), {})
            runner.environment = env(commit=commit)
            runner.run()
        self.assertEqual(recorded(self.store, "waiting"), [])

    def test_an_orchestrator_without_an_environment_records_nothing(self):
        orchestrator(self.store, None).run()
        self.assertEqual(recorded(self.store), [])
        self.assertIsNone(environment_update({}, None))

    def test_every_event_names_the_one_before_it_as_its_parent(self):
        """Keyword arguments evaluate left to right; each event used to name itself."""
        orchestrator(self.store, env()).run()
        events = self.store.events("r")
        self.assertEqual([e["action"] for e in events if e["parent_event"] == e["event_id"]], [])
        chained = [e for e in events if e["action"] in {RECORDED, "screen"}]
        self.assertEqual(chained[1]["parent_event"], chained[0]["event_id"])


class Disclosure(unittest.TestCase):
    def setUp(self):
        self.store = ReviewStateStore(":memory:")
        self.store.create("r", 1, {"status": "running"})

    def test_every_environment_a_step_ran_under_is_listed_in_order_with_its_steps(self):
        orchestrator(self.store, env(commit="one")).run()
        step(self.store, env(commit="two", model="gpt-oss:20b"))
        used = environments_used(self.store.events("r"))
        self.assertEqual([u["environment"]["code"]["git_commit"] for u in used], ["one", "two"])
        self.assertEqual([u["automated_steps"] for u in used], [1, 1])
        self.assertTrue(all(u["from"] and u["fingerprint"] for u in used))

    def test_an_environment_recorded_while_nothing_ran_is_not_one_the_review_used(self):
        """Ledgers written before recording was lazy hold such records; they must not be disclosed."""
        events = [recorded_event(env()), TOOL_STEP, recorded_event(env(commit="idle", dirty=True))]
        self.assertEqual([u["fingerprint"] for u in environments_used(events)], ["abc"])
        self.assertEqual(disclosure_gaps(events), [])

    def test_gaps_name_what_the_methods_section_still_has_to_say(self):
        self.assertEqual(disclosure_gaps([]), [])
        self.assertIn("were not recorded", disclosure_gaps([TOOL_STEP])[0])
        self.assertIn("1 automated step(s) ran before",
                      disclosure_gaps([TOOL_STEP, recorded_event(env()), TOOL_STEP])[0])
        gaps = disclosure_gaps([recorded_event(env()), TOOL_STEP,
                                recorded_event(env(commit="b", dirty=True)), TOOL_STEP])
        self.assertEqual(len(gaps), 2)
        self.assertIn("2 different setups", gaps[0])
        self.assertIn("uncommitted changes", gaps[1])
        self.assertIn("not identified by a commit", disclosure_gaps([recorded_event(env(commit=None)), TOOL_STEP])[0])
        self.assertIn("qwen3:latest", disclosure_gaps([recorded_event(env(model="qwen3:latest")), TOOL_STEP])[0])
        self.assertIn("qwen3 is named by a tag", disclosure_gaps([recorded_event(env(model="qwen3")), TOOL_STEP])[0])
        self.assertEqual(disclosure_gaps([recorded_event(env(model="gpt-5", provider="openai")), TOOL_STEP]), [])

    def test_a_step_in_the_same_second_as_the_first_record_is_ordered_by_the_ledger(self):
        same = "2026-09-29T10:00:00+00:00"
        events = [{**TOOL_STEP, "timestamp": same}, {**recorded_event(env()), "timestamp": same},
                  {**TOOL_STEP, "timestamp": same}]
        self.assertIn("1 automated step(s) ran before", disclosure_gaps(events)[0])

    def test_the_report_carries_the_environments(self):
        orchestrator(self.store, env()).run()
        report = build_prisma_report(self.store.get_state("r"), self.store.events("r"))
        self.assertEqual(len(report["environments"]), 1)
        self.assertFalse([f for f in report["missing_fields"] if f.startswith("software and models used")])
        # The environment event is not automation acting on evidence.
        self.assertEqual([row["tool"] for row in report["automation"]], ["echo"])


if __name__ == "__main__":
    unittest.main()


class RecordedBeforeTheRename(unittest.TestCase):
    """The ledger is never rewritten, so an environment recorded before the project was renamed keeps its old key."""

    def test_the_old_version_key_reads_as_the_current_one(self):
        old = env()
        old["code"] = {("agentslr_version" if k == "kherad_version" else k): v for k, v in old["code"].items()}
        events = [{"action": RECORDED, "timestamp": "t0",
                   "output": {"state_update": {StateKey.RUN_ENVIRONMENT: {"environment": old, "fingerprint": "f"}}}},
                  {"action": "screen", "tool": "screening_tool", "agent": "screening_agent", "timestamp": "t1"}]
        used = environments_used(events)
        self.assertEqual(used[0]["environment"]["code"]["kherad_version"], "0.4.0")
        self.assertNotIn("agentslr_version", used[0]["environment"]["code"])
