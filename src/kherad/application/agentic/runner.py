"""One model/tool turn per orchestrator action, committed with its session state."""
from __future__ import annotations

import copy
import hashlib
import json
import time
from typing import Any

from kherad.application.agentic import search
from kherad.application.agentic.assessment import pack, prepare_tool, substituted, validation_issues
from kherad.application.agentic.capabilities import SUPPLIED, capabilities, parse_call, recovery_capabilities
from kherad.application.agentic.retrieval import supplied_first, try_route, unavailable
from kherad.application.agentic.scope import TOOL_PHASES, authorize, brief, evidence, record_id, session_key
from kherad.application.agentic.settings import AgentLimits
from kherad.domain.contracts import Action, Observation
from kherad.domain.state.keys import Phase, StateKey
from kherad.infrastructure.prompts import prompts

#: What a phase agent is told, from ``phase_agent.prompt.yaml`` beside this module: the
#: system message, the correction, and (in capabilities.py) its tools.
PROMPTS = prompts("phase_agent")
#: What a retrieval session is told besides (``retrieval_agent.prompt.yaml``).
RETRIEVAL_PROMPTS = prompts("retrieval_agent")
PROMPT_VERSION = PROMPTS.version
#: The room a reply needs beyond the prompt that carries it. Tokens are counted
#: per turn, prompt and reply, and every turn resends the conversation, so the
#: next turn costs about the last one plus a reply; below that, no reply fits.
#: A reply cut off at the limit read as a broken model -- "tool-calling failed
#: twice" -- and blocked the review without one assessment. The budget is
#: spent; the phase's own assessment runs.
REPLY_FLOOR = 2000
#: Reads of the document before the first assessment. The evaluators read all
#: of it; an agent that read it first, a chunk a turn, spent its whole budget
#: doing so and never assessed.
INSPECTIONS_BEFORE_ASSESSMENT = 2
RETRIEVAL_PROMPT_VERSION = RETRIEVAL_PROMPTS.version
#: Items set aside and still undecided in a phase before another failure stops
#: the review instead. A model that fails every record alike -- uninstalled,
#: misconfigured, a gateway down for the day -- is a fault to fix once, not a
#: queue of records for the reviewer to work through one by one.
MAX_UNDECIDED_SET_ASIDE = 5
#: Error types that mean the provider or the model is not there: an outage, not an item.
DEPLOYMENT_FAULTS = ("ProviderUnavailableError", "ModelUnavailableError")
SYSTEM = PROMPTS.text("system")


def correction(exc: Exception, schemas: list[dict[str, Any]]) -> str:
    """What the model is told when its reply could not be run.

    It leads with what to do and then says why, because the model acts on the
    first line. A bare "failed validation" left it to guess whether it had sent
    two calls, an unknown tool or one bad argument, and the second guess was
    usually the same as the first. A refusal worded as a prohibition also tends
    to be carried through the rest of the session; an instruction to act does not.
    """
    names = ", ".join(s["function"]["name"] for s in schemas)
    usable = isinstance(exc, (ValueError, PermissionError))
    reason = str(exc)[:400] if usable else PROMPTS.text("correction_unusable")
    return PROMPTS.text("correction", tools=names, reason=reason)


class PhaseAgentTool:
    """Wrap a phase tool without replacing the application's single execution loop."""
    def __init__(self, tool: Any, planner: Any, client: Any, limits: AgentLimits | None = None, *,
                 adapters: dict[str, Any] | None = None, model_options: list[str] | None = None,
                 settings_for: Any = None) -> None:
        self.tool, self.planner, self.client = tool, planner, client
        self.name = tool.name
        self.phase = TOOL_PHASES[self.name]
        self.limits = limits or AgentLimits()
        #: The review's models a failing evaluator slot may be moved to, and how
        #: to build one's settings from the slot's own (persona, temperature kept).
        self.model_options = list(model_options or []) if settings_for is not None else []
        self.settings_for = settings_for
        self.schemas = capabilities(self.phase, tool) + recovery_capabilities(self.phase, tool, self.model_options)
        self.prompt_version = PROMPT_VERSION
        # Query revision needs a database to probe; without one the phase keeps
        # only the one-shot strategist behind run_assessment.
        self.adapters = adapters or {}
        sources = [s for s in getattr(tool, "sources", None) or [] if s in self.adapters]
        if self.phase == Phase.SEARCH and sources:
            self.schemas += search.search_capabilities(sources)
            self.prompt_version += "+" + search.SEARCH_PROMPT_VERSION
        # Retrieval sessions begin with the reviewer's file, and the model is told
        # when there was none: its conversation is not the one v3 described.
        if self.phase == Phase.RETRIEVAL:
            self.prompt_version += "+" + RETRIEVAL_PROMPT_VERSION

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tool, name)

    def execute(self, state: dict[str, Any], action: Action) -> Observation:
        try:
            action = authorize(state, action, self.planner)
        except PermissionError as exc:
            return Observation(False, message=str(exc), retryable=False)
        slot = f"{self.name}:{record_id(action)}"
        identity = f"{self.client.settings.model}:{self.client.settings.temperature}:{self.prompt_version}"
        if self.phase == Phase.RETRIEVAL:
            # A file the reviewer supplies mid-session is a new task, not the old
            # one resumed: that session already tried the reviewer's route and
            # found nothing, and would never look at the new file.
            supplied = (state.get(StateKey.SUPPLIED_FULLTEXT) or {}).get(record_id(action)) or {}
            identity += f":{supplied.get('sha256') or ''}"
        fingerprint = hashlib.sha256((session_key(state, action) + identity).encode()).hexdigest()
        previous = (state.get(StateKey.AGENT_SESSIONS) or {}).get(slot) or {}
        session = copy.deepcopy(previous) if previous.get("fingerprint") == fingerprint else {}
        if not session or session.get("status") in {"complete", "unresolved", "blocked"}:
            session = self._new_session(state, action, fingerprint)
        if self._supplied_first(state, action, session):
            return self._close(state, action, slot, session, "")
        started = time.monotonic()
        reason = self._limit(session)
        if reason:
            return self._close(state, action, slot, session, reason)
        session["turns"] += 1
        try:
            reply = self.client.turn(session["messages"], self.schemas,
                                     timeout=min(self.client.settings.timeout, self.limits.max_seconds - session["seconds"]),
                                     max_tokens=self.limits.max_tokens - session["tokens"])
            session["last_turn_tokens"] = max(0, int(reply.get("tokens") or 0))
            session["tokens"] += session["last_turn_tokens"]
            session["served_model"] = reply.get("served_model")
            if (session["tokens"] >= self.limits.max_tokens
                    or session["seconds"] + time.monotonic() - started >= self.limits.max_seconds):
                raise TimeoutError("agent response consumed the remaining budget; no tool executed")
            message = reply["message"]
            call_id, name, args = parse_call(message, self.schemas)
            # Never persist backend-specific reasoning fields as chat protocol messages.
            assistant = {"role": "assistant", "content": message.get("content"),
                         "tool_calls": message["tool_calls"]}
            session["messages"].append(assistant)
            try:
                output, done = self._dispatch(state, action, session, name, args)
            except Exception as exc:
                output, done = {"error": f"{type(exc).__name__}: {exc}"[:1000]}, False
            session["last_call"] = {"name": name, "arguments": args, "result": output}
            session["messages"].append({"role": "tool", "tool_call_id": call_id,
                                        "content": json.dumps(output, ensure_ascii=False, default=str)[:10000]})
            session["failures"] = 0
            session["cut_offs"] = 0
        except Exception as exc:
            session["failures"] += 1
            # A reply cut off at its limit is the model thinking past it, not the
            # endpoint failing: remembered, so two of them fall back rather than block.
            cut_off = isinstance(exc, ValueError) and ("truncated" in str(exc) or "finish reason" in str(exc))
            session["cut_offs"] = session.get("cut_offs", 0) + 1 if cut_off else 0
            session["last_call"] = {"error": f"{type(exc).__name__}: {exc}"[:1000]}
            session["messages"].append({"role": "user", "content": correction(exc, self.schemas)})
            done = False
        session["seconds"] += time.monotonic() - started
        if done:
            return self._close(state, action, slot, session, session.get("stop_reason", ""))
        reason = self._limit(session)
        if reason:
            return self._close(state, action, slot, session, reason)
        if session["failures"] >= 2:
            if session.get("cut_offs", 0) >= session["failures"]:
                # The controller's replies were cut off: the item is still assessed,
                # by the phase's own tool, and the record says the agent did not finish.
                return self._close(state, action, slot, session, "the agent's replies were cut off twice")
            # A deployment fault, not a judgment: say so rather than run every record without the agent.
            return self._close(state, action, slot, session, "model tool-calling failed twice", fallback=False)
        return self._checkpoint(slot, session)

    def _supplied_first(self, state: dict, action: Action, session: dict) -> bool:
        """Whether retrieval is settled without the model: the reviewer's file used, or no open route to try.

        Otherwise the model is told the reviewer's file was tried, and chooses
        among the open-access routes.
        """
        if self.phase != Phase.RETRIEVAL or session["turns"]:
            return False
        started = time.monotonic()
        try:
            observation = supplied_first(self.tool, state, action, session)
        except Exception as exc:
            # As a route failing under the model would be: recorded among the
            # report's attempts, and the open routes remain.
            observation = None
            session.setdefault("retrieval_attempts", []).append({
                "route": SUPPLIED, "locator": None, "outcome": "error",
                "reason": f"the reviewer's file could not be read: {type(exc).__name__}: {exc}"[:500]})
        session["seconds"] += time.monotonic() - started
        if observation is not None:
            session["pending"] = pack(observation)
            session["last_call"] = {"name": SUPPLIED, "arguments": {}, "result": "used the reviewer's file"}
            return True
        if not any(s["function"]["name"] == "try_retrieval_route" for s in self.schemas):
            # No open-access route is configured: there is nothing to ask a model to choose.
            session["pending"] = pack(unavailable(self.tool, state, action, session,
                                                  "no usable file was supplied, and no open-access route is configured"))
            return True
        if SUPPLIED in session.get("routes_tried", []):
            session["messages"].append({"role": "user", "content": json.dumps({
                "application_note": RETRIEVAL_PROMPTS.text("supplied_tried")})})
        return False

    def _new_session(self, state: dict, action: Action, fingerprint: str) -> dict:
        return {"fingerprint": fingerprint, "phase": self.phase.stage, "record_id": record_id(action),
                "model": self.client.settings.model, "prompt_version": self.prompt_version,
                "status": "running", "turns": 0, "assessments": 0, "seconds": 0.0, "tokens": 0, "failures": 0,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": json.dumps(self._brief(state, action), default=str)}]}

    def _brief(self, state: dict, action: Action) -> dict:
        task = brief(state, action)
        if self.prompt_version != PROMPT_VERSION and self.phase == Phase.SEARCH:
            task.update(approved_queries=action.input.get("queries") or {},
                        sources=action.input.get("sources") or [], instructions=search.GUIDANCE)
        return task

    def _limit(self, session: dict) -> str:
        if session["turns"] >= self.limits.max_turns:
            return "agent turn budget exhausted"
        if session["seconds"] >= self.limits.max_seconds:
            return "agent active-time budget exhausted"
        needed = min(session.get("last_turn_tokens", 0) + REPLY_FLOOR, self.limits.max_tokens)
        if self.limits.max_tokens - session["tokens"] < needed:
            return "agent controller token budget exhausted"
        if len(json.dumps(session["messages"])) >= self.limits.max_context_chars:
            return "agent context budget exhausted"
        return ""

    def _dispatch(self, state: dict, action: Action, session: dict, name: str, args: dict) -> tuple[dict, bool]:
        if name == "inspect_evidence":
            if not session["assessments"]:
                session["reads_before_assessment"] = session.get("reads_before_assessment", 0) + 1
                if session["reads_before_assessment"] > INSPECTIONS_BEFORE_ASSESSMENT:
                    raise PermissionError("run the assessment first: the evaluators read the whole document; "
                                          "inspect evidence afterwards to repair what it reports")
            output = evidence(state, action, **args)
            if output.get("text"):
                session["excerpts"] = (session.get("excerpts", []) + [output])[-2:]
            return output, False
        if name == "try_retrieval_route":
            observation = try_route(self.tool, state, action, session, args["route"])
            session["pending"] = pack(observation)
            return dict(observation.result), bool(observation.result.get("available"))
        if name == "run_assessment":
            return self._assess(state, action, session)
        if name == "retry_with_model":
            return self._retry_with_model(state, action, session, args)
        if name == "set_aside_for_reviewer":
            self._may_set_aside(state, session)
            observation = self.tool.set_aside(state, action, args["reason"])
            session["pending"] = pack(observation)
            session["set_aside"] = args["reason"]
            session["stop_reason"] = f"set aside for the reviewer: {args['reason']}"
            return {"set_aside": True}, True
        if name in search.SEARCH_TOOLS:
            result = search.dispatch(self.tool, self.adapters, state, action, session, name, args,
                                     self.client.settings.model)
            if isinstance(result, dict):
                return result, False
            session["pending"] = pack(result)
            return {k: v for k, v in result.result.items() if k != "state_update"}, True
        if name == "search_diagnostics":
            from kherad.agents.search.diagnostics import build_diagnostics
            sources = action.input.get("sources") or []
            return {"diagnostics": build_diagnostics(state, sources).to_dict(),
                    "queries": action.input.get("queries", {})}, False
        if name == "draft_reporting_note":
            report = session.get("pending", {}).get("result", {}).get("report")
            if not report or not all(ref in report for ref in args["references"]):
                raise ValueError("compute the report first and cite existing report fields")
            session["draft"] = {**args, "human_approval_required": True, "model": self.client.settings.model}
            return {"draft_saved": True, "provisional": True}, False
        if name == "finish_report":
            if not session.get("pending", {}).get("success"):
                raise ValueError("a mechanically validated report is required")
            return {"finished": True}, True
        if name == "finish_unresolved":
            session["stop_reason"] = args["reason"]
            return {"unresolved": args["reason"]}, True
        raise PermissionError("tool is unavailable")

    def _retry_with_model(self, state: dict, action: Action, session: dict, args: dict) -> tuple[dict, bool]:
        """Move the named evaluator slots to another of the review's models, and assess again.

        Nothing is recorded unless the assessment runs: a substitution the
        budget refused would otherwise read, on whatever entry closes the task,
        as a model that answered.
        """
        if session["assessments"] >= self.limits.max_assessments:
            raise ValueError("assessment retry budget exhausted; set the item aside or finish unresolved")
        model = args["model"]
        substitutions = session.setdefault("substitutions", {})
        for slot in args["slots"]:
            session.setdefault("recoveries", []).append({"slot": slot, "from": substitutions.get(slot) or self._slot_model(slot),
                                                         "to": model, "reason": args.get("reason", "")})
            substitutions[slot] = model
        return self._assess(state, action, session)

    def _may_set_aside(self, state: dict, session: dict) -> None:
        """Refuse to set an item aside that no evaluator failed on, or that only a deployment fault stopped.

        Setting aside is for a model that cannot assess this item. With no
        failure it would skip the recommendations; when every evaluator failed
        because a provider is not configured or not reachable, it would turn
        one outage into an item-level entry on every report -- that stops the
        review instead, with its reason.
        """
        failed = ((session.get("pending") or {}).get("result") or {}).get("failed_evaluators") or []
        if not failed:
            raise PermissionError("set_aside_for_reviewer needs an evaluator failure to recover from; run the assessment")
        refusal = self._set_aside_refusal(state, failed)
        if refusal:
            raise PermissionError(refusal + "; finish unresolved")

    def _set_aside_refusal(self, state: dict, failed: list[dict]) -> str:
        """Why these failures must stop the review rather than set the item aside; empty when they need not."""
        if all(str(f.get("error", "")).startswith(DEPLOYMENT_FAULTS) for f in failed):
            return ("every AI assessor failed because its provider or model is unavailable: a deployment fault, "
                    "not an item a reviewer can decide")
        waiting = [key for key, item in (state.get(self.phase.collection) or {}).items()
                   if item.get("assessment_set_aside") and not item.get("withdrawn")
                   and not item.get(StateKey.HUMAN_FINAL_DECISION)]
        if len(waiting) >= MAX_UNDECIDED_SET_ASIDE:
            return (f"{len(waiting)} items are already set aside undecided after their models failed; "
                    "the models are failing systematically -- check the providers and models in Run settings")
        return ""

    def _slot_model(self, slot: str) -> str | None:
        if slot == "evaluator":
            evaluator = getattr(self.tool, "extractor", None) or getattr(self.tool, "assessor", None)
        else:
            evaluators = getattr(self.tool, "evaluators", None) or []
            evaluator = evaluators["abc".index(slot)] if slot in "abc" and len(evaluators) == 3 else None
        return getattr(getattr(evaluator, "settings", None), "ref", None)

    def _assess(self, state: dict, action: Action, session: dict) -> tuple[dict, bool]:
        if session["assessments"] >= self.limits.max_assessments:
            raise ValueError("assessment retry budget exhausted; finish unresolved")
        session["assessments"] += 1
        tool = substituted(self.tool, session.get("substitutions") or {}, self.settings_for)
        prepared = prepare_tool(tool, self.phase, session, self.limits.max_seconds - session["seconds"])
        observation = prepared.execute(state, action)
        session["pending"] = pack(observation)
        issues = validation_issues(observation, self.phase, action)
        session["issues"] = issues
        # A failure that names the evaluator and its model can be recovered from --
        # another model, or the reviewer -- so it does not end the task even where
        # retrying the same model would be pointless: the agent decides.
        recoverable = bool(observation.result.get("failed_evaluators")) and any(
            s["function"]["name"] in {"retry_with_model", "set_aside_for_reviewer"} for s in self.schemas)
        # Completion is determined by existing validators, never by model prose.
        done = (observation.success and not issues and self.phase != Phase.REPORTING
                or not observation.success and not observation.retryable and not recoverable)
        if self.phase == Phase.REPORTING:
            return {"success": observation.success, "report": observation.result.get("report"),
                    "issues": issues}, done
        return {"success": observation.success, "issues": issues,
                "result": {k: v for k, v in observation.result.items() if k != "state_update"}}, done

    def _fallback(self, state: dict, action: Action, session: dict) -> dict | None:
        """Run the phase's own assessment once when the agent stopped without one.

        That is exactly what the review does with the agents off. Blocking instead
        stopped a whole review on its first record because the model spent its
        turns searching; the stop is still recorded as the agent's, and the
        assessment keeps its own uncertainty and human-review requirements.
        """
        if session["assessments"] or not any(s["function"]["name"] == "run_assessment" for s in self.schemas):
            return None
        try:
            # The tool as composed, with its own timeouts: the agent's budget is spent.
            observation = self.tool.execute(state, action)
        except Exception as exc:
            session["fallback_error"] = f"{type(exc).__name__}: {exc}"[:500]
            return None
        session["assessments"] += 1
        session["issues"] = validation_issues(observation, self.phase, action)
        session["fallback_assessment"] = True
        return pack(observation)

    def _recover(self, state: dict, action: Action, session: dict, pending: dict) -> dict:
        """What the runner does when the agent stopped on an evaluator's model failure.

        Once, each failed slot moves to a model of this phase it has not run on
        -- another provider's first, since an overloaded gateway or a model that
        thinks past its budget fails the same way twice -- and the assessment
        runs again. If that fails too, the item is set aside for the reviewer
        and the review goes on. Neither is left to the agent: given a failure,
        it chose to stop, and a review blocked whole on one record. An
        outage of every provider still stops the review, with its reason.
        """
        if not session.get("automatic_recovery") and self.settings_for is not None:
            session["automatic_recovery"] = True
            moves = {f["slot"]: model for f in pending["result"]["failed_evaluators"]
                     if (model := self._untried(session, f["slot"], f.get("model")))}
            if moves:
                substitutions = session.setdefault("substitutions", {})
                for slot, model in moves.items():
                    session.setdefault("recoveries", []).append({
                        "slot": slot, "from": substitutions.get(slot) or self._slot_model(slot), "to": model,
                        "reason": "automatic, after the agent stopped on this slot's failure"})
                    substitutions[slot] = model
                try:
                    # The tool as composed, with its own timeouts and retries: the agent's budget is spent.
                    observation = substituted(self.tool, substitutions, self.settings_for).execute(state, action)
                except Exception as exc:
                    session["recovery_error"] = f"{type(exc).__name__}: {exc}"[:500]
                else:
                    session["assessments"] += 1
                    pending = pack(observation)
                    session["issues"] = validation_issues(observation, self.phase, action)
                    if observation.success or not observation.result.get("failed_evaluators"):
                        session["stop_reason"] = (f"{session.get('stop_reason') or 'the agent stopped'}; "
                                                  "recovered automatically on another model")
                        return pending
        failed = pending["result"].get("failed_evaluators") or []
        if not hasattr(self.tool, "set_aside"):
            return pending
        refusal = self._set_aside_refusal(state, failed)
        if refusal:
            session["stop_reason"] = f"{session.get('stop_reason') or 'the agent stopped'}; {refusal}"
            return pending
        tried = [r["to"] for r in session.get("recoveries", [])]
        reason = ("no model of this review could assess it"
                  + (f" (also tried {', '.join(dict.fromkeys(tried))})" if tried else "") + ": "
                  + "; ".join(f"{f.get('model')}: {str(f.get('error'))[:160]}" for f in failed))[:800]
        observation = self.tool.set_aside(state, action, reason)
        session["set_aside"] = reason
        session["stop_reason"] = f"set aside for the reviewer: {reason}"
        session["issues"] = []
        return pack(observation)

    def _untried(self, session: dict, slot: str, failing: str | None) -> str | None:
        """The first model of this phase the slot has not run on, another provider's before the failing one's."""
        from kherad.domain.model_slots import parse_model_ref
        tried = {failing, self._slot_model(slot)} | {r["to"] for r in session.get("recoveries", []) if r["slot"] == slot}
        provider = parse_model_ref(failing)[0] if failing else None
        options = [m for m in self.model_options if m not in tried]
        return next((m for m in options if parse_model_ref(m)[0] != provider), options[0] if options else None)

    def _checkpoint(self, slot: str, session: dict) -> Observation:
        return Observation(True, result={"state_update": {StateKey.AGENT_SESSIONS: {slot: session}},
                                         "agent_step": self._summary(session), "agent_pending": True})

    def _summary(self, session: dict) -> dict:
        return {k: session.get(k) for k in ("phase", "record_id", "model", "served_model", "prompt_version",
                                           "status", "turns", "assessments", "seconds", "tokens",
                                           "last_call", "stop_reason", "issues", "fallback_assessment",
                                           "substitutions", "recoveries", "set_aside", "automatic_recovery")}

    def _close(self, state: dict, action: Action, slot: str, session: dict, reason: str, *,
               fallback: bool = True) -> Observation:
        if reason:
            session["stop_reason"] = reason
        pending = session.get("pending") or (self._fallback(state, action, session) if fallback else None)
        if pending and not pending["success"] and pending["result"].get("failed_evaluators"):
            pending = self._recover(state, action, session, pending)
            # What happened is now the recovery's outcome, not only the agent's stop.
            reason = session.get("stop_reason") or reason
        # A retrieval the agent ended without a copy is a report not retrieved --
        # but not when the model itself failed: that is a deployment fault, and
        # stamping it on the report would, with every report retrieved first,
        # mark the whole included set not retrieved during one outage.
        if not pending and self.phase == Phase.RETRIEVAL and fallback:
            pending = pack(unavailable(self.tool, state, action, session, reason or "no copy retrieved"))
        if not pending or not pending["success"]:
            session["status"] = "blocked"
            failure = (pending or {}).get("message") or "; ".join(session.get("issues") or [])
            # "Token budget exhausted" says the agent stopped, not why it could not
            # finish: the failure it kept meeting is what a reviewer can fix.
            message = (f"{reason}; the last attempt failed: {failure}" if reason and failure
                       else reason or failure or "agent stopped before completing the phase task")
            return Observation(True, result={"state_update": {
                StateKey.AGENT_SESSIONS: {slot: session}, "status": "blocked", "last_error": message},
                "agent_step": self._summary(session)}, uncertainty=message)
        result = copy.deepcopy(pending["result"])
        update = result.setdefault("state_update", {})
        session["status"] = "unresolved" if reason or session.get("issues") else "complete"
        summary = self._summary(session)
        if self.phase.collection:
            entry = (update.get(self.phase.collection) or {}).get(record_id(action))
            if entry is not None:
                entry["agent_execution"] = {k: v for k, v in summary.items() if k != "last_call"}
        if self.phase == Phase.REPORTING and session.get("draft"):
            update[StateKey.PRISMA_REPORT]["agent_draft"] = session["draft"]
        # The ledger retains every checkpoint's transcript, and a closed session is never
        # resumed, so the state document keeps only its summary: one transcript per record
        # would otherwise grow the materialised view with the size of the review.
        for key in ("pending", "messages", "excerpts"):
            session.pop(key, None)
        update[StateKey.AGENT_SESSIONS] = {slot: session}
        result["agent_step"] = summary
        result["agent_pending"] = False
        return Observation(True, result=result, confidence=pending["confidence"],
                           uncertainty=pending["uncertainty"] or reason or None,
                           source_references=pending["source_references"])
