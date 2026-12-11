"""The protocol, the run settings, and the credentials the review can use.

Editing the protocol rebuilds the agents: they are composed from it at
construction -- criteria, sources, search strategy, models -- so without
that an edit is saved, shown back, and then ignored until the workspace
is restarted."""
from __future__ import annotations

from typing import Any

from kherad.agents.search.adapters import source_status
from kherad.agents.search.repository import SearchRepository
from kherad.application.policy import (
    PROTOCOL_FIELDS,
    RUN_SETTINGS,
    align_risk_of_bias_adjudication,
    apply_run_settings,
    normalise_core_criteria,
    normalise_extraction_schema,
    normalise_fulltext_only_criteria,
    normalise_risk_of_bias_policy,
    normalise_synthesis_strategy,
)
from kherad.domain.derivations.prisma import identification_counts
from kherad.domain.derivations.summary import gate_title
from kherad.domain.state.keys import Phase, StateKey


def configuration(service) -> dict[str, Any]:
    state = service._state()
    config = dict(state.get(StateKey.REVIEW_CONFIG, {}))
    config.setdefault("inclusion_criteria", state.get("inclusion_criteria", []))
    config.setdefault("exclusion_criteria", state.get("exclusion_criteria", []))
    config.setdefault("search_sources", [])
    config.setdefault("search_strategy", {})
    return config

def _apply_protocol(base: dict[str, Any], payload: dict[str, Any], installed: list[str] | None = None,
                    endpoints: dict[str, Any] | None = None) -> dict[str, Any]:
    """The protocol with ``payload`` applied, validated, and nothing else.

    Shared by an in-version edit and a new version, which differ only in what
    they are allowed to touch and what they do afterwards. Two copies of this
    would drift, and the half that drifted would be the one a reviewer used
    once a year.
    """
    config = dict(base)
    config.update({key: payload[key] for key in PROTOCOL_FIELDS if key in payload})
    if "glossary" in payload:
        from kherad.domain.config import normalise_glossary
        config["glossary"] = normalise_glossary(payload["glossary"])
    if "prompt_overrides" in payload:
        from kherad.domain.config import normalise_prompt_overrides
        config["prompt_overrides"] = normalise_prompt_overrides(payload["prompt_overrides"])
    # Deliberately not a protocol field, so approving the criteria does not
    # freeze it. The criteria gate approves which studies belong in the
    # review; the extraction schema says what to collect from the ones that
    # do, and changing it cannot change who is included. It also has to be
    # editable in the one situation that matters: a review reaching
    # extraction with an empty schema, extracting nothing from every report,
    # and a synthesis with no dimensions to group on. Before this there was
    # no way to fix that but to edit the state document by hand.
    if "extraction_schema" in payload:
        config["extraction_schema"] = normalise_extraction_schema(payload["extraction_schema"])
    # Same reasoning: how the studies are combined is not what the criteria
    # gate approved, and a reviewer must be able to change it once they can
    # see what was extracted.
    if "risk_of_bias_policy" in payload:
        config["risk_of_bias_policy"] = normalise_risk_of_bias_policy(payload["risk_of_bias_policy"])
    # Who screens is a run setting, like who is asked: the criteria gate
    # approved what is being asked, not who answers.
    if "reviewers" in payload:
        from kherad.domain.config import normalise_reviewers
        config["reviewers"] = normalise_reviewers(payload["reviewers"])
    if "synthesis_strategy" in payload:
        config["synthesis_strategy"] = normalise_synthesis_strategy(payload["synthesis_strategy"])
    if RUN_SETTINGS & set(payload):
        previous = config.get("screening_policy") or {}
        config["screening_policy"] = apply_run_settings(previous, payload)
        refuse_unreachable_models(previous, config["screening_policy"], installed, endpoints)
    if "execution_policy" in payload:
        from kherad.application.policy import apply_execution_policy
        config["execution_policy"] = apply_execution_policy(
            config.get("execution_policy"), payload["execution_policy"])
        # The one flag older readers still consult says the same thing as
        # the policy, so a review never carries two answers to "who decides".
        config["screening_policy"] = {**(config.get("screening_policy") or {}),
                                      "human_required": config["execution_policy"]["mode"] != "automated"}
    config = align_risk_of_bias_adjudication(config, payload)
    if "fulltext_only_criteria" in config:
        config["fulltext_only_criteria"] = normalise_fulltext_only_criteria(
            config["fulltext_only_criteria"], config.get("inclusion_criteria"), config.get("exclusion_criteria"))
    if "core_criteria" in config:
        config["core_criteria"] = normalise_core_criteria(
            config["core_criteria"], config.get("inclusion_criteria"), config.get("exclusion_criteria"),
            config.get("fulltext_only_criteria"))
    if not str(config.get("research_question", "")).strip():
        raise ValueError("research_question must not be empty")
    if not config.get("search_sources"):
        raise ValueError("at least one search source is required")
    return config


def refuse_unreachable_models(before: dict[str, Any], after: dict[str, Any],
                              installed: list[str] | None = None, endpoints: dict[str, Any] | None = None) -> None:
    """Refuse a newly chosen model this workspace cannot call.

    A hosted model whose provider has no key here; and a local model the
    endpoint does not serve, where ``installed`` says what it serves. Only the
    models this save changes: a key that went missing after a model was chosen
    must not make every later save of an unrelated setting fail. With
    ``installed`` unknown -- the endpoint unconfigured or answering oddly -- a
    local name is accepted as it always was, and its first call says if it is
    wrong.

    ``endpoints`` is what each self-hosted server (Ollama, 9router) said just
    now. A model on one that is down is refused: the menu shows it turned off,
    and a save must not accept what the menu would not offer. A gateway that
    is up and lists its models is held to that list, as the local endpoint is.

    Three screening models were saved of which the endpoint served one; the
    other two answered every call with 404, and the review blocked on "token
    budget exhausted".
    """
    from kherad.domain.model_slots import LOCAL, MODEL_SETTINGS, parse_model_ref
    from kherad.infrastructure.providers import (
        DOWN,
        missing_credential_message,
        provider_available,
        unreachable_message,
    )

    def refs(policy: dict[str, Any], key: str) -> set[str]:
        value = policy.get(key)
        return set(value) if isinstance(value, list) else ({value} if isinstance(value, str) else set())

    missing: list[str] = []
    for key in sorted(MODEL_SETTINGS | {"fallback_models"}):
        for ref in sorted(refs(after, key) - refs(before, key)):
            provider, model = parse_model_ref(ref)
            if provider != LOCAL and not provider_available(provider):
                raise ValueError(missing_credential_message(provider, ref))
            state = (endpoints or {}).get(provider)
            if state is not None and state.status == DOWN:
                raise ValueError(unreachable_message(provider, ref))
            if provider != LOCAL and state is not None and state.models is not None and model not in state.models:
                raise ValueError(f"{model!r} is not among the models {provider} serves "
                                 f"({', '.join(state.models) or 'none'}); choose one it lists")
            if provider == LOCAL and installed is not None and model not in installed and model not in missing:
                missing.append(model)
    if missing:
        one = len(missing) == 1
        raise ValueError(
            f"{', '.join(repr(m) for m in missing)} {'is' if one else 'are'} not installed on this workspace's local "
            f"model server, which serves {', '.join(installed or []) or 'no models'}. Install {'it' if one else 'them'} "
            f"(for Ollama: {'; '.join(f'`ollama pull {m}`' for m in missing)}) or choose an installed model.")


def new_configuration_version(service, payload: dict[str, Any], note: str = "") -> dict[str, Any]:
    """Reopen the review under the next protocol version.

    Five places in this system tell a reviewer to start a new configuration
    version -- to change an approved criterion, to add a record to a completed
    review, to revisit a stated result -- and until now nothing implemented it.
    The advice pointed at a door that was not there.

    A version is what a decision is attributable to. Within one, the criteria
    are frozen once approved, because amending them changes what was approved.
    Across one, everything may change: that is what the new version is for, and
    every decision already recorded keeps the version it was taken under.

    Nothing is withdrawn. The evidence base, the screening and eligibility
    decisions, the extractions and the assessments all stand; they were made
    under the previous version and remain so. What changes is that the review
    is open again, at the version the reviewer just declared, and its final
    approval is no longer given -- the sign-off belonged to the version that
    has been superseded.

    Criteria approval is cleared only when a protocol field actually changed.
    Re-approving criteria nobody edited is ceremony, and ceremony is what makes
    a gate meaningless.
    """
    if not note.strip():
        raise ValueError("a new configuration version requires a note explaining why")
    with service._exclusive():
        state = service._state()
        previous = int(state.get(StateKey.WORKFLOW_VERSION, 1) or 1)
        version = previous + 1
        config = _apply_protocol(service.configuration(), payload, _installed_models(service),
                                 _endpoint_states(service))
        if "reviewers" in payload:  # where there are accounts, a reviewer is one
            from kherad.application.service.reviewers import check_accounts
            config["reviewers"] = check_accounts(service, config["reviewers"])
        config["version"] = version
        # Empty and absent are the same protocol: a field a review never had
        # (fulltext_only_criteria, on a review older than it) sent back empty
        # changes nothing and must not take the criteria approval back.
        changed = sorted(field for field in PROTOCOL_FIELDS
                         if field in payload
                         and (payload[field] or None) != (state.get(field, service.configuration().get(field)) or None))
        update: dict[str, Any] = {
            StateKey.REVIEW_CONFIG: config,
            StateKey.WORKFLOW_VERSION: version,
            "status": "running",
            StateKey.FINAL_APPROVAL: None,
            StateKey.PENDING_GATE: None,
            "criteria": {"inclusion": config.get("inclusion_criteria", []),
                         "exclusion": config.get("exclusion_criteria", [])},
            "inclusion_criteria": config.get("inclusion_criteria", []),
            "exclusion_criteria": config.get("exclusion_criteria", []),
        }
        if changed:
            update[StateKey.CRITERIA_APPROVED] = None
        service.store.record_event(
            service.review_id, event_id=service._event_id("version"),
            action="review_configuration_version", agent="human",
            input={"note": note.strip(), "from_version": previous, "version": version,
                   "changed_protocol_fields": changed, "payload": payload},
            output={"state_update": update}, state_update=update,
            human_review={"reviewer": service.reviewer, "note": note.strip()},
        )
    return {"version": version, "from_version": previous, "reopened": True,
            "criteria_reapproval_required": bool(changed), "config": service.configuration()}


def _installed_models(service) -> list[str] | None:
    lister = getattr(service, "installed_models", None)
    return lister() if callable(lister) else None


def _endpoint_states(service) -> dict[str, Any] | None:
    prober = getattr(service, "endpoint_states", None)
    return prober() if callable(prober) else None


def update_configuration(service, payload: dict[str, Any]) -> dict[str, Any]:
    with service._exclusive():
        state = service._state()
        # Two allow-lists, because two different things are being protected.
        # Amending the protocol after approval changes what was approved, so
        # those fields stay frozen; the run settings do not change the question
        # and a reviewer must be able to change them on a running review.
        touched_protocol = PROTOCOL_FIELDS & set(payload)
        if state.get(StateKey.CRITERIA_APPROVED) and touched_protocol:
            raise RuntimeError(
                "criteria are already approved; create a new config version to change "
                + ", ".join(sorted(touched_protocol)))
        config = _apply_protocol(service.configuration(), payload, _installed_models(service),
                                 _endpoint_states(service))
        if "reviewers" in payload:  # where there are accounts, a reviewer is one
            from kherad.application.service.reviewers import check_accounts
            config["reviewers"] = check_accounts(service, config["reviewers"])
        return _commit_configuration(service, config, action="review_configuration_updated",
                                     event_input=payload)


def propose_extraction_form(service) -> dict[str, Any]:
    """A model's proposal for the extraction form, from the protocol as it stands. Saves nothing.

    The form is the reviewer's: the proposal goes to the page as a draft, and becomes the
    review's only through ``update_configuration``. What was proposed is recorded all the
    same, with the model that proposed it, so a saved form can be traced to the draft it
    began as. The model is called outside the lock: it can take minutes, and a reviewer
    deciding records meanwhile must not wait on it.
    """
    proposer = getattr(service.orchestrator, "form_proposer", None)
    if proposer is None:
        raise RuntimeError("no model is configured to propose a form; write the fields by hand")
    config = service.configuration()
    from kherad.domain.declared_outcomes import sought
    outcomes = sought(config.get("synthesis_strategy"))
    current = config.get("extraction_schema") or {}
    proposal = proposer(question=str(config.get("research_question", "")), title=str(config.get("title", "")),
                        inclusion=list(config.get("inclusion_criteria") or []),
                        exclusion=list(config.get("exclusion_criteria") or []),
                        outcomes=sorted(outcomes) if outcomes else None,
                        current=current if isinstance(current, dict) else {"fields": list(current)})
    # Held to the same rules as a form a reviewer saves, so what the page shows can be saved as it is.
    form = normalise_extraction_schema(proposal["form"])
    with service._exclusive():
        service.store.record_event(
            service.review_id, event_id=service._event_id("form"), action="extraction_form_proposed",
            agent="extraction_form_proposer", input={"research_question": config.get("research_question")},
            output={"form": form, "rationale": proposal["rationale"]}, model_version=proposal["model_version"],
            human_review={"requested_by": service.reviewer})
    return {"form": form, "rationale": proposal["rationale"], "model_version": proposal["model_version"]}


def _commit_configuration(service, config: dict[str, Any], *, action: str,
                          event_input: dict[str, Any]) -> dict[str, Any]:
    """Save a validated configuration with its event and recompose the agents. Caller holds the lock."""
    update = {
        StateKey.REVIEW_CONFIG: config,
        "criteria": {
            "inclusion": config.get("inclusion_criteria", []),
            "exclusion": config.get("exclusion_criteria", []),
        },
        "inclusion_criteria": config.get("inclusion_criteria", []),
        "exclusion_criteria": config.get("exclusion_criteria", []),
    }
    service.store.record_event(
        service.review_id, event_id=service._event_id("config"),
        action=action, agent="human",
        input=event_input, output={"state_update": update}, state_update=update,
        human_review={"reviewer": service.reviewer},
        # Which evaluators screen is provenance, not preference: without it
        # on the event, decisions taken either side of a model change cannot
        # be told apart afterwards.
        model_version=", ".join(
            (config.get("screening_policy") or {}).get("models") or []) or None,
    )
    saved = service.configuration()
    saved["restart_required"] = not service._rebuild_orchestrator()
    # Imported here rather than at module scope: automation imports this
    # module, so a top-level import closes the cycle. The workspace needs
    # these so it can name the gates that stop it anyway, instead of
    # offering "continue without me" as though it meant all of them.
    from kherad.application.automation import HUMAN_ONLY_GATES
    saved["human_only_gates"] = sorted(HUMAN_ONLY_GATES)
    return saved


def export_protocol(service) -> dict[str, Any]:
    """The question, criteria and search as a template another review can start from."""
    from importlib.metadata import PackageNotFoundError, version

    from kherad.domain.protocol_template import export_template
    from kherad.domain.state import utc_now
    try:
        app_version: str | None = version("kherad")
    except PackageNotFoundError:
        app_version = None
    state = service._state()
    return export_template(service.configuration(), review_id=service.review_id,
                           version=state.get(StateKey.WORKFLOW_VERSION, 1), exported_at=utc_now(),
                           exported_by=service.reviewer, app_version=app_version)


def import_protocol(service, template: Any) -> dict[str, Any]:
    """Fill this review's protocol from a template, before its criteria are approved.

    After approval the protocol is frozen for its version, and a template is no
    exception: loading one would change what was approved as surely as typing it.
    The event names the template's source, so the review says where its protocol
    started; the reviewer still edits and approves it as their own.
    """
    from kherad.domain.protocol_template import PROTOCOL_FIELDS as TEMPLATE_PROTOCOL
    from kherad.domain.protocol_template import read_template
    protocol, source = read_template(template)
    with service._exclusive():
        if service._state().get(StateKey.CRITERIA_APPROVED):
            raise RuntimeError("the criteria of this review are already approved, so its protocol is frozen; "
                               "load the template into a new review or declare a new configuration version")
        # The template's criteria replace this review's, so their full-text tags and
        # core concepts do too: kept, they would name criteria that are gone.
        config = _apply_protocol(service.configuration(),
                                 {"fulltext_only_criteria": [], "core_criteria": [],
                                  **{key: protocol[key] for key in TEMPLATE_PROTOCOL if key in protocol}})
        # The descriptive fields are not frozen by approval and are not editable in
        # the form, so they are set as the template has them, absent included.
        for key in set(protocol) - set(TEMPLATE_PROTOCOL):
            config[key] = protocol[key]
        return _commit_configuration(service, config, action="protocol_template_imported",
                                     event_input={"template_source": source, "protocol": protocol})

def _rebuild_orchestrator(service) -> bool:
    """Recompose the agents from the protocol as it now stands.

    Returns whether the running agents reflect the edit. The orchestrator
    snapshots the protocol when it is built, so an edit that is not followed
    by a rebuild reaches the state, the API and the reviewer's screen but not
    the agents doing the work — which is the same divergence as reading the
    protocol from a file that init wrote once, one level further up.
    """
    if service.orchestrator is None:
        return True  # nothing is composed from the protocol
    if service.orchestrator_factory is None:
        return False
    rebuilt = service.orchestrator_factory()
    # The old tools' work ahead was asked under the old protocol; let it start nothing more.
    from kherad.application.service.controls import halt_lookahead
    halt_lookahead(service, forget=True)
    # The open checkpoint lives in the state, not in the object, so the new
    # orchestrator picks it up rather than losing the reviewer's place.
    service.orchestrator = rebuilt
    service.orchestrator._restore_pending_human()
    return True

def _protocol_query(service, source: str) -> str | None:
    strategy = service.configuration().get("search_strategy") or {}
    return ((strategy.get("database_queries") or {}).get(source) or "").strip() or None

def sources(service) -> dict[str, Any]:
    """Per-source reachability and the protocol query that belongs to it."""
    config = service.configuration()
    strategy = config.get("search_strategy") or {}
    queries = strategy.get("database_queries") or {}
    dates = strategy.get("searched_on") or {}
    history = service._state().get(StateKey.SEARCH_HISTORY, []) or []
    rows = []
    for name in (config.get("search_sources") or sorted(service.adapters or {})):
        status = source_status(name)
        status["query"] = queries.get(name)
        status["protocol_date"] = dates.get(name)
        status["configured"] = bool(service.adapters and name in service.adapters)
        runs = [item for item in history if item.get("source") == name]
        status["runs"] = len(runs)
        status["records"] = sum(int(item.get("new_records") or 0) for item in runs)
        rows.append(status)
    return {"sources": rows, "notes": strategy.get("notes"),
            "formats": ["auto", "ris", "bibtex", "delimited"]}

def _apply_ingest(service, repository: SearchRepository, sources: list[str],
                  entries: list[dict[str, Any]], last_query: str,
                  dates: dict[str, Any] | None) -> dict[str, Any]:
    """Fold newly ingested records into state; counts come from the repository."""
    state = service._state()
    records = dict((state.get(StateKey.RECORDS) or {}))
    for key, record in repository.records():
        records[key] = record
    occurrences, unique = repository.count_occurrences(), repository.count_records()
    update: dict[str, Any] = {
        "records": records,
        StateKey.SEARCHED_SOURCES: sorted(set(state.get(StateKey.SEARCHED_SOURCES, [])) | set(sources)),
        "last_query": last_query,
        StateKey.SEARCH_HISTORY: list(state.get(StateKey.SEARCH_HISTORY, []) or []) + entries,
        "search_truncated": bool(state.get("search_truncated")) or any(e.get("truncated") for e in entries),
        "prisma": {**identification_counts(occurrences, unique, state.get(StateKey.DEDUPLICATION_CANDIDATES)),
                   # Stored as well as derived: a reviewer confirming a duplicate
                   # rewrites the stored counts, and the breakdown has to move
                   # with them or the flow stops adding up.
                   **{k: v for k, v in repository.identification_summary().items()
                      if k.startswith(("identified_", "unique_")) or k == "other_method_records"}},
    }
    if dates is not None:
        update["search_dates"] = dates
    return update

def _guard_records_addable(service, state: dict[str, Any]) -> None:
    """Whether a record may still enter the review at all.

    Looser than :meth:`_guard_search_open` on purpose. Confirming the search
    closes the *database search*: re-running a query after that would change
    what the protocol says was searched. Finding a paper by hand is not that —
    PRISMA 2020 has a route for records identified by other methods precisely
    because they turn up while screening and reading, after any sensible
    search is finished. A review that cannot accept one is not being rigorous,
    it is losing evidence.

    A completed review is still refused: its counts have been reported.
    """
    if state.get(StateKey.FINAL_APPROVAL) or state.get("status") == "completed":
        raise RuntimeError("this review is complete and its PRISMA counts have been reported; "
                           "adding a record now means a new configuration version")

def _reopen_screening_for(service, state: dict[str, Any], record_key: str) -> dict[str, Any]:
    """State changes that stop a late record from being stranded.

    The production planner consults the screening delegate only while
    ``screening_complete`` is false, so a record added after that gate is
    never screened and never appears in any count — present in the review,
    invisible to it. Screening genuinely is not complete once an unscreened
    record exists, so the flag is corrected rather than worked around, and
    deduplication re-runs because the new record has not been compared with
    anything.

    It re-runs while screening is still open too. PRISMA's order is identify,
    remove duplicates, then screen, and a record added part-way through
    screening -- a hand-searched paper, a full text the reviewer uploaded --
    used to be screened without ever being compared: the flag was reset only
    once screening had been signed off. A re-run keeps every duplicate decision
    already taken (``dedup.tool._keep_decided``).
    """
    update = service._close_open_gate(state, "screening")
    if not state.get(StateKey.SCREENING_COMPLETE):
        if state.get(StateKey.DEDUPLICATED):
            update[StateKey.DEDUPLICATED] = False
        if update:
            update["screening_reopened_for"] = sorted(set(state.get("screening_reopened_for") or []) | {record_key})
        return update
    update.update({StateKey.SCREENING_COMPLETE: False, StateKey.DEDUPLICATED: False,
                   "screening_reopened_for": sorted(
                       set(state.get("screening_reopened_for") or []) | {record_key})})
    # If the record is included, it needs a full text; a full-text phase that
    # was signed off before it existed is not complete either.
    update.update(service._invalidate_downstream(state, "retrieval"))
    return update

def _close_open_gate(service, state: dict[str, Any], from_phase: str) -> dict[str, Any]:
    """Withdraw a completion gate that a late input has made premature.

    A full text supplied while the review waits at "extraction complete", a
    record added while it waits at "screening complete": approving that
    gate would carry the new input past the phase unread. The gate is
    withdrawn — the agents run the phase again and raise it afresh — and
    the withdrawal is part of the same recorded event as the input.
    """
    gate = str(state.get(StateKey.PENDING_GATE) or "")
    if gate not in service.GATES_FROM[from_phase]:
        return {}
    queue = [dict(i, status="withdrawn", withdrawn_reason=f"premature: new input at {from_phase}")
             if i.get("status") == "open" and i.get("gate") == gate else i
             for i in (state.get(StateKey.HUMAN_REVIEW_QUEUE) or [])]
    return {"status": "running", StateKey.PENDING_GATE: None, StateKey.HUMAN_REVIEW_QUEUE: queue}

def _gate_closed(service, update: dict[str, Any]) -> None:
    if StateKey.PENDING_GATE in update and update[StateKey.PENDING_GATE] is None and service.orchestrator is not None:
        service.orchestrator.pending_human = None

def _reopen_fulltext_for(service, state: dict[str, Any], record_key: str) -> dict[str, Any]:
    """A full text that arrives after the phase was signed off reopens it.

    The full-text agent is consulted only while ``fulltext_complete`` is
    false. An automated review signs that flag off over whatever it could
    retrieve; a reviewer then supplies the missing documents — and the upload
    withdrew the failed attempts, but the flag stood, so the planner went
    straight past the agent to final approval and the supplied files were
    never opened. The phase genuinely is not complete once an included report
    has an unassessed full text, so the flag is corrected, and so is
    everything that was built on the incomplete set.
    """
    if state.get("status") == "completed":
        raise RuntimeError("the review is complete; a new full text needs a new configuration version")
    update = service._close_open_gate(state, "fulltext")
    if state.get(StateKey.FULLTEXT_COMPLETE):
        update.update(service._invalidate_downstream(state, "retrieval"))
    if update:
        update["fulltext_reopened_for"] = sorted(set(state.get("fulltext_reopened_for") or []) | {record_key})
    return update

def _invalidate_downstream(service, state: dict[str, Any], phase_key: str) -> dict[str, Any]:
    """Clear the completion of ``phase_key`` and every phase after it.

    Per-report work — a retrieval, an extraction, a risk-of-bias assessment —
    stands on its own report and is kept; the agents only act on reports that
    lack it. Review-level aggregates — the synthesis, the PRISMA report — stand
    on the included set and are removed: the previous ones remain in the
    ledger, and the agents regenerate them from what is included now. In a
    review with human checkpoints the approvals are asked again.
    """
    from kherad.domain.execution import PHASE_RESETS, downstream_of
    update: dict[str, Any] = {}
    for phase in [phase_key] + downstream_of(phase_key):
        spec = PHASE_RESETS.get(phase) or {}
        for flag in spec.get("flags", []):
            if state.get(flag) is not None:
                update[flag] = None
        for collection in spec.get("collections", []):
            if collection in {"synthesis", StateKey.PRISMA_REPORT} and state.get(collection) is not None:
                update[collection] = None
    return update

#: What clearing each flag or result undoes, in the reviewer's words.
WITHDRAWN_LABELS = {
    StateKey.SCREENING_COMPLETE: "title/abstract screening marked complete",
    StateKey.DEDUPLICATED: "deduplication marked complete",
    StateKey.FULLTEXT_COMPLETE: "full-text review marked complete",
    StateKey.STUDIES_LINKED: "the linking of reports to studies",
    StateKey.RISK_BIAS_COMPLETE: "risk of bias marked complete",
    StateKey.SYNTHESIS_APPROVED: "the approval of the evidence synthesis",
    StateKey.REPORT_APPROVED: "the approval of the PRISMA report",
    "synthesis": "the evidence synthesis",
    StateKey.PRISMA_REPORT: "the PRISMA report",
}


def describe_withdrawals(state: dict[str, Any], update: dict[str, Any], record_id: str | None = None) -> list[str]:
    """What an update withdraws or reopens, as the person who caused it should hear it.

    An upload or a late record reopens phases and withdraws results -- rightly,
    since they stood on a set that has changed -- and the action used to answer
    with a file name, leaving the reviewer to find out from a phase table that
    their approved synthesis had gone. Nothing here is deleted: every entry is
    withdrawn in place and the ledger keeps what it replaced.
    """
    said: list[str] = []
    for key, label in WITHDRAWN_LABELS.items():
        if key in update and update[key] is None and state.get(key):
            said.append(label)
    if StateKey.PENDING_GATE in update and update[StateKey.PENDING_GATE] is None and state.get(StateKey.PENDING_GATE):
        said.append(f"the waiting approval point \"{gate_title(state[StateKey.PENDING_GATE])}\"")
    if record_id:
        for phase, what in ((Phase.RETRIEVAL, "the copy of this report it held"),
                            (Phase.ELIGIBILITY, "the eligibility decision made on that copy"),
                            (Phase.EXTRACTION, "its data extraction"), (Phase.RISK_OF_BIAS, "its risk-of-bias assessment")):
            before = (state.get(phase.collection) or {}).get(record_id) or {}
            after = (update.get(phase.collection) or {}).get(record_id) or {}
            if after.get("withdrawn") and before and not before.get("withdrawn"):
                if phase is Phase.RETRIEVAL and not before.get("available"):
                    continue          # a failed attempt replaced is not a loss
                if phase is Phase.ELIGIBILITY:
                    decision = (before.get(StateKey.HUMAN_FINAL_DECISION) or before.get(StateKey.AUTOMATED_FINAL_DECISION)
                                or {}).get("decision")
                    if before.get("full_text_available") is False:
                        continue      # "not retrieved" becoming retrievable is the point
                    what = f"{what} ({decision})" if decision else what
                said.append(what)
    return said

def credentials(service) -> dict[str, Any]:
    """Which credentials are configured and which retrieval routes they open.

    Presence only. A value is never returned, logged or written into a
    review; the point of the view is to answer "why did nothing download"
    without anyone having to read the file.
    """
    from pathlib import Path as _Path

    from kherad.infrastructure.config import config
    from kherad.infrastructure.env import DEFAULT_ENV_FILE, credential_status, retrieval_routes_available
    routes = retrieval_routes_available()
    return {"credentials": credential_status(), "retrieval_routes": routes,
            "routes_active": [name for name, ok in routes.items() if ok],
            # What the page calls each route: the configuration's label, so the page keeps no copy.
            "route_labels": {name.value: route.label for name, route in config().fulltext.routes.items()},
            "env_file": DEFAULT_ENV_FILE, "env_file_present": _Path(DEFAULT_ENV_FILE).is_file()}


def model_catalogue(service) -> dict[str, Any]:
    """The models a review's roles can be pointed at, and which providers have a key.

    Presence only, as with credentials: a key's value never leaves the
    environment. The review's own choices are in its configuration; this is
    the menu, not the order.
    """
    from kherad.infrastructure.config import local_endpoint
    from kherad.infrastructure.providers import catalogue_payload
    states = _endpoint_states(service)
    return catalogue_payload(local_endpoint().model or None,
                             None if states is not None else _installed_models(service), states)


def prompt_pieces(service) -> dict[str, Any]:
    """The prompt pieces a review may word for itself: each one's default and the review's own wording.

    Read from the prompt files, so the page shows exactly what a screener is
    sent when the review leaves a piece alone.
    """
    from kherad.domain.config import EDITABLE_PROMPTS
    from kherad.infrastructure.prompts import piece
    own = (service.configuration() or {}).get("prompt_overrides") or {}
    return {"pieces": [{"key": key, "label": label, "default": piece(key), "current": own.get(key)}
                       for key, label in EDITABLE_PROMPTS.items()]}
