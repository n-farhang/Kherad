"""Researcher-facing operations over the persisted review state.

``HumanReviewService`` is an adapter over ``ReviewStateStore`` and the
orchestrator. It owns no state of its own: every value it returns is derived
from the SQLite state document, the provenance ledger, or the search repository,
and every mutation goes through a provenance-recorded path — orchestrator human
gates, or explicit human events for configuration, metadata search, revisions
and duplicate resolution.

Its work is split across this package's modules, one per concern, each a set
of functions taking the service. The public methods are what the HTTP layer
and the CLI call. The underscore methods -- the state, the write lock, event
ids, the run thread -- are what those modules share with each other, and are
this package's alone: nothing outside it reaches one
(``tests/architecture/test_service_boundary.py``).
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

from kherad.agents.search.adapters import source_status
from kherad.agents.search.identifiers import resolve
from kherad.agents.search.importers import parse_records
from kherad.agents.search.repository import SearchRepository
from kherad.agents.search.repository import record_key as repository_key
from kherad.application.policy import (
    APPROVAL_GATES,
    EXCLUSION_REASONS,
    PHASE_COMPLETION_GATES,
    PROTOCOL_FIELDS,
    RECENT_EVENT_WINDOW,
    RISK_JUDGMENTS,
    RUN_SETTINGS,
    _phase_for_target,
    apply_run_settings,
    pending_screening_items,
    undecided_records,
    validate_screening_decision,
)
from kherad.application.service import config as config
from kherad.application.service import controls as controls
from kherad.application.service import decisions as decisions
from kherad.application.service import ingest as ingest
from kherad.application.service import queue as queue
from kherad.application.service import records as records
from kherad.application.service import reviewers
from kherad.application.service import running as running
from kherad.application.service import search as search
from kherad.application.service import uploads as uploads
from kherad.application.service import views as views
from kherad.application.service.base import ServiceBase
from kherad.application.service.search import MetadataSearchPlan, ProbeResult
from kherad.domain.contracts import HumanDecision
from kherad.domain.derivations import (
    derive_workflow,
    event_summary,
    final_decision,
    pending_actions,
    prisma_counts,
    record_pipeline_status,
)
from kherad.domain.state import new_event_id, utc_now
from kherad.domain.state.keys import Gate, Phase, StateKey
from kherad.infrastructure.store import ReviewStateStore

logger = logging.getLogger(__name__)

class HumanReviewService(ServiceBase):
    # ----------------------------------------------------------- overview
    def overview(self) -> dict[str, Any]:
        return queue.overview(self)

    # ------------------------------------------------------------- queue
    def queue(self, phase: str | None = None) -> dict[str, Any]:
        return queue.queue(self, phase)

    def _gate_summary(self, state: dict[str, Any], gate: str,
                      workflow: dict[str, Any] | None = None) -> dict[str, Any]:
        return queue._gate_summary(self, state, gate, workflow)

    @staticmethod
    def _phase_counts(state: dict[str, Any], key: str) -> dict[str, Any]:
        return queue._phase_counts(state, key)

    # ---------------------------------------------------------- decisions
    def submit(self, record_id: str, decision: str, reason: str | None = None,
               note: str = "", evidence_reference: str | None = None, resolution: bool = False) -> dict[str, Any]:
        return decisions.submit(self, record_id, decision, reason, note, evidence_reference, resolution)

    def resolve_gate(self, approved: bool, note: str = "", decision: str | None = None,
                     gate_id: str | None = None, payload: dict[str, Any] | None = None,
                     automated: bool = False) -> dict[str, Any]:
        return decisions.resolve_gate(self, approved, note, decision, gate_id, payload, automated)

    def set_risk_framework(self, report_id: str, framework: str, note: str = "") -> dict[str, Any]:
        return decisions.set_risk_framework(self, report_id, framework, note)

    def resume(self, note: str, *, start_run: bool = False) -> dict[str, Any]:
        return decisions.resume(self, note, start_run=start_run)

    def reviewers(self) -> list[str]:
        return reviewers.names(self)

    def synthesis_tables(self) -> dict[str, Any]:
        from kherad.agents.synthesis.tables import comparison_tables
        return comparison_tables(self._state())

    def risk_of_bias_tables(self) -> dict[str, Any]:
        """The risk-of-bias tables alone, one per instrument, for the risk-of-bias page and its downloads."""
        from kherad.agents.synthesis.tables import risk_of_bias_tables
        state = self._state()
        return {"review_id": state.get("review_id"), "tables": risk_of_bias_tables(state)}

    def require_reviewer(self) -> None:
        """Refuse this request unless its account may act as a reviewer here."""
        reviewers.require_named(self, self._state())

    def set_session_reviewer(self, name: str) -> dict[str, Any]:
        return reviewers.set_session_reviewer(self, name)

    def revise(self, record_id: str, phase: str, decision: str, reason: str | None = None, note: str = "") -> dict[str, Any]:
        return decisions.revise(self, record_id, phase, decision, reason, note)

    #: What a reviewer may upload as a full text. PDFs and plain text because
    #: that is what a publisher's site gives you; the extraction agent reads text
    #: and the retriever already classifies PDFs.
    UPLOAD_SUFFIXES = {"application/pdf": ".pdf", "text/plain": ".txt",
                       "text/html": ".html", "application/xml": ".xml", "text/xml": ".xml"}

    def artifacts_dir(self) -> Path:
        return decisions.artifacts_dir(self)

    def upload_fulltext(self, record_id: str, content: bytes, *, filename: str | None = None,
                        content_type: str | None = None, note: str = "",
                        matched_by: str | None = None) -> dict[str, Any]:
        return decisions.upload_fulltext(self, record_id, content, filename=filename, content_type=content_type,
                                         note=note, matched_by=matched_by)

    def receive_chunk(self, upload_id: str, index: int, content: bytes) -> dict[str, Any]:
        return uploads.receive_chunk(self, upload_id, index, content)

    def finish_upload(self, upload_id: str, *, filename: str = "", content_type: str | None = None,
                      note: str = "", record_id: str | None = None) -> dict[str, Any]:
        return uploads.finish_upload(self, upload_id, filename=filename, content_type=content_type,
                                     note=note, record_id=record_id)

    def assign_upload(self, digest: str, record_id: str, note: str = "") -> dict[str, Any]:
        return uploads.assign_upload(self, digest, record_id, note)

    def uploads(self, reports_only: bool = False) -> dict[str, Any]:
        return uploads.uploads(self, reports_only)

    def add_upload_as_record(self, digest: str) -> dict[str, Any]:
        return uploads.add_upload_as_record(self, digest)

    def preview_adding_records(self) -> dict[str, Any]:
        return uploads.preview_adding_records(self)

    def add_previewed_records(self, payload: dict[str, Any]) -> dict[str, Any]:
        return uploads.add_previewed_records(self, payload)

    def retry_retrieval(self, record_id: str, note: str = "") -> dict[str, Any]:
        return decisions.retry_retrieval(self, record_id, note)

    def resolve_duplicate(self, record_key: str, resolution: str, note: str = "") -> dict[str, Any]:
        return decisions.resolve_duplicate(self, record_key, resolution, note)

    # --------------------------------------------------------------- run
    def status(self) -> dict[str, Any]:
        return running.status(self)

    # ----------------------------------------------------------- phases
    def phases(self) -> dict[str, Any]:
        return running.phases(self)

    # ------------------------------------------------- execution controls
    def _running_phase(self) -> str | None:
        return running._running_phase(self)

    def execution_control(self) -> dict[str, Any] | None:
        return controls.execution_control(self)

    def _phase_row(self, key: str) -> dict[str, Any]:
        return running._phase_row(self, key)

    def _require_action(self, row: dict[str, Any], action: str) -> None:
        return controls._require_action(self, row, action)

    def _write_control(self, control: dict[str, Any] | None, action: str, extra: dict[str, Any] | None = None) -> None:
        return controls._write_control(self, control, action, extra)

    # ------------------------------------------------- the run as a whole
    #: What long operation is in flight, if it is not the agent run: a database
    #: search can take minutes across five sources, and "wherever a long process
    #: can be started" has to include the one the reviewer starts by hand.
    _operation: dict[str, Any] | None = None

    def busy_with(self) -> dict[str, Any] | None:
        return controls.busy_with(self)

    def _run_control(self, state_name: str, note: str) -> dict[str, Any]:
        return controls._run_control(self, state_name, note)

    def pause_run(self, note: str = "") -> dict[str, Any]:
        return controls.pause_run(self, note)

    def stop_run(self, note: str = "") -> dict[str, Any]:
        return controls.stop_run(self, note)

    def resume_run(self) -> dict[str, Any]:
        return controls.resume_run(self)

    def pause_phase(self, key: str) -> dict[str, Any]:
        return controls.pause_phase(self, key)

    def stop_phase(self, key: str) -> dict[str, Any]:
        return controls.stop_phase(self, key)

    def _spent_control(self) -> dict[str, Any] | None:
        return controls._spent_control(self)

    def resume_phase(self, key: str) -> dict[str, Any]:
        return controls.resume_phase(self, key)

    def rerun_phase(self, key: str, note: str = "") -> dict[str, Any]:
        return controls.rerun_phase(self, key, note)

    def _finalise_control(self) -> None:
        return controls._finalise_control(self)

    def run_phase(self, key: str) -> dict[str, Any]:
        return running.run_phase(self, key)

    def start_phase(self, key: str) -> dict[str, Any]:
        return running.start_phase(self, key)

    def _launch_thread(self, work: Callable[[], None]) -> dict[str, Any]:
        return running._launch_thread(self, work)

    def reset_phase(self, key: str, note: str = "") -> dict[str, Any]:
        return controls.reset_phase(self, key, note)

    def run(self) -> dict[str, Any]:
        return running.run(self)

    def start_run(self) -> dict[str, Any]:
        return running.start_run(self)

    def _launch_run(self) -> dict[str, Any]:
        return running._launch_run(self)

    # ----------------------------------------------------- configuration
    def configuration(self) -> dict[str, Any]:
        return config.configuration(self)

    def new_configuration_version(self, payload: dict[str, Any], note: str = "") -> dict[str, Any]:
        return config.new_configuration_version(self, payload, note)

    def update_configuration(self, payload: dict[str, Any]) -> dict[str, Any]:
        return config.update_configuration(self, payload)

    def propose_extraction_form(self) -> dict[str, Any]:
        return config.propose_extraction_form(self)

    def prompt_pieces(self) -> dict[str, Any]:
        return config.prompt_pieces(self)

    def export_protocol(self) -> dict[str, Any]:
        return config.export_protocol(self)

    def import_protocol(self, template: Any) -> dict[str, Any]:
        return config.import_protocol(self, template)

    def _rebuild_orchestrator(self) -> bool:
        return config._rebuild_orchestrator(self)

    def _protocol_query(self, source: str) -> str | None:
        return config._protocol_query(self, source)

    def sources(self) -> dict[str, Any]:
        return config.sources(self)

    def _apply_ingest(self, repository: SearchRepository, sources: list[str],
                      entries: list[dict[str, Any]], last_query: str,
                      dates: dict[str, Any] | None) -> dict[str, Any]:
        return config._apply_ingest(self, repository, sources, entries, last_query, dates)

    def _guard_records_addable(self, state: dict[str, Any]) -> None:
        return config._guard_records_addable(self, state)

    def _reopen_screening_for(self, state: dict[str, Any], record_key: str) -> dict[str, Any]:
        return config._reopen_screening_for(self, state, record_key)

    #: The completion gates from each phase onward: a late input at that phase
    #: makes an open one premature.
    GATES_FROM = {
        "screening": (Gate.SCREENING_COMPLETE, Gate.FULLTEXT_EXTRACTION_COMPLETE, Gate.RISK_OF_BIAS_COMPLETE,
                      Gate.SYNTHESIS_COMPLETE, Gate.REPORT_COMPLETE, Gate.COMPLETE_REVIEW),
        "fulltext": (Gate.FULLTEXT_EXTRACTION_COMPLETE, Gate.RISK_OF_BIAS_COMPLETE, Gate.SYNTHESIS_COMPLETE,
                     Gate.REPORT_COMPLETE, Gate.COMPLETE_REVIEW),
    }

    def _close_open_gate(self, state: dict[str, Any], from_phase: str) -> dict[str, Any]:
        return config._close_open_gate(self, state, from_phase)

    def _gate_closed(self, update: dict[str, Any]) -> None:
        return config._gate_closed(self, update)

    def _reopen_fulltext_for(self, state: dict[str, Any], record_key: str) -> dict[str, Any]:
        return config._reopen_fulltext_for(self, state, record_key)

    def _invalidate_downstream(self, state: dict[str, Any], phase_key: str) -> dict[str, Any]:
        return config._invalidate_downstream(self, state, phase_key)

    def credentials(self) -> dict[str, Any]:
        return config.credentials(self)

    def model_catalogue(self) -> dict[str, Any]:
        return config.model_catalogue(self)

    # ------------------------------------------------------ study identity
    STUDY_LINK_RESOLUTIONS = {
        "same_study": "these reports describe one study",
        "distinct": "these reports describe different studies",
    }

    def study_links(self) -> dict[str, Any]:
        return records.study_links(self)

    def resolve_study_link(self, report_id: str, matched_report: str, resolution: str,
                           note: str = "") -> dict[str, Any]:
        return records.resolve_study_link(self, report_id, matched_report, resolution, note)

    # ------------------------------------------------- incremental search
    def _searches_for(self, record_id: str) -> list[dict[str, Any]]:
        return ingest._searches_for(self, record_id)

    def _pool_snapshot(self) -> dict[str, int]:
        return ingest._pool_snapshot(self)

    def _previous_batch_for(self, repository: SearchRepository, source: str) -> str | None:
        return ingest._previous_batch_for(self, repository, source)

    def _search_config(self, payload: dict[str, Any], pages: int, truncated: bool) -> dict[str, Any]:
        return search._search_config(self, payload, pages, truncated)

    def _search_batch_summary(self, repository: SearchRepository, batch_ids: list[str],
                              before: dict[str, int]) -> dict[str, Any]:
        return ingest._search_batch_summary(self, repository, batch_ids, before)

    def _absorb_new_records(self, state: dict[str, Any], summary: dict[str, Any],
                            batch_ids: list[str], update_search: bool) -> dict[str, Any]:
        return ingest._absorb_new_records(self, state, summary, batch_ids, update_search)

    def search_batches(self) -> dict[str, Any]:
        return ingest.search_batches(self)

    def new_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        return ingest.new_search(self, payload)

    def _guard_search_open(self, state: dict[str, Any], *, update: bool = False) -> None:
        return search._guard_search_open(self, state, update=update)

    def search_metadata(self, payload: dict[str, Any]) -> dict[str, Any]:
        return search.search_metadata(self, payload)

    def _search_plan(self, payload: dict[str, Any]) -> "MetadataSearchPlan":
        return search._search_plan(self, payload)

    def _search_query_for(self, plan: "MetadataSearchPlan", source: str) -> str:
        return search._search_query_for(self, plan, source)

    def _probe_sources(self, plan: "MetadataSearchPlan") -> "ProbeResult":
        return search._probe_sources(self, plan)

    def _absorb_search(self, plan: "MetadataSearchPlan", probe: "ProbeResult", repository: Any,
                       run_id: str, before: Any, payload: dict[str, Any]) -> dict[str, Any]:
        return search._absorb_search(self, plan, probe, repository, run_id, before, payload)


    #: PRISMA 2020 reports these apart from database searching, and the reviewer
    #: has to say which applies rather than having them all called "manual".
    HAND_SEARCH_METHODS = {
        "hand_search": "hand searching",
        "citation_chasing": "citation searching (reference lists or citing articles)",
        "other_method": "another method",
    }

    def hand_search(self, payload: dict[str, Any]) -> dict[str, Any]:
        return ingest.hand_search(self, payload)

    #: The OpenAlex client citation searching asks; injected in tests, which never touch the network.
    citation_client: Any = None

    def preview_citations(self, payload: dict[str, Any]) -> dict[str, Any]:
        from kherad.application.service import citations
        return citations.preview(self, payload)

    def import_citations(self, payload: dict[str, Any]) -> dict[str, Any]:
        from kherad.application.service import citations
        return citations.import_selected(self, payload)

    def import_records(self, payload: dict[str, Any]) -> dict[str, Any]:
        return ingest.import_records(self, payload)

    # ------------------------------------------------------------ records
    def records(self, stage: str | None = None, decision: str | None = None, query: str | None = None) -> dict[str, Any]:
        return views.records(self, stage, decision, query)

    def record_detail(self, record_id: str) -> dict[str, Any]:
        return views.record_detail(self, record_id)

    def document(self, record_id: str, limit: int = 20000) -> dict[str, Any]:
        return views.document(self, record_id, limit)

    # ------------------------------------------------------------- events
    def events(self, limit: int = 200, kind: str | None = None, stage: str | None = None) -> dict[str, Any]:
        return views.events(self, limit, kind, stage)

    def event_detail(self, event_id: str) -> dict[str, Any]:
        return views.event_detail(self, event_id)

    def prisma(self) -> dict[str, Any]:
        return views.prisma(self)
