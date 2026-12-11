"""The comparison tables a synthesis is read through.

The tables, each a pure function of the review state, each cell carrying
the evidence it came from:

* **studies** -- one row per included study: who, where, when, and every
  field of the protocol's extraction schema;
* **results** -- one row per study, outcome and comparison: the effect, its
  interval, standard error, p value, timepoint and numbers analysed;
* **risk_of_bias_<instrument>** -- one per risk-of-bias instrument: one row per
  assessed report, one column per domain of that instrument, with the overall
  judgement and who adjudicated it, and "not applicable" where the instrument
  does not fit the report;
* **rows_<group>** -- one per group of fields the form says repeat together: one
  row per instance a report gave, a paper's six parameters as six rows;
* **synthesis** -- one row per comparability group: what it holds, whether
  it was pooled, and the descriptive statistics over its measures.

A study is one row even when several reports describe it; the links the
study-linking step recorded are honoured and a report with no link stands
as its own study, exactly as PRISMA counts them. A value the extraction did
not find is a cell that says so; a value whose quote was not found in the
document is shown with the flag, never dropped -- the reader decides what a
number without a verifiable source is worth.

The tables are built here rather than in the browser so that the file a
reviewer downloads is the table the page showed, and both are the state.
"""
from __future__ import annotations

import re
from statistics import median
from typing import Any

from kherad.agents.synthesis.harmonisation import NOT_REPORTED as UNSTATED
from kherad.agents.synthesis.risk import worst_domain
from kherad.domain import citation
from kherad.domain.evidence.metrics import field_metric
from kherad.domain.risk_judgement import HIGH
from kherad.domain.state.keys import Phase, StateKey

#: Cell flags, in the order a reader should worry about them.
NOT_REPORTED = "not_reported"
UNVERIFIED = "unverified"
#: A value in a metric's column that could not be put on the column's scale,
#: shown as the paper reported it.
NOT_UNIFIED = "not_unified"

#: The identity columns every study row starts with.
IDENTITY = [("study", "Study"), ("title", "Title")]
#: In the downloaded file but not on the page: the identifiers a row is traced
#: back by. On the page the study's name links to the paper, and a column of
#: DOIs beside it said nothing a reader could use.
DOWNLOAD_ONLY = [("reports", "Report ID(s)"), ("link", "Link")]

#: Relational-form results, in the order a results table reads.
RESULT_COLUMNS = [("outcome", "Outcome"), ("comparison", "Comparison / arm"), ("timepoint", "Timepoint"),
                  ("metric", "Effect measure"), ("value", "Estimate"), ("ci", "95% CI"),
                  ("se", "Standard error"), ("p", "p value"), ("n", "N analysed"), ("events", "Events")]



def _live(state: dict[str, Any], collection: str) -> dict[str, dict[str, Any]]:
    return {key: item for key, item in (state.get(collection) or {}).items()
            if isinstance(item, dict) and not item.get("withdrawn")}


def _studies(state: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """``(study id, report ids)`` for every extracted report, one entry per study."""
    links = state.get(StateKey.REPORT_STUDY_LINKS) or {}
    grouped: dict[str, list[str]] = {}
    for report_id in sorted(_live(state, Phase.EXTRACTION.collection)):
        grouped.setdefault(links.get(report_id, report_id), []).append(report_id)
    return sorted(grouped.items())


def _identity(state: dict[str, Any], study: str, reports: list[str]) -> dict[str, tuple[Any, dict[str, Any] | None, str | None]]:
    """The study as a reader names it -- "Rykov et al., 2021" -- linked to its paper, and its title."""
    record = (state.get(StateKey.RECORDS) or {}).get(reports[0]) or {}
    href = citation.link(record)
    name = citation.short_label(record, study)
    return {"study": _cell(name, {"href": href, "reports": list(reports), "id": study}),
            "title": _cell(record.get("title")),
            "reports": _cell("; ".join(reports)), "link": _cell(href)}


def _cell(value: Any, evidence: dict[str, Any] | None = None) -> tuple[Any, dict[str, Any] | None, str | None]:
    """``(value, evidence, flag)`` for one cell."""
    if value in (None, "", [], {}):
        return None, evidence, NOT_REPORTED
    verified = (evidence or {}).get("verified")
    return value, evidence, (UNVERIFIED if verified is False else None)


def _field_evidence(field: dict[str, Any]) -> dict[str, Any]:
    verification = field.get("verification") or {}
    return {"span": field.get("evidence_span"), "location": field.get("location"),
            "verified": verification.get("valid") if "valid" in verification else None,
            "confidence": field.get("confidence")}


def _field_value(field: dict[str, Any]) -> Any:
    """The value with its unit, once: "40-69 years" with units "years" is not "40-69 years years"."""
    value = field.get("value")
    if value not in (None, "") and field.get("units"):
        from kherad.agents.synthesis.measures import dimension_value
        return dimension_value(field)
    return value


#: Suffixes naming a bound of another field's interval, on that field's scale.
_BOUNDS = ("_ci_lower", "_ci_upper", "_lower", "_upper")


def _stem(name: str) -> str:
    """A field's name without the interval-bound suffix it may carry."""
    return next((name[: -len(suffix)] for suffix in _BOUNDS if name.endswith(suffix)), name)


def _companion(name: str) -> bool:
    """A field about another's uncertainty or size -- its SE, SD, n, p, CI level -- not a value on its scale."""
    from kherad.agents.synthesis.measures import COMPANIONS
    key = name.lower()
    return any(key.endswith(suffix) for suffix in COMPANIONS if suffix not in _BOUNDS)


def _metric_of(name: str, fields: dict[str, dict[str, Any]]):
    """The metric a study's field is a value of, or None.

    The field's own name (``auroc``), or the field an interval bound belongs to
    (``auroc_ci_lower``), or -- for a generic ``metric_value`` beside a
    ``metric`` field -- the metric that study names, since that column holds a
    different metric in every row.
    """
    from kherad.domain.evidence.metrics import canonical_metric
    if _companion(name):
        return None
    stem = _stem(name)
    metric = field_metric(name) or field_metric(stem)
    if metric is None and stem.endswith("_value"):
        named = (fields.get(stem[: -len("_value")]) or {}).get("value")
        metric = canonical_metric(named) if named else None
    return metric


def _column_label(name: str) -> str:
    """A field's column heading; a metric's says which metric and on what scale its values are shown."""
    base = name.replace("_", " ")
    if _companion(name):
        return base
    metric = field_metric(name) or field_metric(_stem(name))
    if metric is None:
        return f"{base} (on each study's metric's scale)" if _stem(name).endswith("_value") else base
    if metric.proportion_scale:
        return f"{base} ({metric.label}, 0-1)"
    return f"{base} ({metric.label})"


def _metric_cell(metric: Any, field: dict[str, Any]) -> tuple[Any, dict[str, Any] | None, str | None]:
    """One metric value on the column's scale, with what the paper reported and how it was converted."""
    from kherad.agents.synthesis.measures import unified_field
    evidence = {**_field_evidence(field), "reported": _field_value(field)}
    unified = unified_field(metric, field)
    if unified is None:
        value, found, flag = _cell(_field_value(field), evidence)
        return value, found, flag or NOT_UNIFIED
    evidence.update({"transformation": unified.transformation, "assumptions": list(unified.assumptions)})
    return _cell(round(unified.value, 4), evidence)


def _table(key: str, title: str, description: str, columns: list[tuple[str, str]],
           download_only: list[tuple[str, str]] | None = None) -> dict[str, Any]:
    return {"key": key, "title": title, "description": description,
            "columns": [{"key": k, "label": label} for k, label in columns]
            + [{"key": k, "label": label, "download_only": True} for k, label in download_only or []], "rows": []}


def _row(table: dict[str, Any], row_id: str, cells: dict[str, tuple[Any, dict[str, Any] | None, str | None]]) -> None:
    values = {k: v for k, (v, _, _) in cells.items()}
    evidence = {k: e for k, (_, e, _) in cells.items() if e}
    flags = {k: f for k, (_, _, f) in cells.items() if f}
    table["rows"].append({"id": row_id, "values": values, "evidence": evidence, "flags": flags})


def study_characteristics(state: dict[str, Any]) -> dict[str, Any]:
    schema = ((state.get(StateKey.REVIEW_CONFIG) or {}).get("extraction_schema") or {})
    fields = list(schema.get("fields") or []) if isinstance(schema, dict) else list(schema or [])
    field_names = [f if isinstance(f, str) else str(f.get("name") or f.get("field") or "") for f in fields]
    extraction = _live(state, Phase.EXTRACTION.collection)
    # The schema's fields, then any field an extraction carries that the
    # schema does not name (an older version's), so nothing extracted is lost.
    seen = list(dict.fromkeys(field_names))
    for item in extraction.values():
        for field in item.get("fields") or []:
            if field.get("field") and field["field"] not in seen:
                seen.append(field["field"])
    relational = any(isinstance(item.get("structured"), dict) for item in extraction.values())
    extra = [("design", "Design"), ("participants", "Participants"), ("arms", "Arms / groups"),
             ("outcomes", "Outcomes")] if relational else []
    # A column that is a metric is shown on that metric's own scale, the one
    # the synthesis reads it on: an AUROC of "85 %" and one of "0.85" are the
    # same number, and a column holding both is not a column.
    columns = IDENTITY + extra + [(name, _column_label(name)) for name in seen]
    table = _table("studies", "Study characteristics",
                   "One row per included study; every field of the extraction schema, with the quote it was taken from. "
                   "A column that is a metric (AUROC, accuracy, sensitivity...) shows every value on that metric's own "
                   "scale -- a percentage becomes a proportion -- with the value as reported kept beside it; a value "
                   "that cannot be put on the scale is shown as reported and marked.", columns, DOWNLOAD_ONLY)
    # Alphabetical by the name a reader cites, as a characteristics table in a
    # review is ordered -- not by DOI, which orders nothing a reader can see.
    records = state.get(StateKey.RECORDS) or {}
    ordered = sorted(_studies(state), key=lambda sr: (citation.short_label(records.get(sr[1][0]) or {}, sr[0]).casefold(), sr[0]))
    for study, reports in ordered:
        cells: dict[str, Any] = dict(_identity(state, study, reports))
        merged: dict[str, dict[str, Any]] = {}
        structured: dict[str, Any] = {}
        for report_id in reports:
            item = extraction.get(report_id) or {}
            for field in item.get("fields") or []:
                if field.get("field") and field["field"] not in merged and field.get("value") not in (None, ""):
                    merged[field["field"]] = field
            if isinstance(item.get("structured"), dict) and not structured:
                structured = item["structured"]
        for name in seen:
            field = merged.get(name)
            metric = _metric_of(name, merged) if field else None
            cells[name] = (_metric_cell(metric, field) if metric is not None
                           else _cell(_field_value(field), _field_evidence(field))) if field else _cell(None)
        if relational:
            participants = structured.get("participants") or {}
            design = structured.get("design")
            cells["design"] = _cell(str(design).replace("_", " ") if design else None)
            cells["participants"] = _cell(
                " ".join(str(x) for x in [participants.get("population"),
                                          f"n = {participants.get('n_analysed')}" if participants.get("n_analysed") is not None else None] if x) or None,
                {"span": participants.get("evidence_span"), "verified": None})
            cells["arms"] = _cell("; ".join(str(a.get("label") or a.get("arm_id")) for a in structured.get("arms") or []) or None)
            cells["outcomes"] = _cell("; ".join(str(o.get("name")) for o in structured.get("outcomes") or []) or None)
        _row(table, study, cells)
    return table


def _fields_result_rows(table: dict[str, Any], state: dict[str, Any], study: str, reports: list[str],
                        extraction: dict[str, dict[str, Any]], synthesis_values: dict[str, dict[str, Any]]) -> None:
    """The flat form: one outcome per report, so one row per report."""
    for report_id in reports:
        fields = {f.get("field"): f for f in (extraction.get(report_id) or {}).get("fields") or []}
        get = lambda name: fields.get(name)  # noqa: E731
        f = lambda name: _cell(_field_value(get(name)), _field_evidence(get(name))) if get(name) else _cell(None)  # noqa: E731
        lower, upper = get("metric_value_ci_lower"), get("metric_value_ci_upper")
        ci = (f"{lower.get('value')} to {upper.get('value')}" if lower and upper
              and lower.get("value") not in (None, "") and upper.get("value") not in (None, "") else None)
        derived = synthesis_values.get(report_id) or {}
        se = get("metric_value_se")
        se_cell = (f(("metric_value_se")) if se and se.get("value") not in (None, "")
                   else _cell(derived.get("standard_error"), {"span": derived.get("evidence_span"), "verified": None,
                                                              "location": "; ".join(
                                                                  ([f"on the {derived['pooling_scale']} scale"]
                                                                   if derived.get("pooling_scale") not in (None, "identity") else [])
                                                                  + list(derived.get("assumptions") or [])) or None})
                   if derived.get("standard_error") is not None else _cell(None))
        cells = {"study": _cell(study), "report": _cell(report_id), "outcome": f("outcome"), "comparison": f("task"),
                 "timepoint": f("time_horizon"), "metric": f("metric"), "value": f("metric_value"),
                 "ci": _cell(ci, _field_evidence(lower) if lower else None), "se": se_cell,
                 "p": _cell(None), "n": f("sample_size"), "events": _cell(None)}
        _row(table, f"{study}:{report_id}", cells)


def _relational_result_rows(table: dict[str, Any], study: str, report_id: str, structured: dict[str, Any]) -> None:
    outcomes = {o.get("outcome_id"): o for o in structured.get("outcomes") or []}
    arms = {a.get("arm_id"): a for a in structured.get("arms") or []}
    for index, result in enumerate(structured.get("results") or []):
        effect = result.get("effect") or {}
        outcome = outcomes.get(result.get("outcome_id")) or {}
        arm = arms.get(result.get("arm_id")) or {}
        ci = (f"{effect.get('ci_low')} to {effect.get('ci_high')}"
              if effect.get("ci_low") is not None and effect.get("ci_high") is not None else None)
        evidence = {"span": result.get("evidence_span"), "location": result.get("location"), "verified": None}
        cells = {"study": _cell(study), "report": _cell(report_id), "outcome": _cell(outcome.get("name")),
                 "comparison": _cell(arm.get("label")), "timepoint": _cell(result.get("timepoint") or outcome.get("timepoint")),
                 "metric": _cell(effect.get("metric") or outcome.get("measure")), "value": _cell(effect.get("value"), evidence),
                 "ci": _cell(ci, evidence), "se": _cell(effect.get("se"), evidence), "p": _cell(effect.get("p"), evidence),
                 "n": _cell(result.get("n"), evidence), "events": _cell(result.get("events"), evidence)}
        _row(table, f"{study}:{report_id}:{index}", cells)


def results_table(state: dict[str, Any]) -> dict[str, Any]:
    table = _table("results", "Results by study and outcome",
                   "One row per study, outcome and comparison: the estimate, its interval and precision, and the numbers behind it.",
                   [("study", "Study"), ("report", "Report")] + RESULT_COLUMNS)
    extraction = _live(state, Phase.EXTRACTION.collection)
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    result = synthesis.get("result") if isinstance(synthesis.get("result"), dict) else {}
    # The flat row shows the metric/metric_value pair, so the derived error beside
    # it is that measure's, not the last of a report's several measures.
    synthesis_values = {v.get("report_id"): v for v in (result.get("values") or [])
                        if isinstance(v, dict) and str(v.get("origin") or "field:metric_value") == "field:metric_value"}
    for study, reports in _studies(state):
        structured = [(r, extraction[r]["structured"]) for r in reports if isinstance((extraction.get(r) or {}).get("structured"), dict)]
        if structured:
            for report_id, form in structured:
                _relational_result_rows(table, study, report_id, form)
        else:
            _fields_result_rows(table, state, study, reports, extraction, synthesis_values)
    return table


def row_tables(state: dict[str, Any]) -> list[dict[str, Any]]:
    """One table for each repeating group of the form that any report gave a row of.

    The study characteristics hold one value per field and study, which is what a field
    that repeats does not have. A cell the extractor quoted carries its quote and whether
    it was found; a cell chosen from the form's options carries neither and says it was
    chosen, since it is a reading of the paper and not a quotation from it.
    """
    schema = (state.get(StateKey.REVIEW_CONFIG) or {}).get("extraction_schema") or {}
    groups = dict(schema.get("groups") or {}) if isinstance(schema, dict) else {}
    extraction = _live(state, Phase.EXTRACTION.collection)
    tables = []
    for group in list(groups) + sorted({name for item in extraction.values() for name in item.get("rows") or {}} - set(groups)):
        held = [name for item in extraction.values() for row in (item.get("rows") or {}).get(group) or [] for name in row]
        columns = [name for name in groups.get(group, []) if name in held] + sorted(set(held) - set(groups.get(group, [])))
        table = _table("rows_" + re.sub(r"[^a-z0-9]+", "_", group.lower()).strip("_"), f"{group}, row by row",
                       f"Every row of the group \"{group}\" that a report gave: one line per instance, as the extraction form asks.",
                       [IDENTITY[0], ("row", "Row")] + [(name, _column_label(name)) for name in columns], DOWNLOAD_ONLY)
        for study, reports in _studies(state):
            identity = _identity(state, study, reports)
            number = 0
            for report_id in reports:
                for row in (extraction[report_id].get("rows") or {}).get(group) or []:
                    number += 1
                    cells = {key: identity[key] for key in ("study", "reports", "link")}
                    cells["row"] = _cell(number)
                    for name in columns:
                        cell = row.get(name) or {}
                        cells[name] = _cell(_field_value(cell), {"chosen": True} if cell.get("coded") else _field_evidence(cell))
                    _row(table, f"{study}#{group}#{number}", cells)
        if table["rows"]:
            tables.append(table)
    return tables


def _overall(items: list[dict[str, Any]]) -> str | None:
    """The agents' overall judgement, read as the synthesis reads it (``risk.worst_domain``)."""
    return worst_domain(items)


#: What a table shows for a report its instrument does not fit.
NOT_APPLICABLE = "not applicable"


def risk_of_bias_tables(state: dict[str, Any]) -> list[dict[str, Any]]:
    """One table per risk-of-bias instrument, each listing every assessed report.

    A report is assessed under every instrument the protocol selected, and
    each instrument is its own table, with its own domains as columns: RoB 2's
    randomisation has no place beside QUADAS-2's reference standard, and one
    table holding both had a column per domain of every instrument, mostly
    empty. A report not assessed under an instrument -- a reviewer limited it
    to another -- is still a row of that table, marked not applicable, so each
    table accounts for every report.
    """
    from kherad.agents.risk_bias import FRAMEWORKS, FRAMEWORKS_BY_NAME, review_checklist
    from kherad.domain.state.document import assessments_by_framework
    links = state.get(StateKey.REPORT_STUDY_LINKS) or {}
    entries = _live(state, Phase.RISK_OF_BIAS.collection)
    per_report = {report_id: assessments_by_framework(entry) for report_id, entry in entries.items()}
    used = {name for each in per_report.values() for name in each}
    order = [framework.name for framework in FRAMEWORKS if framework.name in used] + sorted(
        used - set(FRAMEWORKS_BY_NAME))
    tables = []
    for name in order:
        # The review's own checklist is an instrument too, read from its protocol.
        framework = FRAMEWORKS_BY_NAME.get(name) or next(
            (own for own in [review_checklist(((state.get(StateKey.REVIEW_CONFIG) or {}).get("risk_of_bias_policy")
                                               or {}).get("checklist"))] if own and own.name == name), None)
        domains = list(framework.domains) if framework else []
        for each in per_report.values():
            for domain in (i.get("domain") for i in (each.get(name) or {}).get("items") or []):
                if domain and domain not in domains:
                    domains.append(domain)
        title = f"Risk of bias — {framework.label if framework and framework.label else name}"
        # RoB 2 judges a result: its table says which outcome and result each row is of.
        of_result = any((each.get(name) or {}).get("outcome") or (each.get(name) or {}).get("outcomes")
                        for each in per_report.values())
        table = _table(f"risk_of_bias_{name}", title,
                       "One row per assessed report, one column per domain of this instrument; the overall "
                       "judgement is the reviewer's where one adjudicated, else the worst domain. A report "
                       "not assessed under this instrument (its design is not one the instrument is for, or a reviewer chose "
                       "another) is marked not applicable."
                       + (f" Adapted from {framework.instrument}, not the published tool: {framework.adaptation}."
                          if framework and framework.adapted else "")
                       + (f" {framework.citation}" if framework and framework.citation else ""),
                       [("study", "Study"), ("report", "Report")]
                       + ([("outcome", "Outcome"), ("result", "Result assessed")] if of_result else [])
                       + [("overall", "Overall"), ("adjudicated_by", "Adjudicated by"), ("note", "Adjudication note")]
                       + [(d, d.replace("_", " ")) for d in domains])
        for report_id in sorted(per_report):
            _rob_rows(table, links.get(report_id, report_id), report_id, per_report[report_id].get(name), domains,
                      of_result)
        tables.append(table)
    return tables


def _rob_rows(table: dict[str, Any], study: str, report_id: str, assessment: dict[str, Any] | None,
              domains: list[str], of_result: bool) -> None:
    """A report's rows in one instrument's table: one per outcome it was judged for, else one."""
    outcomes = [one for one in (assessment or {}).get("outcomes") or [] if one.get("reported")]
    if not outcomes:
        cells = _rob_cells(study, report_id, assessment, domains)
        if of_result:
            cells.update(outcome=_cell((assessment or {}).get("outcome")),
                         result=_cell((assessment or {}).get("result"),
                                      {"verified": (assessment or {}).get("result_verified")}))
        _row(table, report_id, cells)
        return
    for one in outcomes:
        cells = _rob_cells(study, report_id, {**(assessment or {}), "items": one.get("items") or []}, domains)
        named = one.get("review_outcome")
        cells.update(outcome=_cell(named if not one.get("outcome") or one["outcome"] == named
                                   else f"{named} (reported as {one['outcome']})"),
                     result=_cell(one.get("result"), {"verified": one.get("result_verified")}))
        _row(table, f"{report_id} — {named}", cells)


def _rob_cells(study: str, report_id: str, assessment: dict[str, Any] | None,
               domains: list[str]) -> dict[str, tuple[Any, dict[str, Any] | None, str | None]]:
    """One report's row in one instrument's table."""
    cells = {"study": _cell(study), "report": _cell(report_id)}
    if assessment is None:
        return {**cells, "overall": _cell(NOT_APPLICABLE), "adjudicated_by": _cell("—"), "note": _cell("—"),
                **{domain: _cell("—") for domain in domains}}
    final = assessment.get("final_adjudication") or {}
    adjudicated = bool(final) and not final.get("automated")
    overrides = final.get("domain_judgments") or {}
    cells.update({"overall": _cell(final.get("overall_judgment") or _overall(assessment.get("items") or [])),
                  "adjudicated_by": _cell(final.get("reviewer") if adjudicated else ("automated rule" if final else None)),
                  "note": _cell(final.get("note"))})
    by_domain = {i.get("domain"): i for i in assessment.get("items") or []}
    for domain in domains:
        assessed = by_domain.get(domain)
        if not assessed:
            cells[domain] = _cell(None)
            continue
        verification = assessed.get("verification") or {}
        cells[domain] = _cell(overrides.get(domain) or assessed.get("judgment"),
                              {"span": assessed.get("evidence_span"), "location": assessed.get("location"),
                               "verified": verification.get("valid") if "valid" in verification else None,
                               "rationale": assessed.get("rationale"), "adjudicated": domain in overrides})
    return cells


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _fmt(value: Any, digits: int = 3) -> Any:
    return round(value, digits) if isinstance(value, float) else value


def _interval(pair: Any) -> str | None:
    if isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(v, (int, float)) for v in pair):
        return f"{_fmt(pair[0])} to {_fmt(pair[1])}"
    return None


def _subgroup_tests(analysis: dict[str, Any]) -> str | None:
    tests = []
    for item in analysis.get("subgroup_analyses") or []:
        test = item.get("test_for_subgroup_differences")
        if test:
            tests.append(f"{item['dimension']}: Q = {_fmt(test['q_between'], 2)}, df = {test['df']}, "
                         f"p = {_fmt(test['p_value'], 3)}")
    return "; ".join(tests) or None


def synthesis_summary(state: dict[str, Any]) -> dict[str, Any]:
    """One row per comparability group: what it holds, and what was concluded from it.

    A pooled group shows its estimate on the metric's own scale -- an odds
    ratio, not its log; an AUROC, not its logit -- with the confidence and
    prediction intervals, the heterogeneity and any test for subgroup
    differences. Every group shows the median and range of its studies'
    estimates, one per study. The unweighted mean the table once showed is
    gone: it weighted a study of ten the same as a study of ten thousand, and
    averaged a percentage with a proportion.
    """
    synthesis = _mapping(state.get("synthesis"))
    result = _mapping(synthesis.get("result"))
    values = [v for v in (result.get("values") or []) if isinstance(v, dict)]
    by_id = {v.get("measure_id"): v for v in values if v.get("measure_id")}
    links = state.get(StateKey.REPORT_STUDY_LINKS) or {}
    table = _table("synthesis", "Synthesis by group",
                   f"Method: {synthesis.get('method') or 'not run'}. One row per comparability group -- one outcome "
                   "measured with one metric: the studies in it, the pooled estimate on the metric's own scale with "
                   "its intervals and heterogeneity where it was pooled, and the spread of the studies' estimates.",
                   [("group", "Group"), ("studies", "Studies"), ("reports", "Reports"), ("population", "Population"),
                    ("outcome", "Outcome"), ("outcome_labels", "Outcome as reported"), ("metric", "Metric"),
                    ("time_horizon", "Time horizon"), ("comparable", "Pooled"), ("n_measures", "Measures"),
                    ("k", "Studies pooled"), ("estimate", "Pooled estimate"), ("ci", "95% CI"),
                    ("prediction_interval", "95% prediction interval"), ("i2", "I² (%)"), ("tau2", "τ²"),
                    ("model", "Model"), ("subgroup_test", "Subgroup differences"), ("min", "Min"),
                    ("median", "Median"), ("max", "Max"), ("rationale", "Rationale")])
    # Each risk-of-bias instrument has its own column, as it has its own table:
    # how many of the group's studies it judged at high risk, of those it
    # judged at all. A study it does not fit is not counted either way.
    from kherad.agents.risk_bias import FRAMEWORKS
    from kherad.agents.synthesis.risk import for_outcome, judgements
    from kherad.domain.state.document import assessments_by_framework
    entries = _live(state, Phase.RISK_OF_BIAS.collection)
    risk, unadjudicated, outcome_risk = judgements(entries)
    assessed = {report: set(assessments_by_framework(entry)) for report, entry in entries.items()}
    used = set(risk) | {name for names in assessed.values() for name in names}
    instruments = [f.name for f in FRAMEWORKS if f.name in used] + sorted(used - {f.name for f in FRAMEWORKS})
    labels = {f.name: f.short_name for f in FRAMEWORKS}
    table["columns"] += [{"key": f"high_risk_{name}", "label": f"High risk of bias — {labels.get(name, name)}"}
                         for name in instruments]
    for group in synthesis.get("groups") or []:
        if not isinstance(group, dict):
            continue
        reports = list(group.get("report_ids") or [])
        if group.get("measure_ids"):
            chosen = [by_id[i] for i in group["measure_ids"] if i in by_id]
        else:
            chosen = [v for v in values if v.get("report_id") in reports]
        measures: list[float] = [float(v["normalized_value"]) for v in chosen
                                 if isinstance(v.get("normalized_value"), (int, float))]
        analysis = _mapping(group.get("analysis"))
        described = _mapping(analysis.get("descriptive"))
        pooled = _mapping(analysis.get("pooled"))
        # A dimension the papers did not state is grouped as "not reported"; the table flags it as such.
        dims = {k: v for k, v in (group.get("dimensions") or {}).items() if v != UNSTATED}
        cells = {"group": _cell(group.get("group_id")),
                 "studies": _cell("; ".join(sorted({links.get(r, r) for r in reports})) or None),
                 "reports": _cell("; ".join(reports) or None),
                 "population": _cell(dims.get("population")), "outcome": _cell(dims.get("outcome")),
                 "outcome_labels": _cell("; ".join(group.get("outcome_labels") or []) or None),
                 "metric": _cell(analysis.get("metric_label") or dims.get("metric")),
                 "time_horizon": _cell(dims.get("time_horizon")),
                 "comparable": _cell("yes" if group.get("comparable") else "no"),
                 "n_measures": _cell(len(measures) or None),
                 "k": _cell(pooled.get("k")),
                 "estimate": _cell(_fmt(pooled.get("estimate_natural"))),
                 "ci": _cell(_interval(pooled.get("ci_natural"))),
                 "prediction_interval": _cell(_interval(pooled.get("prediction_interval_natural"))),
                 "i2": _cell(_fmt(pooled.get("i2_percent"), 1)), "tau2": _cell(_fmt(pooled.get("tau2"), 4)),
                 "model": _cell(" ".join(str(x) for x in (pooled.get("method"), pooled.get("tau2_estimator"),
                                                          pooled.get("interval_method")) if x) or None),
                 "subgroup_test": _cell(_subgroup_tests(analysis)),
                 "min": _cell(_fmt(described.get("min", min(measures) if measures else None), 4)),
                 "median": _cell(_fmt(described.get("median", median(measures) if measures else None), 4)),
                 "max": _cell(_fmt(described.get("max", max(measures) if measures else None), 4)),
                 "rationale": _cell(group.get("rationale"))}
        # The group's own outcome: RoB 2 judged each outcome of a trial apart.
        judged = for_outcome(risk, outcome_risk, dims.get("outcome"))
        for name in instruments:
            cells[f"high_risk_{name}"] = _cell(_high_risk_count(name, reports, judged.get(name) or {}, assessed,
                                                                unadjudicated.get(name) or set()))
        _row(table, str(group.get("group_id")), cells)
    return table


def _high_risk_count(instrument: str, reports: list[str], judged: dict[str, str],
                     assessed: dict[str, set[str]], unadjudicated: set[str]) -> str:
    """How many of a group's studies one instrument judged at high risk, of those it judged.

    The judgement is the reviewer's where one adjudicated, else the worst
    assessed domain, as in the instrument's own table; how many no reviewer
    has adjudicated is said. A study it does not fit is not counted; "not
    applicable" when it fits none of them.
    """
    under = [report for report in reports if instrument in assessed.get(report, set())]
    if not under:
        return NOT_APPLICABLE
    judgements = {report: judged[report] for report in under if report in judged}
    high = sum(1 for j in judgements.values() if j in HIGH)
    waiting = sum(1 for report in judgements if report in unadjudicated)
    return f"{high} of {len(judgements)}" + (f" ({waiting} not yet adjudicated)" if waiting else "")


def comparison_tables(state: dict[str, Any]) -> dict[str, Any]:
    """Every table, keyed, with the review id for the file names."""
    from kherad.domain.evidence.metrics import declared_metrics
    strategy = (state.get(StateKey.REVIEW_CONFIG) or {}).get("synthesis_strategy") or {}
    with declared_metrics(strategy.get("metrics")):
        return _tables(state)


def _tables(state: dict[str, Any]) -> dict[str, Any]:
    tables = [study_characteristics(state), *row_tables(state), results_table(state), *risk_of_bias_tables(state),
              synthesis_summary(state)]
    return {"review_id": state.get("review_id"), "tables": tables,
            "studies": len(_studies(state)), "flags": {NOT_REPORTED: "not reported in the paper",
                                                       UNVERIFIED: "the quote behind this value was not found in the document",
                                                       NOT_UNIFIED: "shown as reported: it could not be put on the column's scale"}}
