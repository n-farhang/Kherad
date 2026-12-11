"""Score Lassa runs against PERG's decisions.

    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_score.py RUN [RUN ...] [--without SAMPLE] [--rest RUN] [--json FILE]
    PYTHONPATH=src .venv/bin/python scripts/evaluation/agentslr/lassa_score.py --two-stage-screened RUN [RUN ...] --two-stage-read RUN [RUN ...] [--two-stage-copies RUN ...]

This
reads what scripts/evaluation/agentslr/lassa_run.py left in each review's state and ledger, and
writes nothing there.

The agents' judgement is read apart from the decision of record. On a ``perg``
run the decision of record is PERG's own, so scoring it would score PERG against
itself; what is scored is what the agents recommended before that decision.

Screening is scored as a diagnostic test of "should this go on to full text?",
weighted back to the 667 records by the sample's strata. The published AgentSLR
scores are macro averages over the two classes, so a macro score is reported
beside recall of the included records: a recall of 0.95 and a macro recall of
0.72 are not the same measure and are never compared.
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentslr import lassa_dataset as dataset  # noqa: E402
from screening import screening_score as scoring  # noqa: E402

REVIEWS = dataset.OUT / "reviews"
RUNS = dataset.OUT / "runs"
#: What AgentSLR published for Lassa (data/agentslr/evals/article_screening/ in its
#: repository), as macro averages. gpt-oss-120b, then the best of the five models.
PUBLISHED = {"screening": {"gpt-oss-120b": 0.753, "best (kimi-k2.5)": 0.797},
             "fulltext_expert_conditioned": {"gpt-oss-120b": 0.877, "best (gpt-oss-120b)": 0.877},
             "two_stage": {"gpt-oss-120b": 0.783, "best (gpt-oss-120b)": 0.783}}
SLOTS = ("agent_decision_a", "agent_decision_b", "agent_decision_c")
#: Gaps longer than this between two events are someone away, not a model thinking.
IDLE_SECONDS = 1800
ACTIONS = ("screen_title_abstract", "retrieve_full_text", "assess_fulltext_eligibility", "extract_evidence",
           "assess_risk_of_bias")


def refused_in_argument(entry: dict[str, Any]) -> bool:
    """Whether a model declined during the round of argument, after all three had voted."""
    positions = (entry.get("deliberation") or {}).get("positions") or []
    return any("LLMRefusedError" in str(item.get("deliberation_error") or "") for item in positions)


def agents_forward(entry: dict[str, Any]) -> bool | None:
    """Whether the agents send a record on; None when they gave no answer.

    The automated decision where the policy made one, otherwise the rule that
    decision follows: only a recommendation to exclude stops a record. A record a
    model declined is unanswered at any point: the protocol counts it so, though
    the backend keeps the three votes of one refused only in the argument.
    """
    if refused_in_argument(entry):
        return None
    automated = (entry.get("automated_final_decision") or {}).get("decision")
    if automated:
        return automated != "exclude"
    recommendation = (entry.get("automated_consensus") or {}).get("recommendation")
    votes = [(entry.get(slot) or {}).get("decision") for slot in SLOTS]
    if not recommendation or not any(votes):
        return None
    return recommendation != "exclude"


def agents_include(entry: dict[str, Any]) -> bool | None:
    """Whether the agents include a report at full text; None when they did not assess it.

    At full text "no consensus" sends it to a person, so only a recommendation
    to include counts as including it.
    """
    automated = (entry.get("automated_final_decision") or {}).get("decision")
    if automated:
        return automated == "include"
    recommendation = (entry.get("automated_consensus") or {}).get("recommendation")
    votes = [(entry.get(slot) or {}).get("decision") for slot in SLOTS]
    if not recommendation or not any(votes):
        return None
    return recommendation == "include"


def macro(cells: dict[str, float]) -> dict[str, float | None]:
    """Precision, recall and F1 averaged over the two classes, as AgentSLR reports them.

    As scikit-learn's ``average='macro'``, which AgentSLR's code calls: the mean is over the
    labels that occur in the reference or the decisions, so a table with one label only (every
    report negative and none flagged, say) is scored on that label alone, not halved by the absent
    one; a zero denominator gives zero (``zero_division=0``).
    """
    def per_class(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        return precision, recall, 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if not sum(cells.values()):
        return {"macro_precision": None, "macro_recall": None, "macro_f1": None}
    present = [per_class(tp, fp, fn) for tp, fp, fn in ((cells["tp"], cells["fp"], cells["fn"]),
                                                       (cells["tn"], cells["fn"], cells["fp"])) if tp + fp + fn]
    return {name: round(sum(scores[i] for scores in present) / len(present), 3)
            for i, name in enumerate(("macro_precision", "macro_recall", "macro_f1"))}


def _rows(sample: dict[str, Any], decided: dict[str, bool | None], label: Any, *,
          design_weights: bool = False) -> list[dict[str, Any]]:
    """One row per sampled record the agents answered, weighted back by its stratum.

    By default the records answered in a stratum stand for all of it. With ``design_weights`` each
    keeps the weight the sample was drawn with, so a record left out is left out of the count, as
    AgentSLR's evaluation code drops a row it has no full text for, and is not stood in for.
    """
    design = sample["design"]
    answered: dict[str, int] = {}
    rows = []
    for record in sample["records"]:
        doi = dataset.normalise_doi(record["doi"])
        if decided.get(doi) is None:
            continue
        answered[record["stratum"]] = answered.get(record["stratum"], 0) + 1
        rows.append({"record_key": doi, "title": record["title"], "stratum": record["stratum"],
                     "positive": label(record), "forwarded": decided[doi]})
    for row in rows:
        stratum = design[row["stratum"]]
        row["weight"] = (stratum["population"] / stratum["sampled"] if design_weights
                         else stratum["population"] / answered[row["stratum"]])
    return rows


def assess(rows: list[dict[str, Any]], *, extra_true_negatives: float = 0.0) -> dict[str, Any]:
    """The measures for a set of rows: counted, weighted back, and with intervals."""
    raw, weighted = scoring.table(rows, weighted=False), scoring.table(rows, weighted=True)
    weighted["tn"] += extra_true_negatives
    measures = scoring.measures(weighted)
    positives = int(raw["tp"] + raw["fn"])
    return {"scored": len(rows), "positives": positives, "table": raw,
            "recall_of_included": round(raw["tp"] / positives, 3) if positives else None,
            "recall_wilson_95": scoring.wilson(int(raw["tp"]), positives),
            "specificity": round(measures["specificity"], 3) if measures["specificity"] is not None else None,
            "precision": round(measures["precision"], 3) if measures["precision"] is not None else None,
            "wss": round(measures["wss"], 3) if measures["wss"] is not None else None,
            "forwarded_share": round(measures["forwarded"], 3) if measures["forwarded"] is not None else None,
            **macro(weighted),
            "missed": [{"doi": row["record_key"], "title": row["title"]} for row in rows
                       if row["positive"] and not row["forwarded"]]}


def by_doi(state: dict[str, Any], collection: str) -> dict[str, dict[str, Any]]:
    """A phase's entries by the record's DOI, which is what the labels are keyed on.

    A record with no DOI is keyed as the sample keys it (``dataset.NO_DOI``), so it is scored and
    not taken for one the agents never answered. Two such records in one run could not be told
    apart by that key, and that is an error, not a record left out.
    """
    records = state.get("records") or {}
    keyed = {}
    without_doi = []
    for key, entry in (state.get(collection) or {}).items():
        if isinstance(entry, dict) and not entry.get("withdrawn"):
            record = records.get(key) or entry.get("record_snapshot") or {}
            if not record.get("doi"):
                without_doi.append(key)
            keyed[dataset.normalise_doi(record.get("doi")) if record.get("doi") else dataset.NO_DOI] = entry
    if len(without_doi) > 1:
        raise ValueError(f"{collection}: {len(without_doi)} records have no DOI and cannot be matched to their labels: "
                         + ", ".join(sorted(without_doi)))
    return keyed


def _votes(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """How the three assessors split, and how often a quote failed the check against its source."""
    votes = [entry.get(slot) or {} for entry in entries for slot in SLOTS]
    cast = [vote for vote in votes if vote.get("decision")]
    unverified = sum(1 for vote in cast if vote.get("verification") and not vote["verification"].get("valid", True))
    split = [entry for entry in entries if len({(entry.get(slot) or {}).get("decision") for slot in SLOTS}) > 1]
    return {"votes_cast": len(cast), "votes_expected": len(entries) * 3, "unverified_quotes": unverified,
            "records_split": len(split), "independence": sorted({str(entry.get("evaluator_independence"))
                                                                 for entry in entries})}


def is_abstract_positive(record: dict[str, Any]) -> bool:
    return record["perg_abstract_result"] == "INCLUDE"


def is_fulltext_positive(record: dict[str, Any]) -> bool:
    return record["perg_fulltext_result"] == "INCLUDE"


def unanswered(records: list[dict[str, Any]], screening: dict[str, dict[str, Any]],
               answered: dict[str, bool | None]) -> dict[str, Any]:
    """The records with no answer, and why: never exclusions, and named where PERG included them."""
    rows = []
    for record in records:
        doi = dataset.normalise_doi(record["doi"])
        if answered.get(doi) is None:
            entry = screening.get(doi)
            why = ("not reached" if entry is None else str(entry.get("assessment_set_aside") or "") or
                   ("refused during the argument" if refused_in_argument(entry) else "no votes recorded"))
            rows.append({"doi": doi, "title": record["title"], "stratum": record["stratum"], "why": why,
                         "included_by_perg": is_abstract_positive(record)})
    by_stratum: dict[str, int] = {}
    for row in rows:
        by_stratum[row["stratum"]] = by_stratum.get(row["stratum"], 0) + 1
    return {"records": len(rows), "by_stratum": by_stratum,
            "included_by_perg": [row for row in rows if row["included_by_perg"]],
            "excluded_by_perg": [row for row in rows if not row["included_by_perg"]]}


def score_stages(state: dict[str, Any], sample: dict[str, Any], condition: str, *,
                 drop_unread: bool = False) -> dict[str, Any]:
    """Screening, retrieval and full text against PERG. Pure: state and sample in, numbers out.

    With ``drop_unread`` the full-text scores are as AgentSLR's evaluation code computes them: a record
    with no full-text reading (not retrieved, a copy of another paper, not judged) is left out of the
    score, each record keeping its sampling weight, where by default it counts as not included.
    """
    screening = by_doi(state, "screening")
    retrieval = by_doi(state, "retrieval")
    eligibility = by_doi(state, "fulltext_eligibility")
    records = sample["records"]
    answered = {doi: agents_forward(entry) for doi, entry in screening.items()}
    report: dict[str, Any] = {"records": len(records), "screened": sum(v is not None for v in answered.values()),
                              "screening": assess(_rows(sample, answered, is_abstract_positive)),
                              "screening_votes": _votes(list(screening.values())),
                              "unanswered": unanswered(records, screening, answered)}
    # ``recall_of_included`` is over the positives answered. The pass mark is on all of them.
    found, positives = int(report["screening"]["table"]["tp"]), sum(map(is_abstract_positive, records))
    report["screening"]["recall_of_all_included"] = {"found": found, "of": positives,
                                                     "wilson_95": scoring.wilson(found, positives)}
    sought =[dataset.normalise_doi(r["doi"]) for r in records if dataset.normalise_doi(r["doi"]) in retrieval]
    got = [doi for doi in sought if retrieval[doi].get("available")]
    report["retrieval"] = {"sought": len(sought), "retrieved": len(got), "share": round(len(got) / len(sought), 3) if sought else None,
                           "reasons_not_retrieved": sorted({str(retrieval[doi].get("failure_reason"))[:120]
                                                            for doi in sought if doi not in got})}
    included = {doi: agents_include(entry) for doi, entry in eligibility.items()}
    report["fulltext_votes"] = _votes(list(eligibility.values()))
    # Only the reports that were read: a retrieval failure is not a judgement, so it
    # is counted under retrieval and not as an exclusion here.
    read = {doi: value for doi, value in included.items() if retrieval.get(doi, {}).get("available")}
    if condition == "perg":
        # The reports PERG sent on, so this one stage is measured alone. As AgentSLR
        # scored this variant, PERG's abstract exclusions stand as true negatives, so
        # the macro score is comparable; the plain table is over the reports read.
        rows = _rows(sample, read, is_fulltext_positive, design_weights=drop_unread)
        rest = sample["design"].get(dataset.EXCLUDED, {}).get("population", 0)
        report["fulltext_on_expert_abstracts"] = assess(rows, extra_true_negatives=rest)
    elif condition == "direct":
        # Every record went to full text, so a record is included only if the agents included its
        # paper: one not retrieved, or refused, was not included, as in the two-stage score.
        chain = {} if drop_unread else {dataset.normalise_doi(r["doi"]): False for r in records}
        chain.update({doi: bool(value) for doi, value in (read if drop_unread else included).items()
                      if not drop_unread or value is not None})
        report["direct_fulltext"] = assess(_rows(sample, chain, is_fulltext_positive, design_weights=drop_unread))
        # The same votes with PERG's abstract screening laid over them, which is how AgentSLR
        # scores its expert-conditioned variant from one set of full-text decisions.
        sent_by_perg = {dataset.normalise_doi(r["doi"]) for r in records if is_abstract_positive(r)}
        rows = _rows(sample, {doi: value for doi, value in read.items() if doi in sent_by_perg}, is_fulltext_positive,
                     design_weights=drop_unread)
        rest = sample["design"].get(dataset.EXCLUDED, {}).get("population", 0)
        report["fulltext_on_expert_abstracts"] = assess(rows, extra_true_negatives=rest)
    else:
        # The two stages as one test, over every record: what the review ends up with.
        chain = {dataset.normalise_doi(r["doi"]): False for r in records}
        chain.update({doi: bool(value) for doi, value in included.items()})
        report["two_stage"] = assess(_rows(sample, chain, is_fulltext_positive))
    return report


#: Keys that quote or describe a source rather than state a value: a number in a
#: quotation is not a number the extraction reports.
NOT_VALUES = frozenset({"evidence_span", "definition", "description", "location", "verification", "confidence",
                        "outcome_id", "arm_id", "timepoint", "data_source"})
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
#: How near an extracted number must be to count as PERG's: rounding, not a different estimate.
TOLERANCE = 0.01


def reported_numbers(value: Any) -> list[float]:
    """Every number a piece of an extraction states as a value, including inside text like '3/13'."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [float(found.replace(",", "")) for found in NUMBER.findall(value)]
    if isinstance(value, dict):
        return [n for key, item in value.items() if key not in NOT_VALUES for n in reported_numbers(item)]
    if isinstance(value, list):
        return [n for item in value for n in reported_numbers(item)]
    return []


def _found(target: Any, numbers: list[float]) -> bool:
    expected = float(target)
    return any(abs(n - expected) <= TOLERANCE * max(abs(expected), 1e-9) for n in numbers)


def _present(value: Any) -> bool:
    return value not in (None, "") and value == value  # NaN is the one value unequal to itself


def named_fields(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """An extraction's fields, and every cell of its rows as a field of the same name.

    A row of a repeating group (``extraction_schema.groups``) is one parameter,
    model or outbreak; its "Parameter type" names a type the report gives as surely
    as the flat field does, so a flag is read from either.
    """
    cells = [{"field": name, "value": (cell or {}).get("value")}
             for rows in (entry.get("rows") or {}).values() for row in rows for name, cell in row.items()]
    return list(entry.get("fields") or []) + cells


def _row_targets(table: str, row: dict[str, Any]) -> list[float]:
    """The numbers a PERG row states, which an extraction of that row should also state."""
    if table == "outbreak":
        keys = ("cases_confirmed", "cases_suspected", "deaths")
    elif _present(row.get("parameter_value")):
        scale = 10 ** float(row["exponent"]) if _present(row.get("exponent")) else 1.0
        return [float(row["parameter_value"]) * scale]
    else:
        keys = ("cfr_ifr_numerator", "cfr_ifr_denominator")
    return [float(row[key]) for key in keys if _present(row.get(key))]


def score_extraction(state: dict[str, Any], labels: dict[str, list[dict[str, Any]]],
                     only: set[str] | None = None) -> dict[str, Any]:
    """Whether what PERG extracted from each report can be found in what the agents extracted.

    This is not AgentSLR's field-level F1 and is never compared with it. It asks
    one thing of each row: are PERG's numbers among those reported for that
    paper? A row PERG gave no number for, such as most risk factors, cannot be
    asked. Precision has no meaning here: PERG's rows are what its form collected,
    and a paper states much else that is true. ``only`` keeps the reports named, so two
    runs can be scored on the same ones.
    """
    extraction = {doi: entry for doi, entry in by_doi(state, "extraction").items() if only is None or doi in only}
    report: dict[str, Any] = {"reports_extracted": len(extraction)}
    for table, rows in labels.items():
        scorable = found = unscorable = 0
        for row in rows:
            entry = extraction.get(str(row.get("doi")))
            if entry is None:
                continue
            targets = _row_targets(table, row) if table != "model" else []
            if not targets:
                unscorable += 1
                continue
            numbers = (reported_numbers(entry.get("fields")) + reported_numbers(entry.get("structured"))
                       + reported_numbers(entry.get("rows")))
            scorable += 1
            found += all(_found(target, numbers) for target in targets)
        report[table] = {"rows_with_numbers": scorable, "numbers_found": found,
                         "share": round(found / scorable, 3) if scorable else None, "rows_without_numbers": unscorable}
    report["model_rows_with_a_reported_model"] = sum(
        1 for row in labels.get("model", []) if any(
            field.get("field") == "Transmission model type" and _present(field.get("value"))
            for field in (extraction.get(str(row.get("doi"))) or {}).get("fields") or []))
    return report


#: The repeating group of the Lassa form that holds each of PERG's tables, one row per instance.
ROW_GROUPS = {"parameter": "Parameters", "model": "Transmission models", "outbreak": "Outbreaks"}


def score_rows(state: dict[str, Any], labels: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """PERG's rows against the run's rows of the same kind, on the reports the run extracted with rows.

    Stricter than ``score_extraction``, which finds a number anywhere in the report's
    extraction: a PERG row counts here only when one extracted row of its kind states
    all of its numbers, so a number lifted from an unrelated field does not match it.
    The count compares how many rows of each kind each paper got with how many PERG
    recorded, the closest Kherad comes to AgentSLR's count of extracted items.
    """
    extraction = {doi: entry for doi, entry in by_doi(state, "extraction").items() if entry.get("rows") is not None}
    report: dict[str, Any] = {"reports_with_rows": len(extraction)}
    for table, rows in labels.items():
        group = ROW_GROUPS[table]
        matched = scorable = 0
        perg_counts: Counter[str] = Counter(str(row.get("doi")) for row in rows if str(row.get("doi")) in extraction)
        for row in rows:
            entry = extraction.get(str(row.get("doi")))
            targets = _row_targets(table, row) if entry is not None and table != "model" else []
            if not targets:
                continue
            scorable += 1
            matched += any(all(_found(target, reported_numbers(extracted)) for target in targets)
                           for extracted in (entry.get("rows") or {}).get(group) or [])
        counts = [(perg_counts.get(doi, 0), len((entry.get("rows") or {}).get(group) or []))
                  for doi, entry in extraction.items()]
        report[table] = {
            "rows_with_numbers": scorable, "matched_in_one_row": matched,
            "share": round(matched / scorable, 3) if scorable else None,
            "perg_rows": sum(perg for perg, _ in counts), "extracted_rows": sum(got for _, got in counts),
            "papers_with_the_same_count": sum(perg == got for perg, got in counts),
            "papers": len(counts),
            "mean_absolute_count_error": round(sum(abs(perg - got) for perg, got in counts) / len(counts), 2)
            if counts else None}
    return report


#: The field of the extraction form that names each data type. The form leaves a field out
#: when the paper does not report it, so a value here is the run saying the report holds one.
FLAG_FIELDS = {"parameter": "Parameter type", "model": "Transmission model type", "outbreak": "Outbreak country"}


def flagging_rows(state: dict[str, Any], sample: dict[str, Any], labels: dict[str, list[dict[str, Any]]],
                  table: str, only: set[str] | None = None) -> list[dict[str, Any]]:
    """One row per report the run extracted: whether PERG extracted this data type from it, and whether the run did.

    This is AgentSLR's Flagging, over the reports the run itself included and
    extracted. A report PERG did not include has no extraction of any type, so a
    flag raised on it is a false one. Parameters are flagged as one type here
    and as nine classes by AgentSLR, so that score is the easier of the two. ``only``
    keeps the reports named.
    """
    extraction = {doi: entry for doi, entry in by_doi(state, "extraction").items() if only is None or doi in only}
    held = {dataset.normalise_doi(str(row["doi"])) for row in labels.get(table, []) if _present(row.get("doi"))}
    rows = []
    for record in sample["records"]:
        doi = dataset.normalise_doi(record["doi"])
        entry = extraction.get(doi)
        if entry is None:
            continue
        flagged = any(field.get("field") == FLAG_FIELDS[table] and _present(field.get("value"))
                      for field in named_fields(entry))
        rows.append({"record_key": doi, "title": record["title"], "stratum": record["stratum"],
                     "positive": doi in held, "forwarded": flagged,
                     "weight": sample["design"][record["stratum"]]["weight"]})
    return rows


def score_flagging(state: dict[str, Any], sample: dict[str, Any],
                   labels: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Flagging for each data type PERG extracted: macro precision, recall and F1 over the reports extracted."""
    report = {}
    for table in FLAG_FIELDS:
        measured = assess(flagging_rows(state, sample, labels, table))
        report[table] = {key: measured[key] for key in ("scored", "positives", "table", "macro_precision",
                                                        "macro_recall", "macro_f1")}
    return report


#: AgentSLR's implemented parameter classes, keyed by PERG's ``parameter_class`` (its utils/schemas.py at
#: 3111fcf); risk factors, mosquito, other and overdispersion are not among them.
AGENTSLR_CLASSES = {"Attack rate": "attack_rate", "Growth rate": "growth_rate", "Human delay": "human_delay",
                    "Mutations": "mutation_rate", "Relative contribution": "relative_contribution",
                    "Reproduction number": "reproduction_number", "Seroprevalence": "seroprevalence",
                    "Severity": "severity"}
#: The words that put one of Kherad's "Parameter type" values into an AgentSLR class.
CLASS_WORDS = {"severity": r"severity|fatality", "seroprevalence": r"seroprevalence",
               "reproduction_number": r"reproduction number", "relative_contribution": r"relative contribution",
               "mutation_rate": r"mutation", "attack_rate": r"attack rate", "growth_rate": r"growth rate",
               "human_delay": r"delay|incubation|serial interval|generation time|infectious period"}


def parameter_classes(value: Any) -> set[str]:
    """The AgentSLR classes one "Parameter type" value names; empty for risk factors and anything else."""
    text = str(value or "").lower()
    return {name for name, words in CLASS_WORDS.items() if re.search(rf"\b(?:{words})", text)}


def _flagged(entry: dict[str, Any] | None, table: str) -> bool:
    return entry is not None and any(field.get("field") == FLAG_FIELDS[table] and _present(field.get("value"))
                                     for field in named_fields(entry))


def _positive_class(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def score_flagging_agentslr(state: dict[str, Any], sample: dict[str, Any], labels: dict[str, list[dict[str, Any]]],
                            only: set[str] | None = None, every_include: bool = False) -> dict[str, Any]:
    """Flagging as AgentSLR's evaluation code computes it, unweighted.

    Models and outbreaks: over the records PERG included at full text that the run
    assessed at full text, macro F1. Parameters: one row per extracted report and
    AgentSLR class, positive-class F1. ``only`` keeps the records named, for models and
    outbreaks the ones read and for parameters the ones extracted.

    ``every_include`` scores over every record PERG included at full text and no other,
    which is the set AgentSLR's published rows are over: a report
    the run did not reach or did not extract is flagged for nothing.
    """
    extraction = {doi: entry for doi, entry in by_doi(state, "extraction").items() if only is None or doi in only}
    retrieval = by_doi(state, "retrieval")
    assessed = {doi for doi, entry in by_doi(state, "fulltext_eligibility").items()
                if agents_include(entry) is not None and retrieval.get(doi, {}).get("available")
                and (only is None or doi in only)}
    report: dict[str, Any] = {}
    for table in ("model", "outbreak"):
        held = {dataset.normalise_doi(str(row["doi"])) for row in labels.get(table, []) if _present(row.get("doi"))}
        rows = [{"record_key": doi, "title": record["title"], "stratum": record["stratum"], "weight": 1.0,
                 "positive": doi in held, "forwarded": _flagged(extraction.get(doi), table)}
                for record in sample["records"] if is_fulltext_positive(record)
                for doi in [dataset.normalise_doi(record["doi"])] if every_include or doi in assessed]
        measured = assess(rows)
        report[table] = {key: measured[key] for key in ("scored", "positives", "table", "macro_precision",
                                                        "macro_recall", "macro_f1")}
    perg = {(dataset.normalise_doi(str(row["doi"])), AGENTSLR_CLASSES[row.get("parameter_class")])
            for row in labels.get("parameter", []) if _present(row.get("doi"))
            and row.get("parameter_class") in AGENTSLR_CLASSES}
    cells = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    unclassed: Counter[str] = Counter()
    reports = 0
    for record in sample["records"]:
        doi = dataset.normalise_doi(record["doi"])
        entry = extraction.get(doi)
        if not is_fulltext_positive(record) if every_include else entry is None:
            continue
        reports += 1
        named: set[str] = set()
        for field in named_fields(entry or {}):
            if field.get("field") == FLAG_FIELDS["parameter"] and _present(field.get("value")):
                classes = parameter_classes(field["value"])
                named |= classes
                if not classes:
                    unclassed[str(field["value"]).lower()] += 1
        for name in AGENTSLR_CLASSES.values():
            truth, flag = (doi, name) in perg, name in named
            cells["tp" if truth and flag else "fn" if truth else "fp" if flag else "tn"] += 1
    report["parameter"] = {"reports": reports, "rows": reports * len(AGENTSLR_CLASSES),
                           "positives": cells["tp"] + cells["fn"], "table": cells,
                           **_positive_class(cells["tp"], cells["fp"], cells["fn"]),
                           "values_in_no_class": dict(unclassed.most_common())}
    return report


def without(sample: dict[str, Any], other: dict[str, Any]) -> dict[str, Any]:
    """A sample less another's records, weighted to what is left: the score on records nothing was decided by seeing."""
    seen = {dataset.normalise_doi(record["doi"]) for record in other["records"]}
    kept = [record for record in sample["records"] if dataset.normalise_doi(record["doi"]) not in seen]
    design = {}
    for name, row in sample["design"].items():
        removed = sum(1 for record in other["records"] if record.get("stratum") == name)
        design[name] = {**row, "population": row["population"] - removed,
                        "sampled": sum(1 for record in kept if record["stratum"] == name)}
    return {**sample, "records": kept, "design": design}


def screening_with_rest(state: dict[str, Any], rest_state: dict[str, Any], whole: dict[str, Any]) -> dict[str, Any]:
    """A run's screening joined to the screening of the records it did not hold, scored on them all.

    Over every record the weights are all one, so this is a count and not an
    estimate, and AgentSLR's published screening score was reached the same way.
    """
    answered = {doi: agents_forward(entry) for doi, entry in by_doi(rest_state, "screening").items()}
    answered.update({doi: agents_forward(entry) for doi, entry in by_doi(state, "screening").items()})
    return assess(_rows(whole, answered, is_abstract_positive))


def timing(database: Path) -> dict[str, Any]:
    """Seconds between successive events of one action, from the ledger; idle gaps are left out."""
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        table = next(row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
                     if "event" in row[0] or "provenance" in row[0])
        columns = {row[1] for row in connection.execute(f"PRAGMA table_info({table})")}
        stamp = next(name for name in ("created_at", "timestamp", "recorded_at", "at", "ts") if name in columns)
        rows = connection.execute(f"SELECT action, {stamp} FROM {table} ORDER BY rowid").fetchall()
    finally:
        connection.close()
    times = [(action, datetime.fromisoformat(str(at).replace("Z", "+00:00"))) for action, at in rows]
    gaps: dict[str, list[float]] = {}
    for (_, before), (action, after) in zip(times, times[1:]):
        seconds = (after - before).total_seconds()
        if action in ACTIONS and seconds < IDLE_SECONDS:
            gaps.setdefault(action, []).append(seconds)
    failures = sum(1 for action, _ in times if action == "tool_failed")
    active = sum(g for values in gaps.values() for g in values)
    return {"events": len(times), "tool_failures": failures, "active_hours": round(active / 3600, 2),
            "seconds": {action: {"n": len(values), "median": round(statistics.median(values), 1),
                                 "mean": round(statistics.mean(values), 1)} for action, values in gaps.items()}}


def repeatability(first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """How often two runs of one configuration reach the same screening answer on the same record."""
    common = [doi for doi in first if doi in second and agents_forward(first[doi]) is not None
              and agents_forward(second[doi]) is not None]
    same = sum(agents_forward(first[doi]) == agents_forward(second[doi]) for doi in common)
    return {"compared": len(common), "same": same, "share": round(same / len(common), 3) if common else None}


def state_of(name: str) -> dict[str, Any]:
    """A run's state document, read without writing."""
    connection = sqlite3.connect(f"file:{REVIEWS / name / 'review.sqlite3'}?mode=ro", uri=True)
    try:
        return json.loads(connection.execute("SELECT state_json FROM reviews").fetchone()[0])
    finally:
        connection.close()


def two_stage_over_all(screened: list[dict[str, Any]], read: list[dict[str, Any]], whole: dict[str, Any],
                       copies: list[dict[str, Any]] = (), *, drop_unread: bool = False) -> dict[str, Any]:
    """The two stages as AgentSLR's code scores them (``ai4epi_abstract_conditioned``): over every record.

    A record's abstract answer is the last of ``screened`` to hold one; an exclusion there is
    final, and include or uncertain sends it on. A record sent on takes the full-text decision
    of the first of ``read`` that holds one; with none read, the reading of a supplied copy in
    ``copies``. A paper not retrieved, refused or not judged is not included. A record nobody
    answered at abstract is left out, as at screening. With ``drop_unread`` a record sent on that has no
    full-text reading is left out too, as AgentSLR's code drops a row with no full text, where by default
    it is not included. Pure: states and sample in, numbers out.
    """
    answered: dict[str, bool | None] = {}
    for state in screened:
        answered.update({doi: agents_forward(entry) for doi, entry in by_doi(state, "screening").items()})
    readings: list[tuple[dict[str, Any], dict[str, Any]]] = [
        (by_doi(state, "retrieval"), by_doi(state, "fulltext_eligibility")) for state in read]
    supplied = [(by_doi(state, "retrieval"), by_doi(state, "fulltext_eligibility")) for state in copies]
    chain: dict[str, bool | None] = {}
    unread, from_copy, left_out = [], [], []
    for record in whole["records"]:
        doi = dataset.normalise_doi(record["doi"])
        sent = answered.get(doi)
        if not sent:
            chain[doi] = sent
            continue
        source = next(((got, judged) for got, judged in readings if doi in judged), None)
        if source is not None and not (source[0].get(doi) or {}).get("available"):
            copy_of = next(((got, judged) for got, judged in supplied if doi in judged
                            and (got.get(doi) or {}).get("available")
                            and ((got.get(doi) or {}).get("identity") or {}).get("status") != "mismatch"), None)
            if copy_of is not None:
                source = copy_of
                from_copy.append(doi)
        if source is None:
            unread.append(doi)
            chain[doi] = False
            continue
        got, judged = source
        decision = agents_include(judged[doi]) if (got.get(doi) or {}).get("available") else None
        if decision is None and drop_unread:
            left_out.append(doi)
            chain[doi] = None
            continue
        chain[doi] = bool(decision)
    extra = {"left_out_with_no_full_text": sorted(left_out)} if drop_unread else {}
    return {"sent_on": sum(1 for value in answered.values() if value), "sent_on_unread": sorted(unread),
            "read_from_a_supplied_copy": sorted(from_copy), **extra,
            **assess(_rows(whole, chain, is_fulltext_positive, design_weights=drop_unread))}


def load(name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], Path]:
    """A run's description, its sample and its state."""
    meta = json.loads((RUNS / f"{name}.json").read_text(encoding="utf-8"))
    sample = json.loads((dataset.OUT / f"sample-{meta['sample']}.json").read_text(encoding="utf-8"))
    database = REVIEWS / name / "review.sqlite3"
    connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
    try:
        state = json.loads(connection.execute("SELECT state_json FROM reviews").fetchone()[0])
    finally:
        connection.close()
    return meta, sample, state, database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*")
    parser.add_argument("--without", help="leave out this sample's records, such as the pilot's")
    parser.add_argument("--rest", help="the run that screened the records the others did not, to score screening on all of them")
    parser.add_argument("--json", type=Path, help="also write the scores here")
    parser.add_argument("--two-stage-screened", nargs="+", metavar="RUN",
                        help="score the two stages over every record instead: the runs that screened them all")
    parser.add_argument("--two-stage-read", nargs="+", metavar="RUN", default=[],
                        help="with --two-stage-screened: the runs whose full-text readings stand, first first")
    parser.add_argument("--two-stage-copies", nargs="+", metavar="RUN", default=[],
                        help="with --two-stage-screened: runs that read supplied copies")
    parser.add_argument("--two-stage-sample", default="full", metavar="SAMPLE",
                        help="with --two-stage-screened: the sample scored, weighted back by its strata; "
                             "'full' (the default) is every record, weights one")
    parser.add_argument("--drop-unread", action="store_true",
                        help="with --two-stage-screened: leave out a record sent on with no full-text reading, "
                             "as AgentSLR's code does, instead of counting it as not included")
    args = parser.parse_args()
    if args.two_stage_screened:
        whole_sample = json.loads((dataset.OUT / f"sample-{args.two_stage_sample}.json").read_text(encoding="utf-8"))
        result = two_stage_over_all([state_of(n) for n in args.two_stage_screened], [state_of(n) for n in args.two_stage_read],
                                    whole_sample, [state_of(n) for n in args.two_stage_copies],
                                    drop_unread=args.drop_unread)
        text = json.dumps({"sample": args.two_stage_sample, "screened": args.two_stage_screened, "read": args.two_stage_read,
                           "copies": args.two_stage_copies, "drop_unread": args.drop_unread,
                           "two_stage_over_all": result}, indent=1, ensure_ascii=False)
        print(text)
        if args.json:
            args.json.write_text(text + "\n", encoding="utf-8")
        return
    loaded = [load(name) for name in args.runs]
    rest_state = load(args.rest)[2] if args.rest else None
    whole = json.loads((dataset.OUT / "sample-full.json").read_text(encoding="utf-8")) if args.rest else None
    if whole and args.without:
        whole = without(whole, json.loads((dataset.OUT / f"sample-{args.without}.json").read_text(encoding="utf-8")))
    results: dict[str, Any] = {}
    labels_file = dataset.OUT / "extraction_labels.json"
    labels = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.is_file() else {}
    for meta, sample, state, database in loaded:
        if args.without:
            sample = without(sample, json.loads((dataset.OUT / f"sample-{args.without}.json").read_text(encoding="utf-8")))
        result = {**meta, "status": state.get("status"), **score_stages(state, sample, meta["condition"]),
                  "extraction": score_extraction(state, labels),
                  "extraction_flagging": score_flagging(state, sample, labels),
                  "extraction_flagging_agentslr": score_flagging_agentslr(state, sample, labels),
                  "extraction_rows": score_rows(state, labels), "ledger": timing(database)}
        if rest_state is not None:
            result["screening_all_records"] = screening_with_rest(state, rest_state, whole)
        results[meta["name"]] = result
    if len(loaded) > 1:
        results["repeatability"] = [{"runs": [a[0]["name"], b[0]["name"]],
                                     **repeatability(by_doi(a[2], "screening"), by_doi(b[2], "screening"))}
                                    for a, b in zip(loaded, loaded[1:])]
    results["published_macro_f1"] = PUBLISHED
    text = json.dumps(results, indent=1, ensure_ascii=False)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
