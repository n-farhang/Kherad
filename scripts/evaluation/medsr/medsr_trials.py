"""Score a MedSR-Bench run trial by trial: the numbers it extracted and its risk-of-bias judgements.

Imported by scripts/evaluation/medsr/medsr_score.py. Every retrieved trial is scored, whether or not the
other trials of its groups were retrieved: what the review did with a paper it had says
nothing about the papers it did not have.

**Extraction.** One bench row is one trial in one analysis group, with each arm's
numbers. It is *found* when one outcome of the trial's extraction, at one time point,
subgroup and analysis, gives both arms those numbers: events and totals for a binary
outcome, means and totals for a continuous one (an SD is compared and reported apart,
because the Cochrane authors often derive it). The outcome's name is not compared: the
paper's name for it and the review's need not be the same words. Whether the number
reached the right group is ``placed``: the trial's estimate in the review's group of
the bench group's names is the bench's.

**Risk of bias.** The bench uses Cochrane RoB 1.0 and the backend RoB 2, so each RoB
1.0 domain is mapped once onto the RoB 2 domain that asks the nearest question (``DOMAINS``),
and Low, Unclear and High onto low, some concerns and high. Where the bench gives a
domain several judgements (one per outcome type), the most severe stands, because the
backend makes one per trial; a combined blinding judgement stands only for a question the
bench does not also judge alone. It shows direction, and is not RoB 2 agreement.
``reliability`` reads the same pairs as reliability studies do, chance-corrected and on
three ordered levels, with the backend's "unclear" counted as a judgement
(scripts/evaluation/medsr/medsr_agreement.py); its intervals are drawn over the trials of all the reviews
together.
"""
from __future__ import annotations

from typing import Any

from medsr import medsr_agreement as agreement

#: RoB 1.0 domain -> RoB 2 domain, by the words in the bench's domain name. First match wins;
#: a combined blinding domain names both. "Other bias" and review-specific items map to nothing.
DOMAINS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("sequence generation", "randomisation process", "randomization process"), ("randomization",)),
    (("allocation concealment",), ("randomization",)),
    (("performance bias and detection bias",), ("deviations", "measurement")),
    (("participants and personnel", "performance bias", "‐ participants", "- participants"), ("deviations",)),
    (("deviations from intended",), ("deviations",)),
    (("outcome assessment", "detection bias", "outcome assessors", "measurement of the outcome"), ("measurement",)),
    (("incomplete outcome", "attrition bias", "missing outcome data"), ("missing_outcome",)),
    (("selective reporting", "selection of the reported"), ("reporting",)),
)
#: The backend's RoB 2 domains, in the tool's order.
ROB2_DOMAINS = ("randomization", "deviations", "missing_outcome", "measurement", "reporting")
RANK = {"low": 0, "some_concerns": 1, "high": 2}
BENCH_JUDGEMENT = {"low": "low", "unclear": "some_concerns", "some concerns": "some_concerns", "high": "high"}
RANDOMISED = "randomized_trials"
#: How near a mean or SD must be to the bench's to count.
TOLERANCE = 0.01


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _near(found: Any, wanted: float | None) -> bool:
    found = _number(found)
    if found is None or wanted is None:
        return False
    return abs(found - wanted) <= TOLERANCE * max(abs(wanted), 1e-9)


def _equal(found: Any, wanted: float | None) -> bool:
    found = _number(found)
    return found is not None and wanted is not None and found == wanted


def pmid_by_report(state: dict[str, Any]) -> dict[str, str]:
    return {key: str(record.get("pmid") or "") for key, record in (state.get("records") or {}).items()}


def retrieved_reports(state: dict[str, Any]) -> dict[str, str]:
    """PMID -> report id, for every report whose full text the review obtained."""
    pmids = pmid_by_report(state)
    return {pmids[key]: key for key, entry in (state.get("retrieval") or {}).items()
            if entry.get("available") and pmids.get(key)}


# --- extraction ---------------------------------------------------------------------------

def bench_arms(row: dict[str, Any]) -> tuple[str, dict[str, dict[str, float | None]]] | None:
    """A bench row's kind and each arm's numbers, or ``None`` when it gives neither kind."""
    side = {"intervention": "Experimental", "control": "Control"}
    binary = {arm: {"events": _number(row.get(f"{name} cases")), "n": _number(row.get(f"{name} N"))}
              for arm, name in side.items()}
    if all(value is not None for numbers in binary.values() for value in numbers.values()):
        return "binary", binary
    continuous = {arm: {"mean": _number(row.get(f"{name} mean")), "sd": _number(row.get(f"{name} SD")),
                        "n": _number(row.get(f"{name} N"))} for arm, name in side.items()}
    if all(numbers["mean"] is not None and numbers["n"] is not None for numbers in continuous.values()):
        return "continuous", continuous
    return None


def with_share_read(result: dict[str, Any], outcome: dict[str, Any]) -> dict[str, Any]:
    """A result that prints a share of its arm and no count, with the count the synthesis reads from it."""
    from kherad.agents.synthesis.results import events_from_share
    read = events_from_share(result, outcome, _number(result.get("n")))
    return {**result, "events": read[0]} if read else result


def extracted_cells(extraction: dict[str, Any], *, shares: bool = False) -> list[dict[str, dict[str, Any]]]:
    """Each outcome x time point x subgroup x analysis of one extraction, with its per-arm result by role.

    ``shares`` reads "15%" of an arm of 140 as 21 events, by the synthesis's own
    rule: without it such an arm has no count, though the synthesis pools it.
    """
    structured = extraction.get("structured") or {}
    roles = {arm.get("arm_id"): arm.get("role") for arm in structured.get("arms") or []}
    outcomes = {outcome.get("outcome_id"): outcome for outcome in structured.get("outcomes") or []}
    cells: dict[tuple, dict[str, dict[str, Any]]] = {}
    for result in structured.get("results") or []:
        role = roles.get(result.get("arm_id"))
        if role not in {"intervention", "control"}:
            continue
        if shares:
            result = with_share_read(result, outcomes.get(result.get("outcome_id")) or {})
        key = tuple(str(result.get(name) or "") for name in ("outcome_id", "timepoint", "subgroup", "analysis"))
        cells.setdefault(key, {}).setdefault(role, result)
    return list(cells.values())


def _arm_matches(kind: str, result: dict[str, Any] | None, wanted: dict[str, float | None]) -> bool:
    if result is None:
        return False
    if kind == "binary":
        return _equal(result.get("events"), wanted["events"]) and _equal(result.get("n"), wanted["n"])
    return _near(result.get("mean"), wanted["mean"]) and _equal(result.get("n"), wanted["n"])


def compare_row(kind: str, arms: dict[str, dict[str, float | None]], cells: list[dict[str, dict[str, Any]]]) -> dict[str, Any]:
    """Where a bench row's numbers stand in an extraction: found, arms swapped, one arm, or not found.

    ``events_only`` says a miss had both arms' event counts with other totals, the
    denominator being the usual fault.
    """
    flip = {"intervention": "control", "control": "intervention"}
    best = "not_found"
    for cell in cells:
        hits = {arm: _arm_matches(kind, cell.get(arm), wanted) for arm, wanted in arms.items()}
        if all(hits.values()):
            sd = kind != "continuous" or all(_near(cell[arm].get("sd"), arms[arm]["sd"]) for arm in arms)
            return {"status": "found", "sd_right": sd if kind == "continuous" else None}
        if all(_arm_matches(kind, cell.get(flip[arm]), wanted) for arm, wanted in arms.items()):
            best = "arms_swapped"
        elif any(hits.values()) and best == "not_found":
            best = "one_arm"
    events_only = kind == "binary" and best != "arms_swapped" and any(
        all(_equal((cell.get(arm) or {}).get("events"), wanted["events"]) for arm, wanted in arms.items())
        for cell in cells)
    return {"status": best, "events_only": events_only}


def placed(state: dict[str, Any], report_id: str, key: tuple[str, str, str], wanted: float | None,
           produced: list[dict[str, Any]]) -> bool:
    """Whether the trial's estimate in the review's group of these names is the bench's."""
    for item in produced:
        if item["key"] != key:
            continue
        for row in (item["group"].get("analysis") or {}).get("forest") or []:
            if row.get("report_id") == report_id and _near(row.get("value"), wanted):
                return True
    return False


def score_extraction(review: dict[str, Any], state: dict[str, Any], *, rows_of, key_of,
                     produced: list[dict[str, Any]]) -> dict[str, Any]:
    """Every bench row of every retrieved trial, against what the review extracted from that trial.

    ``rows_of(review, group)`` gives a group's rows by PMID and ``key_of(group)`` the
    names a produced group must share with it; both are the conclusion scorer's.
    """
    reports = retrieved_reports(state)
    extractions = state.get("extraction") or {}
    rows = []
    for group in review.get("study group") or []:
        for pmid, row in rows_of(review, group).items():
            arms = bench_arms(row) if pmid in reports else None
            if arms is None:
                continue
            report_id = reports[pmid]
            extraction = extractions.get(report_id)
            outcome = (compare_row(arms[0], arms[1], extracted_cells(extraction)) if extraction
                       else {"status": "not_extracted"})
            rows.append({"pmid": pmid, "group": group["group num"], "kind": arms[0], **outcome,
                         "placed": placed(state, report_id, key_of(group), _number(row.get("Mean")), produced),
                         "bench": arms[1]})
    return summarise_extraction(rows, reports, extractions)


def summarise_extraction(rows: list[dict[str, Any]], reports: dict[str, str],
                         extractions: dict[str, Any]) -> dict[str, Any]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    found = counts.get("found", 0)
    spans = ungrounded = 0
    for report_id in reports.values():
        check = ((extractions.get(report_id) or {}).get("structured") or {}).get("verification") or {}
        spans += int(check.get("spans") or 0)
        ungrounded += len(check.get("ungrounded") or [])
    return {"trials_retrieved": len(reports), "trials_extracted": sum(key in extractions for key in reports.values()),
            "rows": len(rows), "by_status": counts,
            "found_rate": round(found / len(rows), 3) if rows else None,
            "placed": sum(row["placed"] for row in rows),
            "events_right_totals_wrong": sum(bool(row.get("events_only")) for row in rows),
            "sd_right": sum(row.get("sd_right") is True for row in rows),
            "quotes": spans, "quotes_unverified": ungrounded, "detail": rows}


# --- risk of bias -------------------------------------------------------------------------

def bench_domains(review: dict[str, Any], study: str) -> dict[str, dict[str, Any]] | None:
    """One trial's bench judgements on the RoB 2 domains, the most severe of each, or ``None``."""
    entry = next((row for row in review.get(study) or [] if isinstance(row, dict) and row.get("RoB")), None)
    if entry is None:
        return None
    specific: dict[str, dict[str, Any]] = {}
    combined: dict[str, dict[str, Any]] = {}
    for name, value in entry.items():
        if not name.startswith("Domain") or "Support for judgement" in name:
            continue
        judgement = BENCH_JUDGEMENT.get(str(value).strip().lower())
        targets = next((targets for words, targets in DOMAINS if any(word in name.lower() for word in words)), ())
        for target in targets if judgement else ():
            slot = (combined if len(targets) > 1 else specific).setdefault(target, {"judgement": judgement, "entries": 0})
            slot["entries"] += 1
            if RANK[judgement] > RANK[slot["judgement"]]:
                slot["judgement"] = judgement
    # A combined blinding judgement stands only where the bench gives no judgement of that question alone.
    return {**combined, **specific}


def backend_domains(entry: dict[str, Any]) -> dict[str, str] | None:
    assessment = (entry.get("assessments") or {}).get(RANDOMISED)
    if not assessment:
        return None
    return {item["domain"]: item.get("judgment") for item in assessment.get("items") or [] if item.get("domain")}


def score_risk_of_bias(review: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Every retrieved trial's RoB 2 domains against the bench's RoB 1.0, mapped by ``DOMAINS``."""
    reports = retrieved_reports(state)
    assessed = state.get("risk_of_bias") or {}
    study_of = {str(trial["pmid"]): trial.get("study name") for trial in review.get("trials") or []}
    pairs, trials, not_assessed = [], 0, []
    for pmid, report_id in reports.items():
        bench = bench_domains(review, study_of.get(pmid) or "")
        if not bench:
            continue
        trials += 1
        ours = backend_domains(assessed.get(report_id) or {})
        if ours is None:
            not_assessed.append(pmid)
            continue
        for domain, wanted in bench.items():
            said = ours.get(domain)
            pairs.append({"pmid": pmid, "domain": domain, "bench": wanted["judgement"], "said": said,
                          "bench_entries": wanted["entries"]})
    return summarise_risk_of_bias(pairs, trials, not_assessed)


def summarise_risk_of_bias(pairs: list[dict[str, Any]], trials: int, not_assessed: list[str]) -> dict[str, Any]:
    judged = [pair for pair in pairs if pair["said"] in RANK]
    same = sum(pair["said"] == pair["bench"] for pair in judged)
    milder = sum(RANK[pair["said"]] < RANK[pair["bench"]] for pair in judged)
    confusion: dict[str, dict[str, int]] = {}
    for pair in judged:
        row = confusion.setdefault(pair["bench"], {})
        row[pair["said"]] = row.get(pair["said"], 0) + 1
    return {"trials_with_bench_judgements": trials, "not_assessed": not_assessed, "domains": len(pairs),
            "domains_judged": len(judged), "agreement": round(same / len(judged), 3) if judged else None,
            "milder_than_bench": milder, "stricter_than_bench": len(judged) - same - milder,
            "bench_rows_by_backend": confusion,
            # One review's trials are too few for an interval: those are drawn over every review's trials.
            "reliability": agreement.report(pairs, ROB2_DOMAINS, draws=0), "detail": pairs}
