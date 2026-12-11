"""Risk of bias in the included studies: per instrument, how many were assessed and how they were judged."""
from __future__ import annotations

from typing import Iterable, NamedTuple

from kherad.domain.report_facts.ledger import Fact, fmt
from kherad.domain.risk_judgement import HIGH, severity


class Judged(NamedTuple):
    """One assessment of one report under one instrument, as the decision of record has it."""

    instrument: str
    study: str
    #: The overall judgement, or ``None`` where the assessment has none.
    overall: str | None
    #: The domains judged worse than low, as the record names them.
    domains: tuple[str, ...] = ()


def _unique(studies: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(studies))


def bias_facts(judged: Iterable[Judged]) -> list[Fact]:
    """Per instrument, in the order first met: the studies assessed, each overall judgement, each domain above low.

    ``bias.<instrument>.studies`` counts studies; ``.overall.<judgement>`` and
    ``.domain.<domain>`` count assessments, so a study assessed through two of
    its reports is counted in each. Overall judgements are stated worst first,
    domains most often rated first. A judgement nobody received and a domain
    never rated above low are absent.
    """
    by_instrument: dict[str, list[Judged]] = {}
    for one in judged:
        by_instrument.setdefault(one.instrument, []).append(one)
    facts = []
    for instrument, made in by_instrument.items():
        key, source = f"bias.{instrument}", f"risk_of_bias[].assessments.{instrument}"
        studies = _unique(one.study for one in made)
        facts.append(Fact(f"{key}.studies", len(studies), fmt(len(studies)), studies, source))
        overall: dict[str, list[str]] = {}
        domains: dict[str, list[str]] = {}
        for one in made:
            if one.overall:
                overall.setdefault(one.overall, []).append(one.study)
            for domain in one.domains:
                domains.setdefault(domain, []).append(one.study)
        for judgement, of in sorted(overall.items(), key=lambda kv: -severity(kv[0])):
            facts.append(Fact(f"{key}.overall.{judgement}", len(of), fmt(len(of)), _unique(of),
                              f"{source}.overall_judgment"))
        for domain, of in sorted(domains.items(), key=lambda kv: -len(kv[1])):
            facts.append(Fact(f"{key}.domain.{domain}", len(of), fmt(len(of)), _unique(of), f"{source}.items[].judgment"))
    return facts


def at_high_risk(facts: Iterable[Fact]) -> int:
    """How many overall judgements, over every instrument, were high or worse."""
    return sum(int(fact.value) for fact in facts
               if ".overall." in fact.id and fact.id.startswith("bias.") and fact.id.rsplit(".", 1)[1] in HIGH)
