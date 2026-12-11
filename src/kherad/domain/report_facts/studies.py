"""Study characteristics: what each included study is, and what the set of them adds up to."""
from __future__ import annotations

import re
from statistics import median
from typing import Any, Mapping

from kherad.domain.report_facts.ledger import Fact, fmt

#: Study designs as a results section groups them, most specific first. "Randomised" is
#: the word itself and not "random": a random forest, or data split at random, is not a
#: trial, and a design that says it was not randomised is not one either. A survey of the
#: literature is not a survey of people.
DESIGNS = (("randomised controlled trial", r"(?<!non )(?<!not )(?<![a-z-])randomi[sz]ed\b|\brct\b"),
           ("case-control study", r"case[- ]control"),
           ("cohort study", r"cohort|longitudinal|prospective|retrospective"),
           ("cross-sectional study", r"cross[- ]sectional|(?<!literature )\bsurvey\b(?! of (?:the )?literature)"),
           ("diagnostic accuracy study", r"diagnostic"), ("prediction model study", r"prediction|prognostic"),
           ("machine-learning development study", r"machine|deep|learning|classification|neural"))


def design_class(design: str | None) -> str | None:
    """The design a results section counts a study under; its own words where none of the classes fits."""
    if not design:
        return None
    for name, pattern in DESIGNS:
        if re.search(pattern, design, re.I):
            return name
    return design


def study_facts(study: str, read: Mapping[str, tuple[Any, str]]) -> list[Fact]:
    """One study's characteristics, each ``name -> (value, where it was read)``; one not reported is no fact."""
    return [Fact(f"study.{study}.{name}", value, fmt(value), (study,), source)
            for name, (value, source) in read.items() if value not in (None, "")]


def characteristics_facts(studies: Mapping[str, Mapping[str, tuple[Any, str]]]) -> list[Fact]:
    """What the included studies add up to: how many, when, of which designs and how large.

    ``studies`` is each study's characteristics as `study_facts` takes them, in
    the order the report lists the studies. Each count names the studies counted.
    """
    ids = tuple(studies)
    if not ids:
        return []

    def read(study: str, name: str) -> Any:
        return (studies[study].get(name) or (None, ""))[0]

    facts = [Fact("studies.count", len(ids), fmt(len(ids)), ids, "the included studies")]
    dated = sorted((str(read(s, "year")), s) for s in ids if read(s, "year"))
    if dated:
        facts += [Fact("studies.year_first", dated[0][0], dated[0][0], (dated[0][1],), "records[].publication_date"),
                  Fact("studies.year_last", dated[-1][0], dated[-1][0], (dated[-1][1],), "records[].publication_date")]
    designs: dict[str, list[str]] = {}
    unreported = []
    for s in ids:
        design = design_class(read(s, "design"))
        (unreported if design is None else designs.setdefault(design, [])).append(s)
    for design, members in sorted(designs.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        facts.append(Fact(f"studies.design.{design}", len(members), str(len(members)), tuple(members),
                          "extraction[].design"))
    if unreported:
        facts.append(Fact("studies.design_unreported", len(unreported), str(len(unreported)), tuple(unreported),
                          "extraction[].design"))
    sized = [(read(s, "size"), s) for s in ids if read(s, "size")]
    if sized:
        sizes, of = [n for n, _ in sized], tuple(s for _, s in sized)
        for name, value, text in (("reported", len(sizes), str(len(sizes))), ("total", int(sum(sizes)), None),
                                  ("median", median(sizes), None), ("min", min(sizes), None), ("max", max(sizes), None)):
            facts.append(Fact(f"studies.size_{name}", value, fmt(value) if text is None else text, of,
                              "extraction[].sample size"))
    return facts
