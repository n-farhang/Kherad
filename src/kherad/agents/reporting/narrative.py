"""The results section of the review, written from the review's own data.

A reviewer writing up needs prose, and prose written by hand from a phase table
drifts from the numbers it describes. So the results are written here, as a
pure function of the state: every count, estimate and judgement in a sentence
is read from the record that holds it, and the same review always reads the
same way. Nothing is paraphrased by a model, so nothing can be invented.

It follows the order PRISMA 2020 gives a results section, and SWiM for what is
not pooled:

1. **Study selection** (item 16a) -- the flow, with exclusion reasons.
2. **Study characteristics** (item 17) -- every included study cited, with its
   design, population, size and outcome.
3. **Risk of bias in studies** (item 18) -- the instruments used, how the
   judgements came out by instrument and domain, who settled them, and what
   that means for the findings.
4. **Results of syntheses** (items 19-20) -- one paragraph per outcome and
   metric: the pooled estimate with its intervals and heterogeneity, subgroup
   and sensitivity analyses; or, where not pooled, the median and range and
   why it was not pooled.
5. **Interpretation** (item 23) -- what the evidence shows, and the limits of
   the evidence and of the review's own process.

Each paragraph is a list of runs, text or a link, so the page can escape every
third-party string and still link each study to its paper. The same runs give
the Markdown and the plain text a reviewer copies.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Any

from kherad.agents.reporting.paragraphs import Paragraph, Paragraphs
from kherad.domain import citation
from kherad.domain.report_facts import (
    Fact,
    Judged,
    Ledger,
    at_high_risk,
    bias_facts,
    characteristics_facts,
    group_facts,
    group_key,
    group_studies,
    selection_facts,
    study_facts,
)
from kherad.domain.report_facts import design_class as _design_class
from kherad.domain.report_facts import fmt as _fmt
from kherad.domain.risk_judgement import severity, worst
from kherad.domain.state.keys import Phase, StateKey

Run = dict[str, str]

_JUDGEMENT_WORDS = {"low": "low risk", "some_concerns": "some concerns", "moderate": "moderate risk",
                    "unclear": "unclear risk", "no_information": "no information", "high": "high risk",
                    "serious": "serious risk", "critical": "critical risk"}



# ------------------------------------------------------------------ runs


def _t(text: Any) -> Run:
    return {"text": str(text)}


def _link(text: str, href: str | None) -> Run:
    return {"text": text, "href": href} if href else {"text": text}


def _markdown(runs: list[Run]) -> str:
    return "".join(f"[{r['text']}]({r['href']})" if r.get("href") else r["text"] for r in runs)


def _plain(runs: list[Run]) -> str:
    return "".join(r["text"] for r in runs)


def _count(n: int, one: str, many: str | None = None) -> str:
    return f"{_fmt(n)} {one if n == 1 else (many or one + 's')}"


def _counted(fact: Fact, one: str, many: str | None = None) -> str:
    """A count read from the ledger, with its noun: the number is the fact's, the plural is the sentence's."""
    return f"{fact.text} {one if fact.value == 1 else (many or one + 's')}"


def _series(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" and {items[-1]}"


#: Names that open a metric's label and keep their capital: they are people.
_PROPER = frozenset({"Matthews", "Cohen", "Hedges", "Brier", "Pearson", "Spearman", "Harrell", "Kendall"})


def _sentence_case(text: Any) -> str:
    """Lower the first letter of a phrase going mid-sentence, unless it opens with an acronym."""
    text = str(text or "").strip()
    first = text.split(" ")[0] if text else ""
    if not first or sum(ch.isupper() for ch in first) > 1 or re.sub(r"['’]s$", "", first) in _PROPER:
        return text
    return text[0].lower() + text[1:]


def _metric_words(label: Any) -> str:
    """"AUROC / c-statistic" -> "AUROC", "Sensitivity / recall" -> "sensitivity": the name a sentence uses."""
    return _sentence_case(str(label or "the metric").split(" / ")[0])


def _number_word(n: int) -> str:
    return "None" if n == 0 else _fmt(n)


def _manuscript_reason(analysis: dict[str, Any]) -> str:
    """Why a group was not pooled, as a methods section would say it."""
    reason = str(analysis.get("reason") or "")
    if "prevalence" in reason:
        return (f"{_metric_words(analysis.get('metric_label'))} depends on the prevalence of the condition in each "
                "sample, so estimates were summarised rather than pooled")
    if "not authorised" in reason:
        return "meta-analysis was not pre-specified in the protocol"
    if "poolable" in reason:
        return ("fewer than two independent studies reported a standard error, confidence interval or the counts "
                "needed to derive one")
    if "recognises" in reason:
        return "the metric could not be mapped to a standard measure"
    return reason[:1].lower() + reason[1:] if reason else "see the synthesis"


def _join_runs(parts: list[list[Run]], *, last: str = " and ") -> list[Run]:
    out: list[Run] = []
    for index, part in enumerate(parts):
        if index:
            out.append(_t(last if index == len(parts) - 1 else ", "))
        out.extend(part)
    return out


# ------------------------------------------------------------------ studies


def _live(state: dict[str, Any], collection: str) -> dict[str, dict[str, Any]]:
    return {key: item for key, item in (state.get(collection) or {}).items()
            if isinstance(item, dict) and not item.get("withdrawn")}


class Studies:
    """The included studies, their reports, and how each is cited."""

    def __init__(self, state: dict[str, Any]) -> None:
        from kherad.domain.execution import included_keys
        self.state = state
        links = state.get(StateKey.REPORT_STUDY_LINKS) or {}
        included = set(included_keys(state, Phase.ELIGIBILITY.collection))
        extraction = _live(state, Phase.EXTRACTION.collection)
        reports = sorted(included | (set(extraction) if not included else set()))
        self.study_of = {r: links.get(r, r) for r in reports}
        self.reports: dict[str, list[str]] = {}
        for report, study in self.study_of.items():
            self.reports.setdefault(study, []).append(report)
        self.extraction = extraction
        self.records = state.get(StateKey.RECORDS) or {}
        self.references: list[dict[str, Any]] = []
        self._numbers: dict[str, int] = {}

    def record(self, study: str) -> dict[str, Any]:
        return self.records.get(self.reports.get(study, [study])[0]) or {}

    def year(self, study: str) -> str | None:
        return citation.year(self.record(study))

    def label(self, study: str) -> str:
        return citation.short_label(self.record(study), study)

    def cite(self, study: str) -> list[Run]:
        """``Author et al., 2022 [3]`` linked to the paper, numbered in order of first citation."""
        if study not in self._numbers:
            self._numbers[study] = len(self._numbers) + 1
            record = self.record(study)
            self.references.append({"n": self._numbers[study], "study": study, "label": self.label(study),
                                    "title": unicodedata.normalize("NFKC", str(record.get("title") or "")) or None, "journal": record.get("journal"),
                                    "year": self.year(study), "url": citation.link(record)})
        return [_link(f"{self.label(study)} [{self._numbers[study]}]", citation.link(self.record(study)))]

    def cites(self, studies: list[str]) -> list[Run]:
        parts = [self.cite(s) for s in sorted(dict.fromkeys(studies), key=lambda s: (self.year(s) or "9999", s))]
        return _join_runs(parts, last="; " if len(parts) > 2 else " and ") if parts else [_t("no study")]

    def found(self, study: str, *names: str) -> tuple[Any, str]:
        """The first of the named fields a report of the study gives, and where it was read."""
        for report in self.reports.get(study, []):
            fields = {re.sub(r"[\s-]+", "_", str(f.get("field") or "").lower()): f
                      for f in (self.extraction.get(report) or {}).get("fields") or [] if isinstance(f, dict)}
            for name in names:
                value = (fields.get(name) or {}).get("value")
                if value not in (None, "", "null"):
                    units = str((fields.get(name) or {}).get("units") or "")
                    return (f"{value} {units}" if units and units != "%" and units not in str(value) else value,
                            f"extraction[{report}].fields[{name}]")
        return None, ""

    def field(self, study: str, *names: str) -> Any:
        return self.found(study, *names)[0]

    def form(self, study: str) -> tuple[dict[str, Any], str]:
        """The study's structured extraction form, and the report it is in."""
        for report in self.reports.get(study, []):
            form = (self.extraction.get(report) or {}).get("structured")
            if isinstance(form, dict) and form:
                return form, f"extraction[{report}].structured"
        return {}, ""

    def structured(self, study: str) -> dict[str, Any]:
        return self.form(study)[0]

    def counts_people(self, study: str) -> bool:
        """Whether the study's size is a number of people: it says so, or its form counted participants.

        A sample size is whatever the study sampled. A dataset of 100,000 functions and
        three hardware prototypes were both written up as that many "participants".
        """
        if (self.structured(study).get("participants") or {}).get("n_analysed"):
            return True
        # A study that reports a population sampled people from it.
        return self.field(study, "n_participants", "participants", "population") is not None or bool(
            re.search(r"participants|patients|individuals|subjects|people|adults|children",
                      str(self.field(study, "sample_size") or ""), re.IGNORECASE))

    def sized(self, study: str) -> tuple[float | None, str]:
        """How many the study analysed, and where that was read."""
        form, where = self.form(study)
        for value, source in (((form.get("participants") or {}).get("n_analysed"), f"{where}.participants.n_analysed"),
                              self.found(study, "sample_size", "n_participants", "participants")):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return float(value), source
            match = re.fullmatch(r"\s*(\d[\d,]*)\s*(participants|patients|individuals|subjects)?\s*", str(value or ""))
            if match:
                return float(match.group(1).replace(",", "")), source
        return None, ""

    def size(self, study: str) -> float | None:
        return self.sized(study)[0]

    def design(self, study: str) -> str | None:
        return self.read(study)["design"][0]

    def read(self, study: str) -> dict[str, tuple[Any, str]]:
        """The study's characteristics as the report states them, each with where it was read."""
        form, where = self.form(study)
        design, design_source = (form.get("design"), f"{where}.design") if form.get("design") else self.found(
            study, "study_design", "design")
        population, population_source = self.found(study, "population")
        if not population:
            population = (form.get("participants") or {}).get("population")
            population_source = f"{where}.participants.population"
        return {"year": (self.year(study), f"records[{self.reports.get(study, [study])[0]}]"),
                "design": (str(design).replace("_", " ").strip() if design else None, design_source),
                "size": self.sized(study), "population": (population, population_source),
                "device": self.found(study, "device", "devices", "wearable"),
                "outcome": self.found(study, "outcome", "outcomes")}


# ------------------------------------------------------------------ sections


def _selection(counts: dict[str, Any], prisma: dict[str, Any], paragraphs: Paragraphs | None = None) -> list[list[Run]]:
    facts = Ledger(selection_facts(counts, prisma.get("full_text_exclusion_reasons")))
    if "selection.records_identified" not in facts:
        return [[_t("The searches have not yet identified any records.")]]
    has = lambda key: f"selection.{key}" in facts   # noqa: E731
    n = lambda key: facts.text(f"selection.{key}")   # noqa: E731
    counted = lambda key, one, many=None: _counted(facts[f"selection.{key}"], one, many)   # noqa: E731
    by_other_methods = bool(facts.value("selection.identified_from_hand_search"))
    sentences = [f"The searches identified {counted('records_identified', 'record')}"
                 + (f" ({n('identified_from_databases')} from databases and "
                    f"{n('identified_from_hand_search')} by other methods)" if by_other_methods else "") + "."]
    if by_other_methods:
        # The flow diagram draws one path, not the template's second column for
        # other methods; the text says so, because a reader of PRISMA 2020
        # expects that column.
        sentences.append("Records identified by other methods were screened, sought and assessed with those from "
                         "the databases, and are counted with them at every later stage of the flow diagram "
                         "(Figure 1) rather than in a separate column.")
    if has("unique_records"):
        sentences.append(f"After {counted('duplicate_occurrences', 'duplicate')} were removed, "
                         f"{counted('unique_records', 'record')} remained, and {n('records_screened')} "
                         f"were screened on title and abstract; {n('title_abstract_excluded')} were "
                         "excluded at this stage.")
    if facts.value("selection.records_requiring_full_text"):
        excluded = _series([f"{fact.id[len('selection.excluded.'):].replace('_', ' ')} ({fact.text})"
                            for fact in facts.under("selection.excluded.")])
        sentences.append(
            f"Of the {counted('records_requiring_full_text', 'report')} sought for retrieval, "
            f"{n('reports_not_retrieved')} could not be retrieved and "
            f"{n('reports_assessed')} were assessed in full text; "
            f"{n('reports_excluded')} were excluded"
            + (f" ({excluded})" if excluded else "") + ".")
    if has("studies_included"):
        sentences.append(f"In total, {counted('studies_included', 'study', 'studies')}"
                         f" ({counted('reports_included', 'report')}) met the eligibility criteria "
                         "and were included (Figure 1).")
    runs = [_t(" ".join(sentences))]
    if paragraphs is not None:
        runs = paragraphs.place(Paragraph("selection", "Study selection", tuple(facts.printed()), (), _plain(runs)),
                                runs, lambda study: [])
    return [runs]


def _characteristics(studies: Studies, paragraphs: Paragraphs | None = None) -> list[list[Run]]:
    ids = sorted(studies.reports, key=lambda s: (studies.year(s) or "9999", s))
    if not ids:
        return [[_t("No study has been included yet.")]]
    read = {s: studies.read(s) for s in ids}
    facts = Ledger(characteristics_facts(read))
    for s in ids:
        facts.extend(study_facts(s, read[s]))
    n = lambda name: facts.text(f"studies.{name}")   # noqa: E731
    overview = f"The {_counted(facts['studies.count'], 'included study', 'included studies')}"
    if "studies.year_first" in facts:
        overview += (f" were published between {n('year_first')} and {n('year_last')}"
                     if n("year_first") != n("year_last") else f" were published in {n('year_first')}")
    kinds = [f"{fact.text} {d if fact.value == 1 else d.replace('study', 'studies')}"
             for fact in facts.under("studies.design.") for d in [fact.id[len("studies.design."):]]]
    if kinds:
        overview += ". They comprised " + _series(kinds + ([f"{n('design_unreported')} whose design was not reported"]
                                                         if "studies.design_unreported" in facts else [])) + "."
    else:
        overview += ". No study reported its design."
    if "studies.size_total" in facts:
        people = all(studies.counts_people(s) for s in facts["studies.size_total"].studies)
        total = (f"they analysed {_counted(facts['studies.size_total'], 'participant')} in total" if people
                 else f"their sample sizes sum to {n('size_total')}")
        overview += (f" Where reported ({n('size_reported')} of {n('count')} studies), {total} (median {n('size_median')} "
                     f"per study, range {n('size_min')} to {n('size_max')}).")
    opening = [_t(overview)]
    if paragraphs is not None:   # the overview is writable; each study's own sentence is its extracted words
        opening = paragraphs.place(Paragraph("characteristics.overview", "Study characteristics",
                                             tuple(facts.printed("studies.")), (), overview), opening, studies.cite)
    out = [opening]
    sentences = [studies.cite(s) + [_t(" " + _study_words(s, facts) + ".")] for s in ids]
    for start in range(0, len(sentences), 6):   # a paragraph of six studies reads; one of forty does not
        chunk: list[Run] = []
        for sentence in sentences[start:start + 6]:
            chunk.extend(([_t(" ")] if chunk else []) + sentence)
        out.append(chunk)
    return out


def _study_words(study: str, facts: Ledger) -> str:
    """What one study was, from its facts: design, who or what it studied, with what, for which outcome."""
    said = lambda name: facts.text(f"study.{study}.{name}") if f"study.{study}.{name}" in facts else None   # noqa: E731
    population, size, design = said("population"), said("size"), _design_class(said("design"))
    # A study of circuits or of code has no population to report; say what it gave, not that one is missing.
    details = [f"studied {_sentence_case(population)}" if population else "reported a sample" if size else "",
               (f"(n = {size})" if population else f"of {size}") if size else ""]
    text = " ".join(d for d in details if d)
    if design:
        text = f"({design}) " + text
    if said("device"):
        text += f", using {said('device')}"
    if said("outcome"):
        text += f", for {_sentence_case(said('outcome'))}"
    return text.strip().lstrip(",").strip() or "was included"


def _framework(name: str) -> Any:
    try:
        from kherad.agents.risk_bias import FRAMEWORKS_BY_NAME
    except ImportError:   # pragma: no cover - the registry is part of the package
        return None
    return FRAMEWORKS_BY_NAME.get(name)


def _instrument_name(name: str) -> tuple[str, str]:
    """``(short name, citation)`` for an instrument: an adapted one is never called by the published tool's name."""
    framework = _framework(name)
    if name == "review_checklist":   # written in the protocol, and said to be: it is no published tool
        return "this review's own checklist, which is not a published instrument", ""
    if framework is None:
        return name.replace("_", " "), ""
    return framework.short_name, framework.citation


def _cited(name: str) -> str:
    """An instrument as the methods sentence names it, with its citation: "domains adapted from" where it is."""
    framework = _framework(name)
    short, citation = _instrument_name(name)
    if framework is not None and framework.adapted:
        short = f"domains adapted from {framework.instrument}"
    return f"{short} ({citation})" if citation else short


def _assessors(entries: dict[str, dict[str, Any]]) -> str:
    """Who judged the domains: two independent assessors and how often they differed, or one, said as one."""
    assessed = [a for entry in entries.values() for a in _assessments(entry).values()]
    if not any(a.get("second_assessment") for a in assessed):
        return ("Each domain was judged by one AI assessor, not by two independent assessors as the Cochrane "
                "Handbook asks of risk-of-bias assessment. ")
    differed = sum(1 for a in assessed for item in a.get("items") or [] if item.get("agreement") is False)
    return ("Each domain was judged independently by two AI assessors running different models; "
            + (f"where they disagreed ({_count(differed, 'domain')}), the worse judgement was kept and the domain "
               "was flagged for a reviewer. " if differed else "they agreed on every domain. "))


def _truncated(entries: dict[str, dict[str, Any]]) -> str:
    """How many reports were assessed on part of their text, said where any were."""
    cut = sum(1 for entry in entries.values() if any(a.get("truncated") for a in _assessments(entry).values()))
    return (f"{_count(cut, 'report')} {'was' if cut == 1 else 'were'} longer than the assessor reads and "
            f"{'was' if cut == 1 else 'were'} assessed on {'its' if cut == 1 else 'their'} opening part only. "
            if cut else "")


#: What a RoB 2 variant adds, said where a review used it.
_VARIANT_METHODS = {
    "cluster": ("Cluster-randomized trials were assessed with RoB 2's variant for them (Eldridge S, Campbell MK, "
                "Campbell MJ, et al. RoB 2 CRT, 18 March 2021), which adds bias from the identification or recruitment "
                "of individual participants after the clusters were randomized. "),
    "crossover": ("Crossover trials were assessed with RoB 2's preliminary variant for them (Higgins JPT, Li T, Sterne "
                  "JAC, eds. RoB 2 for crossover trials, 18 March 2021), which adds bias from period and carryover "
                  "effects. "),
}


def _registries(entries: dict[str, dict[str, Any]]) -> tuple[int, int]:
    """``(read, assessed)``: RoB 2 assessments with a registry record read beside the report, of all RoB 2 ones."""
    rob2 = [a for e in entries.values() for name, a in _assessments(e).items() if name == "randomized_trials"]
    return sum(1 for a in rob2 if a.get("registry")), len(rob2)


def _plan_sources(read: int, assessed: int) -> str:
    """What 5.1, whether a result was analysed as planned, was answered from, said as it was."""
    alone = ("no protocol, analysis plan or registry record was consulted, so whether a result was analysed as "
             "pre-specified (signalling question 5.1) was answered as no information")
    if not read:
        return f"Each trial was assessed from its published report alone: {alone}. "
    record = ("its ClinicalTrials.gov record was read beside the report, in its current version with the dates it was "
              "first posted and last updated, and 5.1 was answered against the outcomes it listed")
    if read == assessed:
        return f"For each trial {record}; no protocol or analysis plan was read. "
    return (f"For {_count(read, 'trial')} {record}; for the other {_fmt(assessed - read)}, which printed no single "
            f"ClinicalTrials.gov number or whose record could not be had, {alone}. ")


def _instrument_methods(names: list[str], per_outcome: bool = False, registries: tuple[int, int] = (0, 0),
                        variants: frozenset[str] = frozenset()) -> str:
    """How each instrument was applied, said as it was done: the published tool, or an adaptation of it."""
    frameworks = [f for f in (_framework(n) for n in names) if f is not None]
    target = ("RoB 2 judges a result, so each trial was assessed for each of the review's outcomes it reported, and a "
              "study's judgement below is its worst over those outcomes. " if per_outcome else
              "RoB 2 judges a result; each trial was assessed for its primary outcome, which each assessment names. ")
    target += _plan_sources(*registries) + "".join(_VARIANT_METHODS[v] for v in sorted(variants) if v in _VARIANT_METHODS)
    said = ["RoB 2 was applied as its signalling questions, each answered from the report, and each domain's "
            "judgement derived from the answers by the published algorithm. " + target
            if any(f.instrument == "RoB 2" and not f.adapted for f in frameworks) else ""]
    adapted = [f for f in frameworks if f.adapted]
    if adapted:
        said.append(("The adapted instruments are not the published tools: "
                     + "; ".join(f"for {f.instrument}, {f.adaptation}" for f in adapted)
                     + ". Their judgements are not comparable with assessments made with the published tools. "))
    return "".join(said)


def _assessments(entry: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each instrument's assessment of a report: several where the report was assessed under several."""
    nested = entry.get("assessments")
    if isinstance(nested, dict) and nested:
        return {str(k): v for k, v in nested.items() if isinstance(v, dict)}
    return {str(entry["framework"]): entry} if entry.get("framework") else {}


def _overall(assessment: dict[str, Any], final: dict[str, Any]) -> str | None:
    if final.get("overall_judgment"):
        return str(final["overall_judgment"])
    return worst(i.get("judgment") for i in assessment.get("items") or [])


def judged(state: dict[str, Any], studies: Studies) -> list[Judged]:
    """Every assessment of an included report, under each instrument, as the decision of record has it."""
    out = []
    for report, entry in _bias_entries(state, studies).items():
        final = entry.get("final_adjudication") or {}
        for name, assessment in _assessments(entry).items():
            # Each instrument carries its own adjudication; an entry from before
            # that has only the report's, which speaks for its one instrument.
            own = assessment.get("final_adjudication") or (
                final if assessment is entry or len(_assessments(entry)) == 1 else {})
            overrides = own.get("domain_judgments") or {}
            out.append(Judged(name, studies.study_of.get(report, report), _overall(assessment, own), tuple(
                str(item.get("domain") or "") for item in assessment.get("items") or []
                if severity(overrides.get(item.get("domain")) or item.get("judgment")) > severity("low"))))
    return out


def _bias_entries(state: dict[str, Any], studies: Studies) -> dict[str, dict[str, Any]]:
    return {r: e for r, e in _live(state, Phase.RISK_OF_BIAS.collection).items()
            if r in studies.study_of or not studies.study_of}


def _risk_of_bias(state: dict[str, Any], studies: Studies, paragraphs: Paragraphs | None = None) -> list[list[Run]]:
    entries = _bias_entries(state, studies)
    from kherad.domain.state.policy import risk_of_bias_not_assessed
    reason = risk_of_bias_not_assessed(state.get(StateKey.REVIEW_CONFIG))
    if reason and not entries:
        return [[_t("Risk of bias in the included studies was not assessed. The protocol gives the reason: "
                    f"{reason.rstrip('.')}. The findings below are therefore reported without an appraisal of "
                    "the studies they come from.")]]
    if not entries:
        return [[_t("Risk of bias has not yet been assessed for the included studies.")]]
    finals = [entry.get("final_adjudication") or {} for entry in entries.values()]
    adjudicated = sum(1 for final in finals if final and not final.get("automated"))
    automated = sum(1 for final in finals if final and final.get("automated"))
    names = list(dict.fromkeys(name for entry in entries.values() for name in _assessments(entry)))
    # Said as it was done: the protocol's instruments applied to every study,
    # or -- where the protocol selected none -- those each study's design fits.
    selected = ((state.get(StateKey.REVIEW_CONFIG) or {}).get("risk_of_bias_policy") or {}).get("frameworks")
    how = (", each study being assessed separately under every instrument the protocol selected that its design "
           "fits" if selected else ", each study being assessed separately under every instrument that fits its design")
    method = (f"Risk of bias was assessed in {_count(len(entries), 'report')} with "
              + _series([_cited(name) for name in names])
              + how + ". " + _instrument_methods(names, any(
                  a.get("outcomes") for e in entries.values() for a in _assessments(e).values()), _registries(entries),
                  frozenset(str(a.get("variant")) for e in entries.values() for a in _assessments(e).values()))
              + _truncated(entries) + _assessors(entries) + "Each assessor "
                "quoted the passage of the report each answer or judgement rested on, and "
                "every quotation was checked against the full text. A judgement whose quotation was not found, or a "
                "favourable RoB 2 answer given without one, was flagged for a reviewer, and the check could raise a "
                "domain's judgement but never lower it. ")
    method += (f"A reviewer adjudicated {_count(adjudicated, 'assessment')}" if adjudicated else
               "No assessment has yet been adjudicated by a reviewer")
    method += (f"; {_fmt(automated)} overall judgement(s) were derived automatically from the worst-rated domain"
               if automated else "")
    provisional = len(entries) - adjudicated - automated
    method += (f", and {_fmt(provisional)} remain provisional AI judgements." if provisional else ".")
    return [[_t(method)], _bias_results(Ledger(bias_facts(judged(state, studies))), names, paragraphs)]


def _bias_results(facts: Ledger, names: list[str], paragraphs: Paragraphs | None) -> list[Run]:
    """How the studies were judged under each instrument, and what that says of the evidence as a whole."""
    results: list[str] = []
    assessed: set[str] = set()
    at_high = at_high_risk(facts)
    for name in names:
        key = f"bias.{name}"
        assessed.update(facts[f"{key}.studies"].studies)
        spread = _series([f"{fact.text} {'with' if j == 'some_concerns' else 'at'} "
                          f"{_JUDGEMENT_WORDS.get(j, j.replace('_', ' '))}"
                          for fact in facts.under(f"{key}.overall.") for j in [fact.id.rsplit(".", 1)[1]]])
        stem = f"{key}.domain."
        frequent = [facts[fact.id] for fact in [f for f in facts if f.id.startswith(stem)][:3]]
        results.append(f"Under {_instrument_name(name)[0]}, of "
                       f"{_counted(facts[f'{key}.studies'], 'study', 'studies')} assessed, "
                       f"{spread or 'none received an overall judgement'} overall"
                       + ("; the domains most often rated at high or unclear risk, or with some concerns, were "
                          + _series([f"{fact.id[len(stem):].replace('_', ' ')} ({fact.text})" for fact in frequent])
                          if frequent else "") + ".")
    share = at_high / len(assessed) if assessed else 0
    reading = ("Most of the evidence therefore comes from studies at high risk of bias, and the findings below "
               "should be read with corresponding caution." if share > 0.5 else
               "A substantial minority of studies is at high risk of bias, and their results should be weighed "
               "accordingly; where results were pooled, a sensitivity analysis leaves them out." if share > 0.2 else
               "Few studies were judged at high risk of bias overall, so risk of bias is unlikely to explain the "
               "findings on its own, although domains with some concerns remain." if at_high else
               "No study was judged at high risk of bias overall.")
    runs = [_t(" ".join(results) + " " + reading)]
    if paragraphs is not None and names:
        # An instrument's name is the writer's to type as it is, digit and all: "RoB 2" is no finding.
        runs = paragraphs.place(Paragraph("bias.results", "Risk of bias in studies", tuple(facts.printed()), (),
                                          _plain(runs), tuple(_instrument_name(name)[0] for name in names)),
                                runs, lambda study: [])
    return runs


def _group_sentences(group: dict[str, Any], studies: Studies, values: dict[str, dict[str, Any]],
                     paragraphs: Paragraphs | None = None) -> list[Run]:
    analysis = group.get("analysis") or {}
    dims = group.get("dimensions") or {}
    outcome = str(dims.get("outcome") or "the outcome")
    metric = _metric_words(analysis.get("metric_label") or dims.get("metric"))
    # Every number below is the ledger's: the sentence chooses the words around it.
    facts, key = Ledger(group_facts(group, studies.study_of)), group_key(group)
    cited = list(group_studies(group, studies.study_of))
    if f"{key}.pooled.estimate" in facts:
        return _placed(paragraphs, group, facts, cited, studies,
                       _pooled_sentences(analysis, facts, key, outcome, metric, studies.cites(cited)))
    has = lambda name: f"{key}.{name}" in facts   # noqa: E731
    n = lambda name: facts.text(f"{key}.{name}")   # noqa: E731
    if facts.value(f"{key}.k") == 1:
        return [_t(f"For {outcome}, "), *studies.cites(cited), _t(f" reported {metric} of {n('single.value')}"
                + (f" (95% CI {n('single.interval')})" if has("single.interval") else "") + ".")]
    runs = [_t(f"For {outcome}, {_counted(facts[f'{key}.k'], 'study', 'studies')} ("), *studies.cites(cited),
            _t(f") reported {metric}, with a median of {n('described.median')} "
               f"(range {n('described.min')} to {n('described.max')}"
               + (f", interquartile range {n('described.iqr')}" if has("described.iqr") else "") + ")")]
    extra = ""
    if has("described.null"):
        extra += (f"; {n('described.above_null')} of {n('k')} estimates lay above the no-effect value of "
                  f"{n('described.null')}")
    extra += f". They were not pooled because {_manuscript_reason(analysis)}."
    return _placed(paragraphs, group, facts, cited, studies, runs + [_t(extra)])


def _placed(paragraphs: Paragraphs | None, group: dict[str, Any], facts: Ledger, cited: list[str], studies: Studies,
            runs: list[Run]) -> list[Run]:
    """One synthesis group's paragraph where it goes: writable when the group has an identifier to store it under."""
    if paragraphs is None or group.get("group_id") is None:
        return runs
    order = sorted(dict.fromkeys(s for s in cited if s), key=lambda s: (studies.year(s) or "9999", s))
    return paragraphs.place(Paragraph(f"syntheses.{group['group_id']}", "Results of syntheses", tuple(facts.printed()),
                                      tuple((s, studies.label(s)) for s in order), _plain(runs)), runs, studies.cite)


def _pooled_sentences(analysis: dict[str, Any], facts: Ledger, key: str, outcome: str, metric: str,
                      cites: list[Run]) -> list[Run]:
    """One pooled group: the estimate, its intervals and heterogeneity, then each subgroup and sensitivity analysis."""
    pooled = analysis.get("pooled") or {}
    has = lambda name: f"{key}.{name}" in facts   # noqa: E731
    n = lambda name: facts.text(f"{key}.{name}")   # noqa: E731
    runs = [_t(f"For {outcome}, {_counted(facts[f'{key}.k'], 'study', 'studies')} ("), *cites,
            _t(f") reported {metric} with a usable standard error. Pooled with a random-effects model "
               f"({pooled.get('tau2_estimator') or 'REML'} estimate of between-study variance"
               + (", Hartung-Knapp-Sidik-Jonkman interval" if "Hartung" in str(pooled.get("interval_method")) else "")
               + f"), the summary {metric} was {n('pooled.estimate')} "
               f"(95% CI {n('pooled.ci')})")]
    text = ""
    if has("pooled.prediction_interval"):
        text += (f"; the 95% prediction interval, the range expected for a new study, was "
                 f"{n('pooled.prediction_interval')}")
    text += (f". Heterogeneity was I² = {n('pooled.i2')}% "
             f"({pooled.get('i2_reading') or ''}; τ² = {n('pooled.tau2')}).")
    for sub in analysis.get("subgroup_analyses") or []:
        name = f"subgroup.{sub.get('dimension')}"
        if has(f"{name}.p"):
            text += (f" By {str(sub.get('dimension')).replace('_', ' ')}, the test for subgroup differences gave "
                     f"p = {n(f'{name}.p')} (Q = {n(f'{name}.q')}, df = {n(f'{name}.df')})"
                     + (", a difference to treat as exploratory given the number of studies" if sub.get("caution") else "") + ".")
    if has("leave_one_out.min"):
        text += (f" Leaving out each study in turn, the summary ranged from {n('leave_one_out.min')} to "
                 f"{n('leave_one_out.max')}.")
    # One analysis per risk-of-bias instrument, each named.
    for instrument in sorted((analysis.get("sensitivity") or {}).get("excluding_high_risk_of_bias") or {}):
        name = f"excluding_high_risk.{instrument}"
        if not has(f"{name}.ci"):
            continue
        kept = facts[f"{key}.{name}.unclear_kept"] if has(f"{name}.unclear_kept") else None
        text += (f" Excluding studies at high risk of bias under {_instrument_name(instrument)[0]}, it was "
                 f"{n(f'{name}.estimate')} (95% CI {n(f'{name}.ci')})"
                 + (f"; {n(f'{name}.unadjudicated')} of the {n(f'{name}.left_out')} studies left "
                    "out were judged at high risk by the AI assessor and not yet adjudicated by a reviewer"
                    if has(f"{name}.unadjudicated") else "")
                 + (f"; {_counted(kept, 'study', 'studies')} judged at unclear risk "
                    f"{'was' if kept.value == 1 else 'were'} kept in" if kept else "") + ".")
    if has("excluding_assumed_se.ci"):
        text += (" Excluding estimates whose standard error rests on an assumption, it was "
                 f"{n('excluding_assumed_se.estimate')} (95% CI {n('excluding_assumed_se.ci')}).")
    return runs + [_t(text)]


def _single_study_results(groups: list[dict[str, Any]], studies: Studies) -> list[Run]:
    """Results only one study reported, one sentence per study and outcome rather than per number."""
    by_study: dict[tuple[str, str], list[str]] = {}
    for group in groups:
        analysis = group.get("analysis") or {}
        facts, key = Ledger(group_facts(group, studies.study_of)), group_key(group)
        row = (analysis.get("forest") or [{}])[0]
        study = row.get("study_id") or studies.study_of.get((group.get("report_ids") or [""])[0], "")
        by_study.setdefault((study, str((group.get("dimensions") or {}).get("outcome") or "its outcome")), []).append(
            f"{_metric_words(analysis.get('metric_label'))} {facts.text(f'{key}.single.value')}"
            + (f" (95% CI {facts.text(f'{key}.single.interval')})" if f"{key}.single.interval" in facts else ""))
    runs: list[Run] = [_t("Other results came from single studies. ")]
    for index, ((study, outcome), findings) in enumerate(sorted(by_study.items(),
                                                               key=lambda kv: (studies.year(kv[0][0]) or "9999", kv[0]))):
        runs.extend(([_t(" ")] if index else []) + studies.cite(study)
                    + [_t(f" reported {_series(findings)} for {_sentence_case(outcome)}.")])
    return runs


def _syntheses(state: dict[str, Any], studies: Studies, paragraphs: Paragraphs | None = None) -> list[list[Run]]:
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    groups = [g for g in (synthesis or {}).get("groups") or [] if isinstance(g, dict)]
    if not groups:
        return [[_t("The evidence synthesis has not been run yet.")]]
    values = {v.get("measure_id"): v for v in ((synthesis.get("result") or {}).get("values") or []) if isinstance(v, dict)}
    quantitative = [g for g in groups if (g.get("analysis") or {}).get("status") in {"pooled", "described"}]
    narrative = [g for g in groups if (g.get("analysis") or {}).get("status") == "narrative"]
    unrecognised = [g for g in quantitative if str((g.get("dimensions") or {}).get("metric") or "").startswith("unrecognised:")]
    quantitative = [g for g in quantitative if g not in unrecognised]
    pooled = [g for g in quantitative if g["analysis"]["status"] == "pooled"]
    multi = [g for g in quantitative if g not in pooled and (g["analysis"].get("k_studies") or 0) > 1]
    single = [g for g in quantitative if g not in pooled and g not in multi]
    outcomes = {str((g.get("dimensions") or {}).get("outcome")) for g in quantitative}
    intro = (f"The extracted results formed {_count(len(quantitative), 'comparison')} of an outcome with a metric, "
             f"across {_count(len(outcomes), 'outcome')}. "
             + (f"{_fmt(len(pooled))} could be pooled by meta-analysis; the others are described"
                if pooled else "None could be pooled by meta-analysis, so all are described")
             + " by the median and range of their estimates, following the Synthesis Without Meta-analysis (SWiM) "
               "guideline, with the reason each was not pooled.")
    out = [[_t(intro)]]
    for group in pooled + multi:
        out.append(_group_sentences(group, studies, values, paragraphs))
    if single:
        out.append(_single_study_results(single, studies))
    if unrecognised:
        out.append([_t("Some studies reported performance with a metric the synthesis does not recognise ("
                              + _series(sorted({str(g['dimensions']['metric'])[len('unrecognised:'):] for g in unrecognised}))
                              + "), by "), *studies.cites([studies.study_of.get(r, r) for g in unrecognised
                                                           for r in g.get("report_ids") or []]),
                           _t("; these are reported as found and compared with nothing.")])
    if narrative:
        cited = [studies.study_of.get(r, r) for g in narrative for r in g.get("report_ids") or []]
        out.append([_t(f"{_count(len(set(cited)), 'study', 'studies')} ("), *studies.cites(cited),
                           _t(f") reported no numeric result with a recognised effect or performance measure and "
                              f"{'contributes' if len(set(cited)) == 1 else 'contribute'} to the synthesis narratively.")])
    return out


def _interpretation(state: dict[str, Any], studies: Studies) -> list[list[Run]]:
    synthesis = state.get("synthesis") if isinstance(state.get("synthesis"), dict) else {}
    groups = [g for g in (synthesis or {}).get("groups") or [] if isinstance(g, dict)]
    pooled = [g for g in groups if (g.get("analysis") or {}).get("status") == "pooled"]
    described = [g for g in groups if (g.get("analysis") or {}).get("status") == "described"]
    k = len(studies.reports)
    if not k:
        return [[_t("There is no included evidence to interpret yet.")]]
    sentences = []
    if pooled:
        heterogeneous = [g for g in pooled if (g["analysis"]["pooled"].get("i2_percent") or 0) >= 50]
        sentences.append(
            f"Across {_count(k, 'included study', 'included studies')}, {_count(len(pooled), 'comparison')} could be "
            "combined quantitatively"
            + (f", and {_fmt(len(heterogeneous))} of them showed substantial heterogeneity (I² of 50% or more), so their "
               "prediction intervals, rather than the summary estimates alone, describe what a new study may find"
               if heterogeneous else "") + ".")
    else:
        sentences.append(f"Across {_count(k, 'included study', 'included studies')}, no comparison had enough "
                         "independent studies with a standard error to be pooled, so the evidence is summarised "
                         "descriptively.")
    prevalence = [g for g in described if "prevalence" in str((g.get("analysis") or {}).get("reason") or "")]
    thin = [g for g in described if (g.get("analysis") or {}).get("k_studies") == 1]
    if prevalence:
        one = len(prevalence) == 1
        sentences.append(f"{_count(len(prevalence), 'comparison')} used a metric whose value depends on the "
                         f"prevalence of the condition in each sample (such as accuracy), and {'was' if one else 'were'} "
                         "described rather than pooled, because studies of different populations are not directly "
                         "comparable on it.")
    if thin:
        sentences.append(f"{_count(len(thin), 'outcome-metric combination')} rested on a single study, which "
                         "limits what can be concluded about it.")
    limitations = ("The certainty of the evidence was not graded (GRADE), and small-study effects and reporting "
                   "biases were not formally assessed. Screening, data extraction and risk-of-bias assessment were "
                   "assisted by language models: every extracted value and judgement carries the quotation it was "
                   "taken from where the report has one, checked against the full text, and the decisions of record "
                   "are the reviewers'. "
                   "Grouping of differently worded outcomes into one comparison was a judgement shown to and "
                   "approved by the reviewer at the synthesis stage.")
    return [[_t(" ".join(sentences))], [_t(limitations)]]


# ------------------------------------------------------------------ report


def _reference(ref: dict[str, Any]) -> str:
    parts = [f"{ref['n']}. {ref['label'].rstrip('.')}.", str(ref.get("title") or "").rstrip(".") + "." if ref.get("title") else "",
             f"{ref['journal']}." if ref.get("journal") else "", ref.get("url") or ""]
    return " ".join(p for p in parts if p)


def report_paragraphs(state: dict[str, Any]) -> list[Paragraph]:
    """The paragraphs agents may write for a review, as its generated report's counts state them."""
    report = state.get(StateKey.PRISMA_REPORT) or {}
    paragraphs = Paragraphs()
    narrative_report(state, report.get("counts"), report, paragraphs)
    return paragraphs.plan


def narrative_report(state: dict[str, Any], counts: dict[str, Any] | None = None,
                     prisma: dict[str, Any] | None = None, paragraphs: Paragraphs | None = None) -> dict[str, Any]:
    """The results section: sections of paragraphs of runs, with Markdown and plain text of the whole.

    With ``paragraphs``, each writable paragraph is recorded there, and the agents' text
    is printed in its place where a stored one stands.
    """
    studies = Studies(state)
    sections = [
        ("selection", "Study selection", _selection(counts or state.get(StateKey.PRISMA) or {}, prisma or {},
                                                    paragraphs)),
        ("characteristics", "Study characteristics", _characteristics(studies, paragraphs)),
        ("bias", "Risk of bias in studies", _risk_of_bias(state, studies, paragraphs)),
        ("syntheses", "Results of syntheses", _syntheses(state, studies, paragraphs)),
        ("interpretation", "Interpretation", _interpretation(state, studies)),
    ]
    out_sections: list[dict[str, Any]] = [{"key": key, "heading": heading, "paragraphs": section}
                                          for key, heading, section in sections]
    if paragraphs is not None and paragraphs.written:
        # Beside each paragraph agents were asked to write: whose text it is, and the drafts behind it.
        for made in out_sections:
            records = [paragraphs.record_of(runs) for runs in made["paragraphs"]]
            if any(records):
                made["writing"] = records
    references = studies.references
    md_refs = [_reference(r) for r in references]
    markdown = "\n\n".join(
        [f"## {s['heading']}\n\n" + "\n\n".join(_markdown(p) for p in s["paragraphs"]) for s in out_sections]
        + (["## References\n\n" + "\n".join(md_refs)] if references else []))
    text = "\n\n".join(
        [f"{s['heading']}\n\n" + "\n\n".join(_plain(p) for p in s["paragraphs"]) for s in out_sections]
        + (["References\n\n" + "\n".join(md_refs)] if references else []))
    report = {"review_id": state.get("review_id"), "sections": out_sections, "references": references,
              "markdown": markdown, "text": text,
              "note": "Written from the review's own records, without a model: every number is read from the "
                      "extraction, synthesis or risk-of-bias record that holds it. Edit it as a draft."}
    if paragraphs is not None and paragraphs.used:
        report["agent_paragraphs"] = list(paragraphs.used)
        report["note"] = (f"{_count(len(paragraphs.used), 'paragraph')} of {_fmt(len(paragraphs.plan))} that agents may "
                          "write here were written by a language model and read by a second one, and revised where "
                          "the second found fault; the rest is the software's own wording. In those paragraphs too every number and every citation was put "
                          "in by the software from the record that holds it, and a paragraph that typed a number, left "
                          "one out or was found to say more than the records was replaced by the software's. Edit it "
                          "as a draft.")
    return report
