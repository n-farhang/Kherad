"""What the workspace is allowed to be told, and what it refuses.

Pure functions over the state document: no store, no orchestrator, no HTTP. They
are the rules a decision has to satisfy before any of the machinery around them
gets involved, which is why they live apart from the service that applies them —
a rule you can read without reading a 300-line request handler is a rule that can
be checked against the protocol it claims to enforce.
"""
from __future__ import annotations

import re
from typing import Any

#: Events the derived views actually read: the last failure, the last agent step
#: and the handful shown as recent activity all live in the tail.
RECENT_EVENT_WINDOW = 400

# One taxonomy for agents, reviewers and PRISMA; defined beside the decisions and
# re-exported here so existing callers keep importing it from the workspace.
from kherad.agents.screening.models import EXCLUSION_REASONS  # noqa: E402
from kherad.agents.synthesis.orientation import explicit_direction
from kherad.domain.declared_outcomes import DATA_TYPES
from kherad.domain.evidence.horizons import parse_time_window
from kherad.domain.model_slots import MODEL_SETTINGS, normalise_ref
from kherad.domain.state.keys import Gate, Phase, StateKey, decision_phase

RISK_JUDGMENTS = ("low", "some_concerns", "high", "unclear")

#: The protocol's question. Frozen once criteria are approved.
#: ``fulltext_only_criteria`` names the criteria an abstract cannot settle, which
#: screening therefore does not ask; it changes what screening judged, so it
#: freezes with the criteria it tags. ``core_criteria`` names the inclusion
#: criteria whose absence from an abstract excludes, with the terms that search
#: confirms it: it changes who is excluded, so it freezes too. ``glossary`` says
#: what the criteria's terms mean to this review; it changes how every
#: criterion is read, so it freezes with them. So does ``prompt_overrides``,
#: the review's own wording for what the screeners look for.
PROTOCOL_FIELDS = frozenset({
    "title", "research_question", "inclusion_criteria", "exclusion_criteria",
    "fulltext_only_criteria", "core_criteria", "glossary", "prompt_overrides", "search_sources", "search_strategy",
})

#: How that question is executed — which evaluators screen, and when the reviewer
#: is asked. Editable on an approved review: these do not change what is being
#: asked, and refusing them meant the only way to point the agents at a different
#: model was to edit the state document by hand.
RUN_SETTINGS = frozenset({"review_mode", "human_required", "execution_policy", "fallback_models",
                          "extraction_form", "deliberation", "title_only_when_no_abstract",
                          "narrative_agents"}) | MODEL_SETTINGS

#: How many fallback models a review may name for the phase agent to recover with.
MAX_FALLBACK_MODELS = 5

#: The shape extraction collects into. ``fields`` is a flat list of values, which
#: describes any study and pools none. ``relational`` adds arms, outcomes and
#: results with their intervals, which is what a meta-analysis needs. Switching
#: it mid-review does not rewrite what was already collected: each entry records
#: the form it was collected against.
EXTRACTION_FORMS = ("fields", "relational", "targeted")

EXECUTION_MODES = ("automated", "human_in_loop", "step_by_step")


def apply_execution_policy(current: dict[str, Any] | None, payload: dict[str, Any]) -> dict[str, Any]:
    """Validate a submitted execution policy and return the one to store.

    Mode and checkpoints come from the reviewer; whether heuristic evaluators
    may stand in for models is a property of the deployment, not of this form,
    so it is carried over from what the review already had.
    """
    from kherad.domain.execution import CHECKPOINTS, DEFAULT_HUMAN_CHECKPOINTS
    if not isinstance(payload, dict):
        raise ValueError("execution_policy must be an object with mode and human_checkpoints")
    mode = str(payload.get("mode") or "").strip()
    if mode not in EXECUTION_MODES:
        raise ValueError(f"execution_policy.mode must be one of {list(EXECUTION_MODES)}")
    raw = payload.get("human_checkpoints")
    if raw is None:
        raw = [] if mode == "automated" else sorted(DEFAULT_HUMAN_CHECKPOINTS)
    if not isinstance(raw, list) or not all(isinstance(c, str) for c in raw):
        raise ValueError("`execution_policy.human_checkpoints` must be a list of approval point names")
    unknown = sorted(set(raw) - set(CHECKPOINTS))
    if unknown:
        raise ValueError(f"unknown approval point(s) {unknown}; choose from {list(CHECKPOINTS)}")
    if mode == "automated" and raw:
        raise ValueError("an automated review has no approval points for a reviewer; choose human_in_loop or step_by_step to keep them")
    checkpoints = [c for c in CHECKPOINTS if c in set(raw)]
    return {"mode": mode, "human_checkpoints": checkpoints,
            "allow_heuristic_evaluators": bool((current or {}).get("allow_heuristic_evaluators", False))}

REVIEW_MODES = frozenset({"after_screening", "per_record"})


def normalise_fulltext_only_criteria(value: Any, inclusion: Any, exclusion: Any) -> list[str]:
    """The criteria screening leaves to the full text, each one a criterion of this protocol.

    Refused rather than dropped when a tag names no criterion: a criterion
    reworded without its tag being moved would otherwise go back to being asked
    at screening with nobody having decided that. Stored as the criterion text
    the assessors are shown, once each.
    """
    from kherad.domain.eligibility import unmatched_fulltext_only
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("fulltext_only_criteria must be a list of criterion texts")
    unknown = unmatched_fulltext_only(value, inclusion or [], exclusion or [])
    if unknown:
        raise ValueError("fulltext_only_criteria names text that is not a criterion of this protocol: "
                         + "; ".join(unknown[:3]) + (" ..." if len(unknown) > 3 else ""))
    kept: list[str] = []
    for item in value:
        text = " ".join(item.split())
        if text and text not in kept:
            kept.append(text)
    return kept


def normalise_core_criteria(value: Any, inclusion: Any, exclusion: Any, fulltext_only: Any) -> list[dict[str, Any]]:
    """The core concepts as stored: ``[{"criterion", "terms", "reason"}]``, each checked.

    Each names an inclusion criterion of this protocol that screening asks (a
    criterion left to the full text is not judged there, so it cannot be
    absent there) and at least one term. The reason, when given, is the
    exclusion reason PRISMA reports for such a record; without one it reports
    "other" with the criterion's text.
    """
    from kherad.domain.eligibility import criterion_ids, structure_criteria

    def fold(text: Any) -> str:
        return " ".join(str(text or "").split())
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("core_criteria must be a list of {criterion, terms, reason}")
    structured = structure_criteria(inclusion or [], exclusion or [])
    asked = {text for key, text in criterion_ids(structured).items() if key.startswith("I")}
    deferred = {fold(item) for item in fulltext_only or []}
    kept: list[dict[str, Any]] = []
    for item in value:
        criterion = fold(item.get("criterion"))
        if criterion not in asked:
            raise ValueError(f"core_criteria names text that is not an inclusion criterion of this protocol: {criterion}")
        if criterion in deferred:
            raise ValueError(f"a criterion settled only by the full text cannot be core at screening: {criterion}")
        terms = item.get("terms")
        if isinstance(terms, str):
            terms = terms.split(",")
        if not isinstance(terms, list):
            raise ValueError(f"core_criteria terms must be a list of words: {criterion}")
        terms = list(dict.fromkeys(" ".join(str(term).split()) for term in terms if str(term).strip()))
        if not terms:
            raise ValueError(f"a core criterion needs at least one term to search the abstract for: {criterion}")
        reason = item.get("reason") or None
        if reason is not None and reason not in EXCLUSION_REASONS:
            raise ValueError(f"core_criteria reason must be one of {list(EXCLUSION_REASONS)}")
        if any(existing["criterion"] == criterion for existing in kept):
            raise ValueError(f"core_criteria names a criterion twice: {criterion}")
        kept.append({"criterion": criterion, "terms": terms, "reason": reason})
    return kept


def normalise_extraction_schema(value: Any) -> dict[str, Any]:
    """The fields to extract, in the one shape the extractor reads.

    Accepts the full form the protocol file uses, ``{"fields": [...]}``, or a
    bare list, because that is what a reviewer types. Names are kept in the
    order given: it is the order the evidence table is read in.

    Four names are load-bearing rather than descriptive. ``population``,
    ``outcome``, ``metric`` and ``time_horizon`` are the dimensions the
    synthesis groups on, so a schema without them can never produce a
    comparable group, whatever else it collects.
    """
    if isinstance(value, dict):
        fields = value.get("fields", [])
    elif isinstance(value, list):
        fields = value
    else:
        raise ValueError("extraction_schema must be a list of field names or {\"fields\": [...]}")
    if not isinstance(fields, list):
        raise ValueError("extraction_schema.fields must be a list of field names")
    cleaned: list[str] = []
    for field_name in fields:
        if not isinstance(field_name, str) or not field_name.strip():
            raise ValueError("every extraction field must be a non-empty name")
        name = field_name.strip()
        if name in cleaned:
            raise ValueError(f"extraction field named twice: {name}")
        cleaned.append(name)
    schema = dict(value) if isinstance(value, dict) else {}
    schema["fields"] = cleaned
    groups = normalise_field_groups(schema.get("groups"), cleaned)
    if groups:
        schema["groups"] = groups
    else:
        schema.pop("groups", None)
    definitions = normalise_field_definitions(schema.get("definitions"), cleaned, groups)
    if definitions:
        schema["definitions"] = definitions
    else:
        schema.pop("definitions", None)
    choices = normalise_field_choices(schema.get("choices"), cleaned, groups)
    if choices:
        schema["choices"] = choices
    else:
        schema.pop("choices", None)
    return schema


#: The most options one field may list. A codebook's longest lists are a few dozen; past
#: that the list is a vocabulary, and belongs in a definition.
FIELD_OPTIONS_MAX = 60


def normalise_field_choices(value: Any, fields: list[str], groups: dict[str, list[str]]) -> dict[str, list[str]]:
    """The values a field may take, for the fields a codebook closes: ``{field: [option, ...]}``.

    A reviewer's form asks "population group" with a list to pick from, and two
    extractions agree on such a field only when both picked from the same list. Free
    text never does: "febrile adult patients" and "Persons under investigation" are
    the same population and different strings. A field with options is coded -- given
    one of them, exactly as written here -- and the others stay as the report prints
    them. A group keeps at least one field without options, because a row is found by
    what the report states and only then coded.
    """
    if value in (None, {}):
        return {}
    if not isinstance(value, dict):
        raise ValueError("extraction_schema.choices must map a field name to the options it may take")
    kept: dict[str, list[str]] = {}
    for name, options in value.items():
        if name not in fields:
            raise ValueError(f"options are given for {name!r}, which the extraction schema does not ask for")
        if not isinstance(options, list) or len(options) < 2:
            raise ValueError(f"the field {name!r} must list at least two options")
        if len(options) > FIELD_OPTIONS_MAX:
            raise ValueError(f"the field {name!r} lists more than {FIELD_OPTIONS_MAX} options")
        cleaned = [" ".join(option.split()) if isinstance(option, str) else "" for option in options]
        if not all(cleaned):
            raise ValueError(f"every option of {name!r} must be non-empty text")
        if len({option.casefold() for option in cleaned}) != len(cleaned):
            raise ValueError(f"the field {name!r} lists an option twice")
        kept[name] = cleaned
    for group, members in groups.items():
        if all(name in kept for name in members):
            raise ValueError(f"every field of the group {group!r} has options; a row needs one field the report states")
    return kept


def normalise_field_groups(value: Any, fields: list[str]) -> dict[str, list[str]]:
    """The fields that repeat together, one row per instance: ``{group: [field, ...]}``.

    One value per field recorded one parameter of a paper that estimated six. A
    group says which fields describe one instance -- a parameter's type, value and
    interval -- and the extractor lists every instance as its own row. Each field
    is one the schema asks for, and belongs to one group at most, so a value is
    never read into two kinds of row.
    """
    if value in (None, {}):
        return {}
    if not isinstance(value, dict):
        raise ValueError("extraction_schema.groups must map a group name to the fields that repeat together")
    kept: dict[str, list[str]] = {}
    for group, members in value.items():
        if not isinstance(group, str) or not group.strip():
            raise ValueError("every extraction group must have a non-empty name")
        if group.strip() in fields:
            raise ValueError(f"the group {group!r} has the name of a field")
        if not isinstance(members, list) or not members:
            raise ValueError(f"the group {group!r} must list the fields it holds")
        for name in members:
            if name not in fields:
                raise ValueError(f"the group {group!r} names {name!r}, which the extraction schema does not ask for")
            if any(name in other for other in kept.values()):
                raise ValueError(f"the field {name!r} is in two groups")
        if len(set(members)) != len(members):
            raise ValueError(f"the group {group!r} names a field twice")
        kept[group.strip()] = list(members)
    return kept


#: The longest definition a field may carry; the same bound an outcome's has.
FIELD_DEFINITION_MAX = 1000


def normalise_field_definitions(value: Any, fields: list[str],
                                groups: dict[str, list[str]] | None = None) -> dict[str, str]:
    """What a field means, for the fields whose name alone does not say, and what one row of a group is.

    A name is all the extractor otherwise sees, and "Outbreak country" was filled
    with the country a study was done in. A definition says what the field holds
    and what it does not; it is sent with the field. Each names a field the schema
    asks for, so a definition cannot outlive its field unnoticed.

    A definition may name a group instead, and then says what counts as one row of
    it. That is a rule of the review and not of extraction: one review wants a
    fatality rate for every age band a paper tabulates, another wants the overall
    one and the range. Without it every instance is a row, and the Lassa extraction
    held twice the parameters PERG's reviewers recorded from the same papers.
    """
    if value in (None, {}):
        return {}
    if not isinstance(value, dict):
        raise ValueError("extraction_schema.definitions must map field names to what each field means")
    kept: dict[str, str] = {}
    for name, text in value.items():
        if name not in fields and name not in (groups or {}):
            raise ValueError(f"a definition is given for {name!r}, which the extraction schema does not ask for")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"the definition of {name!r} must be non-empty text")
        if len(text.strip()) > FIELD_DEFINITION_MAX:
            raise ValueError(f"the definition of {name!r} is longer than {FIELD_DEFINITION_MAX} characters")
        kept[name] = " ".join(text.split())
    return kept


def normalise_declared_metrics(value: Any) -> list[dict[str, Any]]:
    """The review's own metrics: what its studies report that the registry has no entry for.

    Each is ``{"name", "unit", "aliases", "higher_is_better", "lower", "upper"}``; only the
    name is required. A result is read as a declared metric when its metric is named by
    that name or an alias, exactly, and is grouped only with others in the same unit. No
    two declared metrics may share a name, since a result would then be either.
    """
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError("synthesis_strategy.metrics must be a list of metrics, each with a name")
    out: list[dict[str, Any]] = []
    taken: set[str] = set()
    for item in value:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str) or not item["name"].strip():
            raise ValueError("each declared metric needs a name")
        entry: dict[str, Any] = {"name": " ".join(item["name"].split())}
        aliases = item.get("aliases") or []
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"the other names of {entry['name']!r} must be a list")
        names = [entry["name"], *(" ".join(a.split()) for a in aliases if a.strip())]
        for name in names:
            key = re.sub(r"[_\s]+", " ", name.lower())
            if key in taken:
                raise ValueError(f"the metric name {name!r} is declared twice")
            taken.add(key)
        if names[1:]:
            entry["aliases"] = names[1:]
        if item.get("unit") not in (None, ""):
            if not isinstance(item["unit"], str):
                raise ValueError(f"the unit of {entry['name']!r} must be text")
            entry["unit"] = " ".join(item["unit"].split())
        if item.get("higher_is_better") is not None:
            if not isinstance(item["higher_is_better"], bool):
                raise ValueError(f"higher_is_better of {entry['name']!r} must be true or false")
            entry["higher_is_better"] = item["higher_is_better"]
        for bound in ("lower", "upper"):
            if item.get(bound) is not None:
                if isinstance(item[bound], bool) or not isinstance(item[bound], (int, float)):
                    raise ValueError(f"the {bound} bound of {entry['name']!r} must be a number")
                entry[bound] = float(item[bound])
        if "lower" in entry and "upper" in entry and entry["lower"] >= entry["upper"]:
            raise ValueError(f"the lower bound of {entry['name']!r} must be below its upper bound")
        out.append(entry)
    return out


def normalise_synthesis_strategy(value: Any) -> dict[str, Any]:
    """How the included studies may be combined, validated.

    ``allow_meta_analysis`` is off unless the protocol says otherwise, and that
    default is the point. Pooling is a claim that the studies estimate the same
    thing; it is the reviewer's to make, not a step that happens because the
    arithmetic is available.

    The rest say how, and each has the recommended default:

    * ``group_by`` -- dimensions a group must share beyond its outcome and
      metric (e.g. ``["time_horizon"]``). Default none.
    * ``subgroups`` -- characteristics a pooled group is split by, with a test
      for subgroup differences. Default ``["population"]``; the time point is
      never one, since every group is keyed by it (or by its outcome's window).
    * ``categories`` -- ``{dimension: [names]}``, the categories the reviewer
      wants outcomes (or any dimension) harmonised into.
    * ``category_definitions`` -- ``{dimension: {name: definition}}``, what a
      named category means, for the harmoniser that reads meaning. A comparison
      named "Drug 2 mg per day vs placebo" beside "Drug vs placebo in specific
      patient groups" cannot be told from a trial's "Drug vs placebo" by name.
    * ``same_categories`` -- ``{dimension: [[name, name, ...]]}``, categories
      named above that the reviewer says are one thing the review analyses
      under each name. A result placed under one is a candidate under each.
    * ``tau2_estimator`` -- ``REML`` (default), ``DL`` or ``PM``; ``hksj`` --
      the Hartung-Knapp-Sidik-Jonkman interval, on by default.
    * ``metrics`` -- the review's own metrics, for what its studies report that
      the registry has no entry for (``normalise_declared_metrics``).
    * ``min_studies`` -- at least 2; ``pool_prevalence_dependent`` -- pool
      accuracy, PPV, NPV, F1 and AUPRC, off by default.
    * ``pooled_field`` / ``pooled_outcome`` -- the value field of a flat
      extraction, and an outcome to restrict relational results to.
    * ``outcome_selection`` -- who decides which outcomes the synthesis is
      about: ``agent`` (the default) has a model choose them critically from
      the review's question and what the studies reported; ``reviewer`` uses
      ``outcomes``; ``all`` groups every outcome reported.
    * ``outcomes`` -- the outcomes the synthesis is about, each
      ``{"name", "definition", "aliases"}``. Declared, only they form synthesis
      groups; every other extracted result is listed apart as an additional
      finding with its reason, so the synthesis answers the question rather
      than tabulating everything a paper printed. An outcome may say its
      ``data_type``, dichotomous or continuous, which a targeted extraction needs.
    * ``analyses`` -- ``[{"outcome", "comparison"}]``, the analyses the protocol
      plans, each a declared outcome under a ``comparison`` category. A targeted
      extraction asks each report for these; without them, for every outcome
      under every comparison.
    """
    if not isinstance(value, dict):
        raise ValueError("synthesis_strategy must be an object")
    strategy = dict(value)
    for key in ("pooled_field", "pooled_outcome"):
        if key in strategy and strategy[key] is not None:
            if not isinstance(strategy[key], str) or not strategy[key].strip():
                raise ValueError(f"{key} must be a field name")
            strategy[key] = strategy[key].strip()
    if "metrics" in strategy:
        strategy["metrics"] = normalise_declared_metrics(strategy["metrics"])
        if not strategy["metrics"]:
            del strategy["metrics"]
    for key in ("allow_meta_analysis", "random_effects", "hksj", "pool_prevalence_dependent"):
        if key in strategy:
            if not isinstance(strategy[key], bool):
                raise ValueError(f"{key} must be true or false")
    for key in ("group_by", "subgroups"):
        if key in strategy and strategy[key] is not None:
            names = strategy[key]
            if not isinstance(names, list) or not all(isinstance(n, str) and n.strip() for n in names):
                raise ValueError(f"{key} must be a list of data item names")
            strategy[key] = list(dict.fromkeys(n.strip() for n in names))
    if "categories" in strategy and strategy["categories"] is not None:
        categories = strategy["categories"]
        if not isinstance(categories, dict) or not all(
                isinstance(names, list) and all(isinstance(n, str) and n.strip() for n in names)
                for names in categories.values()):
            raise ValueError("categories must map a data item to a list of category names")
        strategy["categories"] = {str(k): [n.strip() for n in names] for k, names in categories.items()}
    if strategy.get("category_definitions") is not None:
        strategy["category_definitions"] = _category_definitions(strategy["category_definitions"],
                                                                 strategy.get("categories") or {})
        if not strategy["category_definitions"]:
            del strategy["category_definitions"]
    if "outcomes" in strategy and strategy["outcomes"] is not None:
        strategy["outcomes"] = normalise_synthesis_outcomes(strategy["outcomes"])
    if strategy.get("analyses") is not None:
        strategy["analyses"] = _planned_analyses(strategy["analyses"], strategy)
        if not strategy["analyses"]:
            del strategy["analyses"]
    if strategy.get("same_categories") is not None:
        named = {**(strategy.get("categories") or {})}
        named["outcome"] = [*named.get("outcome", []), *(o["name"] for o in strategy.get("outcomes") or [])]
        strategy["same_categories"] = _same_categories(strategy["same_categories"], named)
        if not strategy["same_categories"]:
            del strategy["same_categories"]
    if "outcome_selection" in strategy:
        selection = str(strategy["outcome_selection"] or "").strip().lower()
        if selection not in OUTCOME_SELECTIONS:
            raise ValueError(f"outcome_selection must be one of {', '.join(OUTCOME_SELECTIONS)}")
        strategy["outcome_selection"] = selection
    if "tau2_estimator" in strategy:
        estimator = str(strategy["tau2_estimator"] or "").strip().upper()
        if estimator not in {"REML", "DL", "PM"}:
            raise ValueError("tau2_estimator must be REML, DL or PM")
        strategy["tau2_estimator"] = estimator
    if "min_studies" in strategy:
        if isinstance(strategy["min_studies"], bool) or not isinstance(strategy["min_studies"], int) \
                or strategy["min_studies"] < 2:
            raise ValueError("min_studies must be a whole number of at least 2")
    return strategy


def _planned_analyses(value: Any, strategy: dict[str, Any]) -> list[dict[str, str]]:
    """The analyses the protocol plans, each a declared outcome under a declared comparison, once each."""
    if not isinstance(value, list) or not all(isinstance(item, dict) for item in value):
        raise ValueError("analyses must be a list of {outcome, comparison}")
    outcomes = {str(o["name"]).lower(): str(o["name"]) for o in strategy.get("outcomes") or []}
    comparisons = (strategy.get("categories") or {}).get("comparison") or []
    found: dict[tuple[str, str], dict[str, str]] = {}
    for item in value:
        outcome, comparison = str(item.get("outcome") or "").strip(), str(item.get("comparison") or "").strip()
        if outcome.lower() not in outcomes:
            raise ValueError(f"analyses names the outcome {outcome!r}, which the strategy does not declare")
        if comparison not in comparisons:
            raise ValueError(f"analyses names the comparison {comparison!r}, which is not a category of 'comparison'")
        found.setdefault((outcome.lower(), comparison), {"outcome": outcomes[outcome.lower()], "comparison": comparison})
    return list(found.values())


#: Who decides which outcomes a synthesis is about; the first is the default.
OUTCOME_SELECTIONS = ("agent", "reviewer", "all")

#: Bounds on a declared synthesis outcome, so a pasted document cannot become one.
def _same_categories(value: Any, categories: dict[str, list[str]]) -> dict[str, list[list[str]]]:
    """The categories the reviewer declares one thing, each set of two or more names the strategy declares."""
    if not isinstance(value, dict) or not all(
            isinstance(sets, list) and all(isinstance(names, list) for names in sets) for sets in value.values()):
        raise ValueError("same_categories must map a data item to lists of category names that are one thing")
    found: dict[str, list[list[str]]] = {}
    for dimension, sets in value.items():
        for names in sets:
            if not all(isinstance(name, str) for name in names):
                raise ValueError("same_categories must name categories")
            unique = list(dict.fromkeys(name.strip() for name in names))
            for name in unique:
                if name not in (categories.get(str(dimension)) or []):
                    raise ValueError(f"same_categories names {name!r}, which is not a category of {dimension!r}")
            if len(unique) < 2:
                raise ValueError("same_categories needs two or more category names in each set")
            found.setdefault(str(dimension), []).append(unique)
    return found


def _category_definitions(value: Any, categories: dict[str, list[str]]) -> dict[str, dict[str, str]]:
    """What each named category means, kept only for categories the strategy names."""
    if not isinstance(value, dict) or not all(isinstance(entries, dict) for entries in value.values()):
        raise ValueError("category_definitions must map a data item to its categories' definitions")
    found: dict[str, dict[str, str]] = {}
    for dimension, entries in value.items():
        for name, text in entries.items():
            if str(name).strip() not in (categories.get(str(dimension)) or []):
                raise ValueError(f"category_definitions defines {name!r}, which is not a category of {dimension!r}")
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"the definition of {name!r} must be text")
            if len(text.strip()) > FIELD_DEFINITION_MAX:
                raise ValueError(f"the definition of {name!r} is longer than {FIELD_DEFINITION_MAX} characters")
            found.setdefault(str(dimension), {})[str(name).strip()] = " ".join(text.split())
    return found


OUTCOME_NAME_MAX, OUTCOME_DEFINITION_MAX, OUTCOME_ALIASES_MAX = 120, 1000, 20


def normalise_synthesis_outcomes(value: Any) -> list[dict[str, Any]]:
    """The outcomes a synthesis is about: a name each, with an optional definition, other names and time window.

    The time window (``domain.evidence.horizons.parse_time_window``) says which
    time points pool together: a range ("3 to <5 years") or "longest". With
    none, a group holds one time point exactly. The direction, "higher is
    better" or "higher is worse", says which way the outcome's scale runs; with
    none it is read from the outcome's own words where they say ("0 is no pain").
    The instruments, most preferred first, say which of a study's several
    measures of the outcome it contributes; with none they are read from the
    definition where it lists them ("preferentially ... from VAS/NRS/WOMAC").

    A bare string is a name. Names are unique regardless of case, since two
    outcomes that differ only in capitals would split one group in two.
    """
    if not isinstance(value, list):
        raise ValueError("synthesis_strategy.outcomes must be a list of outcomes")
    outcomes: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in value:
        entry = {"name": item} if isinstance(item, str) else item
        if not isinstance(entry, dict):
            raise ValueError("each synthesis outcome must be a name or an object with a name")
        name = str(entry.get("name") or "").strip()
        if not name or len(name) > OUTCOME_NAME_MAX:
            raise ValueError(f"each synthesis outcome needs a name of 1 to {OUTCOME_NAME_MAX} characters")
        if name.lower() in seen:
            raise ValueError(f"the synthesis outcome {name!r} is declared twice")
        seen.add(name.lower())
        definition = str(entry.get("definition") or "").strip()
        if len(definition) > OUTCOME_DEFINITION_MAX:
            raise ValueError(f"the definition of {name!r} is longer than {OUTCOME_DEFINITION_MAX} characters")
        aliases = entry.get("aliases") or []
        if isinstance(aliases, str):
            aliases = [a for a in aliases.split(";")]
        if not isinstance(aliases, list) or not all(isinstance(a, str) for a in aliases):
            raise ValueError(f"the other names of {name!r} must be a list of names")
        aliases = list(dict.fromkeys(a.strip() for a in aliases if a.strip() and len(a.strip()) <= OUTCOME_NAME_MAX))
        if len(aliases) > OUTCOME_ALIASES_MAX:
            raise ValueError(f"{name!r} has more than {OUTCOME_ALIASES_MAX} other names")
        entry_out = {"name": name, "definition": definition, "aliases": aliases}
        try:
            window = parse_time_window(entry.get("time_window"))
        except ValueError as error:
            raise ValueError(f"{name!r}: {error}") from None
        if window is not None:
            entry_out["time_window"] = window
        try:
            direction = explicit_direction(entry.get("direction"))
        except ValueError as error:
            raise ValueError(f"{name!r}: {error}") from None
        if direction is not None:
            entry_out["direction"] = direction
        instruments = entry.get("instruments") or []
        if isinstance(instruments, str):
            instruments = instruments.split(",")
        if not isinstance(instruments, list) or not all(isinstance(i, str) for i in instruments):
            raise ValueError(f"the instruments of {name!r} must be a list of names, most preferred first")
        instruments = list(dict.fromkeys(i.strip() for i in instruments if i.strip()))
        if any(len(i) > OUTCOME_NAME_MAX for i in instruments) or len(instruments) > OUTCOME_ALIASES_MAX:
            raise ValueError(f"{name!r} lists more than {OUTCOME_ALIASES_MAX} instruments, or one with too long a name")
        if instruments:
            entry_out["instruments"] = instruments
        data_type = str(entry.get("data_type") or "").strip().lower()
        if data_type:
            if data_type not in DATA_TYPES:
                raise ValueError(f"the data type of {name!r} must be one of {', '.join(DATA_TYPES)}")
            entry_out["data_type"] = data_type
        outcomes.append(entry_out)
    return outcomes


def align_risk_of_bias_adjudication(config: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """One answer to "does a person adjudicate risk of bias", whichever control set it last.

    Two controls say it: the execution policy's checkpoint list (run settings)
    and ``risk_of_bias_policy.human_adjudication`` (the protocol form), and
    :meth:`ExecutionPolicy.from_config` folds the second into the first. Left
    apart they disagreed: adjudication switched on once put ``risk_bias`` back
    into the checkpoints every time the reviewer saved a list without it, and
    the untick never held.

    * Saving the checkpoint list decides it: ``human_adjudication`` goes back to
      "follow the execution mode", so the list is the whole answer.
    * Saving the protocol with adjudication on or off moves ``risk_bias`` into
      or out of the list, so the run settings show what the protocol now says.
      A fully automated review has no checkpoints to move it into.

    Both in one payload: the checkpoint list wins, as the more specific control.
    """
    from kherad.domain.state.policy import CHECKPOINTS
    rob = config.get("risk_of_bias_policy")
    if "execution_policy" in payload:
        if isinstance(rob, dict) and rob.get("human_adjudication") is not None:
            config["risk_of_bias_policy"] = {**rob, "human_adjudication": None}
        return config
    policy = config.get("execution_policy")
    adjudication = rob.get("human_adjudication") if isinstance(rob, dict) else None
    if "risk_of_bias_policy" in payload and adjudication is not None and isinstance(policy, dict) \
            and policy.get("mode") != "automated":
        listed = {c for c in policy.get("human_checkpoints") or [] if c != "risk_bias"} | (
            {"risk_bias"} if adjudication else set())
        config["execution_policy"] = {**policy, "human_checkpoints": [c for c in CHECKPOINTS if c in listed]}
    return config


def normalise_risk_of_bias_policy(value: Any) -> dict[str, Any]:
    """Which instruments this review assesses risk of bias with, and by whom.

    Named ``risk_of_bias_policy`` in the protocol, beside ``screening_policy``
    and ``execution_policy``: ``risk_of_bias`` is the state collection holding
    the assessments themselves, and one string meaning both the settings and
    the results is the kind of collision the state-key guard exists to catch.

    Chosen in the protocol rather than at a checkpoint halfway through. The
    instrument decides which domains a report is judged on, so it is a
    methodological commitment that belongs with the criteria and the search,
    where it is stated once, reviewed, and cited in the write-up. Discovering
    it as a question about report four is how a study ends up assessed against
    domains nobody chose for it.

    ``frameworks`` is a list because one review can include several designs.
    ``default`` answers a design the instruments do not decide between, and
    without one that report goes to a reviewer. ``human_adjudication`` says
    whether uncertain domains are brought to a person; leaving it unset follows
    the review's execution mode.
    """
    from kherad.agents.risk_bias import FRAMEWORKS_BY_NAME, REVIEW_CHECKLIST

    if not isinstance(value, dict):
        raise ValueError("risk_of_bias must be an object")
    block = dict(value)
    # The review's own checklist: a name and the domains each study is judged on. With one
    # written, its name may be selected like any instrument's.
    checklist = block.pop("checklist", None)
    if checklist:
        if not isinstance(checklist, dict) or not isinstance(checklist.get("domains"), list):
            raise ValueError("risk_of_bias.checklist must have a name and a list of domains")
        domains = list(dict.fromkeys(" ".join(str(d).split()) for d in checklist["domains"] if str(d).strip()))
        if not 2 <= len(domains) <= 12:
            raise ValueError("a review's checklist needs between 2 and 12 domains")
        block["checklist"] = {"name": " ".join(str(checklist.get("name") or "Review checklist").split()), "domains": domains,
                              **({"summary": " ".join(str(checklist["summary"]).split())} if checklist.get("summary") else {})}
    known = {*FRAMEWORKS_BY_NAME, *([REVIEW_CHECKLIST] if block.get("checklist") else [])}
    names = block.get("frameworks", [])
    if isinstance(names, str):
        names = [names]
    if not isinstance(names, list):
        raise ValueError("risk_of_bias.frameworks must be a list of framework names")
    chosen: list[str] = []
    for name in names:
        if name not in known:
            raise ValueError(f"unknown risk-of-bias framework: {name!r}")
        if name not in chosen:
            chosen.append(name)
    if block.get("checklist") and not chosen:
        chosen = [REVIEW_CHECKLIST]     # a review that wrote a checklist and selected nothing uses it
    block["frameworks"] = chosen
    fallback = block.get("default")
    if fallback is not None:
        if fallback not in known:
            raise ValueError(f"unknown risk-of-bias framework: {fallback!r}")
        if chosen and fallback not in chosen:
            raise ValueError(f"the default {fallback!r} is not one of the frameworks this review declared")
    if "human_adjudication" in block and block["human_adjudication"] is not None:
        if not isinstance(block["human_adjudication"], bool):
            raise ValueError("risk_of_bias.human_adjudication must be true or false")
    # A review none of the instruments was built for says so, with its reason, rather
    # than have each report forced into one. It cannot also name instruments.
    reason = block.pop("not_assessed", None)
    if reason is not None and not isinstance(reason, str):
        raise ValueError("risk_of_bias.not_assessed must be the reason, in words")
    if reason and reason.strip():
        if chosen or fallback:
            raise ValueError("risk of bias cannot be both not assessed and assessed with an instrument; "
                             "clear the instruments or the reason")
        block["not_assessed"] = " ".join(reason.split())
    return block


def _apply_fallback_models(policy: dict[str, Any], value: Any) -> None:
    """Models the phase agent may move a failing evaluator slot to, beside the review's own roles."""
    if value is None or value == []:
        policy.pop("fallback_models", None)
        return
    if (not isinstance(value, list) or len(value) > MAX_FALLBACK_MODELS
            or not all(isinstance(m, str) and m.strip() for m in value)):
        raise ValueError(f"fallback_models must be a list of up to {MAX_FALLBACK_MODELS} model names, or null")
    policy["fallback_models"] = list(dict.fromkeys(normalise_ref(m) for m in value))


def apply_run_settings(policy: dict[str, Any], payload: dict[str, Any]) -> dict[str, Any]:
    """Validate the run settings named in ``payload`` and return the new policy."""
    policy = dict(policy)
    if "models" in payload and payload["models"] is None:
        # Every screening slot on the review default.
        policy.pop("models", None)
    elif "models" in payload:
        models = payload["models"]
        if (not isinstance(models, list) or len(models) != 3
                or not all(isinstance(m, str) and m.strip() for m in models)):
            raise ValueError("models must be exactly three model names (repeat one to reuse it)")
        policy["models"] = [normalise_ref(m) for m in models]
    if "review_mode" in payload:
        if payload["review_mode"] not in REVIEW_MODES:
            raise ValueError(f"review_mode must be one of {sorted(REVIEW_MODES)}")
        policy["review_mode"] = payload["review_mode"]
    if "human_required" in payload:
        policy["human_required"] = bool(payload["human_required"])
    # Whether disagreeing evaluators read each other and reconsider, at both
    # screening and full text; and whether a record with no abstract is assessed
    # on its title rather than left uncertain. Both are how the assessment is
    # made, not what it asks, so they stay editable while the review runs.
    # And whether agents write the paragraphs of the results they may (a writer, a
    # reviewer, a revision), or the narrative is left as the software words it.
    for flag in ("deliberation", "title_only_when_no_abstract", "narrative_agents"):
        if flag in payload:
            policy[flag] = bool(payload[flag])
    # Per-aspect models. Absent or null means "the same as screening": one model
    # for every aspect is the default, and each aspect can be pointed elsewhere.
    if "eligibility_models" in payload:
        value = payload["eligibility_models"]
        if value is None:
            policy.pop("eligibility_models", None)
        elif (not isinstance(value, list) or len(value) != 3
              or not all(isinstance(m, str) and m.strip() for m in value)):
            raise ValueError("eligibility_models must be exactly three model names, or null to use the screening models")
        else:
            policy["eligibility_models"] = [normalise_ref(m) for m in value]
    if "fallback_models" in payload:
        _apply_fallback_models(policy, payload["fallback_models"])
    if "extraction_form" in payload:
        form = str(payload["extraction_form"] or "relational").strip().lower()
        if form not in EXTRACTION_FORMS:
            raise ValueError(f"extraction_form must be one of {list(EXTRACTION_FORMS)}")
        policy["extraction_form"] = form
    # A model is ``provider:model`` for a hosted provider and a bare name for
    # this workspace's endpoint (domain/model_slots.py). The review default is
    # what every unset role runs on; the planner has no default -- unset, the
    # deployment's planner (or none) supervises.
    for key in ("default_model", "extraction_model", "risk_bias_model", "risk_bias_second_model", "synthesis_model",
                "search_model", "planner_model"):
        if key in payload:
            value = payload[key]
            if value is None or (isinstance(value, str) and not value.strip()):
                policy.pop(key, None)
            elif not isinstance(value, str):
                raise ValueError(f"{key} must be a model name, or null to use the review's default model")
            else:
                policy[key] = normalise_ref(value)
    return policy

APPROVAL_GATES = {
    Gate.APPROVE_CRITERIA, Gate.SEARCH_COMPLETE, Gate.SEARCH_SUFFICIENCY_ESCALATION, Gate.SCREENING_COMPLETE,
    Gate.FULLTEXT_EXTRACTION_COMPLETE, Gate.RISK_OF_BIAS_COMPLETE, Gate.SYNTHESIS_COMPLETE, Gate.REPORT_COMPLETE,
    Gate.COMPLETE_REVIEW, Gate.PLANNER_ESCALATION,
}


def validate_screening_decision(decision: str, reason: str | None, *, phase: str = "screening") -> None:
    # Neither phase takes "uncertain" from a person. Title/abstract screening is
    # over-inclusive by design, and full text is where eligibility is decided:
    # nothing after it revisits a report, so a decision there is final.
    screening = phase == "screening"
    allowed = {"include", "exclude"} if screening else {"include", "exclude", "not_retrieved"}
    if decision not in allowed:
        raise ValueError("decision must be include or exclude"
                         + ("" if screening else " -- full-text review is the final decision, so it cannot be "
                            "uncertain -- or not_retrieved for a report with no full text"))
    if decision == "not_retrieved":
        return
    if decision == "exclude" and reason not in EXCLUSION_REASONS:
        raise ValueError("exclude decisions require a standardized exclusion reason")
    if decision == "include" and reason is not None:
        raise ValueError("include decisions cannot contain an exclusion reason")


def validate_full_text_decision(decision: str, entry: dict[str, Any]) -> None:
    """A report is judged at full text only when its full text was read.

    Without it the one outcome is "not retrieved", which PRISMA counts apart
    from exclusions; with it, "not retrieved" would be untrue.
    """
    readable = entry.get("full_text_available") is not False
    if not readable and decision != "not_retrieved":
        raise ValueError("this report's full text was not retrieved, so it cannot be included or excluded; "
                         "record it as not retrieved, or add the file to the review and retry retrieval")
    if readable and decision == "not_retrieved":
        raise ValueError("this report's full text was retrieved; assess it as include or exclude")


#: Phase-completion gates and the state collection whose decisions they assert.
PHASE_COMPLETION_GATES = {
    Gate.SCREENING_COMPLETE: Phase.SCREENING.collection,
    Gate.FULLTEXT_EXTRACTION_COMPLETE: Phase.ELIGIBILITY.collection,
}


def undecided_records(state: dict[str, Any], collection: str) -> list[str]:
    """Records in ``collection`` with no decision of record, ignoring withdrawn ones.

    A reviewer's decision is what this normally means. Where the protocol has
    explicitly authorised screening without a reviewer, the automated decision
    counts too — otherwise the phase-completion gate refuses a phase that the
    PRISMA counts already consider complete, and the review deadlocks with no way
    forward. The same accessor decides both, so the gate and the counts can never
    disagree about whether a record has been decided.
    """
    from kherad.domain.derivations import final_decision
    return sorted(
        key for key, item in (state.get(collection) or {}).items()
        if not item.get("withdrawn") and not final_decision(item, state).get("decision")
    )


def pending_screening_items(state: dict[str, Any], phase: str = "screening") -> list[dict[str, Any]]:
    items = []
    decided = decision_phase(phase)
    source = state.get(decided.collection, {})
    from kherad.domain.execution import decision_of_record
    for record_id, review in source.items():
        if review.get("withdrawn"):
            continue
        final = decision_of_record(review, state, decided.stage)
        if not final:
            record = (state.get(StateKey.RECORDS) or {}).get(record_id, {})
            # Undecided by the derivation's own reading, and said so, so the page
            # never has to fall back to the raw fields to find out.
            item = {"record_id": record_id, "record": record, "review": review, "decision_of_record": None}
            if decided is Phase.ELIGIBILITY:
                entry = ((state.get(Phase.RETRIEVAL.collection) or {}) or {}).get(record_id) or {}
                item["retrieval"] = {"available": bool(entry.get("available")),
                                     "verified": bool(entry.get("verified")),
                                     "verification": entry.get("verification"),
                                     "source": entry.get("source")}
            items.append(item)
    return items


def _phase_for_target(target: str | None) -> str:
    return "eligibility" if target == "fulltext_eligibility" else "screening"
