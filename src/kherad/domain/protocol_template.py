"""A review's question, criteria and search, saved to start another review from.

A template carries what a protocol asks and how its search is written, and
nothing a review has done: no records, no decisions, no run settings. The new
review runs its own search and approves its own criteria; the template only
spares someone retyping them, and says where they came from.

Pure rules, no I/O: the application layer reads the file and records the event.
"""
from __future__ import annotations

from typing import Any

KIND = "kherad.protocol_template"
SCHEMA_VERSION = 1

#: What the criteria gate approves, and so what freezes once it does. Must match
#: ``application.policy.PROTOCOL_FIELDS``; a test holds the two together.
PROTOCOL_FIELDS = ("title", "research_question", "inclusion_criteria", "exclusion_criteria",
                   "fulltext_only_criteria", "core_criteria", "glossary", "prompt_overrides", "search_sources",
                   "search_strategy")
#: The rest of the question as the protocol states it, and how the search is capped.
DESCRIPTIVE_FIELDS = ("study_designs", "population", "intervention", "comparator", "outcomes",
                      "search_policy")
TEMPLATE_FIELDS = PROTOCOL_FIELDS + DESCRIPTIVE_FIELDS

_LISTS = ("inclusion_criteria", "exclusion_criteria", "fulltext_only_criteria", "glossary", "search_sources",
          "study_designs", "outcomes")
_TEXTS = ("title", "research_question", "population", "intervention", "comparator")
_OBJECTS = ("search_strategy", "search_policy", "prompt_overrides")
_RECORDS = ("core_criteria",)
MAX_ITEMS = 200
MAX_TEXT = 20000


def export_template(config: dict[str, Any], *, review_id: str, version: Any, exported_at: str,
                    exported_by: str | None, app_version: str | None) -> dict[str, Any]:
    protocol = {key: config[key] for key in TEMPLATE_FIELDS if config.get(key) not in (None, "", [], {})}
    return {"kind": KIND, "schema_version": SCHEMA_VERSION, "protocol": protocol,
            "source": {"review_id": review_id, "configuration_version": version,
                       "exported_at": exported_at, "exported_by": exported_by, "app_version": app_version}}


def read_template(document: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The protocol fields and the source a template names, or ValueError saying what is wrong.

    Strict on purpose: a field this version does not know is refused rather than
    dropped, because silently losing part of a protocol is worse than asking
    someone to look at the file.
    """
    if not isinstance(document, dict) or document.get("kind") != KIND:
        raise ValueError("this is not a protocol template (expected \"kind\": \"%s\")" % KIND)
    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported template schema version {document.get('schema_version')!r}; "
                         f"this workspace reads version {SCHEMA_VERSION}")
    protocol = document.get("protocol")
    if not isinstance(protocol, dict):
        raise ValueError("the template has no protocol object")
    unknown = sorted(set(protocol) - set(TEMPLATE_FIELDS))
    if unknown:
        raise ValueError(f"the template has fields this workspace does not know: {', '.join(unknown)}")
    problems = [problem for key, value in protocol.items() for problem in _check(key, value)]
    question = protocol.get("research_question")
    if not isinstance(question, str) or not question.strip():
        problems.append("research_question is missing or empty")
    if not protocol.get("search_sources"):
        problems.append("search_sources must name at least one database")
    if problems:
        raise ValueError("the template cannot be used: " + "; ".join(problems))
    source = document.get("source") if isinstance(document.get("source"), dict) else {}
    return ({key: _clean(key, value) for key, value in protocol.items()},
            {key: source.get(key) for key in ("review_id", "configuration_version", "exported_at",
                                              "exported_by", "app_version")})


def _check(key: str, value: Any) -> list[str]:
    if key in _TEXTS:
        if value is not None and not isinstance(value, str):
            return [f"{key} must be text"]
        if isinstance(value, str) and len(value) > MAX_TEXT:
            return [f"{key} is longer than {MAX_TEXT} characters"]
    if key in _LISTS:
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            return [f"{key} must be a list of text"]
        if len(value) > MAX_ITEMS or any(len(item) > MAX_TEXT for item in value):
            return [f"{key} is too long"]
    if key in _RECORDS and (not isinstance(value, list) or not all(isinstance(item, dict) for item in value)
                            or len(value) > MAX_ITEMS):
        return [f"{key} must be a list of objects"]
    if key in _OBJECTS and not isinstance(value, dict):
        return [f"{key} must be an object"]
    if key == "search_strategy":
        queries = value.get("database_queries", {})
        if not isinstance(queries, dict) or not all(
                isinstance(k, str) and isinstance(v, str) for k, v in queries.items()):
            return ["search_strategy.database_queries must map each database to its query text"]
    return []


def _clean(key: str, value: Any) -> Any:
    if key in _LISTS:
        return [item.strip() for item in value if item.strip()]
    if key in _TEXTS and isinstance(value, str):
        return value.strip()
    return value
