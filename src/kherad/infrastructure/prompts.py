"""The prompts the models are sent, read from ``<name>.prompt.yaml`` files beside the code that sends them.

Prompts are text, and text a methodologist should be able to read, review and
diff without reading Python. The code keeps what is code: which pieces go in
what order, and the parts built per record (the protocol, the criteria an
answer left out). Everything a model is *told* is in a file.

**One file per prompt, in the directory of the component that sends it**:
``agents/screening/screening.prompt.yaml`` for the screeners,
``agents/fulltext/document_details.prompt.yaml`` for the document-details
reader, ``application/agentic/phase_agent.prompt.yaml`` for the phase agents.
The file's name is the prompt's name. A prompt is the unit provenance names,
so it carries a version, and its pieces are the text::

    # Comments say why a piece reads as it does; the model never sees them.
    version: screening-criteria-v3
    pieces:
      title_only: >-
        This record has NO ABSTRACT: judge the criteria on the title alone
        and quote from the title.
      question: "Review question: {{question}}"

A piece is a YAML string. Written folded (``>-``) its lines are joined with
single spaces, so a long sentence can be wrapped for reading, and a blank line
is a line break in what the model is sent; written literal (``|-``) its line
breaks are kept as they are. ``{{name}}`` is a placeholder the caller fills:
one left unfilled, or one filled that the piece does not have, is an error,
never a silent gap in a prompt.

**One way in.** ``prompts("<name>")`` is the only reader, here and in every
component; a prompt's name is unique across the package, and a module reads
only the prompts of its own directory. Text another directory needs is
imported from the module that owns it (``infrastructure.llm.UNTRUSTED_RULE``),
never read a second time. ``tests/architecture/test_prompt_files.py`` holds all of this.
"""
from __future__ import annotations

import functools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SUFFIX = ".prompt.yaml"
_PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")
_NAME = re.compile(r"[a-z][a-z0-9_]*")


@dataclass(frozen=True)
class Prompt:
    name: str
    version: str
    pieces: dict[str, str]
    #: The file it was read from, as a path inside the package.
    source: str = ""

    def text(self, piece: str, **values: str) -> str:
        """One piece, its placeholders filled from ``values``."""
        if piece not in self.pieces:
            raise KeyError(f"{self.source or self.name + SUFFIX} has no piece {piece!r}")
        return fill(self.pieces[piece], f"{self.name}.{piece}", **values)


def fill(template: str, where: str, **values: str) -> str:
    wanted = set(_PLACEHOLDER.findall(template))
    if wanted != set(values):
        raise KeyError(f"{where} takes {sorted(wanted) or 'no placeholders'}, was given {sorted(values) or 'none'}")
    return _PLACEHOLDER.sub(lambda m: str(values[m.group(1)]), template)


class _Strict(yaml.SafeLoader):
    """YAML as written: a key given twice is an error, not the second one winning."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ValueError(f"{key!r} is given twice (line {key_node.start_mark.line + 1})")
            seen.add(key)
        return super().construct_mapping(node, deep)


def parse(name: str, text: str, source: str = "") -> Prompt:
    """The prompt one file holds. ``source`` names the file in what is raised."""
    where = source or name + SUFFIX
    if not _NAME.fullmatch(name):
        raise ValueError(f"{where}: a prompt file is named in lower_snake_case")
    try:
        document = yaml.load(text, Loader=_Strict)  # noqa: S506 -- _Strict is a SafeLoader
    except (yaml.YAMLError, ValueError) as exc:
        raise ValueError(f"{where}: {exc}") from exc
    if not isinstance(document, dict) or set(document) != {"version", "pieces"}:
        raise ValueError(f"{where}: a prompt file has exactly 'version' and 'pieces'")
    version, pieces = document["version"], document["pieces"]
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"{where} has no version: provenance names a prompt by it")
    if not isinstance(pieces, dict) or not pieces:
        raise ValueError(f"{where} has no pieces")
    for piece, wording in pieces.items():
        if not isinstance(piece, str) or not _NAME.fullmatch(piece):
            raise ValueError(f"{where}: the piece {piece!r} needs a name in lower_snake_case")
        if not isinstance(wording, str) or not wording.strip():
            raise ValueError(f"{where}: the piece {piece!r} is not text")
    return Prompt(name, version.strip(), dict(pieces), source)


def prompt_files() -> list[Path]:
    """Every prompt file in the package, in a stable order."""
    return sorted(PACKAGE_ROOT.rglob("*" + SUFFIX))


@functools.cache
def all_prompts() -> dict[str, Prompt]:
    """Every prompt in the package by name, read once per process."""
    found: dict[str, Prompt] = {}
    for path in prompt_files():
        source = path.relative_to(PACKAGE_ROOT).as_posix()
        name = path.name.removesuffix(SUFFIX)
        if name in found:
            raise ValueError(f"two prompts are named {name!r}: {found[name].source} and {source}")
        found[name] = parse(name, path.read_text(encoding="utf-8"), source)
    return found


def prompts(name: str) -> Prompt:
    """The prompt ``name``, from ``<name>.prompt.yaml`` in the directory that owns it."""
    try:
        return all_prompts()[name]
    except KeyError:
        raise KeyError(f"there is no {name}{SUFFIX}; the prompts are: {', '.join(sorted(all_prompts()))}") from None


def piece(key: str) -> str:
    """The text of ``<prompt>.<piece>``, for showing a piece outside the component that sends it."""
    name, _, wanted = key.partition(".")
    return prompts(name).text(wanted)
