"""Reads ``defaults.yaml`` once and refuses it, by name, when it is not a valid configuration."""
from __future__ import annotations

import functools
from pathlib import Path

import yaml
from pydantic import ValidationError

from kherad.infrastructure.config.models import Config, secret_shaped

DEFAULTS = Path(__file__).resolve().with_name("defaults.yaml")


class ConfigError(ValueError):
    """The configuration, or a value the environment gives for it, cannot be used.

    A ``ValueError``, so what already caught a bad number still does; the
    message names the file and key, or the variable, that is wrong.
    """


def parse(text: str, source: str = "defaults.yaml") -> Config:
    """The configuration ``text`` describes. Every problem is reported with where it is."""
    found = secret_shaped(text)
    if found:
        raise ConfigError(f"{source} contains what looks like a credential ({found[:6]}...): "
                          "a secret lives in the environment, and the file names its variable")
    try:
        document = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"{source} is not valid YAML: {exc}") from exc
    if not isinstance(document, dict):
        raise ConfigError(f"{source} is not a mapping of sections")
    try:
        return Config.model_validate(document)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(part) for part in error['loc']) or 'the file'}: {error['msg']}"
                             for error in exc.errors())
        raise ConfigError(f"{source} is not a valid configuration -- {problems}") from exc


@functools.cache
def config() -> Config:
    """The package's configuration: validated once, the same object for every caller."""
    return parse(DEFAULTS.read_text(encoding="utf-8"), DEFAULTS.name)
