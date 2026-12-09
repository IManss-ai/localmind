"""Load and validate the LocalMind config file.

One YAML file drives the prototype: Ollama hosts, the model registry, the
queue directory, and the prompts. Nothing secret lives here. A bad config
fails fast with a plain message instead of failing halfway through a run.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import yaml


@dataclass
class OllamaSettings:
    hosts: list
    timeout_seconds: int = 180
    retries: int = 2
    retry_backoff_seconds: float = 5.0


@dataclass
class ModelEntry:
    model: str
    temperature: float = 0.2
    num_ctx: int = 8192


@dataclass
class Config:
    ollama: OllamaSettings
    default_model: str
    registry: dict
    queue_dir: str
    prompts: dict
    source_path: str = ""

    def prompt_for(self, kind):
        """Prompt text for a task kind. Empty string when the kind has none."""
        return self.prompts.get(kind, "")


def _require(mapping, key, where):
    if key not in mapping or mapping[key] is None:
        raise ValueError("config %s is missing required key %r" % (where, key))
    return mapping[key]


def load_config(path):
    """Read a YAML config file and return a Config. Raises ValueError on
    anything malformed, FileNotFoundError when the file is absent."""
    if not os.path.exists(path):
        raise FileNotFoundError("config file not found: %s" % path)
    with open(path, encoding="utf-8") as handle:
        try:
            raw = yaml.safe_load(handle)
        except yaml.YAMLError as err:
            raise ValueError("config %s has bad YAML: %s" % (path, err)) from err
    if not isinstance(raw, dict):
        raise ValueError("config %s must be a YAML mapping" % path)

    ollama_raw = _require(raw, "ollama", path)
    hosts = _require(ollama_raw, "hosts", "ollama")
    if not isinstance(hosts, list) or not hosts or not all(
        isinstance(h, str) for h in hosts
    ):
        raise ValueError("config ollama.hosts must be a non-empty list of strings")

    models_raw = _require(raw, "models", path)
    default_model = _require(models_raw, "default", "models")
    registry_raw = _require(models_raw, "registry", "models")
    if not isinstance(registry_raw, dict) or not registry_raw:
        raise ValueError("config models.registry must be a non-empty mapping")

    registry = {}
    for kind, entry in registry_raw.items():
        if not isinstance(entry, dict) or "model" not in entry:
            raise ValueError(
                "config models.registry.%s needs a model name" % kind
            )
        registry[kind] = ModelEntry(
            model=entry["model"],
            temperature=float(entry.get("temperature", 0.2)),
            num_ctx=int(entry.get("num_ctx", 8192)),
        )

    queue_raw = raw.get("queue") or {}
    queue_dir = queue_raw.get("dir", "runs")

    prompts = raw.get("prompts") or {}
    if not isinstance(prompts, dict):
        raise ValueError("config prompts must be a mapping")

    config = Config(
        ollama=OllamaSettings(
            hosts=hosts,
            timeout_seconds=int(ollama_raw.get("timeout_seconds", 180)),
            retries=int(ollama_raw.get("retries", 2)),
            retry_backoff_seconds=float(
                ollama_raw.get("retry_backoff_seconds", 5.0)
            ),
        ),
        default_model=default_model,
        registry=registry,
        queue_dir=queue_dir,
        prompts=prompts,
        source_path=os.path.abspath(path),
    )
    return config


def resolve_queue_dir(config):
    """Queue directory as an absolute path. A relative dir in the config
    resolves against the folder the config file lives in."""
    if os.path.isabs(config.queue_dir):
        return config.queue_dir
    base = os.path.dirname(config.source_path) if config.source_path else os.getcwd()
    return os.path.join(base, config.queue_dir)
