"""Load and validate the LocalMind config file.

One YAML file drives the prototype: Ollama hosts, the model registry with
candidate models per task kind, router learning weights, the optional cloud
fallback lane, the queue directory, and the prompts. Nothing secret lives
here. The cloud lane names an environment variable that holds the key. A
literal key in the config is rejected. A bad config fails fast with a plain
message instead of failing halfway through a run.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import yaml

_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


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
    # Full ordered candidate list for this kind, primary first. Each item is
    # a ModelEntry. Empty only for a bare candidate item itself.
    candidates: list = field(default_factory=list)

    def all_candidates(self):
        """Candidate entries in config order, primary first."""
        if self.candidates:
            return list(self.candidates)
        return [ModelEntry(self.model, self.temperature, self.num_ctx)]


@dataclass
class RouterSettings:
    """Weights for the router learning score. See router.py for the math."""

    prior_weight: float = 2.0
    clean_approve_points: float = 1.0
    edited_approve_points: float = 0.5
    reject_points: float = -1.0


@dataclass
class CloudSettings:
    """Optional cloud fallback lane. Off unless enabled is true."""

    enabled: bool = False
    base_url: str = ""
    model: str = ""
    api_key_env: str = ""
    timeout_seconds: int = 60
    retries: int = 1
    retry_backoff_seconds: float = 2.0


@dataclass
class Config:
    ollama: OllamaSettings
    default_model: str
    registry: dict
    queue_dir: str
    prompts: dict
    source_path: str = ""
    router: RouterSettings = field(default_factory=RouterSettings)
    cloud: CloudSettings = field(default_factory=CloudSettings)

    def prompt_for(self, kind):
        """Prompt text for a task kind. Empty string when the kind has none."""
        return self.prompts.get(kind, "")


def _require(mapping, key, where):
    if key not in mapping or mapping[key] is None:
        raise ValueError("config %s is missing required key %r" % (where, key))
    return mapping[key]


def _parse_candidates(kind, entry, primary):
    """Ordered candidate list for one registry entry, primary first.

    A candidate is either a model name string, which inherits the entry
    temperature and context size, or a mapping with model and optional
    temperature and num_ctx. Duplicate model names keep the first entry.
    """
    raw = entry.get("candidates")
    candidates = [ModelEntry(primary.model, primary.temperature,
                             primary.num_ctx)]
    if raw is None:
        return candidates
    if not isinstance(raw, list) or not raw:
        raise ValueError(
            "config models.registry.%s.candidates must be a non-empty list"
            % kind)
    seen = {primary.model}
    for item in raw:
        if isinstance(item, str):
            candidate = ModelEntry(item, primary.temperature,
                                   primary.num_ctx)
        elif isinstance(item, dict) and item.get("model"):
            candidate = ModelEntry(
                model=item["model"],
                temperature=float(item.get("temperature",
                                           primary.temperature)),
                num_ctx=int(item.get("num_ctx", primary.num_ctx)),
            )
        else:
            raise ValueError(
                "config models.registry.%s.candidates items need a model "
                "name" % kind)
        if not isinstance(candidate.model, str) or not candidate.model:
            raise ValueError(
                "config models.registry.%s.candidates items need a model "
                "name" % kind)
        if candidate.model in seen:
            continue
        seen.add(candidate.model)
        candidates.append(candidate)
    return candidates


def _parse_router(raw):
    router_raw = raw.get("router") or {}
    if not isinstance(router_raw, dict):
        raise ValueError("config router must be a mapping")
    settings = RouterSettings(
        prior_weight=float(router_raw.get("prior_weight", 2.0)),
        clean_approve_points=float(
            router_raw.get("clean_approve_points", 1.0)),
        edited_approve_points=float(
            router_raw.get("edited_approve_points", 0.5)),
        reject_points=float(router_raw.get("reject_points", -1.0)),
    )
    if settings.prior_weight <= 0:
        raise ValueError("config router.prior_weight must be above 0")
    if not (settings.reject_points < settings.edited_approve_points
            < settings.clean_approve_points):
        raise ValueError(
            "config router points must satisfy reject below edited below "
            "clean approve")
    if settings.reject_points >= 0 or settings.clean_approve_points <= 0:
        raise ValueError(
            "config router reject_points must be negative and "
            "clean_approve_points must be positive")
    return settings


def _parse_cloud(raw):
    cloud_raw = raw.get("cloud") or {}
    if not isinstance(cloud_raw, dict):
        raise ValueError("config cloud must be a mapping")
    if "api_key" in cloud_raw:
        raise ValueError(
            "config cloud.api_key is not allowed. Put the key in an "
            "environment variable and name it with cloud.api_key_env")
    enabled = cloud_raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("config cloud.enabled must be true or false")
    settings = CloudSettings(
        enabled=enabled,
        base_url=str(cloud_raw.get("base_url") or ""),
        model=str(cloud_raw.get("model") or ""),
        api_key_env=str(cloud_raw.get("api_key_env") or ""),
        timeout_seconds=int(cloud_raw.get("timeout_seconds", 60)),
        retries=int(cloud_raw.get("retries", 1)),
        retry_backoff_seconds=float(
            cloud_raw.get("retry_backoff_seconds", 2.0)),
    )
    if settings.base_url and not settings.base_url.startswith(
            ("http://", "https://")):
        raise ValueError(
            "config cloud.base_url must start with http:// or https://")
    if settings.api_key_env and not _ENV_NAME.match(settings.api_key_env):
        raise ValueError(
            "config cloud.api_key_env must be an environment variable name")
    if settings.enabled:
        for key in ("base_url", "model", "api_key_env"):
            if not getattr(settings, key):
                raise ValueError(
                    "config cloud.%s is required when cloud.enabled is true"
                    % key)
    if settings.timeout_seconds <= 0 or settings.retries < 0:
        raise ValueError(
            "config cloud timeout must be positive and retries cannot be "
            "negative")
    return settings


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
        primary = ModelEntry(
            model=entry["model"],
            temperature=float(entry.get("temperature", 0.2)),
            num_ctx=int(entry.get("num_ctx", 8192)),
        )
        primary.candidates = _parse_candidates(kind, entry, primary)
        registry[kind] = primary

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
        router=_parse_router(raw),
        cloud=_parse_cloud(raw),
    )
    return config


def resolve_queue_dir(config):
    """Queue directory as an absolute path. A relative dir in the config
    resolves against the folder the config file lives in."""
    if os.path.isabs(config.queue_dir):
        return config.queue_dir
    base = os.path.dirname(config.source_path) if config.source_path else os.getcwd()
    return os.path.join(base, config.queue_dir)
