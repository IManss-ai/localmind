"""Router: pick the model for a task kind from the config registry.

The router is a lookup, not a model call. A task kind maps to one registry
entry with a model name, temperature, and context size. An unknown kind falls
back to the default model and says so in the note, instead of guessing.
Auto classification lives in the CLI: it runs the classify kind first and
then routes the answer. That keeps this module pure and testable.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Route:
    kind: str
    model: str
    temperature: float
    num_ctx: int
    note: str = ""


def route(config, kind):
    """Return the Route for a task kind."""
    entry = config.registry.get(kind)
    if entry is not None:
        return Route(
            kind=kind,
            model=entry.model,
            temperature=entry.temperature,
            num_ctx=entry.num_ctx,
        )
    return Route(
        kind=kind,
        model=config.default_model,
        temperature=0.2,
        num_ctx=8192,
        note="unknown kind %r, used default model" % kind,
    )


def known_kinds(config):
    """Task kinds the registry knows, in config order."""
    return list(config.registry.keys())
