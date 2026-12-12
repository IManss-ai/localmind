"""Router: pick the model for a task kind, learning from human verdicts.

Each task kind lists candidate models in config order. The first candidate
is the config choice. History from the approval log re-weights that choice
with one transparent score per model per kind:

    points = clean_approvals * 1.0
           + edited_approvals * 0.5
           + rejections * -1.0
    score  = points / (decided + prior_weight)

The shipped prior_weight is 2.0 and the prior mean is 0. A model with no
history scores exactly 0. Ties keep config order, so a cold start routes
exactly as the config says. The prior also damps small samples. One clean
approval scores 1 / 3 = 0.333. Five clean approvals and one rejection
score 4 / 8 = 0.5, so a proven model beats a lucky one. Weights live in
config under router and the defaults match the numbers above.

An edited approval means a human fixed the output before approving it. It
counts half. The model got close and still needed work. A rejection counts
negative. Pending records and records for other kinds or other models do
not move the score.

An unknown kind falls back to the default model and says so in the note,
instead of guessing. Auto classification lives in the CLI. It runs the
classify kind first and then routes the answer. That keeps this module
pure and testable. No model call happens here.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import RouterSettings


@dataclass
class Route:
    kind: str
    model: str
    temperature: float
    num_ctx: int
    note: str = ""
    lane: str = "local"
    score: float = 0.0
    decided: int = 0
    scores: list = field(default_factory=list)


def _settings(config):
    settings = getattr(config, "router", None)
    return settings if settings is not None else RouterSettings()


def verdict_points(entry, settings=None):
    """Points one decided record contributes, or None when undecided."""
    settings = settings or RouterSettings()
    verdict = entry.get("verdict")
    if verdict == "rejected":
        return settings.reject_points
    if verdict == "edited":
        return settings.edited_approve_points
    if verdict == "approved":
        if entry.get("edited") or entry.get("edit_count"):
            return settings.edited_approve_points
        return settings.clean_approve_points
    return None


def model_score(history, kind, model, settings=None):
    """Score one model on one kind from decided history records.

    Returns counts, raw points, and the smoothed score. History records
    are dicts with kind, model, and verdict keys, plus an edited flag on
    approvals that a human fixed first.
    """
    settings = settings or RouterSettings()
    clean = 0
    edited = 0
    rejected = 0
    points = 0.0
    for entry in history or []:
        if entry.get("kind") != kind or entry.get("model") != model:
            continue
        value = verdict_points(entry, settings)
        if value is None:
            continue
        points += value
        if entry.get("verdict") == "rejected":
            rejected += 1
        elif value == settings.edited_approve_points:
            edited += 1
        else:
            clean += 1
    decided = clean + edited + rejected
    # Smoothing: prior_weight phantom decisions at 0 points pull small
    # samples toward 0. No history means score 0 and config order wins.
    score = points / (decided + settings.prior_weight)
    return {
        "kind": kind,
        "model": model,
        "clean_approved": clean,
        "edited_approved": edited,
        "approved": clean + edited,
        "rejected": rejected,
        "decided": decided,
        "points": points,
        "score": score,
        "approval_rate": (
            round((clean + edited) / decided, 3) if decided else None),
    }


def candidate_scores(config, kind, history=None):
    """Score dicts for every candidate of a kind, in config order."""
    settings = _settings(config)
    entry = config.registry.get(kind)
    if entry is None:
        score = model_score(history, kind, config.default_model, settings)
        score["config_index"] = 0
        return [score]
    scores = []
    for index, candidate in enumerate(entry.all_candidates()):
        score = model_score(history, kind, candidate.model, settings)
        score["config_index"] = index
        scores.append(score)
    return scores


def route(config, kind, history=None):
    """Return the Route for a task kind.

    With no history the first config candidate wins. With history the
    highest score wins and an exact tie keeps the earlier config entry.
    """
    entry = config.registry.get(kind)
    if entry is None:
        scores = candidate_scores(config, kind, history)
        return Route(
            kind=kind,
            model=config.default_model,
            temperature=0.2,
            num_ctx=8192,
            note="unknown kind %r, used default model" % kind,
            score=scores[0]["score"],
            decided=scores[0]["decided"],
            scores=scores,
        )
    candidates = entry.all_candidates()
    scores = candidate_scores(config, kind, history)
    winner = 0
    for index in range(1, len(candidates)):
        # Strictly greater only. Equal scores keep config order.
        if scores[index]["score"] > scores[winner]["score"]:
            winner = index
    chosen = candidates[winner]
    note = ""
    if winner != 0:
        first = scores[0]
        best = scores[winner]
        note = (
            "router learning picked %s over config first %s for %s: "
            "score %.3f from %d decided, config first score %.3f from "
            "%d decided"
            % (chosen.model, candidates[0].model, kind,
               best["score"], best["decided"],
               first["score"], first["decided"]))
    return Route(
        kind=kind,
        model=chosen.model,
        temperature=chosen.temperature,
        num_ctx=chosen.num_ctx,
        note=note,
        score=scores[winner]["score"],
        decided=scores[winner]["decided"],
        scores=scores,
    )


def known_kinds(config):
    """Task kinds the registry knows, in config order."""
    return list(config.registry.keys())
