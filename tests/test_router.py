"""Tests for localmind.router."""

import os
import unittest

from localmind.config import load_config
from localmind.router import candidate_scores, known_kinds, model_score, route

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED_CONFIG = os.path.join(PROJECT_ROOT, "config.yaml")


class TestRouter(unittest.TestCase):
    def setUp(self):
        self.config = load_config(SHIPPED_CONFIG)

    def test_known_kinds_lists_registry_in_config_order(self):
        self.assertEqual(
            known_kinds(self.config),
            ["summarize", "extract", "draft", "classify"])

    def test_summarize_routes_to_huihui(self):
        result = route(self.config, "summarize")
        self.assertEqual(result.kind, "summarize")
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.temperature, 0.2)
        self.assertEqual(result.num_ctx, 8192)
        self.assertEqual(result.note, "")

    def test_extract_routes_with_low_temperature(self):
        result = route(self.config, "extract")
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.temperature, 0.1)
        self.assertEqual(result.num_ctx, 8192)
        self.assertEqual(result.note, "")

    def test_draft_routes_with_high_temperature(self):
        result = route(self.config, "draft")
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.temperature, 0.7)
        self.assertEqual(result.num_ctx, 8192)

    def test_classify_routes_to_qwen(self):
        result = route(self.config, "classify")
        self.assertEqual(result.model, "qwen2.5-coder:7b")
        self.assertEqual(result.temperature, 0.0)
        self.assertEqual(result.num_ctx, 4096)
        self.assertEqual(result.note, "")

    def test_unknown_kind_falls_back_to_default_with_note(self):
        result = route(self.config, "teleport")
        self.assertEqual(result.kind, "teleport")
        self.assertEqual(result.model, self.config.default_model)
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.temperature, 0.2)
        self.assertEqual(result.num_ctx, 8192)
        self.assertIn("unknown kind", result.note)
        self.assertIn("teleport", result.note)

    def test_unknown_kind_does_not_change_registry(self):
        route(self.config, "teleport")
        self.assertEqual(
            known_kinds(self.config),
            ["summarize", "extract", "draft", "classify"])


def history(kind, model, verdict, count=1, edited=False):
    return [{"kind": kind, "model": model, "verdict": verdict,
             "edited": edited, "edit_count": 1 if edited else 0}
            for _ in range(count)]


class TestRouterLearning(unittest.TestCase):
    """Shipped config: summarize candidates are huihui first, qwen second."""

    def setUp(self):
        self.config = load_config(SHIPPED_CONFIG)

    def test_cold_start_keeps_config_order(self):
        for empty in (None, []):
            result = route(self.config, "summarize", history=empty)
            self.assertEqual(result.model, "huihui:latest")
            self.assertEqual(result.note, "")
            self.assertEqual(result.score, 0.0)
            self.assertEqual(result.decided, 0)

    def test_rejections_and_approvals_switch_the_pick(self):
        records = (history("summarize", "huihui:latest", "rejected", 3)
                   + history("summarize", "qwen2.5-coder:7b", "approved", 2))
        result = route(self.config, "summarize", history=records)
        self.assertEqual(result.model, "qwen2.5-coder:7b")
        self.assertIn("router learning picked qwen2.5-coder:7b", result.note)
        self.assertIn("huihui:latest", result.note)
        # qwen: 2 points over 2 decided plus prior 2 = 0.5
        self.assertAlmostEqual(result.score, 0.5)
        self.assertEqual(result.decided, 2)

    def test_score_math_clean_edited_rejected(self):
        records = (history("summarize", "huihui:latest", "approved", 2)
                   + history("summarize", "huihui:latest", "approved", 1,
                             edited=True)
                   + history("summarize", "huihui:latest", "rejected", 1))
        score = model_score(records, "summarize", "huihui:latest",
                            self.config.router)
        self.assertEqual(score["clean_approved"], 2)
        self.assertEqual(score["edited_approved"], 1)
        self.assertEqual(score["rejected"], 1)
        self.assertEqual(score["decided"], 4)
        # points 2 + 0.5 - 1 = 1.5, score 1.5 / (4 + 2) = 0.25
        self.assertAlmostEqual(score["points"], 1.5)
        self.assertAlmostEqual(score["score"], 0.25)
        self.assertEqual(score["approval_rate"], 0.75)

    def test_edited_approval_counts_half_of_clean(self):
        clean = model_score(history("draft", "huihui:latest", "approved"),
                            "draft", "huihui:latest", self.config.router)
        edited = model_score(
            history("draft", "huihui:latest", "approved", edited=True),
            "draft", "huihui:latest", self.config.router)
        self.assertAlmostEqual(clean["score"], 1.0 / 3.0)
        self.assertAlmostEqual(edited["score"], 0.5 / 3.0)

    def test_rejection_counts_negative(self):
        score = model_score(history("draft", "huihui:latest", "rejected"),
                            "draft", "huihui:latest", self.config.router)
        self.assertAlmostEqual(score["points"], -1.0)
        self.assertAlmostEqual(score["score"], -1.0 / 3.0)
        self.assertEqual(score["approval_rate"], 0.0)

    def test_smoothing_proven_model_beats_one_lucky_approval(self):
        # qwen has a perfect rate from 1 record. huihui has 5 clean
        # approvals and 1 rejection. Raw rate favors qwen. The smoothed
        # score keeps huihui: 4 / 8 = 0.5 against 1 / 3 = 0.333.
        records = (history("summarize", "huihui:latest", "approved", 5)
                   + history("summarize", "huihui:latest", "rejected", 1)
                   + history("summarize", "qwen2.5-coder:7b", "approved", 1))
        result = route(self.config, "summarize", history=records)
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.note, "")

    def test_exact_tie_keeps_config_order(self):
        records = (history("summarize", "huihui:latest", "approved", 2)
                   + history("summarize", "qwen2.5-coder:7b", "approved", 2))
        result = route(self.config, "summarize", history=records)
        self.assertEqual(result.model, "huihui:latest")

    def test_history_for_other_kind_or_model_does_not_move_score(self):
        records = (history("extract", "huihui:latest", "rejected", 5)
                   + history("summarize", "other:1", "approved", 5)
                   + [{"kind": "summarize", "model": "huihui:latest",
                       "verdict": None}])
        result = route(self.config, "summarize", history=records)
        self.assertEqual(result.model, "huihui:latest")
        self.assertEqual(result.score, 0.0)
        self.assertEqual(result.decided, 0)

    def test_learning_is_per_kind(self):
        records = (history("extract", "huihui:latest", "rejected", 3)
                   + history("extract", "qwen2.5-coder:7b", "approved", 2))
        self.assertEqual(
            route(self.config, "extract", history=records).model,
            "qwen2.5-coder:7b")
        self.assertEqual(
            route(self.config, "summarize", history=records).model,
            "huihui:latest")

    def test_candidate_scores_follow_config_order(self):
        scores = candidate_scores(self.config, "classify", [])
        self.assertEqual([s["model"] for s in scores],
                         ["qwen2.5-coder:7b", "huihui:latest"])
        self.assertEqual([s["config_index"] for s in scores], [0, 1])
        self.assertTrue(all(s["score"] == 0.0 for s in scores))

    def test_unknown_kind_still_uses_default_with_history(self):
        records = history("teleport", "qwen2.5-coder:7b", "approved", 9)
        result = route(self.config, "teleport", history=records)
        self.assertEqual(result.model, "huihui:latest")
        self.assertIn("unknown kind", result.note)


if __name__ == "__main__":
    unittest.main()
