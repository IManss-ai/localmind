"""Tests for localmind.router."""

import os
import unittest

from localmind.config import load_config
from localmind.router import known_kinds, route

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


if __name__ == "__main__":
    unittest.main()
