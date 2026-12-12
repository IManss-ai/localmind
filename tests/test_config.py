"""Tests for localmind.config."""

import os
import tempfile
import textwrap
import unittest

from localmind.config import load_config, resolve_queue_dir

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED_CONFIG = os.path.join(PROJECT_ROOT, "config.yaml")

GOOD_CONFIG = textwrap.dedent("""\
    ollama:
      hosts:
        - localhost:11434
      timeout_seconds: 30
      retries: 1
      retry_backoff_seconds: 0.5
    models:
      default: base:latest
      registry:
        summarize:
          model: sum:latest
          temperature: 0.2
          num_ctx: 8192
        classify:
          model: cls:latest
          temperature: 0.0
          num_ctx: 4096
    queue:
      dir: myruns
    prompts:
      summarize: "Summarize it."
      classify: "Classify it."
    """)


def write_config(directory, text):
    path = os.path.join(directory, "config.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    return path


class TestLoadShippedConfig(unittest.TestCase):
    def test_loads_config_yaml_correctly(self):
        config = load_config(SHIPPED_CONFIG)
        self.assertEqual(config.default_model, "huihui:latest")
        self.assertEqual(
            list(config.registry.keys()),
            ["summarize", "extract", "draft", "classify"])
        summarize = config.registry["summarize"]
        self.assertEqual(summarize.model, "huihui:latest")
        self.assertEqual(summarize.temperature, 0.2)
        self.assertEqual(summarize.num_ctx, 8192)
        extract = config.registry["extract"]
        self.assertEqual(extract.temperature, 0.1)
        draft = config.registry["draft"]
        self.assertEqual(draft.temperature, 0.7)
        classify = config.registry["classify"]
        self.assertEqual(classify.model, "qwen2.5-coder:7b")
        self.assertEqual(classify.temperature, 0.0)
        self.assertEqual(classify.num_ctx, 4096)
        self.assertEqual(config.ollama.hosts, [
            "localhost:11434", "host.docker.internal:11434", "ai_ollama:11434",
        ])
        self.assertEqual(config.ollama.timeout_seconds, 180)
        self.assertEqual(config.ollama.retries, 2)
        self.assertEqual(config.ollama.retry_backoff_seconds, 5.0)
        self.assertEqual(config.queue_dir, "runs")
        for kind in ("summarize", "extract", "draft", "classify"):
            self.assertTrue(config.prompts[kind])
        self.assertTrue(
            config.prompt_for("summarize").startswith("Summarize"))
        self.assertEqual(config.prompt_for("no-such-kind"), "")

    def test_loads_minimal_config_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(tmp, GOOD_CONFIG)
            config = load_config(path)
        self.assertEqual(config.default_model, "base:latest")
        self.assertEqual(config.queue_dir, "myruns")
        self.assertEqual(config.source_path, os.path.abspath(path))

    def test_registry_entry_defaults(self):
        text = GOOD_CONFIG.replace(
            "          temperature: 0.2\n          num_ctx: 8192\n", "")
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, text))
        entry = config.registry["summarize"]
        self.assertEqual(entry.temperature, 0.2)
        self.assertEqual(entry.num_ctx, 8192)

    def test_missing_queue_and_prompts_sections_default(self):
        text = textwrap.dedent("""\
            ollama:
              hosts: [localhost:11434]
            models:
              default: base:latest
              registry:
                summarize:
                  model: sum:latest
            """)
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, text))
        self.assertEqual(config.queue_dir, "runs")
        self.assertEqual(config.prompts, {})
        self.assertEqual(config.prompt_for("summarize"), "")


class TestLoadConfigErrors(unittest.TestCase):
    def test_missing_file_raises_file_not_found(self):
        with self.assertRaises(FileNotFoundError):
            load_config("/nonexistent/dir/config.yaml")

    def test_malformed_yaml_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(tmp, "key: [unclosed\n")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_non_mapping_yaml_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_config(tmp, "- a\n- b\n")
            with self.assertRaises(ValueError):
                load_config(path)

    def test_missing_required_keys_raise_value_error(self):
        variants = {
            "no ollama": textwrap.dedent("""\
                models:
                  default: base:latest
                  registry:
                    summarize: {model: sum:latest}
                """),
            "no hosts": textwrap.dedent("""\
                ollama: {}
                models:
                  default: base:latest
                  registry:
                    summarize: {model: sum:latest}
                """),
            "empty hosts": textwrap.dedent("""\
                ollama:
                  hosts: []
                models:
                  default: base:latest
                  registry:
                    summarize: {model: sum:latest}
                """),
            "no models": textwrap.dedent("""\
                ollama:
                  hosts: [localhost:11434]
                """),
            "no default model": textwrap.dedent("""\
                ollama:
                  hosts: [localhost:11434]
                models:
                  registry:
                    summarize: {model: sum:latest}
                """),
            "no registry": textwrap.dedent("""\
                ollama:
                  hosts: [localhost:11434]
                models:
                  default: base:latest
                """),
            "empty registry": textwrap.dedent("""\
                ollama:
                  hosts: [localhost:11434]
                models:
                  default: base:latest
                  registry: {}
                """),
            "registry entry without model": textwrap.dedent("""\
                ollama:
                  hosts: [localhost:11434]
                models:
                  default: base:latest
                  registry:
                    summarize: {temperature: 0.2}
                """),
        }
        for name, text in variants.items():
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(ValueError):
                    load_config(write_config(tmp, text))


class TestResolveQueueDir(unittest.TestCase):
    def test_relative_dir_resolves_against_config_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            sub = os.path.join(tmp, "conf")
            os.makedirs(sub)
            config = load_config(write_config(sub, GOOD_CONFIG))
            self.assertEqual(resolve_queue_dir(config),
                             os.path.join(sub, "myruns"))

    def test_absolute_dir_is_used_as_is(self):
        with tempfile.TemporaryDirectory() as tmp:
            text = GOOD_CONFIG.replace("dir: myruns", "dir: /tmp/abs-queue")
            config = load_config(write_config(tmp, text))
            self.assertEqual(resolve_queue_dir(config), "/tmp/abs-queue")

    def test_default_dir_resolves_against_config_folder(self):
        text = textwrap.dedent("""\
            ollama:
              hosts: [localhost:11434]
            models:
              default: base:latest
              registry:
                summarize: {model: sum:latest}
            """)
        with tempfile.TemporaryDirectory() as tmp:
            config = load_config(write_config(tmp, text))
            self.assertEqual(resolve_queue_dir(config),
                             os.path.join(tmp, "runs"))


class TestCandidatesRouterCloud(unittest.TestCase):
    def load(self, text):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return load_config(write_config(tmp.name, text))

    def test_shipped_config_candidates_router_and_cloud_off(self):
        config = load_config(SHIPPED_CONFIG)
        summarize = [c.model for c in
                     config.registry["summarize"].all_candidates()]
        self.assertEqual(summarize, ["huihui:latest", "qwen2.5-coder:7b"])
        classify = [c.model for c in
                    config.registry["classify"].all_candidates()]
        self.assertEqual(classify, ["qwen2.5-coder:7b", "huihui:latest"])
        self.assertEqual(config.router.prior_weight, 2.0)
        self.assertEqual(config.router.clean_approve_points, 1.0)
        self.assertEqual(config.router.edited_approve_points, 0.5)
        self.assertEqual(config.router.reject_points, -1.0)
        self.assertFalse(config.cloud.enabled)
        self.assertEqual(config.cloud.api_key_env, "OPENROUTER_API_KEY")

    def test_missing_router_and_cloud_sections_default_off(self):
        config = self.load(GOOD_CONFIG)
        self.assertFalse(config.cloud.enabled)
        self.assertEqual(config.router.prior_weight, 2.0)
        candidates = config.registry["summarize"].all_candidates()
        self.assertEqual([c.model for c in candidates], ["sum:latest"])

    def test_candidate_string_inherits_and_mapping_overrides(self):
        text = GOOD_CONFIG.replace(
            "      num_ctx: 8192\n    classify:",
            "      num_ctx: 8192\n"
            "      candidates:\n"
            "        - alt:latest\n"
            "        - model: tuned:latest\n"
            "          temperature: 0.9\n"
            "          num_ctx: 2048\n"
            "        - alt:latest\n"
            "    classify:")
        config = self.load(text)
        candidates = config.registry["summarize"].all_candidates()
        self.assertEqual([c.model for c in candidates],
                         ["sum:latest", "alt:latest", "tuned:latest"])
        self.assertEqual(candidates[1].temperature, 0.2)
        self.assertEqual(candidates[1].num_ctx, 8192)
        self.assertEqual(candidates[2].temperature, 0.9)
        self.assertEqual(candidates[2].num_ctx, 2048)

    def test_candidate_primary_stays_first_when_listed_later(self):
        text = GOOD_CONFIG.replace(
            "      num_ctx: 8192\n    classify:",
            "      num_ctx: 8192\n"
            "      candidates: [alt:latest, sum:latest]\n"
            "    classify:")
        config = self.load(text)
        candidates = config.registry["summarize"].all_candidates()
        self.assertEqual([c.model for c in candidates],
                         ["sum:latest", "alt:latest"])

    def test_bad_candidates_raise(self):
        for bad in ("candidates: []", "candidates: [{}]",
                    "candidates: notalist"):
            text = GOOD_CONFIG.replace(
                "      num_ctx: 8192\n    classify:",
                "      num_ctx: 8192\n      %s\n    classify:" % bad)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(text)

    def test_cloud_enabled_needs_endpoint_model_and_key_env(self):
        base = GOOD_CONFIG + "cloud:\n  enabled: true\n"
        with self.assertRaises(ValueError):
            self.load(base)
        full = base + ("  base_url: https://example.test/v1\n"
                       "  model: some-model\n"
                       "  api_key_env: SOME_API_KEY\n")
        config = self.load(full)
        self.assertTrue(config.cloud.enabled)
        self.assertEqual(config.cloud.model, "some-model")

    def test_literal_api_key_in_config_is_rejected(self):
        text = GOOD_CONFIG + ("cloud:\n  enabled: false\n"
                              "  api_key: literal-value-here\n")
        with self.assertRaises(ValueError) as ctx:
            self.load(text)
        self.assertIn("api_key_env", str(ctx.exception))

    def test_cloud_key_env_must_be_a_variable_name(self):
        text = GOOD_CONFIG + ("cloud:\n  enabled: true\n"
                              "  base_url: https://example.test/v1\n"
                              "  model: some-model\n"
                              "  api_key_env: not a name\n")
        with self.assertRaises(ValueError):
            self.load(text)

    def test_bad_router_weights_raise(self):
        for bad in ("router:\n  prior_weight: 0\n",
                    "router:\n  edited_approve_points: 2.0\n",
                    "router:\n  reject_points: 0.5\n"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.load(GOOD_CONFIG + bad)


if __name__ == "__main__":
    unittest.main()
