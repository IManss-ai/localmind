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


if __name__ == "__main__":
    unittest.main()
