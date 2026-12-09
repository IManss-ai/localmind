"""Tests for localmind.cli, driving main() with argv lists.

Each test gets a temp dir holding a config.yaml copied from the shipped
one with its Ollama hosts pointed at the fake server, so the queue lands
in the temp dir and no real model is ever called.
"""

import io
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import yaml

from fake_ollama import FakeOllama, dead_host
from localmind.cli import main
from localmind.queue import ApprovalQueue
from localmind.config import load_config, resolve_queue_dir

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHIPPED_CONFIG = os.path.join(PROJECT_ROOT, "config.yaml")


def make_config(tmpdir, hosts):
    """Copy the shipped config.yaml, pointing Ollama at `hosts` and
    shrinking timeouts so failure cases stay fast."""
    with open(SHIPPED_CONFIG, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["ollama"]["hosts"] = hosts
    data["ollama"]["timeout_seconds"] = 10
    data["ollama"]["retries"] = 1
    data["ollama"]["retry_backoff_seconds"] = 0.01
    path = os.path.join(tmpdir, "config.yaml")
    with open(path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)
    return path


def run_cli(argv):
    """Run main(argv), capturing stdout and stderr. Returns
    (exit_code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


class CliTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def pending_ids(self, config_path):
        config = load_config(config_path)
        queue = ApprovalQueue(resolve_queue_dir(config))
        return [r["id"] for r in queue.list_pending()]


class TestRunListApprove(CliTestCase):
    def test_run_saves_pending_record_and_prints_its_id(self):
        with FakeOllama(generate_text="summary of the memo") as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            code, out, err = run_cli([
                "--config", config_path, "run",
                "--kind", "summarize", "--text", "memo text here",
            ])
        self.assertEqual(code, 0, err)
        match = re.search(r"run saved, pending approval: (lm-[0-9a-f]+)", out)
        self.assertIsNotNone(match, "id not printed in:\n%s" % out)
        record_id = match.group(1)
        self.assertIn(record_id, self.pending_ids(config_path))
        self.assertIn("summary of the memo", out)

    def test_list_shows_it_then_approve_clears_it(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            code, out, _ = run_cli([
                "--config", config_path, "run",
                "--kind", "draft", "--text", "draft this",
            ])
            self.assertEqual(code, 0)
            record_id = re.search(r"(lm-[0-9a-f]+)", out).group(1)

            code, out, _ = run_cli(["--config", config_path, "list"])
            self.assertEqual(code, 0)
            self.assertIn(record_id, out)
            self.assertIn("draft", out)

            code, out, _ = run_cli(
                ["--config", config_path, "approve", record_id])
            self.assertEqual(code, 0)
            self.assertIn("approved %s" % record_id, out)

            code, out, _ = run_cli(["--config", config_path, "list"])
            self.assertEqual(code, 0)
            self.assertIn("queue is empty", out)
            self.assertEqual(self.pending_ids(config_path), [])

    def test_approve_missing_id_exits_nonzero(self):
        config_path = make_config(self.tmp.name, [dead_host()])
        code, _, err = run_cli(["--config", config_path, "approve",
                                "lm-doesnotexist"])
        self.assertEqual(code, 1)
        self.assertIn("no pending record", err)


class TestConfigCheck(CliTestCase):
    def test_config_check_reports_host_and_models(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            code, out, _ = run_cli(["--config", config_path, "config-check"])
        self.assertEqual(code, 0)
        self.assertIn("default model: huihui:latest", out)
        self.assertIn("Ollama host: %s" % fake.host, out)
        self.assertIn(
            "models on this machine: huihui:latest, qwen2.5-coder:7b", out)
        self.assertIn("every registry model is on this machine", out)

    def test_config_check_unreachable_exits_nonzero(self):
        config_path = make_config(self.tmp.name, [dead_host()])
        code, out, _ = run_cli(["--config", config_path, "config-check"])
        self.assertEqual(code, 1)
        self.assertIn("not reachable", out)


class TestRunUnreachable(CliTestCase):
    def test_run_with_unreachable_ollama_exits_nonzero_and_creates_no_record(
            self):
        config_path = make_config(self.tmp.name, [dead_host(), dead_host()])
        code, out, err = run_cli([
            "--config", config_path, "run",
            "--kind", "summarize", "--text", "memo text here",
        ])
        self.assertEqual(code, 2)
        self.assertIn("model error", err)
        self.assertIn("not reachable", err)
        self.assertEqual(self.pending_ids(config_path), [])

    def test_run_without_input_or_text_exits_nonzero(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            code, _, err = run_cli([
                "--config", config_path, "run", "--kind", "summarize",
            ])
        self.assertEqual(code, 1)
        self.assertIn("--input", err)


if __name__ == "__main__":
    unittest.main()
