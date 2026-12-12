"""Tests for localmind.cli, driving main() with argv lists.

Each test gets a temp dir holding a config.yaml copied from the shipped
one with its Ollama hosts pointed at the fake server, so the queue lands
in the temp dir and no real model is ever called.
"""

import csv
import io
import json
import os
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import yaml

from fake_cloud import FakeCloud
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


def enable_cloud(config_path, base_url):
    with open(config_path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    data["cloud"] = {
        "enabled": True,
        "base_url": base_url,
        "model": "test-cloud-model",
        "api_key_env": "TEST_CLOUD_KEY",
        "timeout_seconds": 5,
        "retries": 0,
        "retry_backoff_seconds": 0.01,
    }
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle)
    return config_path


class TestEditStatsExport(CliTestCase):
    def run_one(self, config_path, text="memo text here"):
        code, out, err = run_cli([
            "--config", config_path, "run",
            "--kind", "summarize", "--text", text])
        self.assertEqual(code, 0, err)
        return re.search(r"(lm-[0-9a-f]+)", out).group(1)

    def test_edit_then_approve_two_commands(self):
        with FakeOllama(generate_text="rough summary") as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            record_id = self.run_one(config_path)
            code, out, err = run_cli([
                "--config", config_path, "edit", record_id,
                "--text", "fixed summary"])
            self.assertEqual(code, 0, err)
            self.assertIn("still pending approval", out)
            code, out, err = run_cli([
                "--config", config_path, "approve", record_id])
            self.assertEqual(code, 0, err)
            self.assertIn("approved %s after edit" % record_id, out)
        config = load_config(config_path)
        queue = ApprovalQueue(resolve_queue_dir(config))
        entries = queue.read_signal_log()
        self.assertEqual(len(entries), 1)
        self.assertTrue(entries[0]["edited"])
        self.assertEqual(entries[0]["output"], "fixed summary")
        self.assertEqual(entries[0]["original_output"], "rough summary")

    def test_edit_approve_one_command_from_file(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            record_id = self.run_one(config_path)
            fixed = os.path.join(self.tmp.name, "fixed.txt")
            with open(fixed, "w", encoding="utf-8") as handle:
                handle.write("fixed from file")
            code, out, err = run_cli([
                "--config", config_path, "edit", record_id,
                "--file", fixed, "--approve"])
            self.assertEqual(code, 0, err)
            self.assertIn("edited and approved %s" % record_id, out)
            self.assertEqual(self.pending_ids(config_path), [])

    def test_empty_edit_exits_nonzero_and_keeps_pending(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            record_id = self.run_one(config_path)
            code, _, err = run_cli([
                "--config", config_path, "edit", record_id,
                "--text", "   "])
            self.assertEqual(code, 1)
            self.assertIn("non-empty", err)
            self.assertEqual(self.pending_ids(config_path), [record_id])

    def test_stats_shows_rate_and_score_per_model_and_kind(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            first = self.run_one(config_path)
            second = self.run_one(config_path)
            run_cli(["--config", config_path, "approve", first])
            run_cli(["--config", config_path, "edit", second,
                     "--text", "fixed", "--approve"])
            code, out, err = run_cli(["--config", config_path, "stats"])
        self.assertEqual(code, 0, err)
        self.assertIn("decided records: 2", out)
        self.assertIn("edited approvals: 1", out)
        # huihui summarize: 1 clean + 1 edited = 1.5 points, score
        # 1.5 / (2 + 2) = 0.375, approval rate 1.000.
        self.assertIn(
            "summarize huihui:latest decided=2 clean=1 edited=1 "
            "rejected=0 approval_rate=1.000 score=0.375", out)
        # Cold candidate still shows with score 0.
        self.assertIn(
            "summarize qwen2.5-coder:7b decided=0 clean=0 edited=0 "
            "rejected=0 approval_rate=none score=0.000", out)

    def test_export_json_file_and_csv_stdout(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            record_id = self.run_one(config_path)
            run_cli(["--config", config_path, "approve", record_id])
            out_path = os.path.join(self.tmp.name, "signal.json")
            code, out, err = run_cli([
                "--config", config_path, "export", "--format", "json",
                "--output", out_path])
            self.assertEqual(code, 0, err)
            self.assertIn("exported 1 decided records", out)
            with open(out_path, encoding="utf-8") as handle:
                entries = json.load(handle)
            self.assertEqual(entries[0]["id"], record_id)
            code, out, err = run_cli([
                "--config", config_path, "export", "--format", "csv"])
            self.assertEqual(code, 0, err)
            rows = list(csv.DictReader(io.StringIO(out)))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["verdict"], "approved")
            self.assertEqual(rows[0]["lane"], "local")


class TestRouterLearningCli(CliTestCase):
    def test_run_picks_candidate_history_favors(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            config = load_config(config_path)
            queue = ApprovalQueue(resolve_queue_dir(config))
            for _ in range(3):
                record = queue.submit(
                    kind="summarize", model="huihui:latest",
                    input_text="x", prompt="p", output="bad")
                queue.reject(record["id"], "wrong numbers")
            for _ in range(2):
                record = queue.submit(
                    kind="summarize", model="qwen2.5-coder:7b",
                    input_text="x", prompt="p", output="good")
                queue.approve(record["id"])
            code, out, err = run_cli([
                "--config", config_path, "run",
                "--kind", "summarize", "--text", "memo text here"])
        self.assertEqual(code, 0, err)
        self.assertIn("router learning picked qwen2.5-coder:7b", out)
        self.assertIn("model: qwen2.5-coder:7b", out)
        self.assertEqual(fake.last_generate_payload["model"],
                         "qwen2.5-coder:7b")


class TestCloudLaneCli(CliTestCase):
    def test_fallback_runs_only_when_config_enables_cloud(self):
        config_path = make_config(self.tmp.name, [dead_host()])
        with FakeCloud(text="cloud summary") as fake_cloud:
            enable_cloud(config_path, fake_cloud.base_url)
            with mock.patch.dict(os.environ,
                                 {"TEST_CLOUD_KEY": "dummy-test-value"}):
                code, out, err = run_cli([
                    "--config", config_path, "run",
                    "--kind", "summarize", "--text", "memo text here"])
        self.assertEqual(code, 0, err)
        self.assertIn("warning: cloud lane ran this task", out)
        self.assertIn("cloud summary", out)
        self.assertIn("lane: cloud", out)
        config = load_config(config_path)
        queue = ApprovalQueue(resolve_queue_dir(config))
        pending = queue.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["lane"], "cloud")
        self.assertEqual(pending[0]["data_left_server"], "Yes")
        self.assertEqual(pending[0]["model"], "test-cloud-model")
        self.assertIn("fallback_reason", pending[0]["meta"])

    def test_explicit_cloud_lane_blocked_when_disabled(self):
        with FakeOllama() as fake:
            config_path = make_config(self.tmp.name, [fake.host])
            code, _, err = run_cli([
                "--config", config_path, "run", "--kind", "summarize",
                "--text", "memo text here", "--lane", "cloud"])
        self.assertEqual(code, 2)
        self.assertIn("cloud lane is disabled", err)
        self.assertEqual(self.pending_ids(config_path), [])
        self.assertEqual(fake.generate_calls, 0)

    def test_lane_local_forbids_fallback_even_when_enabled(self):
        config_path = make_config(self.tmp.name, [dead_host()])
        with FakeCloud() as fake_cloud:
            enable_cloud(config_path, fake_cloud.base_url)
            with mock.patch.dict(os.environ,
                                 {"TEST_CLOUD_KEY": "dummy-test-value"}):
                code, _, err = run_cli([
                    "--config", config_path, "run",
                    "--kind", "summarize", "--text", "memo text here",
                    "--lane", "local"])
        self.assertEqual(code, 2)
        self.assertIn("not reachable", err)
        self.assertEqual(fake_cloud.calls, 0)
        self.assertEqual(self.pending_ids(config_path), [])

    def test_cloud_enabled_but_key_missing_fails_plainly(self):
        config_path = make_config(self.tmp.name, [dead_host()])
        with FakeCloud() as fake_cloud:
            enable_cloud(config_path, fake_cloud.base_url)
            with mock.patch.dict(os.environ, {}, clear=True):
                code, _, err = run_cli([
                    "--config", config_path, "run",
                    "--kind", "summarize", "--text", "memo text here"])
        self.assertEqual(code, 2)
        self.assertIn("TEST_CLOUD_KEY", err)
        self.assertEqual(fake_cloud.calls, 0)
        self.assertEqual(self.pending_ids(config_path), [])

    def test_config_check_shows_cloud_state_without_key_value(self):
        with FakeOllama() as fake, FakeCloud() as fake_cloud:
            config_path = make_config(self.tmp.name, [fake.host])
            code, out, _ = run_cli(["--config", config_path, "config-check"])
            self.assertEqual(code, 0)
            self.assertIn("cloud lane: disabled", out)
            self.assertIn("candidates in config order", out)
            enable_cloud(config_path, fake_cloud.base_url)
            with mock.patch.dict(os.environ,
                                 {"TEST_CLOUD_KEY": "dummy-test-value"}):
                code, out, _ = run_cli(
                    ["--config", config_path, "config-check"])
            self.assertEqual(code, 0)
            self.assertIn("cloud lane: enabled", out)
            self.assertIn("TEST_CLOUD_KEY is set", out)
            self.assertNotIn("dummy-test-value", out)


if __name__ == "__main__":
    unittest.main()
