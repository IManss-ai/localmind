"""Tests for localmind.queue, using a temp dir for every test."""

import json
import os
import tempfile
import unittest

from localmind.queue import ApprovalQueue


class QueueTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.queue = ApprovalQueue(os.path.join(self.tmp.name, "runs"))

    def submit(self, kind="summarize", model="huihui:latest",
               output="draft output"):
        return self.queue.submit(
            kind=kind, model=model, input_text="input doc",
            prompt="do the thing", output=output)

    def read_log(self, name):
        path = os.path.join(self.tmp.name, "runs", name)
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]


class TestSubmitAndList(QueueTestCase):
    def test_submit_then_list_pending_shows_it(self):
        record = self.submit()
        self.assertTrue(record["id"].startswith("lm-"))
        self.assertEqual(record["kind"], "summarize")
        self.assertEqual(record["model"], "huihui:latest")
        self.assertEqual(record["input"], "input doc")
        self.assertEqual(record["output"], "draft output")
        self.assertEqual(record["status"], "pending")
        self.assertEqual(record["data_left_server"], "No")
        pending = self.queue.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], record["id"])

    def test_submit_keeps_meta(self):
        record = self.queue.submit(
            kind="draft", model="huihui:latest", input_text="x",
            prompt="p", output="y", meta={"host": "127.0.0.1:11434"})
        self.assertEqual(self.queue.get(record["id"])["meta"],
                         {"host": "127.0.0.1:11434"})

    def test_get_returns_none_for_missing_id(self):
        self.assertIsNone(self.queue.get("lm-doesnotexist"))

    def test_list_pending_is_empty_at_first(self):
        self.assertEqual(self.queue.list_pending(), [])


class TestApproveReject(QueueTestCase):
    def test_approve_moves_to_approved_log_and_removes_from_pending(self):
        record = self.submit()
        decided = self.queue.approve(record["id"], by="mansur")
        self.assertEqual(decided["status"], "approved")
        self.assertEqual(decided["verdict"], "approved")
        self.assertEqual(decided["decided_by"], "mansur")
        self.assertIsNotNone(decided["decided_at"])
        self.assertEqual(self.queue.list_pending(), [])
        self.assertIsNone(self.queue.get(record["id"]))
        approved = self.read_log("approved.jsonl")
        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0]["id"], record["id"])
        self.assertEqual(self.read_log("rejected.jsonl"), [])

    def test_reject_needs_a_reason(self):
        record = self.submit()
        for bad_reason in ("", None):
            with self.subTest(reason=bad_reason):
                with self.assertRaises(ValueError):
                    self.queue.reject(record["id"], bad_reason)
        # The failed rejects left the record pending.
        self.assertEqual(len(self.queue.list_pending()), 1)

    def test_reject_lands_in_rejected_log_with_reason(self):
        record = self.submit()
        decided = self.queue.reject(record["id"], "missed the deadline",
                                    by="mansur")
        self.assertEqual(decided["status"], "rejected")
        self.assertEqual(decided["verdict"], "rejected")
        self.assertEqual(decided["reason"], "missed the deadline")
        self.assertEqual(self.queue.list_pending(), [])
        rejected = self.read_log("rejected.jsonl")
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reason"], "missed the deadline")
        self.assertEqual(self.read_log("approved.jsonl"), [])

    def test_approve_missing_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.queue.approve("lm-doesnotexist")

    def test_reject_missing_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.queue.reject("lm-doesnotexist", "nope")


class TestEdit(QueueTestCase):
    def test_edit_replaces_output_and_keeps_it_pending(self):
        record = self.submit(output="rough draft")
        edited = self.queue.edit(record["id"], "fixed draft")
        self.assertEqual(edited["output"], "fixed draft")
        pending = self.queue.list_pending()
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0]["id"], record["id"])
        self.assertEqual(pending[0]["output"], "fixed draft")
        self.assertEqual(self.queue.get(record["id"])["output"], "fixed draft")

    def test_edit_missing_id_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.queue.edit("lm-doesnotexist", "new text")


class TestSignalSummary(QueueTestCase):
    def test_summary_counts_approved_and_rejected_per_model_and_kind(self):
        first = self.submit(kind="summarize", model="huihui:latest")
        second = self.submit(kind="summarize", model="huihui:latest")
        third = self.submit(kind="summarize", model="huihui:latest")
        fourth = self.submit(kind="extract", model="qwen2.5-coder:7b")
        self.queue.approve(first["id"])
        self.queue.approve(second["id"])
        self.queue.reject(third["id"], "wrong numbers")
        self.queue.reject(fourth["id"], "not an action list")

        summary = self.queue.signal_summary()
        self.assertEqual(summary["total_decided"], 4)
        self.assertEqual(summary["by_model"]["huihui:latest"], {
            "approved": 2, "rejected": 1, "total": 3,
            "approval_rate": 0.667})
        self.assertEqual(summary["by_model"]["qwen2.5-coder:7b"], {
            "approved": 0, "rejected": 1, "total": 1,
            "approval_rate": 0.0})
        self.assertEqual(summary["by_kind"]["summarize"], {
            "approved": 2, "rejected": 1, "total": 3,
            "approval_rate": 0.667})
        self.assertEqual(summary["by_kind"]["extract"], {
            "approved": 0, "rejected": 1, "total": 1,
            "approval_rate": 0.0})

    def test_summary_is_empty_with_no_decisions(self):
        self.submit()
        summary = self.queue.signal_summary()
        self.assertEqual(summary["total_decided"], 0)
        self.assertEqual(summary["by_model"], {})
        self.assertEqual(summary["by_kind"], {})

    def test_read_signal_log_returns_all_decided_records(self):
        first = self.submit()
        second = self.submit()
        self.queue.approve(first["id"])
        self.queue.reject(second["id"], "bad")
        entries = self.queue.read_signal_log()
        self.assertEqual(len(entries), 2)
        self.assertEqual({e["verdict"] for e in entries},
                         {"approved", "rejected"})


if __name__ == "__main__":
    unittest.main()
