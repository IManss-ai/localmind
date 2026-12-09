"""Approval queue. File based, no server.

A run produces a pending record. Nothing counts until a human approves it.
Approved and rejected records go to append-only logs, and those logs are
the training signal: which model handled which kind of task, and what the
human thought of the output. The signal summary turns the logs into counts
and approval rates per model, which is what a future version uses to teach
the router. Version 0.1 records the signal. It does not re-weight yet.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record_path(queue_dir, record_id):
    return os.path.join(queue_dir, "pending", "%s.json" % record_id)


class ApprovalQueue:
    def __init__(self, queue_dir):
        self.dir = os.path.abspath(queue_dir)
        self.pending_dir = os.path.join(self.dir, "pending")
        os.makedirs(self.pending_dir, exist_ok=True)
        self.approved_log = os.path.join(self.dir, "approved.jsonl")
        self.rejected_log = os.path.join(self.dir, "rejected.jsonl")

    def submit(self, kind, model, input_text, prompt, output, meta=None):
        """Save a model output as pending. Returns the record."""
        record_id = "lm-%s" % uuid.uuid4().hex[:8]
        record = {
            "id": record_id,
            "kind": kind,
            "model": model,
            "input": input_text,
            "prompt": prompt,
            "output": output,
            "status": "pending",
            "created_at": _now_iso(),
            "decided_at": None,
            "decided_by": None,
            "verdict": None,
            "reason": None,
            "data_left_server": "No",
        }
        if meta:
            record["meta"] = meta
        with open(_record_path(self.dir, record_id), "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        return record

    def get(self, record_id):
        """Pending record by id, or None."""
        path = _record_path(self.dir, record_id)
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)

    def list_pending(self):
        """Pending records, oldest first."""
        records = []
        for name in sorted(os.listdir(self.pending_dir)):
            if not name.endswith(".json"):
                continue
            with open(os.path.join(self.pending_dir, name), encoding="utf-8") as handle:
                records.append(json.load(handle))
        records.sort(key=lambda r: r.get("created_at", ""))
        return records

    def _decide(self, record_id, verdict, by, reason=None):
        record = self.get(record_id)
        if record is None:
            raise KeyError("no pending record %s" % record_id)
        record["status"] = verdict
        record["verdict"] = verdict
        record["decided_at"] = _now_iso()
        record["decided_by"] = by
        record["reason"] = reason
        log_path = self.approved_log if verdict == "approved" else self.rejected_log
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.remove(_record_path(self.dir, record_id))
        return record

    def approve(self, record_id, by="operator"):
        """Mark a pending record approved and append it to the signal log."""
        return self._decide(record_id, "approved", by)

    def reject(self, record_id, reason, by="operator"):
        """Mark a pending record rejected and append it to the signal log."""
        if not reason:
            raise ValueError("a rejection needs a reason")
        return self._decide(record_id, "rejected", by, reason=reason)

    def edit(self, record_id, new_output):
        """Replace the output text of a pending record. It stays pending
        until a human approves it."""
        record = self.get(record_id)
        if record is None:
            raise KeyError("no pending record %s" % record_id)
        record["output"] = new_output
        record["status"] = "edited"
        with open(_record_path(self.dir, record_id), "w", encoding="utf-8") as handle:
            json.dump(record, handle, indent=2, ensure_ascii=False)
        return record

    def read_signal_log(self):
        """All decided records, approved and rejected, oldest first."""
        entries = []
        for log_path, verdict in ((self.approved_log, "approved"),
                                  (self.rejected_log, "rejected")):
            if not os.path.exists(log_path):
                continue
            with open(log_path, encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        entries.append(json.loads(line))
        entries.sort(key=lambda r: r.get("decided_at") or r.get("created_at", ""))
        return entries

    def signal_summary(self):
        """Counts and approval rates from the signal log. This is the data
        the router learns from in a later version."""
        entries = self.read_signal_log()
        by_model = {}
        by_kind = {}
        for entry in entries:
            model = entry.get("model", "?")
            kind = entry.get("kind", "?")
            verdict = entry.get("verdict", "?")
            for bucket, key in ((by_model, model), (by_kind, kind)):
                stats = bucket.setdefault(key, {"approved": 0, "rejected": 0})
                if verdict in stats:
                    stats[verdict] += 1
        for bucket in (by_model, by_kind):
            for stats in bucket.values():
                total = stats["approved"] + stats["rejected"]
                stats["total"] = total
                stats["approval_rate"] = (
                    round(stats["approved"] / total, 3) if total else None
                )
        return {
            "total_decided": len(entries),
            "by_model": by_model,
            "by_kind": by_kind,
        }
