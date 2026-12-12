"""Approval queue. File based, no server.

A run produces a pending record. Nothing counts until a human approves it.
A human can edit the output first and then approve it. The record keeps
the original model output, the final output, and an edit count, so an
edited approval stays visibly different from a clean approval. Approved
and rejected records go to append-only logs. Those logs are the training
signal and the router reads them to re-weight model choice per kind.

The signal summary gives counts and approval rates per model, per kind,
and per model inside each kind. Export writes the decided records as JSON
with full text or as CSV with one summary row per decision.
"""

from __future__ import annotations

import csv
import io
import json
import os
import uuid
from datetime import datetime, timezone

EXPORT_CSV_FIELDS = [
    "id", "kind", "model", "lane", "verdict", "edited", "edit_count",
    "decided_by", "created_at", "decided_at", "reason", "data_left_server",
]


def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _record_path(queue_dir, record_id):
    return os.path.join(queue_dir, "pending", "%s.json" % record_id)


def _is_edited(record):
    return bool(record.get("edited") or record.get("edit_count"))


class ApprovalQueue:
    def __init__(self, queue_dir):
        self.dir = os.path.abspath(queue_dir)
        self.pending_dir = os.path.join(self.dir, "pending")
        os.makedirs(self.pending_dir, exist_ok=True)
        self.approved_log = os.path.join(self.dir, "approved.jsonl")
        self.rejected_log = os.path.join(self.dir, "rejected.jsonl")

    def submit(self, kind, model, input_text, prompt, output, meta=None,
               lane="local"):
        """Save a model output as pending. Returns the record."""
        if lane not in ("local", "cloud"):
            raise ValueError("lane must be local or cloud")
        record_id = "lm-%s" % uuid.uuid4().hex[:8]
        record = {
            "id": record_id,
            "kind": kind,
            "model": model,
            "lane": lane,
            "input": input_text,
            "prompt": prompt,
            "output": output,
            "original_output": output,
            "edited": False,
            "edit_count": 0,
            "status": "pending",
            "created_at": _now_iso(),
            "decided_at": None,
            "decided_by": None,
            "verdict": None,
            "reason": None,
            "data_left_server": "Yes" if lane == "cloud" else "No",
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
        """Pending records, oldest first. Edited records stay in the list
        until a human approves or rejects them."""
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
        # Records written before version 0.2 lack the edit fields. Fill
        # them in so every log entry carries the same shape.
        record.setdefault("lane", "local")
        record.setdefault("original_output", record.get("output", ""))
        record["edited"] = _is_edited(record)
        record["edit_count"] = int(record.get("edit_count") or 0)
        record.setdefault("data_left_server",
                          "Yes" if record["lane"] == "cloud" else "No")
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
        """Mark a pending record approved and append it to the signal log.
        Works the same after an edit. The log entry keeps edited true and
        the original output, so the router counts it as a partial win."""
        return self._decide(record_id, "approved", by)

    def reject(self, record_id, reason, by="operator"):
        """Mark a pending record rejected and append it to the signal log."""
        if not reason:
            raise ValueError("a rejection needs a reason")
        return self._decide(record_id, "rejected", by, reason=reason)

    def edit(self, record_id, new_output):
        """Replace the output text of a pending record. It stays in the
        queue until a human approves or rejects it. The first edit saves
        the model output as original_output. Later edits keep that first
        original and raise the edit count."""
        if new_output is None or not str(new_output).strip():
            raise ValueError("an edit needs non-empty output text")
        record = self.get(record_id)
        if record is None:
            raise KeyError("no pending record %s" % record_id)
        if not _is_edited(record):
            record["original_output"] = record.get("output", "")
        record.setdefault("original_output", record.get("output", ""))
        record["output"] = new_output
        record["edited"] = True
        record["edit_count"] = int(record.get("edit_count") or 0) + 1
        record["edited_at"] = _now_iso()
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
        """Counts and approval rates from the signal log.

        by_model and by_kind keep the version 0.1 shape. by_model_kind
        splits each kind by model and separates clean approvals from
        edited approvals. Approval rate counts both kinds of approval.
        The router score weights them differently. See router.py.
        """
        entries = self.read_signal_log()
        by_model = {}
        by_kind = {}
        by_model_kind = {}
        edited_approved = 0
        for entry in entries:
            model = entry.get("model", "?")
            kind = entry.get("kind", "?")
            verdict = entry.get("verdict", "?")
            for bucket, key in ((by_model, model), (by_kind, kind)):
                stats = bucket.setdefault(key, {"approved": 0, "rejected": 0})
                if verdict in stats:
                    stats[verdict] += 1
            stats = by_model_kind.setdefault(kind, {}).setdefault(model, {
                "clean_approved": 0,
                "edited_approved": 0,
                "approved": 0,
                "rejected": 0,
            })
            if verdict == "approved":
                stats["approved"] += 1
                if _is_edited(entry):
                    stats["edited_approved"] += 1
                    edited_approved += 1
                else:
                    stats["clean_approved"] += 1
            elif verdict == "rejected":
                stats["rejected"] += 1
        for bucket in (by_model, by_kind):
            for stats in bucket.values():
                total = stats["approved"] + stats["rejected"]
                stats["total"] = total
                stats["approval_rate"] = (
                    round(stats["approved"] / total, 3) if total else None
                )
        for models in by_model_kind.values():
            for stats in models.values():
                total = stats["approved"] + stats["rejected"]
                stats["total"] = total
                stats["approval_rate"] = (
                    round(stats["approved"] / total, 3) if total else None
                )
        return {
            "total_decided": len(entries),
            "edited_approved": edited_approved,
            "by_model": by_model,
            "by_kind": by_kind,
            "by_model_kind": by_model_kind,
        }

    def export_log(self, export_format="json"):
        """Decided records as a string. JSON keeps every field including
        input and output text. CSV keeps one summary row per decision and
        drops the long text fields."""
        entries = self.read_signal_log()
        if export_format == "json":
            return json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
        if export_format == "csv":
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=EXPORT_CSV_FIELDS,
                                    extrasaction="ignore")
            writer.writeheader()
            for entry in entries:
                row = {field: entry.get(field, "")
                       for field in EXPORT_CSV_FIELDS}
                row["lane"] = entry.get("lane", "local")
                row["edited"] = _is_edited(entry)
                row["edit_count"] = int(entry.get("edit_count") or 0)
                row["data_left_server"] = entry.get(
                    "data_left_server",
                    "Yes" if row["lane"] == "cloud" else "No")
                writer.writerow(row)
            return buffer.getvalue()
        raise ValueError("export format must be json or csv")
