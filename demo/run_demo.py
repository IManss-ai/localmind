#!/usr/bin/env python3
"""Demo: one real routine task end to end against the local model.

Reads demo/sample-memo.md (a fictional law firm memo), runs two tasks
against the local Ollama model on the local lane only, queues both
outputs for approval, and
saves the real outputs to demo/output/.

    python3 demo/run_demo.py [--approve]

With --approve the demo also approves both outputs, so the signal log gets
real entries and `python3 -m localmind.cli log` shows the result. That flag
is demo only. In real use a human runs the approve command.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from localmind.cli import _build_client, _run_task  # noqa: E402
from localmind.config import load_config, resolve_queue_dir  # noqa: E402
from localmind.queue import ApprovalQueue  # noqa: E402
from localmind.runner import OllamaError  # noqa: E402


def main():
    approve = "--approve" in sys.argv
    config_path = os.path.join(PROJECT_ROOT, "config.yaml")
    config = load_config(config_path)
    memo_path = os.path.join(PROJECT_ROOT, "demo", "sample-memo.md")
    with open(memo_path, encoding="utf-8") as handle:
        memo = handle.read()

    queue = ApprovalQueue(resolve_queue_dir(config))
    client = _build_client(config)

    host = client.find_host()
    if host is None:
        print("demo failed: Ollama is not reachable at %s"
              % ", ".join(config.ollama.hosts))
        return 1

    out_dir = os.path.join(PROJECT_ROOT, "demo", "output")
    os.makedirs(out_dir, exist_ok=True)
    run_meta = {
        "demo": "sample-memo summarize + extract",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": host,
        "data_left_server": "No",
        "tasks": {},
    }

    try:
        record, result, _ = _run_task(config, client, queue, "summarize", memo,
                                      lane="local")
    except OllamaError as err:
        print("demo failed on summarize: %s" % err)
        return 2
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as handle:
        handle.write(result["text"])
    run_meta["tasks"]["summarize"] = {
        "record_id": record["id"],
        "model": result["model"],
        "total_duration_ms": result.get("total_duration_ms"),
        "output_file": "demo/output/summary.md",
    }
    print("summarize done: %s (%s, %s)"
          % (record["id"], result["model"], result["host"]))

    try:
        record2, result2, _ = _run_task(config, client, queue, "extract", memo,
                                        lane="local")
    except OllamaError as err:
        print("demo failed on extract: %s" % err)
        return 2
    with open(os.path.join(out_dir, "actions.md"), "w", encoding="utf-8") as handle:
        handle.write(result2["text"])
    run_meta["tasks"]["extract"] = {
        "record_id": record2["id"],
        "model": result2["model"],
        "total_duration_ms": result2.get("total_duration_ms"),
        "output_file": "demo/output/actions.md",
    }
    print("extract done: %s (%s, %s)"
          % (record2["id"], result2["model"], result2["host"]))

    with open(os.path.join(out_dir, "run.json"), "w", encoding="utf-8") as handle:
        json.dump(run_meta, handle, indent=2, ensure_ascii=False)

    print("pending queue:")
    for pending in queue.list_pending():
        print("  %s %s %s" % (pending["id"], pending["kind"], pending["model"]))

    if approve:
        queue.approve(record["id"], by="demo")
        queue.approve(record2["id"], by="demo")
        print("demo approved both outputs, signal log updated")
        summary = queue.signal_summary()
        print("signal log: %s decided, %s"
              % (summary["total_decided"], summary["by_model"]))
    else:
        print("outputs are pending. Approve them with:")
        print("  python3 -m localmind.cli approve %s" % record["id"])
        print("  python3 -m localmind.cli approve %s" % record2["id"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
