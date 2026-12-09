"""LocalMind command line.

    python3 -m localmind.cli run --kind summarize --input doc.md
    python3 -m localmind.cli list
    python3 -m localmind.cli show lm-abc12345
    python3 -m localmind.cli approve lm-abc12345
    python3 -m localmind.cli reject lm-abc12345 --reason "missed the deadline"
    python3 -m localmind.cli edit lm-abc12345 --file fixed.txt
    python3 -m localmind.cli log
    python3 -m localmind.cli config-check

A run drafts output with the local model and saves it as pending. Nothing
leaves the queue until a human approves it. Use --kind auto to classify
the input first and then route it to the kind the classifier picks.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .config import load_config, resolve_queue_dir
from .queue import ApprovalQueue
from .router import known_kinds, route
from .runner import OllamaClient, OllamaError


def _build_client(config):
    settings = config.ollama
    return OllamaClient(
        hosts=settings.hosts,
        timeout_seconds=settings.timeout_seconds,
        retries=settings.retries,
        retry_backoff_seconds=settings.retry_backoff_seconds,
    )


def _read_input(args):
    if args.input:
        with open(args.input, encoding="utf-8") as handle:
            return handle.read()
    if args.text:
        return args.text
    raise ValueError("run needs --input FILE or --text TEXT")


def _run_task(config, client, queue, kind, input_text, model_override=None):
    selected = route(config, kind)
    if model_override:
        selected.model = model_override
    prompt = config.prompt_for(kind)
    full_prompt = "%s\n\n%s" % (prompt, input_text) if prompt else input_text
    result = client.generate(
        model=selected.model,
        prompt=full_prompt,
        temperature=selected.temperature,
        num_ctx=selected.num_ctx,
    )
    record = queue.submit(
        kind=kind,
        model=result["model"],
        input_text=input_text,
        prompt=full_prompt,
        output=result["text"],
        meta={
            "host": result["host"],
            "total_duration_ms": result.get("total_duration_ms"),
            "route_note": selected.note,
        },
    )
    return record, result, selected


def cmd_run(args, config):
    input_text = _read_input(args)
    queue = ApprovalQueue(resolve_queue_dir(config))
    client = _build_client(config)
    kind = args.kind
    if kind == "auto":
        picked, _, _ = _run_task(config, client, queue, "classify", input_text)
        answer = (picked["output"] or "").strip().split()
        guessed = answer[0].strip().lower().strip(".,:") if answer else ""
        if guessed not in known_kinds(config) or guessed == "classify":
            print("classifier answered %r, could not route it" % picked["output"])
            print("pending classify record: %s" % picked["id"])
            return 0
        print("classifier picked kind: %s" % guessed)
        kind = guessed
    record, result, selected = _run_task(
        config, client, queue, kind, input_text, model_override=args.model
    )
    if selected.note:
        print("note: %s" % selected.note)
    print("run saved, pending approval: %s" % record["id"])
    print("kind: %s  model: %s  host: %s" % (kind, result["model"], result["host"]))
    if result.get("total_duration_ms") is not None:
        print("model took %.1f seconds" % (result["total_duration_ms"] / 1000.0))
    print("--- output ---")
    print(result["text"])
    print("--- end output ---")
    print("approve it with: python3 -m localmind.cli approve %s" % record["id"])
    return 0


def cmd_list(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    pending = queue.list_pending()
    if not pending:
        print("queue is empty")
        return 0
    for record in pending:
        print("%s  %-10s %-20s %s  %s" % (
            record["id"],
            record.get("kind", "?"),
            record.get("model", "?"),
            record.get("status", "?"),
            record.get("created_at", ""),
        ))
    return 0


def cmd_show(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    record = queue.get(args.id)
    if record is None:
        print("no pending record %s" % args.id, file=sys.stderr)
        return 1
    print(json.dumps(record, indent=2, ensure_ascii=False))
    return 0


def cmd_approve(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    try:
        record = queue.approve(args.id, by=args.by)
    except KeyError:
        print("no pending record %s" % args.id, file=sys.stderr)
        return 1
    print("approved %s (kind %s, model %s)" % (
        record["id"], record["kind"], record["model"]))
    print("verdict written to the signal log")
    return 0


def cmd_reject(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    try:
        record = queue.reject(args.id, reason=args.reason, by=args.by)
    except KeyError:
        print("no pending record %s" % args.id, file=sys.stderr)
        return 1
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 1
    print("rejected %s: %s" % (record["id"], record["reason"]))
    print("verdict written to the signal log")
    return 0


def cmd_edit(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    with open(args.file, encoding="utf-8") as handle:
        new_output = handle.read()
    try:
        record = queue.edit(args.id, new_output)
    except KeyError:
        print("no pending record %s" % args.id, file=sys.stderr)
        return 1
    print("edited %s, still pending approval" % record["id"])
    return 0


def cmd_log(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    summary = queue.signal_summary()
    print("decided records: %s" % summary["total_decided"])
    print("by model:")
    for model, stats in sorted(summary["by_model"].items()):
        print("  %s: %s approved, %s rejected, rate %s" % (
            model, stats["approved"], stats["rejected"],
            stats["approval_rate"]))
    print("by kind:")
    for kind, stats in sorted(summary["by_kind"].items()):
        print("  %s: %s approved, %s rejected, rate %s" % (
            kind, stats["approved"], stats["rejected"],
            stats["approval_rate"]))
    return 0


def cmd_config_check(args, config):
    print("config: %s" % config.source_path)
    print("default model: %s" % config.default_model)
    print("registry:")
    for kind in known_kinds(config):
        entry = config.registry[kind]
        print("  %-10s %s temp=%s ctx=%s" % (
            kind, entry.model, entry.temperature, entry.num_ctx))
    client = _build_client(config)
    host = client.find_host()
    if host is None:
        print("Ollama: not reachable at %s" % ", ".join(config.ollama.hosts))
        return 1
    print("Ollama host: %s" % host)
    try:
        models = client.list_models(host=host)
    except OllamaError as err:
        print("Ollama: %s" % err)
        return 1
    print("models on this machine: %s" % (", ".join(models) if models else "none"))
    wanted = {e.model for e in config.registry.values()}
    wanted.add(config.default_model)
    missing = sorted(w for w in wanted if w not in models)
    if missing:
        print("registry models missing here: %s" % ", ".join(missing))
    else:
        print("every registry model is on this machine")
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="localmind",
        description="Local models on your own machines, with a human "
                    "approving every output.",
    )
    parser.add_argument("--config", default="config.yaml",
                        help="config file (default: config.yaml)")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run a task and queue the output")
    run.add_argument("--kind", required=True,
                     help="task kind from the registry, or auto")
    run.add_argument("--input", help="input file to process")
    run.add_argument("--text", help="input text to process")
    run.add_argument("--model", help="override the routed model")
    run.set_defaults(func=cmd_run)

    lst = sub.add_parser("list", help="list pending outputs")
    lst.set_defaults(func=cmd_list)

    show = sub.add_parser("show", help="show one pending record")
    show.add_argument("id")
    show.set_defaults(func=cmd_show)

    approve = sub.add_parser("approve", help="approve a pending output")
    approve.add_argument("id")
    approve.add_argument("--by", default="operator")
    approve.set_defaults(func=cmd_approve)

    reject = sub.add_parser("reject", help="reject a pending output")
    reject.add_argument("id")
    reject.add_argument("--reason", required=True)
    reject.add_argument("--by", default="operator")
    reject.set_defaults(func=cmd_reject)

    edit = sub.add_parser("edit", help="replace the output of a pending record")
    edit.add_argument("id")
    edit.add_argument("--file", required=True, help="file with the new output")
    edit.set_defaults(func=cmd_edit)

    log = sub.add_parser("log", help="show the approval signal log summary")
    log.set_defaults(func=cmd_log)

    check = sub.add_parser("config-check", help="validate config and Ollama")
    check.set_defaults(func=cmd_config_check)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = load_config(args.config)
    except (FileNotFoundError, ValueError) as err:
        print("config error: %s" % err, file=sys.stderr)
        return 1
    try:
        return args.func(args, config)
    except OllamaError as err:
        print("model error: %s" % err, file=sys.stderr)
        return 2
    except (ValueError, KeyError) as err:
        print("error: %s" % err, file=sys.stderr)
        return 1
    except OSError as err:
        print("file error: %s" % err, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
