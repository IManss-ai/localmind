"""LocalMind command line.

    python3 -m localmind.cli run --kind summarize --input doc.md
    python3 -m localmind.cli list
    python3 -m localmind.cli show lm-abc12345
    python3 -m localmind.cli approve lm-abc12345
    python3 -m localmind.cli reject lm-abc12345 --reason "missed the deadline"
    python3 -m localmind.cli edit lm-abc12345 --file fixed.txt
    python3 -m localmind.cli edit lm-abc12345 --file fixed.txt --approve
    python3 -m localmind.cli stats
    python3 -m localmind.cli export --format csv --output signal.csv
    python3 -m localmind.cli log
    python3 -m localmind.cli config-check

A run drafts output with a local model and saves it as pending. The router
picks among the candidate models for the kind using past human verdicts.
Nothing leaves the queue until a human approves it. Use --kind auto to
classify the input first and then route it to the kind the classifier
picks.

The cloud lane is off unless the config enables it. With the lane enabled,
a failed local run falls back to the cloud endpoint and the record says
the data left the machine. Use --lane local to forbid that fallback for
one run. Use --lane cloud to run on the cloud endpoint directly. That
still needs the config to enable the lane first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from .cloud import CloudClient, CloudError
from .config import load_config, resolve_queue_dir
from .queue import ApprovalQueue
from .router import candidate_scores, known_kinds, model_score, route
from .runner import OllamaClient, OllamaError


def _build_client(config):
    settings = config.ollama
    return OllamaClient(
        hosts=settings.hosts,
        timeout_seconds=settings.timeout_seconds,
        retries=settings.retries,
        retry_backoff_seconds=settings.retry_backoff_seconds,
    )


def _build_cloud_client(config):
    settings = config.cloud
    return CloudClient(
        base_url=settings.base_url,
        model=settings.model,
        api_key_env=settings.api_key_env,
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


def _run_cloud(config, selected, full_prompt, reason, model_override=None):
    if not config.cloud.enabled:
        raise CloudError(
            "cloud lane is disabled in config. Set cloud.enabled to true "
            "to allow it")
    client = _build_cloud_client(config)
    if model_override:
        client.model = model_override
    result = client.generate(
        prompt=full_prompt,
        temperature=selected.temperature,
    )
    result["fallback_reason"] = reason
    return result


def _run_task(config, client, queue, kind, input_text, model_override=None,
              lane="auto"):
    if lane not in ("auto", "local", "cloud"):
        raise ValueError("lane must be auto, local, or cloud")
    # Router learning reads the same log the human verdicts write to.
    selected = route(config, kind, history=queue.read_signal_log())
    if model_override and lane != "cloud":
        selected.model = model_override
        selected.note = "model override %s" % model_override
    prompt = config.prompt_for(kind)
    full_prompt = "%s\n\n%s" % (prompt, input_text) if prompt else input_text
    if lane == "cloud":
        result = _run_cloud(config, selected, full_prompt,
                            "explicit cloud lane",
                            model_override=model_override)
    else:
        try:
            result = client.generate(
                model=selected.model,
                prompt=full_prompt,
                temperature=selected.temperature,
                num_ctx=selected.num_ctx,
            )
            result.setdefault("lane", "local")
        except OllamaError as err:
            if lane != "auto" or not config.cloud.enabled:
                raise
            result = _run_cloud(config, selected, full_prompt, str(err),
                                model_override=model_override)
    selected.lane = result.get("lane", "local")
    meta = {
        "host": result["host"],
        "total_duration_ms": result.get("total_duration_ms"),
        "route_note": selected.note,
        "router_score": round(selected.score, 3),
        "router_decided": selected.decided,
    }
    if result.get("fallback_reason"):
        meta["fallback_reason"] = result["fallback_reason"]
    record = queue.submit(
        kind=kind,
        model=result["model"],
        input_text=input_text,
        prompt=full_prompt,
        output=result["text"],
        meta=meta,
        lane=selected.lane,
    )
    return record, result, selected


def cmd_run(args, config):
    input_text = _read_input(args)
    queue = ApprovalQueue(resolve_queue_dir(config))
    client = _build_client(config)
    kind = args.kind
    if kind == "auto":
        picked, _, _ = _run_task(config, client, queue, "classify",
                                 input_text, lane=args.lane)
        answer = (picked["output"] or "").strip().split()
        guessed = answer[0].strip().lower().strip(".,:") if answer else ""
        if guessed not in known_kinds(config) or guessed == "classify":
            print("classifier answered %r, could not route it" % picked["output"])
            print("pending classify record: %s" % picked["id"])
            return 0
        print("classifier picked kind: %s" % guessed)
        kind = guessed
    record, result, selected = _run_task(
        config, client, queue, kind, input_text,
        model_override=args.model, lane=args.lane,
    )
    if selected.note:
        print("note: %s" % selected.note)
    if selected.lane == "cloud":
        print("warning: cloud lane ran this task. The input left this "
              "machine.")
    print("run saved, pending approval: %s" % record["id"])
    print("kind: %s  model: %s  lane: %s  host: %s"
          % (kind, result["model"], selected.lane, result["host"]))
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
        print("%s  %-10s %-20s %-8s %s  %s" % (
            record["id"],
            record.get("kind", "?"),
            record.get("model", "?"),
            record.get("lane", "local"),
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
    edited_note = " after edit" if record.get("edited") else ""
    print("approved %s%s (kind %s, model %s)" % (
        record["id"], edited_note, record["kind"], record["model"]))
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
    if args.file and args.text:
        print("edit needs --file or --text, not both", file=sys.stderr)
        return 1
    if args.file:
        with open(args.file, encoding="utf-8") as handle:
            new_output = handle.read()
    elif args.text:
        new_output = args.text
    else:
        print("edit needs --file FILE or --text TEXT", file=sys.stderr)
        return 1
    try:
        record = queue.edit(args.id, new_output)
    except KeyError:
        print("no pending record %s" % args.id, file=sys.stderr)
        return 1
    except ValueError as err:
        print(str(err), file=sys.stderr)
        return 1
    if args.approve:
        record = queue.approve(args.id, by=args.by)
        print("edited and approved %s (kind %s, model %s, edits %s)" % (
            record["id"], record["kind"], record["model"],
            record["edit_count"]))
        print("verdict written to the signal log")
        return 0
    print("edited %s, still pending approval" % record["id"])
    print("approve it with: python3 -m localmind.cli approve %s" % record["id"])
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
    print("run stats for approval rates per model inside each kind")
    return 0


def cmd_stats(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    history = queue.read_signal_log()
    summary = queue.signal_summary()
    print("decided records: %s" % summary["total_decided"])
    print("edited approvals: %s" % summary["edited_approved"])
    print("score counts a clean approval as %s, an edited approval as %s, "
          "and a rejection as %s, divided by decided plus prior %s" % (
              config.router.clean_approve_points,
              config.router.edited_approve_points,
              config.router.reject_points,
              config.router.prior_weight))
    kinds = list(known_kinds(config))
    for kind in sorted(summary["by_model_kind"]):
        if kind not in kinds:
            kinds.append(kind)
    for kind in kinds:
        rows = []
        seen = set()
        if kind in config.registry:
            for score in candidate_scores(config, kind, history):
                rows.append(score)
                seen.add(score["model"])
        for model in sorted(summary["by_model_kind"].get(kind, {})):
            if model not in seen:
                rows.append(model_score(history, kind, model,
                                        config.router))
        for score in rows:
            rate = score["approval_rate"]
            print("%s %s decided=%d clean=%d edited=%d rejected=%d "
                  "approval_rate=%s score=%.3f" % (
                      kind, score["model"], score["decided"],
                      score["clean_approved"], score["edited_approved"],
                      score["rejected"],
                      "none" if rate is None else "%.3f" % rate,
                      score["score"]))
    return 0


def cmd_export(args, config):
    queue = ApprovalQueue(resolve_queue_dir(config))
    text = queue.export_log(args.format)
    count = len(queue.read_signal_log())
    if args.output:
        with open(args.output, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
        print("exported %d decided records to %s as %s"
              % (count, args.output, args.format))
    else:
        sys.stdout.write(text)
    return 0


def cmd_config_check(args, config):
    print("config: %s" % config.source_path)
    print("default model: %s" % config.default_model)
    print("registry:")
    for kind in known_kinds(config):
        entry = config.registry[kind]
        print("  %-10s %s temp=%s ctx=%s" % (
            kind, entry.model, entry.temperature, entry.num_ctx))
        candidates = [c.model for c in entry.all_candidates()]
        if len(candidates) > 1:
            print("  %-10s candidates in config order: %s"
                  % ("", ", ".join(candidates)))
    print("router: prior %s, clean %s, edited %s, reject %s" % (
        config.router.prior_weight,
        config.router.clean_approve_points,
        config.router.edited_approve_points,
        config.router.reject_points))
    if config.cloud.enabled:
        key_state = ("set" if os.environ.get(config.cloud.api_key_env)
                     else "missing")
        print("cloud lane: enabled, model %s, endpoint %s, key env %s is %s"
              % (config.cloud.model, config.cloud.base_url,
                 config.cloud.api_key_env, key_state))
    else:
        print("cloud lane: disabled")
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
    wanted = {config.default_model}
    for entry in config.registry.values():
        wanted.update(c.model for c in entry.all_candidates())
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
    run.add_argument("--lane", choices=["auto", "local", "cloud"],
                     default="auto",
                     help="auto falls back to cloud only when config "
                          "enables it, local never leaves, cloud runs on "
                          "the cloud endpoint when config enables it")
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
    edit.add_argument("--file", help="file with the new output")
    edit.add_argument("--text", help="new output text")
    edit.add_argument("--approve", action="store_true",
                      help="approve the record right after the edit")
    edit.add_argument("--by", default="operator")
    edit.set_defaults(func=cmd_edit)

    log = sub.add_parser("log", help="show the approval signal log summary")
    log.set_defaults(func=cmd_log)

    stats = sub.add_parser(
        "stats",
        help="approval rate and router score per model and kind")
    stats.set_defaults(func=cmd_stats)

    export = sub.add_parser("export", help="export decided records")
    export.add_argument("--format", choices=["json", "csv"], default="json")
    export.add_argument("--output", help="write to this file instead of stdout")
    export.set_defaults(func=cmd_export)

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
    except (OllamaError, CloudError) as err:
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
