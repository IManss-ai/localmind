# LocalMind

LocalMind puts small language models inside a firm, on its own machines,
and wires them into its routine work. Private work never leaves the
building.

Most firms that want AI for routine work end up on a public model. Their
data goes to someone else's servers and the bill grows with every token.
Running open models on their own machines avoids that, but it means picking
a model and finding a GPU for it, then wiring it into the tools they
already use. Most firms don't have anyone who can do that, so LocalMind
does the wiring for them.

The founder already does this at GSI. His boss has reports that can't go
on a public model, so the reports run on a local model on the firm's own
machines.

Version 0.1 is the first working piece. It routes a routine task to the
right local model and runs it, then holds the output for a human to
approve. The router learns from the log of those approvals which model
handles which task best.

## What it does

Routing is a lookup in config.yaml. A task kind maps to a model, and an
unknown kind falls back to the default and says so instead of guessing.
The runner calls the Ollama API on the local machine with timeouts and
retries, and if Ollama is down the run fails with a plain message and
nothing is queued. Every output waits as pending until a human approves it
from the command line. The same command lets you reject it or edit it
first. Approved and rejected outputs are logged with the verdict, and
`localmind log` shows approval rates per model and per kind. That's the
data the router learns from.

## Quickstart

Needs Python 3.10 or newer and PyYAML. Ollama has to run on the same
machine with at least one model pulled.

```bash
pip install -r requirements.txt
python3 -m localmind.cli config-check
```

config-check lists the registry and finds the Ollama host, then tells you
which models are on the machine.

Run a task:

```bash
python3 -m localmind.cli run --kind summarize --input doc.md
```

The output is saved as pending. Approve it:

```bash
python3 -m localmind.cli approve lm-abc12345
```

See the queue and the signal:

```bash
python3 -m localmind.cli list
python3 -m localmind.cli log
```

Use `--kind auto` to classify the input first and then route it to the kind
the classifier picks.

## Demo

demo/sample-memo.md is a fictional law firm memo, and the demo runs two
tasks on it against the real local model: summarize, and extract the action
items.

```bash
python3 demo/run_demo.py --approve
```

Recorded run, December 10, 2026, on the laptop against the local 30B
model (huihui:latest). Summarize took 54.7 seconds. Extract took 10.8
seconds. Both outputs went to the queue and were approved, so the signal
log shows 2 approved and 0 rejected. The summary kept the memo's numbers
and dates intact. The extract pulled all five action items with the right
owners and deadlines. The full outputs are in demo/output/.

## How the learning loop works

Each task runs as a round of feedback. The model drafts something and a
human decides what happens to it. That decision is what the system learns
from. Version 0.1 records the signal in runs/approved.jsonl and
runs/rejected.jsonl, and the `log` command turns it into approval rates
per model and per kind. A later version uses those rates to re-weight the
router and fine-tunes the local model on approved outputs, on the firm's
own machines.

## What version 0.1 does not do

Version 0.1 records the signal but does not learn in real time, so
re-weighting the router comes next. It has no cloud fallback yet and no
authentication, so one operator runs it on one machine.

## Stack

Python 3.10+, PyYAML, Ollama. There are no API keys to set up and no paid
service to buy.

## The audit agent

The audit agent is the engine demo that came before this. It runs a local
30B model over a trial balance and finds anomalies with evidence attached
to each one. Nothing goes out without a phone approval. LocalMind is the
general product, and the audit agent is one task it can run.

https://github.com/IManss-ai/audit-agent
