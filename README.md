# LocalMind

LocalMind puts small language models inside a firm, on its own machines,
and wires them into its routine work. Private work stays in the building
on the local lane.

Most firms that want AI for routine work end up on a public model. Their
data goes to someone else's servers and the bill grows with every token.
Running open models on their own machines avoids that, but it means picking
a model and finding a GPU for it, then wiring it into the tools they
already use. Most firms don't have anyone who can do that, so LocalMind
does the wiring for them.

The founder already does this at GSI. His boss has reports that can't go
on a public model, so the reports run on a local model on the firm's own
machines.

Version 0.2 routes a routine task to a candidate local model and runs it,
then holds the output for a human to approve. Human verdicts re-weight
the router. A model that keeps getting approved for a task kind moves
ahead of a model that keeps getting rejected for that same kind. A cloud
fallback lane exists in the code and stays off until the config turns it
on in plain words.

## What it does

Read config.yaml to see the whole setup. Each task kind lists candidate
models in order. The first candidate is the config choice. An unknown
kind falls back to the default model and says so instead of guessing.

Run a task and the runner calls the Ollama API on the local machine with
timeouts and retries. Watch the output land in the queue as pending.
Approve it clean, edit it and then approve it, or reject it with a
reason. Every verdict writes to the signal log with the model, the kind,
the lane, and the edit count. An edited record keeps the original model
output next to the final text.

Check the signal with the stats command. It prints decided count, clean
approvals, edited approvals, rejections, approval rate, and router score
for each model inside each kind. Export the decided records as JSON with
full text or as CSV with one summary row per decision.

## How the router learns

Score each model inside each kind from decided records only.

Count a clean approval as 1.0 points. Count an approval after an edit as
0.5 points. Count a rejection as minus 1.0 points. Divide total points by
decided records plus a prior weight of 2.0. Pick the highest score. Keep
config order on an exact tie.

Run the numbers on two cases. One clean approval scores 1 divided by 3,
which is 0.333. Five clean approvals and one rejection score 4 divided
by 8, which is 0.5. The proven model wins even though the other model has
a perfect rate from one record. A model with no history scores 0. A cold
start routes exactly as the config says.

Change the weights in config.yaml under the router section. The shipped
values match the numbers above. The router only picks among candidates
the config already lists. It does not train model weights.

## Cloud fallback lane

Leave the lane off and nothing leaves the machine. The shipped config
sets enabled to false under the cloud section. A failed local run then
fails with a plain message and queues nothing.

Turn the lane on only by editing the config. Set enabled to true. Set a
base URL for an OpenAI compatible endpoint. Set a model name. Name the
environment variable that holds the key with api_key_env. The code reads
the key from that variable at call time. The config rejects a literal
key. The shipped example names an OpenRouter endpoint and the
nvidia/nemotron-3-ultra-550b-a55b:free model, with the key variable named
OPENROUTER_API_KEY. That example sends nothing while enabled stays false.

Enable the lane and a failed local run falls back to the cloud endpoint.
The command prints a warning. The queue record marks the lane as cloud
and marks data_left_server as Yes. Pass the local lane flag on a run to
forbid fallback for that one run. Pass the cloud lane flag to run on the
cloud endpoint directly. That flag still fails when the config keeps the
lane disabled.

## Quickstart

Needs Python 3.10 or newer and PyYAML. Ollama has to run on the same
machine with at least one model pulled.

```bash
pip install -r requirements.txt
python3 -m localmind.cli config-check
```

config-check lists the registry, the candidate order, the router weights,
and the cloud lane state. It finds the Ollama host and tells you which
models are on the machine. It never prints a key value.

Run a task:

```bash
python3 -m localmind.cli run --kind summarize --input doc.md
```

Approve the pending output:

```bash
python3 -m localmind.cli approve lm-abc12345
```

Edit the output and approve it in one command:

```bash
python3 -m localmind.cli edit lm-abc12345 --file fixed.txt --approve
```

See the queue, the stats, and the export:

```bash
python3 -m localmind.cli list
python3 -m localmind.cli stats
python3 -m localmind.cli export --format csv --output signal.csv
python3 -m localmind.cli export --format json --output signal.json
```

Use the auto kind to classify the input first and then route it to the
kind the classifier picks:

```bash
python3 -m localmind.cli run --kind auto --input doc.md
```

Keep one run on the local lane even when the config enables cloud
fallback:

```bash
python3 -m localmind.cli run --kind summarize --input doc.md --lane local
```

## Demo

demo/sample-memo.md is a fictional law firm memo. The demo runs two tasks
on it against the real local model on the local lane only: summarize, and
extract the action items.

```bash
python3 demo/run_demo.py --approve
```

Recorded run, December 10, 2026, on the laptop against the local 30B
model (huihui:latest). Summarize took 54.7 seconds. Extract took 10.8
seconds. Both outputs went to the queue and were approved, so the signal
log shows 2 approved and 0 rejected. The summary kept the memo's numbers
and dates intact. The extract pulled all five action items with the right
owners and deadlines. The full outputs are in demo/output/.

## Tests

Run the full suite from the project root:

```bash
python3 -m unittest discover -s tests
```

The suite holds 97 tests. Fake Ollama and fake cloud servers run on
localhost inside the tests. No test calls a real model. No test uses a
real key. Tests cover router scoring, candidate parsing, cloud fallback
guards, edit then approve, stats output, and log export.

## What version 0.2 does not do

Version 0.2 does not fine-tune any model. It has no authentication and no
multi-user support, so one operator runs it on one machine. The queue is
files on disk. The router score is the simple formula above, with no
recency weighting and no exploration step. The cloud lane has no spend
cap and no per-kind allow list. Enable it only for work that may leave
the machine.

## Stack

Python 3.10 or newer, PyYAML, and Ollama for the local lane. The cloud
lane uses the Python standard library and an OpenAI compatible endpoint.
It needs a key in an environment variable only after a human enables it
in the config.

## The audit agent

The audit agent is the engine demo that came before this. It runs a local
30B model over a trial balance and finds anomalies with evidence attached
to each one. Nothing goes out without a phone approval. LocalMind is the
general product, and the audit agent is one task it can run.

https://github.com/IManss-ai/audit-agent
