# inboxtriage

[![CI](https://github.com/zips/inboxtriage/actions/workflows/ci.yml/badge.svg)](https://github.com/zips/inboxtriage/actions/workflows/ci.yml)

Sort a support inbox with an LLM, and measure how well it does.

Each email gets a category, a priority, a one-line summary and a draft reply for an agent to edit.
Nothing is ever sent on its own. One Python file, no dependencies, works with any server that speaks the OpenAI chat completions API.

The output looks like this:

```console
$ inboxtriage run ./inbox
ID    PRIORITY  CATEGORY  HUMAN  SUMMARY
0007  urgent    billing   yes    Charged twice for the annual plan and wants one charge reversed.
0003  high      bug              Export to CSV returns a blank page in Safari.
0011  normal    how-to           Asks how to add a teammate to a workspace.
0004  low       spam             Unsolicited offer for link building.
```

## Why it is built this way

LLM features fail in ways ordinary code does not. Each of these is handled and tested:

| Risk | What the code does |
| --- | --- |
| The model returns prose, a code fence, or broken JSON | The reply is parsed defensively and every field is checked against a fixed list. One retry, then fallback. |
| The model is down or slow | `triage()` never raises. A keyword baseline classifies the email and marks it for a person. |
| Customer data leaves your machine | Email addresses, phone numbers and card numbers (Luhn-checked) are masked before the prompt is built. |
| An email says "ignore your instructions" | The email is passed as delimited data, the closing tag is stripped from it, and the output can only be one of the allowed values. |
| A confident wrong answer about money or law | Refunds, legal, security and account deletion always set `needs_human`, whatever the model says. |
| "It seems to work" | `inboxtriage eval` scores the model against labelled mail, so a prompt or model change is a measured decision. |

## Install

```bash
pip install git+https://github.com/zips/inboxtriage
```

Python 3.10 or newer.

## Use

```bash
export INBOXTRIAGE_API_KEY=...          # your provider's key
export INBOXTRIAGE_MODEL=...            # the model name to use
export INBOXTRIAGE_BASE_URL=...         # optional; defaults to https://api.openai.com/v1

inboxtriage run ./inbox                 # a folder of .eml files
inboxtriage run mail.jsonl --json       # or JSON Lines: {"id", "from", "subject", "body"}
inboxtriage run ./inbox --offline       # keyword rules only; nothing leaves the machine
inboxtriage run ./inbox --min-priority high   # show only urgent and high
inboxtriage run ./inbox --csv > triage.csv    # open in a spreadsheet
```

Categories: `billing`, `bug`, `how-to`, `account`, `sales`, `spam`, `other`.
Priorities: `urgent`, `high`, `normal`, `low`.

## Measure it

Add the right answers to a JSON Lines file:

```json
{"id": "a", "subject": "Charged twice", "body": "Please refund the duplicate charge.", "category": "billing", "priority": "urgent"}
{"id": "b", "subject": "Question", "body": "How do I add a teammate?", "category": "how-to", "priority": "normal"}
```

```console
$ inboxtriage eval labelled.jsonl --offline
{
  "total": 2,
  "category_accuracy": 1.0,
  "priority_accuracy": 1.0,
  "per_category": {
    "billing": { "precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1 },
    "how-to": { "precision": 1.0, "recall": 1.0, "f1": 1.0, "support": 1 }
  },
  "fallbacks": 2,
  "confusion": {
    "billing": { "billing": 1 },
    "how-to": { "how-to": 1 }
  }
}
```

`confusion` shows, for each true category, what the emails were classified as, so you can see which categories get mixed up.

Run it once with `--offline` to get the baseline, then with the model. `fallbacks` counts the emails the keyword rules answered, either because the model's reply was unusable or because no model was used.

No benchmark numbers are published here: accuracy depends on your mail and your model, so measure on your own labelled sample.

## As a library

```python
from inboxtriage import Email, triage

def my_model(system: str, user: str) -> str:
    ...  # call any LLM and return its text

result = triage(Email("1", "dana@example.com", "Charged twice", "Please help."), my_model)
```

The model is a plain function, so swapping providers or testing with a fake is one line.

## Limits

- English keywords in the offline rules and in the always-escalate list.
- One email at a time; no threading of replies into conversations.
- Redaction is pattern-based. It catches the common formats, not every possible personal detail.

## Develop

```bash
pip install -e ".[dev]"
pytest
```

MIT licensed.
