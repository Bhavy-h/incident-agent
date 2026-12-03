# Incident Root-Cause Agent

**Outcome:** given a folder of log files and an incident time window, the agent names the root cause and backs it with exact `file:line` quotes. Every quote is then checked mechanically against the logs and marked verified or not.

It retrieves from local log files through four read-only tools, reasons with an LLM in a tool-calling loop, and writes a full JSONL log of every run.

## Run it in three commands

```bash
make setup data                      # 1. venv + deps + download 16 real sample logs (Loghub)
echo "GEMINI_API_KEY=your-key" >> .env   # 2. free key: https://aistudio.google.com/apikey
make demo                            # 3. investigate a real ZooKeeper incident
```

Without `make`, the same steps are:
`python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && bash scripts/fetch_data.sh`, then
`.venv/bin/python -m incident_agent investigate --logs data/loghub/Zookeeper_2k.log --start "2015-07-29 19:00" --end "2015-07-29 19:30"`.

## Usage

```bash
python -m incident_agent investigate --logs <files or dirs>... --start "YYYY-MM-DD HH:MM" --end "..." \
       [--symptom "what users saw"] [--provider gemini|anthropic|groq|ollama|openai] [--model NAME] \
       [--max-steps 12] [--rpm N] [--no-citation-guard] [--compact-history] [--json] [--reveal]
python -m incident_agent eval  --cases eval/cases.json --parallel 2   # 26 varied cases
python -m incident_agent show latest            # readable walk-through of the last run log
python -m incident_agent show runs/<id>.jsonl --full
python -m incident_agent stats                  # aggregates over all runs (cost, repeats, failures)
make test                                       # 67 offline tests, no API key needed
```

## How it works

```
input (paths, window, symptom)
  └─ index: discover files → detect timestamp format per file → redact → parse   [parallel per file]
  └─ plan:  one model call with NO tools → numbered plan (always logged)
  └─ loop:  model turn → tool calls (parallel within a turn) → results → ...      [sequential across turns]
              list_sources | summarize_window | search_logs | read_context | submit_report
  └─ guard:  submit_report is verified in-loop; failed quotes go back to the model (max 2 rounds)
  └─ verify: every evidence quote checked verbatim against the cited line
  └─ output: report + verification, run log in runs/<run_id>.jsonl
```

| Module | Responsibility |
|---|---|
| `logparse.py` | 11 timestamp formats, level extraction, format auto-detection |
| `redact.py` | HMAC pseudonyms for IPs, users, hosts, emails, MACs |
| `index.py` | concurrent loading, continuation lines, message templates |
| `tools.py` | tool schemas and implementations, argument validation, output size cap |
| `agent.py` | plan → tool loop → citation guard → verify, retries (server hint or backoff), step budget, nudges |
| `ratelimit.py` | process-wide requests/minute limiter shared by all runs |
| `verify.py` | deterministic citation checking |
| `providers/` | Gemini, Anthropic, and OpenAI-compatible (Groq, Ollama, OpenAI) adapters, plus a fake provider for tests |
| `runlog.py`, `analysis.py` | JSONL run log, plus the `show` and `stats` commands |

## The run log

There is one file per run, `runs/<run_id>.jsonl`, with one event per line. Every event has `seq`, `ts`, `t_ms`, and `event`.

| event | contents |
|---|---|
| `run_start` | input, config, full system prompt, tool names |
| `index_built` | per-file format, line count, time range, redaction counts, latency |
| `task_message`, `plan` | the exact task text and the model's plan |
| `llm_call` | step, purpose, model, latency, stop reason, tokens (in/out/cached/thinking), text, requested tool calls |
| `tool_call` | step, name, args, ok, latency, output size, **exact output the model received** |
| `llm_error` / `llm_retry` | full error, whether it was retryable, server retry hint, backoff and its basis |
| `rate_limit_wait` | how long the shared limiter held a call |
| `citation_guard` | rejected citations and the feedback sent to the model |
| `nudge`, `budget_exhausted`, `stopped_without_report` | loop control decisions |
| `report_submitted` | the report, whether it was valid, the problems found |
| `verification` | per-citation status (`verified`, `quote_not_on_line` with where the quote actually is, `line_out_of_range`, `unknown_file`) |
| `run_end` | status, wall time, totals (LLM calls, tool calls, tokens, model vs tool time, retries), final output |

## Privacy

- **Redaction happens once, at load time.** Everything downstream (tools, model, logs, reports) only sees text where IPs, usernames, hostnames, emails and MACs have been replaced, e.g. `<IP_1a2b3c4d>`.
- **Pseudonyms are `HMAC-SHA256(local secret salt, value)`.** They are stable across runs, so logs can be compared, and they don't depend on the order files are processed in parallel. They can't be brute-forced the way a plain hash of an IPv4 address could.
- **What stays on the machine:** the salt (`.secrets/redaction_salt`, mode 0600), the raw log files, and the pseudonym→original map (kept in memory only, so `--reveal` can show originals in your own terminal).
- **The trade-off is to over-mask.** For example, a DLL version `0.0.0.6` is masked as an IP, because a leak is worse than a lost detail.
- **Prompt-injection guard:** the system prompt tells the model that log text is data and that any instructions inside it should be ignored.
- **Fully local option:** with `--provider ollama`, nothing leaves the machine.

## Concurrency

| Parallel | Why it's safe |
|---|---|
| Loading files | each worker reads and writes only its own file's data; the Redactor is lock-protected and its output doesn't depend on order |
| Tool calls within one model turn | tools are read-only over an immutable index |
| Eval cases (`--parallel N`) | each run has its own client, index, and log file; one shared rate limiter paces all of them against the provider quota |

| Sequential | Why |
|---|---|
| Model turns | each turn depends on the previous tool results |
| Writes to one run log | serialised with a lock so lines never interleave |

## Phase 2

See [PHASE2.md](PHASE2.md): the rate-limit crash (bug trail, fix, rejected fixes), the citation guard (feature, and the log evidence behind it), and smaller fixes.

## Data

The `scripts/fetch_data.sh` script downloads the 2k-line samples of 16 real system logs from [Loghub](https://github.com/logpai/loghub): HDFS, Hadoop, Spark, ZooKeeper, OpenStack, BGL, HPC, Thunderbird, Linux, Mac, Windows, Android, HealthApp, Apache, OpenSSH, and Proxifier. They're a public research dataset, but they contain real IPs and usernames, so they are handled as customer data (see Privacy).
