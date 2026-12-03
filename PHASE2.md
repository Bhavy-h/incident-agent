# Phase 2: what the logs showed and what changed

The evidence comes from the first eval: 25 cases plus the demo, 26 run logs in total (`results/run_logs`). The provider was Gemini `gemini-3.5-flash-lite` on the free tier, run with `--parallel 2`.

Baseline from `stats` on those logs:

| Metric | Value |
|---|---|
| Runs | 26: 14 completed, 12 errors |
| Run errors | `ClientError` ×12, all `429 RESOURCE_EXHAUSTED` |
| Runs that needed retries | 21 of 26 |
| Citations verified | 27 / 28 |
| Failed tool calls | `search_logs` ×4 ("query must be a non-empty string"), `search_log` ×1 (unknown tool) |
| Tokens per run | in mean 22,784, out mean 564; time split model 100%, tools 0% |

## Bug: runs crashed on rate limits (12 / 25 eval cases lost)

**Symptom.** Twelve runs ended with `status=error`. Each one had a `run_error` of `ClientError: 429 RESOURCE_EXHAUSTED`. Some died at step 0, before any work was done (for example `spark-healthy`: 0 LLM calls, 33.7s).

**Hypothesis 1: the eval was simply too parallel. Killed.** If that were the whole story, the waits would have absorbed it. But the `llm_retry` events show the same schedule in every failed run, and each run gave up after its last retry:

```
20261203-003744-6c03ce  sleeps [2.43, 4.64, 2.69, 4.63, 8.47, 16.75, 2.98, 4.51, 8.75, 16.95]  -> error
20261203-004233-2ac26e  sleeps [2.32, 4.15, 8.79, 16.61]                                         -> error at step 0
```

The maximum total wait per call was about 2+4+8+16 = 31s.

**Hypothesis 2: the backoff gives up before the quota window resets. Confirmed.** The error text names a per-minute quota:

```
Quota exceeded for metric: generativelanguage.googleapis.com/generate_content_free_tier_requests,
limit: 15, model: gemini-3.5-flash-lite, description: Generate content requests per minute ...
```

A per-minute quota frees slots on a 60s sliding window, so 31s of waiting can never be enough when the window is full. The logs show two more problems:

- The schedule restarts at 2s on every model call (`[2.43, 4.64, 2.69, …]`), so each call stays "polite" on its own.
- The two parallel runs have no shared view of the quota, so they keep hitting it at the same time.

**Problem with the log itself.** `llm_error` cut the error text at 500 characters. Gemini puts its own suggested wait (`Please retry in Ns`, `retryDelay`) at the end of the message, so the log could not show whether the server had said how long to wait. The full error is now kept, up to 4,000 characters.

**Fix**, in `incident_agent/ratelimit.py` and `incident_agent/agent.py`:

1. **A process-wide sliding-window rate limiter**, one per provider and model, shared by every run. It paces calls *before* they are sent. The default for Gemini is 12 requests per minute, leaving headroom under the 15 limit. Set it with `--rpm` or `LLM_RPM`. Every wait is logged as `rate_limit_wait`.
2. **Use the server's hint when there is one.** When the error carries `retry in Ns`, `retryDelay`, or a `retry-after` header, the agent waits that long plus 1s. Otherwise it waits 2, 4, 8, 16, 32, then 60s, which is 6 retries and about 122s in total, longer than the quota window. Each `llm_retry` event records `basis` (`server_hint` or `exponential`).
3. **Fail fast on a daily quota.** A per-day 429 is not retryable, so the run fails with a clear message instead of waiting.
4. **Keep the full error text** in `llm_error`, along with `server_retry_after_s`.

**Fixes considered and rejected:**

| Option | Why it was rejected |
|---|---|
| Just run `--parallel 1` | A single run still makes about one call per second. Back-to-back sequential runs exceed 15/min within seconds, so this moves the failure without fixing it. |
| Only raise the retry count | Each run still backs off blindly and parallel runs keep colliding. It wastes time and still exceeds the quota. |
| Rely on the SDK's built-in retries | They are invisible in our run log. The brief requires every step to be traceable, so retries stay in our loop and get logged. |
| Switch to a paid tier | It hides the bug rather than fixing it. The agent should behave correctly within whatever quota it is given. |

**Tests:** `tests/test_phase2.py`
- the limiter paces to the RPM
- the hint is parsed
- a daily quota is not retried
- five 429s in a row (more than the old policy survived) now complete

**What to show in the video:**
- **Before:** `python -m incident_agent show results/run_logs/20261203-004233-2ac26e.jsonl` shows the 2, 4, 8, 16s retries, then the run error.
- **After:** run `make eval`, then `make stats`. Expect 0 `ClientError`, and `rate_limit_wait` lines in `show`.

## Feature: citation guard (the data needs it)

**Log evidence.** In the `bgl-tlb` run (`20261203-003825-63cc7b`), verification failed 1 of 2 citations:

```
VERIFY 1/2 citations verified
! evidence[1] BGL_2k.log:163 -> quote_not_on_line
```

- **The quote the model gave:** `KERNDTLB 1118557983 2005.06.11 … 2005-06-11-23.26.23.330882 …`
- **The real line 163:** `KERNDTLB 1118557583 2005.06.11 … 2005-06-11-23.26.23.330548 …`

The model never saw line 163. `search_logs` returned 30 of its 60 matches, and those started at line 104. It knew line 163 only from `summarize_window`'s `last: {line: 163}`. It rebuilt the text from the template and the timestamp and made up the digits.

That is the most damaging kind of error for this agent: an invented quote that looks correct. In Phase 1, verification only reported it after the run, so the wrong citation reached the user.

**What it does:**

- **Checks before accepting.** When the model calls `submit_report`, the agent runs the same deterministic citation check inside the loop.
- **Sends failures back.** If any quote fails, the report is rejected with a tool error that lists, for each failure:
  - the problem
  - the real text of the cited line
  - where the quote really appears (`quote_found_at_lines`)
- **Bounded retries.** The model gets up to 2 correction rounds. After that the report is accepted with its verification marks, so the run never loops forever.
- **Logged and counted.** Each round is a `citation_guard` event, and `stats` reports how many runs the guard fired in and how many ended fully verified.
- **Can be turned off.** Use `--no-citation-guard` to reproduce the Phase 1 behaviour for a before/after comparison.

**Supporting changes aimed at the same root cause:**
- `summarize_window` now returns `last_example` as well as `first_example`, so a line number the model sees always comes with its real text.
- The prompt says: only quote lines whose full text a tool has shown you, and never rebuild a line from a template.

**Rejected alternatives:**

| Option | Why it was rejected |
|---|---|
| Prompt rule only | Cheap, but the model already had "copy character-for-character" and still made up digits. |
| LLM-as-judge check | Costs money, can't be reproduced, and a substring check is exact. |
| Silently fix the line number | It hides model errors and only works when the quote exists elsewhere in the file. |

**Tests:**
- a bad citation is rejected, and the corrected report is accepted
- the guard gives up after 2 rounds
- the guard can be disabled

**Demo:**
```bash
python -m incident_agent eval --only bgl-tlb --no-citation-guard   # before (may or may not reproduce: LLMs vary)
python -m incident_agent eval --only bgl-tlb                       # after
python -m incident_agent show latest                               # look for GUARD lines
```

## Smaller fixes from the same logs

| Log evidence | Change |
|---|---|
| `search_logs` failed 4× with "query must be a non-empty string": the model wanted every ERROR line in a range | `query` is now optional when a filter (file, start, end, or min_level) is given. Each failure had cost a full model round trip of about 5k input tokens. |
| `search_log` called (unknown tool) | The error now lists the valid tool names, so the model corrects itself in one step. |
| OpenSSH, Linux, Proxifier, HPC and HealthApp have no level field, so `summarize_window` ranked every line `NONE` and errors were buried (Proxifier: `lines_per_level: {"NONE": 66}`) | For formats with no levels at all, a coarse level is inferred from the wording (`error`, `failed`, `denied`, `refused`, …). It is marked `level_inferred: true` so the model knows it is a guess. `min_level` filtering now works on these files. |
| `gemini-2.5-flash` → `404 NOT_FOUND … no longer available to new users` | The default model is now `gemini-3.5-flash-lite`. |
| `proxifier-proxy-down`: the agent said `no_incident_found`. Reading the log shows Chrome connecting fine in that window; it was the **test case** that was wrong | The case moved to the window where Chrome really fails (`2016-07-27 05:00–05:20`). The old window became `proxifier-misleading-symptom`, which checks that the agent does not accept a false symptom. Also worth noting: the keyword grader marked the old case a pass only because the word "proxy" appeared, so it is a hint, not ground truth. |

## Still open (candidates for future work, with evidence)

**Context growth is the main cost.** Investigate calls average 4.9k input tokens and grow every step, because each tool output is re-sent with the history. `windows-noisy-info` used 71k input tokens. The next lever would be to compact older tool outputs or use provider context caching.

## Results after the fixes (re-run: 26 cases + demo, `--parallel 2`, limiter at 12 rpm)

| Metric | Before (`results/`) | After (`results_new/`) |
|---|---|---|
| Runs completed | 14 / 26 | **26 / 27** |
| Rate-limit (429) crashes | 12 | **0** |
| Runs that needed retries | 21 | 3 (all recovered; waits came from the server hint, 10.7s and 11.6s) |
| Citations verified | 27 / 28 (96%) | **53 / 53 (100%)** |
| Failed tool calls | 5 | **0** |
| Mean wall time per run | 29.9s | 61.0s (the client-side pacing waited 1,394s in total) |
| Mean input tokens per run | 22,784 | 31,227 |

**The citation guard caught a real error live.** In `hadoop-mr-hang` (`20261203-082103-65980e`), the first report had two quotes that were not on their cited lines (`Hadoop_2k.log:1020` and `:849`). In one case the model had written the pseudonym as `USER_e68d4217`, dropping the `< >` that are part of the token `<USER_e68d4217>`. The guard rejected the report and sent back the real line text. The model resubmitted, and the final check was 3/3 verified. Without the guard, this report would have shipped with 2 bad citations.

**A new bug found by the re-run, and fixed.** `hdfs-block-serving` (`20261203-081746-bf4f41`) recovered from a 429, and then the resent request failed:

```
LLM_ERROR {"attempt": 1, "latency_ms": 12783, "error_type": "RemoteProtocolError",
           "error": "Server disconnected without sending a response.", "retryable": false}
```

`is_retryable` matched on status codes or on class-name substrings (`Connection`, `Timeout`, …). `RemoteProtocolError` has no status code and none of those names, so a safe-to-resend transport failure was treated as fatal.

- **Fix:** any `httpx`/`httpx2` `TransportError` is now retryable, as are `ConnectionError`/`TimeoutError`, including when it is wrapped as `__cause__`.
- **Tests:** `test_transport_errors_are_retryable` and `test_disconnect_mid_run_is_retried`.

**Trade-offs and remaining issues seen in the re-run:**

- **Runs are slower.** Mean wall time doubled because calls are paced, not dropped. That was the intended trade: a run that finishes in 60s beats one that crashes in 30s.
- **Input tokens rose by about 37%.** Filter-only `search_logs` calls, the newly enabled path, return up to 30 full lines (8–9k characters). The model now uses them freely, and every result is re-sent with the history. This is the next cost lever: compact older tool outputs, or lower the default `limit`.
- **`empty-window` is wasteful.** There are no lines at all in the 2010 window (`lines_in_window: 0`), yet the model still made 7 LLM calls and used 46k tokens searching outside it. A deterministic pre-check could tell the model up front that the window is empty and give it the nearest data range.

## Further improvements from the second eval (`results_new/`)

| Log evidence | Change |
|---|---|
| 93% of input tokens are re-sent history. Tool outputs average 4–5k characters, and input tokens per step grow like `469 → 1,756 → … → 11,861`. | **`--compact-history` (opt-in).** After each turn, tool outputs older than the last 2 tool turns are cut to 1,200 characters, with a note telling the model to call the tool again if it needs the text. Only our own tool outputs are shortened, never the model's turns, so Gemini thought signatures stay intact. It is not applied to Claude, because editing earlier turns breaks prompt caching and thinking replay there. It is off by default until an A/B eval shows it keeps accuracy. Logged as `history_compacted`; `stats` reports the characters removed. |
| `empty-window`: 0 lines in the window, yet 7 LLM calls and 46k tokens were spent searching all of history. | **Empty-window pre-check.** The task message now states how many lines fall in the window. If there are none, it gives the range of data that does exist and asks for `no_incident_found` unless something just before the window explains the symptom. Logged as `window_empty`. |
| Confidence was `high` in 25 of 27 reports, including the misleading-symptom case. | **Confidence rubric in the prompt.** `high` only if the root cause is quoted, comes before the symptoms, and has no rival explanation. `medium` or `low` otherwise, with `open_questions` saying what would raise confidence. |
| No request timeout. The dropped connection took 12.8s, and a stalled one could hang a run forever. | **90s request timeout** on every provider. A timeout counts as a transport error, so it is retried. |
| The model writes regexes for `search_logs`. A nested quantifier such as `(a+)+` can take exponential time on a long line (ReDoS). | **Nested-quantifier regexes are rejected** with a tool error telling the model to simplify. |

**A/B to run before switching compaction on by default:**
```bash
.venv/bin/python -m incident_agent eval --runs-dir runs_ab_off
.venv/bin/python -m incident_agent eval --runs-dir runs_ab_on --compact-history
.venv/bin/python -m incident_agent stats --runs-dir runs_ab_off
.venv/bin/python -m incident_agent stats --runs-dir runs_ab_on
```
Compare mean input tokens, citations verified, and the keyword hits in the eval tables.
