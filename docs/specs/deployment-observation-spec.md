# Deployment wait and log interaction specification

Internal test addresses are redacted as `<GPUSTACK_URL>`; the original addresses remain in private acceptance receipts.

Users waiting for a deployment need visibility into download and startup stages and access to instance logs. This document records decisions extending the existing [CLI specification](gpustack-cli-mvp-spec.md). Dynamic progress and pinned-instance log following are implemented. [简体中文](deployment-observation-spec.zh-CN.md)

## Observing deployment progress

TTY pretty mode automatically displays dynamic wait progress. Explicit `--output json` preserves existing behavior: no incremental wait progress and one final JSON document on stdout.

Users explicitly opt into incremental progress with `--progress`. Progress goes to stderr; the final response remains on stdout. This option controls wait progress only and does not change existing launch prompts or plan review.

## Accessing logs while waiting

The initial wait display shows phases and download progress and provides a log command for the model. Users who need continuous startup logs run `models logs --follow` in another terminal. Deployment waiting and log following are independent operations.

On a confirmed deployment failure, the CLI automatically displays a bounded tail of relevant instance logs with instance identity. If logs cannot be read, explain why and preserve the original deployment failure. JSON-mode log diagnostics belong in the final structured response and follow the output contract below.

The initial scope excludes a deployment `--logs` option, keyboard-driven log expansion, and a full-screen interface. A wait timeout is distinct from a deployment failure: downloading or startup may continue after the wait ends.

### Pinning the log source

At startup, `models logs --follow` reuses existing snapshot instance selection: honor explicit `--instance-id`; otherwise use the existing failed or abnormal instance selection logic. If candidates cannot be uniquely resolved, list them and require explicit selection.

After selection, pin the model and instance identity and identify the log source to the user. State changes do not trigger reselection. When the instance is confirmed gone, end following, explain why, and provide commands to inspect instances and select a new log source. A replacement instance under the same model does not trigger automatic switching.

A disconnected connection or failed log read alone does not prove that the instance disappeared. Reconnections may only target the original instance. Following a replacement requires a new command invocation and selection.

### Reconnecting after a disconnection

Transient failures such as network interruptions trigger a bounded number of automatic reconnections with visible retry status. Authentication or authorization failures, confirmed instance disappearance, invalid arguments, and unsupported log interfaces end following immediately. Exhausted retries exit nonzero, preserving model and instance identity and next-step commands.

Without a verifiable upstream resume position, warn that resumed logs may contain gaps or duplicates; JSON Lines includes the same warning. Do not deduplicate identical text, which may represent distinct real events.

## Continuing observation after timeout

`deploy apply --wait` and interactive launch check synchronous wait capability before any deployment write. `models wait` checks it before resolving remote resources. Calls that do not request waiting do not acquire or require signal ownership.

`--wait-timeout` retains its total wait budget, including downloading and startup, with the existing 300-second default. Download progress neither resets the timer nor extends the wait. Users expecting a long download can explicitly select a larger budget.

Synchronous reads share that deadline; a ready model and route do not wait for optional instance reads. A zero timeout performs one observation with an I/O cap of 5 seconds, without polling. After failure or timeout, supplementary logs and remediation share one separate budget of at most 5 seconds, reported as `diagnostics.budget_seconds`; failures there preserve the original result. A cancellable notification thread sends `SIGALRM` specifically to the POSIX main thread at the deadline. Cleanup joins the sender before discarding pending delivery and restoring the caller's handler and signal mask. The notification thread never runs HTTP client calls or remote requests. Embedding in a worker thread, nesting deadlines or sharing an active `SIGALRM` timer is rejected explicitly rather than silently disabling the bound.

At expiry, the CLI preserves `wait_timeout` and existing exit codes, shows the last observed phase and progress, explains that the local wait timed out without cancelling the deployment, and provides status, logs, and continued-wait commands for the existing model. Describe downloading or startup as ongoing only when supported by observation evidence; identify stale or unavailable observations.

Users start another observation period with `models wait` without repeating deployment writes. For model ID 123:

```bash
gpustackctl --pretty models wait --id 123 --wait-timeout 1800
```

Ctrl+C retains existing interruption semantics: stop the local wait and preserve remote resources. This interaction change does not alter deployment cancellation or deletion operations.

## Command design

Observe progress while retaining final JSON:

```bash
gpustackctl deploy apply --plan-file plan.json --confirm --wait --output json --progress auto
```

`--progress` applies to `deploy`, `deploy apply --wait`, `models wait`, `models restart`, `models rollout apply`, `models restore-verify`, and `models runtime verify` (using each command's `WaitProgress` label: `deploy`, `wait`, `restart`, `rollout`, `restore`, or `verify`). The agreed modes are `auto`, `plain`, and `jsonl`; the engineering defaults add `quiet` to disable progress (default for `--output json`). `auto` selects rendering based on stderr terminal capabilities; `plain` appends text events; `jsonl` emits one JSON progress event per line. Explicit `--progress` overrides the progress default associated with the final output format.

Continuous log entry points:

```bash
gpustackctl --pretty models logs --id 123 --follow
gpustackctl models logs --id 123 --follow --output jsonl
```

Existing `models logs --tail` snapshots remain available. Following emits the recent logs requested by `--tail` before receiving new logs. `--previous` remains a snapshot option; combining it with `--follow` fails argument validation before requests begin.

## Output compatibility

### Deployment waiting

| Selection | Wait progress | Final response |
| --- | --- | --- |
| TTY pretty without `--progress` | Dynamic progress | stdout pretty |
| Non-TTY pretty without `--progress` | Throttled stderr text events | stdout pretty |
| Explicit `--output json` without `--progress` | Off | One JSON document on stdout |
| `--output json --progress auto` | stderr, terminal-dependent rendering | One JSON document on stdout |
| `--output json --progress plain` | stderr text events | One JSON document on stdout |
| `--output json --progress jsonl` | stderr JSON Lines | One JSON document on stdout |
| `--progress quiet` | Off | stdout in the selected format |

Without an explicit output format, retain existing command JSON/pretty defaults and then apply this table. `quiet` suppresses incremental progress, preserving final errors and diagnostics. The initial version has no forced `tty` mode; `auto` uses plain when stderr cannot support redraws or `TERM=dumb`.

### Continuous logs

`models logs --follow --output pretty` (or `--pretty`) streams text logs to stdout. Explicit `--output jsonl` streams structured events to stdout across `7` streaming commands: `--follow` on `models logs` and `--watch` collection streams on `6` dynamic list commands, while single-shot snapshot commands reject `--output jsonl` with exit `2`. Deployment `--progress jsonl` remains a stderr progress stream with a separate purpose and channel contract.

| Log command combination | Output contract |
| --- | --- |
| `--follow --pretty` | stdout text log stream |
| `--follow --output jsonl` | stdout JSON Lines log event stream |
| `--follow --output json` | Argument error directing users to `--output jsonl` or `--pretty` |
| No `--follow`, with `--output json` | Existing single-document JSON snapshot |
| No `--follow` / `--watch`, with `--output jsonl` | Argument error explaining that the format requires `--follow` or `--watch` |

Reject invalid combinations before opening the log stream, retaining nonzero argument-error semantics. Argument errors in explicit JSON mode retain the existing structured error format. JSON Lines must contain neither plain text nor pretty-printed multiline JSON. Once streaming starts, termination and errors use stream events rather than an appended ordinary final command response.

Without an explicit output format, stdout TTYs select pretty log following. Redirected stdout defaults to single-document JSON, which cannot represent following and therefore requires an explicit `--pretty` or `--output jsonl`. Agents and scripts select `--output jsonl` for following; `--no-input` does not select a stream format. Combining `--pretty` with explicit `--output jsonl` is invalid.

## Engineering defaults

The following details complete the agreed interaction using existing command contracts and serve as implementation and acceptance defaults.

### Progress and refresh

State polling retains `--wait-interval`, defaulting to 2 seconds; terminal animation causes no additional requests. TTY output preserves completed phases and redraws only the active status region. Restore the cursor and preserve the last status on completion, error, or interruption.

Plain output emits on the first observation, phase or ready-replica changes, download changes of at least 5 percentage points, errors, and termination. Otherwise emit a heartbeat every 30 seconds; phase changes reset the percentage comparison baseline. JSON Lines emits one observation per poll, excluding animation frames. Show time since the last progress change when unchanged; failed observations identify the last successful observation time rather than presenting stale state as current progress.

Download percentages come only from valid server fields. Missing, non-finite, or out-of-range values outside 0–100 are unknown. Represent cache hits, instance replacements, and restarted downloads according to observations. 100% means download completion only; deployment success retains existing model and route readiness rules. Do not synthesize unavailable byte counts, transfer rates, or estimated remaining times.

Summarize multiple instances with ready-replica counts, showing instance phases and percentages when instance-level evidence exists. Label model-level percentages as such instead of copying them to instances or deriving an unsupported average. TTY displays at most 5 instances, prioritizing abnormal ones, plus the remaining count and a full-status command. Structured events are not restricted by terminal row limits.

### Log boundaries and retry budget

A follow invocation permits at most 3 automatic reconnections, delayed by 1, 2, and 4 seconds. New log data does not reset this invocation-wide budget. Connection establishment has a finite timeout; a valid but quiet stream does not reconnect merely because no logs arrive. Authentication failures are not retried. Honor `Retry-After` on rate limits; if it exceeds 30 seconds, exit and advise retrying later.

Container restarts within the same instance retain the pinned source. Announce a restart only when supported by evidence; uncertain continuity after reconnection still produces a gap warning. Normal stream completion neither proves deployment success nor triggers unconditional reconnection.

Failure diagnostics reuse existing instance selection and log retrieval. Pretty output shows at most 50 lines and 16 KiB, marking truncation. Ambiguous selection lists candidates and explicit log commands while retaining the original failure. Structured diagnostics retain existing bounded snapshots; continuous logs are not accumulated in the final deployment result.

### Events and termination

Progress and log events share `schema_version: 1`, `type`, `sequence`, `observed_at`, `identity`, and `data`. `sequence` increments per emitted event within one invocation and is not an upstream log cursor. `observed_at` is CLI observation time; upstream log timestamps are recorded separately only when available. Reuse existing deployment identity fields without inventing unresolved identities.

| Event type | `data` contents |
| --- | --- |
| `progress` | Existing wait snapshot fields such as `phase`, `elapsed_seconds`, `ready_replicas`, `expected_replicas`, and available `download_progress` |
| `start` | Pinned log source, selection basis, and `tail` |
| `log` | `text` and upstream `timestamp` when available |
| `reconnecting` | `attempt`, `max_attempts`, `delay_seconds`, `reason` |
| `warning` | `code`, `message`, `details`; uncertain continuity uses `log_continuity_unknown` |
| `error` | Existing `code`, `message`, `details` error structure |
| `end` | `reason` and `exit_code` |

Log JSON Lines emits `start` when following begins and `end` on controlled termination, with `error` before failure termination. After successful parsing selects a valid JSON Lines mode, configuration, identity-selection, and connection errors also use events, even before `start`. Failures to parse the command or format retain existing parser-error behavior.

Normal log stream completion exits 0; argument errors exit 2; configuration errors exit 3; API errors or retry exhaustion exit 4; instance disappearance or Ctrl+C exits 6. A closed downstream output pipe releases the connection without further stdout events or tracebacks. Progress rendering and log following reuse existing exit code definitions.

## Architecture and upstream verification

Wait observation, log retrieval, and rendering respectively obtain evidence, consume logs from a pinned source, and display output. Reuse existing identity selection, readiness checks, and error classification. TTY, plain, and JSON Lines consume the same observations; rendering does not mutate remote state.

Log snapshots use `get_text`; continuous logs use management GET streaming with existing management authentication and path handling. Inference uses a separate run-owned async connection through `inference_execution`, not the management log stream.

On 2026-09-18, the locally installed GPUStack 2.1.2 package and upstream `v2.1.2` sources were checked for static interface behavior, without connecting to a live service:

- The log route in [`model_instances.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/routes/model_instances.py) supports `follow=true` and proxies Worker bytes. Decode incrementally rather than treating HTTP chunks as complete log lines.
- `LogOptions` in [`worker/logs.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/worker/logs.py) exposes `tail` and `follow`, without a resume cursor. Continuity warnings therefore apply to this version.
- [`api/responses.py`](https://github.com/gpustack/gpustack/blob/v2.1.2/gpustack/api/responses.py) waits for the first body chunk before sending response headers. Distinguish TCP connection establishment from waiting for initial logs. Missing initial logs alone do not establish a connection failure; waiting remains interruptible and displays that no logs have arrived.

After streaming begins, this version ignores status codes carried by later chunks, so proxy failures may appear as log text or stream termination. Do not infer deployment failure from body keywords alone. Preserve text and distinguish identifiable transport failures from unexplained termination. Recheck the instance resource before declaring it gone: a log-route 404 may instead indicate an unassigned Worker.

If upstream does not support continuous logs, report unsupported capability and provide a snapshot command. The initial version does not present repeated tail polling as a lossless stream or promise exactly-once output after reconnection. Reconnection and event requirements describe target behavior, not verified service capabilities.

## Implementation boundaries

1. The wait and rollout/verification entry points (`deploy`, `deploy apply --wait`, `models wait`, `models restart`, `models rollout apply`, `models restore-verify`, `models runtime verify`) share progress output: `--progress`, TTY redraws, throttled plain output, and JSON Lines, preserving final JSON and wait deadlines. Start with model-level evidence in existing wait snapshots; instance-level rendering uses only available observations.
2. Management GET log streaming reuses instance selection and provides pinned sources, incremental decoding, text and JSON Lines output, and option-combination validation.
3. Bounded reconnection, failure log tails, and terminal restoration have local fault tests. Silent logs, container restarts, permissions, and proxy timeouts still require verification against the target service and its actual GPUStack version.

Tests use pseudo-terminals, injected HTTP failures, and the native HTTPX CLI runtime against a local HTTP server to verify management paths, authentication, chunk decoding, and connection release.

## Acceptance and known limitations

Cover these combinations and verify that progress never contaminates the final JSON response and explicit `--progress` enables incremental observation with JSON output. Rendering does not change deployment operations or exit codes.

Log acceptance covers independent following, bounded relevant instance log tails on failure, and preservation of deployment errors when log retrieval fails. Ordinary waiting does not automatically stream raw logs.

Instance-follow acceptance covers explicit selection, reuse of existing automatic selection, ambiguous candidates, instance disappearance, and replacement instances. Verify that following never switches instances automatically and connection failures are not reported as instance disappearance.

Output acceptance covers log format combinations, invalid combinations failing before the log stream opens, and rejection of `--output jsonl` for single-shot non-streaming commands and log snapshots (while allowing `--output jsonl` on `--follow` and `--watch` streams). Parse JSON Lines individually, verify that embedded log newlines are JSON-encoded, and check that no ordinary final response is appended.

Timeout acceptance covers downloads that keep advancing until the total budget expires, unavailable final observations, and a subsequent `models wait` on the existing model. Verify that progress does not extend the deadline and neither timeout nor interruption deletes or recreates the deployment.

Reconnection acceptance simulates transient disconnections, repeated failures, authentication failures, instance disappearance, and recovery without a resume position. Verify bounded retries, pinned sources, and machine-readable continuity warnings. Use pseudo-terminals and pipes to verify redraws, throttling, cursor restoration, Ctrl+C, and early downstream closure.

Dynamic progress and log following are implemented and locally tested. GPUStack 2.1.2 continuous logs are source-verified, without a resume cursor. On 2026-09-18, a read-only model listing against `<GPUSTACK_URL>` exceeded 20 seconds and TCP reachability also timed out. No live log stream was verified and no deployment writes were performed (evidence retained in the local archival record). Target-service version, authentication, container restarts, and stream termination still need live verification; local tests do not establish those results.
