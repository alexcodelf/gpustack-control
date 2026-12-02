# Fresh per-command real-machine acceptance

Replace the example URL with the exact `GPUSTACK_URL` from `.env` before execution.

Start with a new private run directory, one selected installed wheel, and a fresh Server baseline. Historical results may locate commands or installations but never contribute passing results to this run. The workflow and concrete examples are in [the Chinese guide](fresh-cli-real-machine-testing.zh-CN.md).

## Run an explicit phase

The test harness runs from the repository; every service operation runs the exact executable supplied with `--cli-bin`, without development-source import overrides. `--wheel` is verified against current runtime source and installed bytes before each phase. `.env` is parsed as literal connection data, not executed as a shell program. `--expected-server` must match that configuration.

```sh
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -B -m tests.live.run_fresh_cli \
  --run-dir "$RUN" --cli-bin "$CLI" --wheel "$WHEEL" \
  --expected-server http://gpustack.example.invalid/ --phase inventory
```

Set `RUN` to a new directory for a from-zero run. Reusing the same directory continues that run without replacing its baseline. Review phase results before choosing the next phase; no automatic experiment coordinator is added to the product CLI.

## Cases and effects

The case catalog in `tests/live/fresh_case_catalog.py` is checked against the actual public parser. Each command has a required fixture and an expected observation. The executable phases are:

| Phase | Explicit admission |
| --- | --- |
| `local`, `inventory`, `snapshot-runtime`, `readonly-runtime`, `infrastructure`, `postflight` | No remote mutation admission |
| `prepare-model`, `plan-only`, `launch-cancel` | `--allow-assessment` |
| `route-key`, `scale`, `cleanup-model`, `cleanup-control` | `--allow-writes` |
| `deploy-model` | `--allow-assessment --allow-writes` |
| `model-ops`, `runtime-change` | `--allow-writes --allow-inference` |
| `benchmark-only` | `--allow-inference` |
| `audit` | No Server request |

The cached small model, cluster, Worker, backend and native parameters in `fresh_model_cases.py` are reviewed test fixtures, not general performance recommendations. The deployment phase requires fresh file visibility, a compatible Server plan and observed GPU headroom. It does not stop existing models, widen capacity or alter a rejected plan's hash.

Run `snapshot-runtime` immediately after `deploy-model`, before other exercises. The fixture is checked against serialization, reviewed environment and runtime support before assessment. Retain `--enforce-eager` and `OMP_NUM_THREADS=1`; v3 snapshots preserve their configuration. Save the first fresh generation-bound runtime observation with `--result-file` and obtain new observations after replacement. Process environment remains explicitly unverified; persisted equality is not thread-count evidence. Never restart an existing workload merely to recover startup logs.

`incident-recovery --allow-writes --allow-inference` is a separately selected recovery phase for a run-owned failed candidate. It retains the original journal, requires the original deletion to be accepted and the old generation to be freshly observed absent, and creates a distinct baseline-bound recovery plan for the observed replacement. It never admits unresolved old deletions by making a new plan. Successful recovery does not erase the original failed candidate scenario.

Mutations use resource IDs established by this run's successful creation receipts. Shared Worker and cluster writes remain blocked until a separately authorized disposable fixture and restoration plan exist. Real inference is bounded and uses a short-lived key for the new route. Unknown writes are not replayed.

## Verify results

`run.json` records intent before effects. `calls/NNN.json` stores actual argv, timestamps, exit code and redacted output. A passing command needs its own fresh invocation plus command-specific assertions: persisted configuration, real generation, identity or explicit absence. Help text, fake-ID rejection, neighboring reads and historical passes do not qualify.

The independent result-audit code derives the complete command matrix from raw receipts. A later successful scenario does not erase an earlier unresolved scenario; the command is partial. A test-fixture failure can be linked to a newly executed matching retest with an explicit explanation. Old failures and actual request counts remain available.

Snapshot creation may correctly report an incomplete restorable configuration; this is not successful restoration. A no-change restore plan on an existing model is planning evidence only. Terminal review and cancellation provide partial launch coverage, not a completed launch deployment. Automatic route or target removal during model deletion does not count as an explicit route or target delete invocation.

The runner returns nonzero for failed, blocked or partial phase results as applicable. Final `audit` is successful only when all command cases and postflight pass. JUnit marks blocked and partial cases as skipped rather than passed.

## Clean up and retain evidence

Run `cleanup-model` and `cleanup-control` with explicit write admission, then `postflight` and `audit`. Cleanup observes already-cascaded resources without inventing an explicit-delete pass. Postflight compares current resource IDs and original-model configuration projections, replicas and instance IDs. It does not claim no transient performance impact on shared hardware.

Retain `verified-results.json`, `command-coverage.json`, `fresh-command-results.xml`, plans, receipts and redacted per-call records. Never export `.env`, private configuration directories or credential files. The fresh per-command suite is separate from independent Agent D1–D3 acceptance.
