# Keep unreviewed backend options instead of refusing them

On 2026-10-26 the maintainer judged the reviewed-option policy in
[ADR-0006](0006-reviewed-runtime-configuration-policy.md) too restrictive. A
single engine flag the CLI had never listed made the whole `backend_parameters`
field unrecoverable. That blocked snapshot restoration and change admission for
real deployments whose engine options the CLI simply did not enumerate. This
ADR narrows that rule; the rest of ADR-0006 stands.

## Decisions

The CLI keeps a native option it has not reviewed. `backend_parameters` is saved
and replayed as the exact argv the operator supplied, including options absent
from any reviewed table. Rejecting the whole field for an unknown name
conflated two different facts: that the CLI cannot describe an option, and that
the option is invalid.

On 2026-10-28 the maintainer also removed local judgments about native option
values. Server and the engine decide whether a value is supported. The CLI
checks representation and protects credentials; runtime adapters describe the
evidence they can obtain.

Three checks still reject the field:

- **Credential-bearing flags** return `redacted_secret`. Saving one would put a
  secret into a private file and later resend it. Evaluation, backend registration
  and snapshots share the check, including prefixed names such as `--hf-token`,
  `--access-token` and `--openai-api-key`.
  Session capacity and timeout options such as `--session-len` and
  `--session-timeout` remain ordinary settings; session IDs, keys and tokens
  remain credentials.
  Token timeouts and latency settings such as `--token-timeout` and
  `FIRST_TOKEN_TIMEOUT` are ordinary process settings. Explicit API-key,
  password and session-token markers remain sensitive even with a time qualifier.
- **Options that load executable code**, such as a backend plugin path, return
  `unsafe_value`. These are not tuning values, and the CLI cannot verify what
  they run.
- **Malformed argv** returns `invalid_backend_parameters`. This covers an
  unsupported argv shape, repeated flag, control character or invalid JSON.
  Numeric ranges, boolean spellings and enum membership are not argv structure.

Serialization does not choose rules from the backend name. Saving
`--max-model-len=-1`, `--max-model-len=auto` or an empty attached value does not
assert engine support. Their exact spelling reaches Server unchanged.

Saved argv retains the existing budgets of 128 entries and 8192 total
characters. There is no separate 512-character limit on one entry: an inline
template within the total budget remains available for snapshot and restore.

Unknown options accept a single separate value (`--native-option value`), an
attached value (`--native-option=value`), or the existing combined string form.
The CLI preserves the array, order and spelling, including underscore names and
negative separate values. A separate value beginning with `--` is treated as the
next option. A bare option is retained without guessing whether its engine
requires a value.

Dot-separated option paths such as `--compilation-config.cudagraph_mode=FULL`
use the same value forms and retain their original spelling. Credential checks
inspect each path segment. Dotted compilation values undergo the same nested
credential and code-loading checks as the JSON object form. Duplicate JSON keys,
non-finite JSON numbers and malformed JSON objects remain excluded.

`--compilation-config` accepts unambiguous, finite JSON without a list of
permitted modes, capture sizes or ordinary settings. Credential-bearing JSON and
known code-loading entries remain excluded. In particular, nonempty
`inductor_passes` and an import/path-shaped compiler `backend` are not admitted
as saved configuration. The CLI does not import them to test
their validity.

## Observation is separate from validity

`runtime/vllm_runtime.py` parses engine startup logs. It reports options it cannot
confirm as `unobservable_options` and lists them in
`unverified_runtime_fields` as `backend_parameters.<name>` in ordinary observation
and rollout verification. That is a statement
about evidence, not a refusal. Runtime verification still fails when a value it
can read disagrees with the configuration; it no longer fails because an option
was never listed.

The same split applies to environment settings. Names stay open, and each value
must still be a usable process variable: no newline, no NUL, no `=` in the name.
Model, role and recovery paths share these structural checks. They preserve
strings such as `OMP_PROC_BIND=spread,close` without inferring a type from a
variable or backend name. Credential-shaped names are withheld from
public output while the deployment keeps the real value. A credential-shaped
environment key excludes the entire `env` field from a recovery snapshot;
incomplete snapshots cannot produce a restore plan.

An `env` change does not block the existing scoped vLLM startup checks. Restoration
still requires its correlated rollout, configuration readback, readiness and smoke.
Process environment values remain in `unverified_runtime_fields` as `env.<name>`.
An empty list after restoring null or `{}` does not prove process variables were
removed; the declared runtime scope covers backend parameters and speculation.

Restoring `extended_kv_cache` to null, `{}`, or `{"enabled":false}`, and
`lora_list` to null or `[]`, can proceed through the same scoped verification.
The target value is still checked: active extended cache or a nonempty LoRA list
remains outside the supported runtime proof. Other unknown restoration effects
retain their existing restrictions; a successful configuration write alone does
not establish activation.

## Snapshot and restore use the same field scope

Restore plans and their apply validation use `SNAPSHOT_CONFIGURATION_FIELDS`,
the same declared field set used by snapshot validation. A complete snapshot
can restore admitted fields such as `cpu_offloading`, `categories`,
`restart_on_error`, `image_name`, `extended_kv_cache` and `revision_history_limit`
when identity and schema evidence still match. Ordinary tuning plans retain
their existing field scope.

Restoring a model source includes explicit nulls that clear the previous source
identity. Non-null references for another source remain invalid. A persisted
configuration match does not establish process activation; unsupported runtime
effects remain unknown.

## Public output

Public model records and deployment configuration output show URL origins
(`scheme://host`, including an explicit port). They omit user info, paths,
queries and fragments. Values beginning with `Bearer`, `Basic`, `Token` or
`Digest` become `[REDACTED_CREDENTIAL]`; URL-shaped keys receive the same URL
projection. Plain process settings remain visible. Connection identities keep
the Server's path prefix so operators can distinguish deployments on one host.

Assessment reports omit credential-bearing environment entries and list their
names in `env_omitted_fields` on the corresponding model or role. Planning keeps
the existing refusal when an assessment omits or masks evidence. A plain mirror URL retains its full path
inside the planner and the private plan, so comparing Server defaults does not
change or reject that URL.

The saved deployment plan is the execution artifact. When its terminal view
contains narrowed configuration values, the response adds
`meta.configuration_values_projected=true` on success and failure responses.
Credential-bearing `backend_parameters` and `injected_backend_parameters` are
omitted as whole fields from public records and structured error evidence.
Safe injected argv remains visible; it is runtime information and is not
added to model snapshots or restore requests. Historical snapshots containing such arguments are rejected
without rewriting the original file. Apply the private file named by
`meta.plan_file`; redirecting that projected terminal response cannot replace the
saved plan. Snapshot and restore-plan terminal views use the same rule; their
saved files retain admitted values and never substitute display placeholders.

A public configuration revision omits any field that needs URL or authorization
projection, records `redacted_secret`, and hashes the remaining configuration.
It reports an incomplete revision rather than pairing projected values with a
hash of their original contents.

## Consequences

Operators can deploy, snapshot and restore an engine option the CLI has not
reviewed. A typo inside its value reaches the Server unchanged, and the CLI will not claim the
process honoured it. Observability, not acceptance, now carries that
uncertainty.

Reviewing a new option remains useful when it adds startup evidence. Adding an
observation adapter does not require a semantic value list in serialization.

## Validation

Local tests cover exact argv preservation through snapshot, restore planning
and one confirmed write on built-in and custom backends. They check that native
values reach Server without local semantic refusal, credential and plugin
options remain refused, and NUL, newline, duplicate flags and request-size limits
still apply.
Runtime tests place separate unknown values before known options and confirm
that only the known fields enter startup checks. Public output tests cover URL
and authorization projection. These local results do not establish whether a
real engine accepts an unknown option.

## Remaining gaps

Repeated flags, multiple separate values for one unknown option, short options
and positional arguments remain outside the saved-parameter grammar. This
change supports one separate value without claiming every native argv form.

Runtime observation lists unobserved option names separately from the startup
checks that matched. A `matched` result covers its declared scope and checks;
`unverified_runtime_fields` still records the options and environment values
whose effects were not established.
Dotted options are unverified. When a dotted option accompanies its parent JSON
option, that parent is also unverified: the CLI does not reconstruct the engine's
merge rules to claim the original object took effect.

The graph probe still covers its existing `NONE` / `FULL_DECODE_ONLY` evidence.
Other modes, extra settings and unresolved numeric or boolean values appear in
`unverified_runtime_fields`; they remain saved. An observation with no supported
checks reports unknown. A supported check that finds a different runtime value
still reports mismatched.
