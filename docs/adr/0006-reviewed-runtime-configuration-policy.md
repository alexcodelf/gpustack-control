# Reviewed runtime configuration recovery

A deployment snapshot must retain the settings that will actually be restored.
Model 30 exposed an overly conservative default: ordinary vLLM options were
excluded by a numeric-only expression, while CLI-generated deployment provenance
and an integer context hint caused all metadata to be treated as external data.

## Workflow

Keep snapshot, reviewed plan, one confirmed write and explicit verification as
separate commands. For a model with multiple routes, `deploy plan --model-id ID
--route-id ROUTE_ID` pins the existing route; it does not alter membership.
A recovery experiment saves its baseline first, changes only reviewed fields,
reads them back, builds a new restore plan from that baseline and applies it once.
Readiness and inference are separate evidence. An unavailable restricted key must
not be replaced by the management key or reported as a successful smoke test.

## Policy module

`configuration_policy` is a pure module consumed by configuration projection and
write admission. It uses structural and credential checks; native option values
are judged by Server and the engine under ADR-0025. This concentrates
policy changes behind a small interface shared by snapshot, planning, readback,
benchmark and restoration verification.

The original array, order and argument spelling are retained for all backends.
There is no native-value table in the backend module. Duplicate flags, malformed
representation and credential/plugin options reject the whole field; no partial list is saved.
Being replayable does not prove compatibility with every engine build or GPU.

[ADR-0025](0025-unreviewed-backend-options-are-preserved.md) supersedes the
option-name, option-value and environment-name rejection rules: native settings
are preserved under structural checks. Secret/plugin refusals stand.

Unreviewed backend parameters retain their exact argv. Malformed bounded input
returns `invalid_backend_parameters`, and credential-bearing options return
`redacted_secret`. Rejected parameter fields remain omitted and block complete
restoration. Missing CLI coverage does not establish engine compatibility.

The concrete `runtime/vllm_runtime.py` adapter owns vLLM startup parsing. Common effect
classification obtains the available verification scope from backend facts;
SGLang has no runtime probe and is not labeled vLLM. Explicit fixed-instance rollout
is a lifecycle operation and does not require this parser. Its completion never
claims parameter activation; runtime-verify and attributable measurements still
refuse missing evidence. This does not add a SGLang tuning loop or runtime guarantee.

Metadata admits the five existing gpustack_control provenance keys and integer
max_model_len only. Every value is validated, and a single unknown key rejects the
whole field. Accepted metadata is included in the configuration digest, compared
for drift and restored explicitly when different. Provenance remains ordinary
data, never a substitute for the reviewed plan, matching receipt or live identity.
Known-empty metadata retains its legacy representation; restoration can explicitly
clear reviewed metadata to an empty object only with that saved empty evidence.
Other external fields retain their previous fail-closed policy except for the narrow environment recovery policy below.

Apply evaluates the proposed resulting model, not only the pre-write state. A
locally recomputed plan hash cannot introduce malformed or credential-bearing
parameters, unreviewed metadata or a backend switch. Snapshots are revalidated using the same projection.
Newly supported values do not retroactively fill missing fields in old snapshots;
create a fresh snapshot to obtain complete evidence.

## Decisions

The original implementation chose finite typed policies. ADR-0025 replaced the
native parameter and process-setting value restrictions after they blocked
otherwise representable deployments. The CLI retains exact values in the
configuration digest, revalidates at the write seam and exposes route selection.
Configuration, readiness and restricted-inference acceptance remain separate.
No model ID,
server address, user key or temporary acceptance override is part of the policy.

## Client-only recovery extension

Snapshot v3 and configuration revision v3 preserve the original boolean eager
flags and the exact admitted environment representation. Names are open under
the structural checks in ADR-0025. Null, an empty object and an omitted field are different facts.
Credential-shaped keys exclude the whole environment field and block complete
restoration; there is no partial replay. Old incomplete snapshots remain
incomplete. Environment changes belong only to an explicit restore plan, not the
ordinary tuning field surface, and require instance replacement when changed.

Persisted environment equality does not prove the process's actual thread count.
Runtime output explicitly records that unverified scope. Eager execution is
instead checked against the actual engine initialization boolean. Every required
native field still needs a supported evidence source.

Fresh startup observations may use two bounded log windows only when the first
contains no initialization. Acquisition timestamps and window hashes describe
how evidence was collected; they are not configuration state. Candidate apply,
verification and repeated-trial checks compare generations, binding, field checks
and backend identity while excluding only that acquisition metadata. A restart
or changed setting still rejects continuation. Saved observations are private
records, not reusable proof of current runtime, and no existing workload is
restarted merely to obtain logs. The live workflow collects its own newly ready
instances promptly, rather than relying on an old tail or adding a daemon.

## Sources and validation scope

- GPUStack model field definitions: https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/schemas/models.py
- GPUStack update semantics: https://github.com/gpustack/gpustack/blob/v2.2.3/gpustack/routes/models.py
- vLLM argument reference: https://docs.vllm.ai/en/stable/cli/serve/
- vLLM tool parser names: https://docs.vllm.ai/en/stable/features/tool_calling/
- SGLang native options: https://docs.sglang.io/docs/advanced_features/server_arguments
- CLI provenance production: `src/gpustack_ctl/deploy/deploy_executor.py`

CLI subprocess tests and real-server evidence are separate. Live results belong
in the acceptance record, not in this policy. Sequential reads and writes do not
provide an atomic server-side lock, and a ready control-plane record does not
prove that an engine has restarted with a new configuration.
