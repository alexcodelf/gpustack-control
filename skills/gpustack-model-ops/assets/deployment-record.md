# Deployment evidence record

Use one record per deployment in a private work directory. Store credential file references, never key values, and log only observed facts and artifact paths.

## Target

- Server URL or profile name:
- GPUStack Server version and build evidence:
- Cluster ID and name:
- Worker IDs, reachability, and topology:
- Accelerator model, count, memory per device, and interconnect:
- Host architecture, OS, and runtime:
- Existing workload affecting capacity:

## Inputs and authorization

- User objective and required capabilities:
- Authorized source, model reference, and revision:
- Approved cluster, replicas, context, and inference limits:
- Downtime allowance and responsible operator:
- Measurement budget and stop rule:

## Artifact identities

| Item | Value | Source | Unknown |
| --- | --- | --- | --- |
| Weight repository and revision | | | |
| Weight format / quantization | | | |
| Backend and configured version | | | |
| Runner image tag and digest | | | |
| Observed engine build / commit | | | |
| Plan ID and hash | | | |
| Apply receipt path | | | |
| Snapshot, benchmark, or rollout paths | | | |

## Reviewed configuration

List each non-default setting, its native value, and its basis (Server default, Catalog, publisher docs, local measurement, or hypothesis).

## Results by layer

| Layer | Result | Evidence |
| --- | --- | --- |
| Server assessment | compatible / incompatible / unknown | `data.evaluation` |
| Creation | not sent / failed / succeeded / unknown | `request_outcome` |
| Resource identity | model, route, target IDs | `data.model`, `data.route` |
| Persisted configuration | matched / mismatched / unknown | `data.verification.configuration` |
| Readiness | ready / timeout / blocked | `data.wait`, `data.progress` |
| Runtime activation | matched / mismatched / unknown / not checked | runtime observation |
| Inference on this target | succeeded / failed / unknown / not run | restricted smoke |
| Measurement | valid / invalid / not run | benchmark report |
| Cleanup | not requested / requested / observed absent / unknown | deletion evidence |

## Failures and recovery

- First failing phase:
- Error code and `request_outcome`:
- Probable cause and evidence:
- Commands already executed:
- Unknown or outstanding writes:
- Recovery plan or handoff:

## Conclusion

State the last verified state and timestamp, remaining unknown items, and whether the deployment fits the user's workload. Do not turn a readiness check or a single benchmark into a claim of quality, capacity or optimal configuration.
