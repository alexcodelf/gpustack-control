# GPUStack operation handoff

Use this record when work pauses or changes operators. Store it in a private directory and preserve original artifact paths and bytes.

## Target and authority

- User objective and non-regression requirements:
- Server/profile and effective organization:
- Model, route, target, and instance IDs:
- CLI version and Skill digest:
- Active authorization, remaining limits, and open decisions:
- Operator responsible for recovery:

## Last verified state

| Layer | Status | Evidence path | Observation time |
| --- | --- | --- | --- |
| Request outcome | not_sent / failed / succeeded / unknown | | |
| Persisted configuration | matched / mismatched / unknown / not_checked | | |
| Model and route readiness | ready / blocked / timeout / unknown | | |
| Instance replacement | verified / incomplete / unknown / not_requested | | |
| Runtime activation | matched / mismatched / unknown / not_checked | | |
| Inference | succeeded / failed / unknown / not_run | | |
| Measurement and attribution | valid / limited / invalid / not_run | | |
| Recovery or cleanup | verified / outstanding / unknown / not_requested | | |

## Native artifacts

- Baseline snapshot path and identity:
- Plan and apply receipts (including unknown writes):
- Rollout journals and deletion attempts:
- Benchmark/trial reports and request counts:
- Credential file references (never key values):

## Remaining work

- Attempted actions and known or unknown outcomes:
- Limits used and unknown consumption:
- Uncertain writes that must stay unretried:
- Pending activation, recovery, cleanup, or verification:
- Next permitted read-only check and its bound:
- Missing evidence required before any new write:
- Handoff owner and escalation condition:

A new operator first inspects the original target and rollout journal; timeouts, partial files, or empty diffs neither authorize replay nor prove restoration.
