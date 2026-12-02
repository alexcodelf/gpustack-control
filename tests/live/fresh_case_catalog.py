"""One positive acceptance contract for every public leaf command.

A listed case is not a passed test. The fresh-run ledger links real invocations
and assertions; absent safe prerequisites remain blocked, not green.
"""

from __future__ import annotations

# command, executable phase, required fixture, expected evidence
GROUPS = (
    (
        ("configure", "config get", "config list", "config use"),
        "local",
        "private empty configuration directory",
        "Saved private profiles, redacted values and read-back default profile",
    ),
    (
        ("config clear-key",),
        "local",
        "a private local test profile containing a synthetic key",
        "Only its saved key removed; URL, default and other profiles preserved; no Server call",
    ),
    (
        ("config delete",),
        "local",
        "a private local test profile in an isolated configuration directory",
        "Only the named local profile removed; default_profile updated or cleared; other profiles preserved; no Server call",
    ),
    (
        ("config check",),
        "inventory",
        "configured Server URL and management key",
        "Verified local settings, OpenAPI version, and visible cluster count with zero inference",
    ),
    (
        ("config whoami",),
        "inventory",
        "configured Server URL and management key",
        "Verified caller principal identity, visible organizations, and requested organization check with zero inference",
    ),
    (
        ("completion",),
        "local",
        "one installed shell per script; no Server connection",
        "Script parses in its shell, offers only registered names and sends no request",
    ),
    (
        (
            "clusters list",
            "clusters get",
            "clusters access",
            "clusters topology",
            "workers list",
            "workers get",
            "gpu-devices list",
            "gpu-devices get",
            "models list",
            "models files",
            "models file-get",
            "models status",
            "models logs",
            "models wait",
            "models catalog",
            "models pd-modes",
            "models draft-models",
            "models my-models",
            "instances list",
            "instances get",
            "instances log-options",
            "routes list",
            "routes get",
            "routes policy get",
            "route-targets list",
            "route-targets get",
            "model-providers list",
            "model-providers get",
            "api-keys list",
            "api-keys get",
            "access show",
            "capabilities",
            "backends list",
            "backends get",
            "backends catalog",
        ),
        "inventory",
        "fresh visible Server resources; ready model for logs/wait",
        "Current identity, inventory and command-specific state, not only an exit code",
    ),
    (
        (
            "models resolve",
            "models inspect",
            "deploy evaluate",
            "deploy plan",
        ),
        "prepare-model",
        "exact source reference, currently visible cached small model and approved cluster",
        "Actual metadata; one Server assessment; matching privately saved plan envelope",
    ),
    (
        (
            "routes create",
            "routes update",
            "routes policy set",
            "api-keys create",
            "api-keys update",
        ),
        "route-key",
        "new unique route and short-lived restricted key",
        "New identities, persisted metadata/policy, token hashes, and unchanged credential scope",
    ),
    (
        ("deploy apply",),
        "deploy-model",
        "fresh compatible plan and observed GPU headroom",
        "One new model, exact configuration, correlated receipt and real readiness",
    ),
    (
        (
            "access create",
            "models smoke",
            "models benchmark",
            "route-targets update",
            "route-targets set-fallback",
            "route-targets delete",
            "models update",
        ),
        "model-ops",
        "run-owned ready model, isolated route/target and private inference key",
        "Read-back fields; real nonempty generation/sample; verified target removal",
    ),
    (
        ("models file-reset",),
        "model-ops",
        "non-ready failed or stalled run-owned model-file record",
        "Ready files rejected before POST; non-ready reset accepted once and readback shows downloading or ready",
    ),
    (
        (
            "models snapshot create",
            "models snapshot show",
            "models runtime observe",
            "models restore-plan",
        ),
        "snapshot-runtime",
        "new model's current snapshot; complete restoration evidence where required",
        "Private snapshot identity/completeness, actual runtime evidence and fresh restore plan",
    ),
    (
        (
            "models rollout plan",
            "models rollout status",
            "models rollout apply",
            "models runtime verify",
            "models restore-verify",
        ),
        "runtime-change",
        "complete restorable baseline, supported engine evidence, correlated plans/receipts",
        "Fixed old/new instance generations; actual activation; bounded inference and restored baseline",
    ),
    (
        ("models scale", "models restart"),
        "scale",
        "run-owned one-replica model with capacity for its own restart",
        "Real 1-to-0-to-1 transition and bounded readiness, not a same-value PUT",
    ),
    (
        ("deploy",),
        "launch-cancel",
        "actual terminal, real source and Server assessment",
        "Selection/review/cancel and unchanged inventories; partial only, not successful deployment",
    ),
    (
        ("models",),
        "inventory",
        "actual terminal and a visible deployment with observed instances and routes",
        "Explicit deployment/task selection, observed status/logs/access and no mutation or inference",
    ),
    (
        ("models stop", "models delete"),
        "cleanup-model",
        "verified ownership of the new model",
        "Zero configured replicas, model/target absence; no claim that capacity was released",
    ),
    (
        ("api-keys delete", "routes delete"),
        "cleanup-control",
        "only this run's confirmed keys and empty routes",
        "Deletion once plus explicit absence observations",
    ),
    (
        ("status",),
        "infrastructure",
        "configured Server URL and management key",
        "Read-only fleet summary across visible clusters, workers, GPUs, models, and tenant routes; no write or inference",
    ),
    (
        ("workers update",),
        "infrastructure",
        "separately authorized disposable Worker and recovery plan for --maintenance / --maintenance-message updates",
        "Blocked on shared fixtures; maintenance state read back only on a disposable Worker; fake IDs or 404s never count as positive coverage",
    ),
)

CASES = {
    command: {"phase": phase, "prerequisite": prerequisite, "expected": expected}
    for commands, phase, prerequisite, expected in GROUPS
    for command in commands
}
