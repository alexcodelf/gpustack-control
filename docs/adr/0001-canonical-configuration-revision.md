# Canonical configuration revision for tuning

The tuning workflow uses one versioned configuration revision projection for baseline association, drift checks, snapshots, candidate plans, and restoration. Runtime readiness, artifact integrity, and unavailable or secret fields remain separate facts; a hash is an integrity check and never represents authorization or server-side idempotency. This prevents each task from inventing a different meaning for configuration equality while preserving the CLI’s explicit plan/apply seam.

The projection exposes `version`, `hash`, `configuration`, `missing_fields`, and
`complete`. It includes only safe, available model settings. Ready-replica
counters, lifecycle state, and timestamps are observation facts and do not
change the hash. Omitted or redacted fields stay in `missing_fields`, so equal
hashes do not establish equivalence when either observation is partial.
