# Centralize deployment identity projection

Existing deployment plans, snapshots, and apply/restore checks use the same
deployment identity: normalized server and organization context, model,
cluster, route, and route-target bindings. Those workflows now share the
`deployment_identity` module for projecting that identity and comparing
field-level drift. Command modules continue to return dictionaries so the
existing CLI and JSON contracts remain stable.

The identity seam deliberately excludes two adjacent concerns. The canonical
`configuration_revision` projection remains the separate contract recorded in
[ADR-0001](0001-canonical-configuration-revision.md). Route name lookup remains
owned by `route_identity`, and transport differences remain behind the
GPUStack adapter. The identity module consumes those results instead of
reimplementing either boundary.

Plan and snapshot creation require one unambiguous route target. Apply and
restore observation may project a non-unique current state so drift is reported
with the changed target bindings instead of being hidden behind a generic
ambiguity error.
