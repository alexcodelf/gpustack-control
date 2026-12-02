# Reviewed default-field compatibility

## Plan and restore an existing single-role deployment

A Server may include newer default fields in assessment results and model reads.
The CLI preserves those values in the plan and snapshot instead of deleting them
to make an older field list pass. This policy covers three neutral `null` values
(`roles`, `disaggregation`, `gather`) plus the supported boolean field
`native_anthropic_api` (default `false`, admitting both `true` and `false` across
planning, updates, and snapshots):

| Field | Admitted value | Meaning within this policy |
| --- | --- | --- |
| `native_anthropic_api` | `true` or `false` (`boolean`, default `false`) | Enables or disables the native Anthropic API. |
| `roles` | `null` | No explicit role configuration. |
| `disaggregation` | `null` | No explicit disaggregation configuration. |
| `gather` | `null` | No explicit gather configuration. |

Planning can retain these values; applying them still requires current writable
Server schema evidence. A complete restorable snapshot requires both approved
schema evidence and each value actually observed in the model response. An absent
field is not replaced by its default. `false`, `null`, `0`, `[]` and `{}` remain
distinct. Non-neutral values for `roles`, `disaggregation`, or `gather` and unknown
fields retain explicit restoration gaps.

Ordinary `models update` generic patches use their existing OpenAPI validation.
That may permit values outside this policy, but does not promise new-deployment
planning, runtime activation evidence, or complete restoration for those values.
This is not multi-role or PD deployment support and is not a performance default.

## Source and schema evidence

The source review on 2026-09-27 used upstream GPUStack checkout
`d586672a6e8614e6ce526fb579327d93bd06f2a5`. In
`gpustack/schemas/models.py`, ModelBase declares `native_anthropic_api` as a
non-nullable boolean defaulting to false; the three role-related fields default
to None. ModelCreate and ModelUpdate inherit those declarations. The model read
in `gpustack/routes/models.py` does not exclude None, and model updates preserve
the distinction between omitted and explicitly supplied fields.

The checkout has unresolved merge conflicts in other files. This is source-level
evidence, not a clean-build or live-Server compatibility certification. No remote
Server was contacted to establish this policy.

The CLI admits restoration coverage only when ModelCreate, ModelUpdate and
ModelPublic all have explicit direct properties matching these reviewed shapes:

- `native_anthropic_api`: `type: boolean`, `default: false`.
- `roles`: `anyOf` an array whose items reference
  `#/components/schemas/RoleSpec`, or `type: null`; `default: null`.
- `disaggregation`: `anyOf` a reference to
  `#/components/schemas/DisaggregationSpec`, or `type: null`; `default: null`.
- `gather`: `anyOf` a reference to `#/components/schemas/GatherSpec`, or
  `type: null`; `default: null`.

Title and description text do not affect this match. Changed defaults, extra
semantic constraints, read-only properties, missing definitions and ambiguous
inherited shapes are not admitted by this policy. The existing schema evidence
record stores the optional `reviewed_fields` list under its fingerprint; records
without that list do not gain this additional coverage. Fresh apply-time checks
remain required. A saved fingerprint is integrity evidence, not permission.

## Limits and verification

The focused regression tests cover missing/null/false/true/empty/zero values,
schema changes, assessment preservation, snapshot projection and the
snapshot → restore-plan → apply path. These are local contract tests.
Candidate wheel identity, installed-command tests, authorized Server acceptance
and independent-operator acceptance remain separate release gates.

See [ADR-0019](../adr/0019-verified-creation-and-reviewed-compatibility.md)
and the [Server integration contract](server-integration-contract.md).
