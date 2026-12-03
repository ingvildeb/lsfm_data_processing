# Optional identity writing release handoff: v0.8.0

Prepared 2026-12-03. Matching pair: **SpatialSignal v0.3.0** and
**lsfm_data_processing v0.8.0**. Publication is an operator step; local release
preparation does not mean that the remote tags are available yet.

## Scope and compatibility

SpatialSignal owns identity creation and generic optional input references.
New logical results receive fresh IDs; repeated exports preserve identity.
Derived metadata never inherits the source ID or the source's ancestry.
Deduplicated objects, memberships, and optional edges are one artifact set.
A colocalized population and its required evidence share one identity, owned
by the population sidecar. Readers and generic serializers do not adopt IDs.

Dataset metadata remains schema 0.2.0, with the existing optional `artifact_id`
and `processing.inputs` fields. Auxiliary colocalization metadata advances to
schema 0.2.0 to support those optional fields. Scientific calculations, tables,
atomic regional CSVs, exact grids, and count-map weights are unchanged.

The shared workflow uses SpatialSignal's creation APIs, compares known direct
IDs and scientific settings, and owns reuse/replacement/recovery policies.
Workflow 03 reports/maps reference the saved source objects rather than
temporary remapped datasets. Glia retains selection and project evidence;
no project-local identity implementation is added.

Schema-0.1 and schema-0.2 no-lineage outputs remain supported and reusable.
Missing IDs are not stale. An established mismatch is stale; malformed data
remain invalid. Historical timestamp signatures remain inert. Existing data
are not rewritten, re-signed, adopted, or recomputed for this release.

Registration and segmentation-set producer IDs remain deferred. Workflow 03
therefore normally remains no-lineage overall even when it can validate the
known source-object reference. Identity checks do not replace completion
markers, downstream protection, or explicit archive policies.

## Validation

- Isolated built candidate packages passed 467 tests and 6 subtests across
  the complete SpatialSignal/shared suites and focused Glia local/HPC tests.
- Tests cover new IDs, repeated saves, identified and unidentified inputs,
  unchanged source metadata, same-count source replacement, optional lineage
  classifications, and synthetic workflow-01/03 apply/restart behavior.
- The operator installed candidates and ran four successful read-only reuse
  plans: workflow 01 and workflow 03 for ALDH IEB0099 and Sytox EH0038. Each
  reported zero pending, one validated complete, and zero unavailable.
- No fresh production subject was processed for this identity release because
  the available ALDH cohort had already completed extraction/deduplication.
  This is not a release blocker; synthetic apply/restart coverage is complete.
  Inspect the next genuinely new brain's IDs/references as a follow-up, without
  overwriting a completed subject purely for metadata validation.
- Final versioned release wheels, rebuilt from clean source distributions and
  installed into an isolated target, also passed all 467 tests and 6 subtests.
  Version/source checks, package source equality, new-module inclusion, removal
  of retired modules, and the shared extra's SpatialSignal v0.3.0 pin passed.
  The operator's candidate environment was not replaced by these checks.

## Publication and installation

Push SpatialSignal's release commit and `v0.3.0` tag first, then the shared
release commit and `v0.8.0` tag. Only publish/use Glia's new pins after both
remote tags are available. Push from the corresponding repository, not all
three from Glia. Do not move or overwrite an existing tag.

In the configured `glia_mapping` environment, after publication:

```powershell
python -m pip install --force-reinstall --no-deps "spatialsignal @ git+https://github.com/ingvildeb/spatialsignal.git@v0.3.0" "lsfm-data-processing[registration,cell-quantification] @ git+https://github.com/ingvildeb/lsfm_data_processing.git@v0.8.0"
python -m pip check
```

Run from the Glia directory (not a shared package checkout), confirm installed
versions/source paths, restart the Interactive Window kernel, and repeat the
four selected-subject read-only reuse plans with `skip` and downstream `error`.
No production data migration or forced recomputation is needed.

Fresh environments should resolve the normal extras/dependencies rather than
use `--no-deps`. For HPC, update the matching pair in its configured environment
when no affected jobs are using it. Scheduler scripts, scientific settings,
CPU/memory requests, and result-transfer behavior are unchanged.
