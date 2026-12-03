# Changelog

## [0.8.0] - 2026-12-03

- Shared workflows 01/03 use SpatialSignal's explicit identity-creation/result
  APIs for new outputs, without assigning IDs to historical inputs.
- The cell-quantification extra pins the matching SpatialSignal v0.3.0 release.
- Workflow 01 checks recorded source-pointcloud IDs as well as structural and
  scientific consistency. Workflow 03 reports and maps reference persisted
  source objects, not transient coordinate-conversion results.
- Common optional direct-lineage validation distinguishes matching, missing,
  stale, and invalid evidence. Missing upstream IDs remain reusable no-lineage
  data; timestamps and custom signatures are not used. Registration and
  segmentation-set producer identities remain deferred.

## [0.7.1] - 2026-12-02

### Fixed

- The cell-quantification extra pins SpatialSignal v0.2.3, which fixes numeric
  column types when centroid extraction combines empty and nonempty mask slices.
  Shared workflow implementation and scientific settings are unchanged.
- Completed compatible outputs remain reusable. Failed unpublished extractions
  can be rerun with `skip` after updating; successful subjects are not rebuilt.

## [0.7.0] - 2026-12-01

### Added

- Shared workflow-03 work items, read-only planning/summaries, validation,
  single-subject execution, and cohort application with aggregated failures.
- Independent publication/reuse of raw atomic regional reports, assignment
  diagnostics, subject-space count maps, and reference-space count maps.
- Explicit hemisphere-aware and hemisphere-unaware operation. Glia requires
  hemispheres; no project is silently downgraded when a required map is absent.
- Default downstream protection and explicit recoverable archiving of screened
  results when raw regional quantification is replaced.
- Acceptance tests for exact grids, unaggregated labels, count reconciliation,
  independent restart, interrupted publication, and no-lineage compatibility.

### Changed

- The cell-quantification extra pins SpatialSignal v0.2.2 for explicit
  destination-grid overflow handling and reference-map loss accounting.
- Workflow 03 consumes only objects and selected registration products, not
  detections, masks, memberships, or detector records. Planning never scans
  point rows or voxel arrays; apply deeply validates consumed inputs.
- Shared publication supports the diagnostic PNG as a single-file artifact.
- CI installs both the registration and cell-quantification extras so the
  complete scientific acceptance suite is exercised.

### Compatibility

- Existing atomic CSVs and exact-grid maps remain reusable. Formal lineage,
  new dataset IDs, and metadata migration are not required.
- Biological screening, hierarchy aggregation, and cohort maps remain separate
  operations. Workflow-01 behavior and scientific parameters are unchanged.

## [0.6.0] - 2026-12-01

### Added

- Staged workflow-01 publication with completion markers and explicit repair
  after interrupted point-cloud/object replacement.
- `DOWNSTREAM_OUTPUT_POLICY`: default `error`, or explicitly selected `archive`
  with exact planned moves, resumable operation state, and permanent inventories.
- Shared source/object space and footer/count checks, plus in-memory coordinate,
  ID, membership, object-plane/count, and accepted-edge integrity validation.

### Changed

- Extraction consumes the validated ordered mask list, including serial retries.
- Glia local and HPC extraction/deduplication share execution and validation;
  transferred outputs no longer use timestamp checks or metadata re-signing.
- Scientific parameters, optional metadata, and schema-v0.1 data remain
  compatible. Identity writing and workflow-03 extraction are still deferred.

### Removed

- Unused generic artifact-request planner, `ArtifactState.LEGACY` alias, and
  lineage-named wrappers with ignored input-path arguments. Maintained callers
  use the typed planner and explicit scientific-parameter helpers instead.

## [0.5.2] - 2026-11-13

### Changed

- Workflow-01 outputs no longer write or validate custom file signatures based
  on modification times. Scientific parameters remain validated, artifacts
  without formal SpatialSignal input references are reported as `no_lineage`,
  and historical `direct_input_signatures` metadata remains readable but is
  ignored for staleness decisions.
- The cell-quantification extra now pins SpatialSignal v0.2.1, which supports
  optional `artifact_id` and `processing.inputs` metadata without requiring
  workflow-01 outputs or existing artifacts to adopt formal lineage.

## [0.5.1] - 2026-11-12

### Added

- Cohort-level workflow-01 application with complete-item exclusion,
  independent subject execution, structured outcomes, and aggregated failures.

### Changed

- Project adapters can now delegate workflow-01 cohort iteration, progress
  reporting, and failure aggregation to the shared layer.

## [0.5.0] - 2026-11-12

### Added

- Canonical workflow-01 work items and read-only planning for channel point
  clouds and deduplicated objects.
- Plan-safe SpatialSignal sidecar and Parquet-footer validation, deep apply-time
  coordinate validation, and lineage-aware object validation.
- Shared mask-centroid extraction and cross-plane deduplication execution with
  mandatory post-write validation and immutable source point clouds.
- A `cell-quantification` dependency extra pinned to `spatialsignal v0.2.0`.
- Acceptance tests for Sytox source reuse, ALDH mask extraction, restart-safe
  reuse, output policies, malformed outputs, and stale lineage.

### Changed

- Workflow-01 planning now uses the canonical point-cloud and object validators
  by default.
- Deduplication artifact validation now includes membership and optional edge
  table schemas.

## [0.4.1] - 2026-11-09

### Added

- Restart-safe selected-registration distribution that creates and validates a
  transformed hemisphere map only for the selected run before backtransfer.

## [0.4.0] - 2026-11-03

### Added

- Reusable cell-quantification contracts for canonical paths, artifact sets,
  output policies, exact-grid validation, lineage validation, configuration,
  and stage planning.
- Developmental hemisphere-source creation and resumable backfill planning for
  existing registration results.
- Acceptance tests covering the shared cell-quantification and hemisphere-map
  contracts used by project repositories.

## [0.3.2] - 2026-10-22

### Fixed

- Registration installations now use `atlasspace v0.2.3`, which records all
  declared and effective image shapes for new registrations and supports
  post-registration segmentation transformation for existing manifests with
  omitted shape metadata.

## [0.3.1] - 2026-10-21

### Fixed

- Registration installations now use `atlasspace v0.2.2`, allowing
  post-registration segmentation transformation when a valid result manifest
  omits the optional declared moving-image shape.

## [0.3.0] - 2026-10-20

### Added

- A reusable `project_workflow` package for building project-specific
  registration pipelines around shared preparation, evaluation, rescue, and
  distribution behavior.
- Immutable batch membership manifests with cross-batch subject checks and
  controlled adoption of existing project batches.
- Resumable native-image preparation with header validation, deterministic
  provenance, and verified staging for HPC registration.
- Canonical evaluation workbooks that synchronize discovered runs while
  preserving human decisions, support multiple rescue requests per subject,
  and warn about unresolved subjects without an active next step.
- A shared rescue catalog with standard parameter sweeps, custom rescues,
  high-memory retries, and source-derived rescues that inherit parameters and
  masked or unmasked inputs from an existing run.
- A mask-assisted rescue workflow with 50 um review files, completed-mask
  validation, masked native-image generation, provenance, and explicit
  replacement of a revised mask rescue.
- Deterministic rescue configuration generation with consolidated batch-level
  provenance and reconstruction of submission helpers for unfinished jobs.
- Atomic, retry-safe distribution of selected registration results, including
  resumable copies and archival handling for alternate runs and exclusions.
- Concise batch-registration HPC preflight and submission summaries with
  missing-input checks, masked-input SHA-256 verification, and submission
  reports stored under `logs/submission/`.

## [0.2.0] - 2026-08-28

### Added

- Canonical batch and sweep registration workflows powered by `atlasspace`.
- Installable registration and HPC configuration templates.
- HPC submission support with per-registration Slurm jobs.
- Registration runtime preflight and `registration_runtime.json` provenance.
- Batch and sweep registration documentation.

### Changed

- Registration now uses tagged `atlasspace v0.2.0` through the optional
  `registration` dependency group.
- HPC workflows execute installed Python modules rather than shared source
  checkouts.
- Registration modules no longer inject a neighboring `atlasspace/src`
  checkout into `sys.path`.
