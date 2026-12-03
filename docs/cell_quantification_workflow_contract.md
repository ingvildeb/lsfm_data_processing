# Cell Quantification Workflow Contract

## Purpose and implementation status

This is the behavioral reference for shared cell-quantification workflows,
following the role of [the registration contract](registration_workflow_contract.md).
It defines ownership, inputs, outputs, validation, replacement, and recovery.
Project READMEs describe how an operator runs the numbered scripts.

As of 2026-12-03, the released baseline is `lsfm_data_processing v0.7.1`
with SpatialSignal `v0.2.3`. Workflow 01 hardening was released in v0.6.0;
workflow 03 was added in v0.7.0. Local and HPC Glia adapters use shared
execution. Installed-wheel and Glia operator validation covered fresh ALDH
extraction/deduplication and restart (LJS032), ALDH quantification and restart
(IEB0099), and completed Sytox reuse (EH0038 and cohort plans). See
[the workflow-03 release handoff](cell_quantification_workflow03_v0.7.0.md).

The **v0.8.0 identity-writing release**, paired with SpatialSignal v0.3.0, adds fresh logical result
IDs and optional direct references through SpatialSignal, plus shared checks
of known IDs. Section 8 defines that behavior. Older SpatialSignal versions do
not provide the new creation helper. See the
[identity release handoff](cell_quantification_identity_v0.8.0.md) for validation
and publication/deployment order. Historical adoption/migration and external producer IDs
for registrations and segmentation sets remain separate follow-ups.

## Ownership boundaries

| Layer | Owns |
| --- | --- |
| SpatialSignal | Extraction and deduplication algorithms; point/object datasets; membership and edge tables; quantification and voxelization primitives; spatial metadata models and scientific integrity checks. |
| `lsfm_data_processing` | Canonical paths and artifact sets; planning; output policies; staged publication and recovery; validation at workflow boundaries; cohort execution and failure reporting. |
| Project repository | Subject selection and tracker access; project roots; channel/population definitions and scientific parameter values; numbered scripts; project detector evidence and historical-data exceptions. |
| AtlasSpace and shared registration workflow | Registration transforms and manifests; reference hemisphere sources and their transformation for the selected registration. |

Local and HPC execution must share scientific behavior and artifact validation.
Projects may retain scheduler submission, resource settings, and transfer
orchestration. A shared counting workflow resolves registration outputs for
consumption; it does not repeat registration or hemisphere-backfill logic.

## Common terms

- **Detection:** one segmented cell observation on one image plane.
- **Point cloud:** the table containing those detections and their coordinates.
- **Object:** the estimated individual cell after repeated detections across
  planes have been merged.
- **Membership table:** the mapping of each detection ID to its object ID.
- **Edge table:** accepted cross-plane detection matches; required when enabled.
- **Population:** one channel or a named materialized colocalized population.
- **Artifact set:** all files required to represent one stage output together.
- **Source:** the direct input of the particular operation being discussed.
  For deduplication, the source is the point-cloud artifact set.
- **Spatial metadata:** what coordinates mean: axes, orientation, shape,
  resolution, units, and indexing.
- **Scientific parameters:** algorithm settings that determine the result.
- **Completion:** the expected artifact set is fully published and validates.
- **Lineage:** a persistent reference to the exact upstream artifact identity
  used to produce a result. It is optional.

Spatial compatibility, scientific parameters, and lineage answer different
questions. Equal resolutions do not establish ancestry; missing ancestry does
not prevent comparing resolutions or checking table integrity.

## 1. Stages and numbered workflows

Projects expose fixed numbered workflows with `RUN_MODE = "plan" | "apply"`,
explicit subject/population selection, and two separate output policies:

- `EXISTING_OUTPUT_POLICY` controls the current stage's own outputs.
- `DOWNSTREAM_OUTPUT_POLICY = "error" | "archive"` controls existing dependent
  outputs when upstream artifacts will change. The default is `"error"`.

1. `01_build_channel_objects.py`: extract a point cloud when needed and
   deduplicate channel detections.
2. `02_run_colocalization.py`: match channel populations and materialize
   colocalized objects where configured. Glia has no workflow-02 script.
3. `03_quantify_populations.py`: write raw regional/hemisphere summaries,
   a region-assignment diagnostic image, subject maps, and reference maps.
4. `04_screen_quantification.py`: reserved for later biological screening.

Glia ALDH starts from instance masks; Glia Sytox starts from an existing point
cloud. Existing source point clouds are read-only under every output policy.
For mask-derived populations, a generated point cloud may be rebuilt explicitly.

Subject selection belongs to a project adapter. There is no required central
subject manifest, arbitrary public `STAGES` setting, or workflow-level lineage
manifest. `summarize` formats a plan; it is not a third run mode.

Optional colocalization retains detection matches, object relationships, and
the resulting unique-object population. Biological screening writes separately
from raw results and never modifies them.

## 2. Canonical artifacts and layout

Paths are relative to a project analysis root, such as `_spatialsignal` or
SING's `_sing`. An analysis lane distinguishes separate processing variants.

```text
<analysis_root>/
  registration/
  segmentations/<channel_id>/<detector_input_type>/...
  segmentations/<channel_id>/<analysis_lane>/
    masks/...
    <ID>_pointcloud.parquet
    <ID>_pointcloud_space.json
    <ID>_objects.parquet
    <ID>_objects_space.json
    <ID>_object_membership.parquet
    <ID>_object_edges.parquet                 # when enabled
  colocalization/<population_id>/<analysis_lane>/
    <ID>_objects.parquet
    <ID>_objects_space.json
    evidence/
      <ID>_detection_matches.parquet
      <ID>_object_relationships.parquet
      <ID>_colocalization_metadata.json
    qc/...
  quantification/<population_id>/<analysis_lane>/raw/
    <ID>_objects_with_regions.parquet
    <ID>_objects_with_regions_space.json
    <ID>_region_summary.csv
    <ID>_quantification_qc.png
  quantification/<population_id>/<analysis_lane>/qc_screened/...
  voxel_maps/<population_id>/<analysis_lane>/
    <ID>_count_map.nii.gz
    <ID>_count_map_space.json
    <ID>_reference_count_map.nii.gz
    <ID>_reference_count_map_space.json
```

The point-cloud artifact is its Parquet/JSON pair. The object artifact includes
its Parquet, JSON, membership, and configured edge table.
A lone table or sidecar is not a completed artifact.

Historical Chandelier and Triple folder generations require separate inventory
and migration. Production runners must not acquire fallback layouts.

## 3. Plan, apply, and output policies

Planning is read-only. It resolves inputs, validates existing artifact sets,
and records the actions to perform. Applying executes those actions.
A blocking plan must fail before canonical outputs are changed.

Artifact states are:

| State | Meaning |
| --- | --- |
| `absent` | No canonical artifact files exist. |
| `partial` | Required files are missing or publication is marked incomplete. |
| `valid` | The required checks pass and applicable identity checks are satisfied. |
| `no_lineage` | Structural and available parameter checks pass; exact direct ancestry is not established. |
| `stale` | Recorded relevant scientific settings or verifiable input identities disagree. |
| `invalid` | Metadata or artifact structure fails validation. |

Both `valid` and compatible `no_lineage` artifacts are reusable.
The following table describes `EXISTING_OUTPUT_POLICY`:

| Policy | Absent | Reusable | Partial, stale, or invalid |
| --- | --- | --- | --- |
| `error` | Write | Stop | Stop |
| `skip` | Write | Reuse | Stop |
| `repair` | Write | Reuse | Rebuild affected generated artifact |
| `overwrite` | Write | Rebuild generated artifact | Rebuild generated artifact |

Immutable-source and downstream-protection rules take precedence over this
table. An overwrite policy does not authorize overwriting source data or
silently keeping incompatible downstream results.

Subject reporting distinguishes pending work, already-complete subjects,
unavailable inputs, and blocking errors. Complete subjects stay outside the
execution queue. Runtime failure of one independent subject does not stop
later subjects; failures are collected and raised at the end.

## 4. Mask inventory and extraction

1. The project adapter discovers and validates the source mask inventory once.
2. It supplies the ordered file list to the shared executor. Slice order is
   meaningful because it determines the point cloud's z coordinates.
3. Extraction consumes that exact ordered list, including on a serial retry.
   It must not rediscover a potentially different list from the directory.
4. Missing or unreadable listed files fail the subject. Additional directory
   files do not silently enter an already-built plan.
5. Detector-input resolution comes from project evidence, not an age-specific
   guess or a second independent parameter definition.

This defines the files selected for the operation. It does not introduce
timestamp signatures, content hashing, or persistent segmentation identities.
Inputs are expected to remain unchanged during a run.

## 5. Object validation

Deduplication consumes a point cloud and creates objects. For example, two
observations on adjacent planes may become one object:

```text
Point cloud: detection 1 on plane 0; detection 2 on plane 1
Objects:     object 1 with n_detections=2 and n_planes=2
Membership:  detection 1 -> object 1; detection 2 -> object 1
```

The object coordinates still use the source point cloud's voxel space.
Deduplication does not change a 20 um plane spacing into a different spacing
merely because the number of rows decreased. Object and source metadata must
agree on axes, orientation, shape, resolution, units, indexing, and any declared
spatial affine. Registration later remaps objects explicitly to another space.

Validation runs before reuse or consumption and after new results are written.
It is technical integrity checking, separate from biological screening.

### Plan-time checks

Planning reads sidecars and Parquet schemas/footers without loading point rows:

- required files, representations, processing-stage requirements, and column
  names/types;
- coherent spatial metadata and object/source spatial agreement;
- available scientific parameters against requested settings;
- footer row counts and recorded summaries where available, including one
  membership row per source detection.

Missing optional processing parameters are accepted. Existing data must not be
rejected merely because an older or external producer omitted optional fields.
A recorded disagreement is still an error.

### Apply-time checks

When point rows are consumed, validate coordinates and required identifiers:
finite values, spatial bounds, appropriate ID types, and unique detection or
object IDs. Validate floating coordinates used by the algorithm as well as
integer coordinate columns.

Before publishing new deduplication results, check the in-memory object,
membership, and edge results together:

- each source detection has exactly one membership assignment;
- memberships refer to existing detection and object IDs;
- per-object counts and plane bounds agree with memberships;
- each object has at most one detection from a plane and respects the
  configured maximum number of planes;
- accepted edges refer to the correct source detections and object groups.

A consumer of saved membership/edge tables validates those relationships when
it loads them. Quantification need not load those tables if it consumes only
objects. Fully reusable subjects do not trigger a deep reload of all upstream
tables just to confirm that they are complete.

## 6. Safe publication and recovery

Recovery protects the operation currently being performed. It does not require
recording the historical ancestry of every artifact.

1. Write new files in a temporary staging location.
2. Validate the staged artifact set before publication.
3. Before replacing any canonical files, mark the affected stage as in progress
   using a small local marker.
4. Publish data/auxiliary files, then the final SpatialSignal sidecar. Replace
   individual files atomically where supported.
5. Validate the published set and clear the in-progress marker only after
   success. A failed or interrupted publication leaves an incomplete state.
6. A marker takes precedence over an apparently complete set of old/new files.
   Rerunning with `skip` stops; `repair` explicitly rebuilds the affected stage.
7. Temporary paths and markers belong to execution, not the scientific
   metadata schema. They require no dataset IDs, timestamps, or lineage graph.
8. Concurrent writers for the same subject/population are unsupported.

Publishing a sidecar last alone is insufficient when an old sidecar already
exists. The in-progress state prevents that old file from hiding a partial
replacement.

For a point-cloud replacement, mark both the point-cloud and object stages as
affected before replacing the point cloud. On success, clear the point-cloud
marker; keep the object stage incomplete until deduplication is published.
Thus a crash between stages cannot turn old objects into reusable outputs.

This is one fixed dependency already known by workflow 01:

```text
replace point cloud -> rebuild objects
```

Markers disappear after success. They do not record which historical point
cloud produced the objects. Outside an operation the workflow controls,
unrecorded historical input changes cannot be inferred reliably.

## 7. Protect existing downstream results

When a workflow-01 plan will create or replace upstream artifacts, it must
resolve existing dependent outputs for the affected subject, population, and
analysis lane. Include partial artifact sets and any configured colocalized
populations that depend on that channel. For Glia, this covers raw
quantification, technical QC, subject/reference maps, and screened results.

Use one shared downstream-artifact resolver for both policies:

| `DOWNSTREAM_OUTPUT_POLICY` | Existing affected downstream outputs |
| --- | --- |
| `error` (default) | Block the plan before any canonical outputs change; list conflicting paths. |
| `archive` | Plan and apply an explicit archive of those outputs before upstream publication. |

The policies are independent. `EXISTING_OUTPUT_POLICY = "overwrite"` does not
authorize archiving. Setting `DOWNSTREAM_OUTPUT_POLICY = "archive"` does not
replace otherwise reusable upstream artifacts. If upstream artifacts remain
unchanged, downstream outputs remain in place under either policy.

### Archive contract

- Plan mode is read-only and lists the exact affected source paths and archive
  destinations. Include the existing files of partial downstream sets.
- Apply uses a fresh, non-overwriting archive beneath
  `<analysis_root>/archived_runs/<archive_name>/`, preserving relative paths
  and recording the source/destination inventory.
- Archive only affected downstream artifacts. Do not move unrelated subjects,
  channels or lanes, source point clouds, segmentation inputs, or registration
  artifacts.
- Finish and verify the archive before publishing changed upstream artifacts.
  If archiving fails or is interrupted, do not publish the upstream replacement.
  Recovery must recognize and safely resume an incomplete archive; moved files
  must remain accounted for, and remaining old downstream outputs must not be
  mistaken for compatible reusable results.
- Preserve archived data; never silently delete it or overwrite an earlier
  archive. Immutable-source rules still apply under both policies.

Workflow 01 runs only its own stages. It never launches workflow 02, 03, or
screening to rebuild archived results. After successful upstream rebuilding,
the operator explicitly runs the relevant numbered workflow; its now-absent
outputs become pending work.

This policy handles known dependencies during an operation the workflow
controls. The archive inventory and recovery state are not a historical lineage
graph, and do not require artifact IDs or timestamp signatures. Without recorded
lineage, changes made outside controlled workflows cannot be inferred reliably.

Registration distribution/backfill retains its own replacement safeguards.

## 8. Optional artifact identity and lineage

The SpatialSignal metadata contract owns `artifact_id` and
`processing.inputs`; workflow packages must not invent parallel identity fields.

An ID belongs to one logical artifact set. For example:

```text
source point cloud: artifact_id = A
deduplicated objects: a different artifact, never artifact_id = A
```

Copying or moving the same dataset preserves A. Creating objects from that
dataset must not copy A onto the object metadata. Version v0.8.0
uses SpatialSignal's explicit creation helper; shared workflows do not allocate
their own UUIDs or introduce another metadata schema.

The following remain optional:

- a dataset's own ID;
- formal direct-input references;
- IDs for external inputs such as a segmentation_set or registration.

SpatialSignal v0.2.1 and later can read and round-trip these fields. The
v0.8.0/v0.3.0 pair writes fresh IDs for new logical outputs in workflows
01/03. Existing v0.1 sidecars remain usable as `no_lineage` without metadata
migration or recomputation. Generic loading/saving never assigns an ID.

Direct-input checks supplement all existing structural and scientific checks:

- `VALID`: own ID, required direct references, and scientific settings match.
- `NO_LINEAGE`: valid files, but some required identity or setting is absent.
  Available settings and verifiable references still have to match; reuse is allowed.
- `STALE`: a recorded scientific setting or verifiable direct ID differs.
- `INVALID`: malformed metadata or failed structural checks; repeated singular
  workflow roles are invalid rather than silently overwritten.

Workflow 01 objects require the `source_pointcloud` reference. Extraction's
`segmentation_set` identity remains unavailable and optional. Workflow 03
requires `source_objects` and `registration` for fully proven direct lineage;
registration producer IDs remain deferred, so new reports/maps normally remain
`NO_LINEAGE` while their known source-object relationship can still detect
replacement. These states describe direct inputs, not all historical ancestors.

Regional reports and maps reference the persisted consumed objects, not
ephemeral remapped/transformed point datasets. The assigned-object table,
summary, and sidecar share a report identity. Subject and reference maps are
separate logical artifacts with separate identities. Completion markers,
downstream protection, and explicit archiving remain necessary even with IDs:
identity detects disagreement; it does not make partial multi-file writes safe
or authorize replacement of downstream results.

Scientific settings remain in `processing.parameters`. Historical timestamp
signatures are inert metadata: do not compare them for reuse, re-sign transferred
outputs, or write them to new shared outputs.

The Glia HPC Sytox adapters use the shared validators and execution operations.
They no longer write timestamp signatures or re-sign transferred sidecars.
Existing signature fields remain inert historical metadata.

## 9. Compatibility and code removal

Preserve compatibility with actual data; remove obsolete calling conventions
and alternate execution paths.

| Keep | Remove or replace |
| --- | --- |
| Reading schema-v0.1 SpatialSignal sidecars. | Old Python API aliases retained solely for past callers. |
| Missing optional parameters and identity fields. | `ArtifactState.LEGACY` alias; use `NO_LINEAGE` consistently. |
| Glia's verified historical ALDH masks without fabricated Cellpose records. | Old workflow-01 branches in Glia's quantification work-item builder. |
| Ignoring historical custom signature fields. | Timestamp-signature writers, re-signing, and timestamp-dependent reuse. |
| Explicit archive/migration utilities where existing data need them. | Misnamed lineage wrappers with unused input-path arguments. |

Update maintained project callers and tests together when removing an API.
A test that exercises an obsolete calling convention is not evidence that the
convention must remain. Historical file-reading support and a redundant Python
wrapper have different purposes.

Glia keeps tracker selection, project settings, and historical ALDH evidence.
Shared scientific parameter construction, artifact validation, and execution
must not be independently reimplemented by its local and HPC adapters.
The unused generic artifact-request planner and old lineage-named wrappers
have been removed. Workflow 01 uses the typed channel-object planner; later
workflow-03 extraction must reuse the artifact policies rather than introduce
another planning layer.

## 10. Workflow 03: raw regional quantification and individual count maps

This section defines the shared workflow-03 contract. SpatialSignal remains
the owner of scientific quantification, the generic atomic report, spatial
remapping, diagnostic rendering, and voxelization. `lsfm_data_processing`
standardizes the workflow around those operations; it must not introduce a
second regional-report format or independently reimplement their algorithms.
Projects retain selection, population/atlas settings, and downstream analysis.

### Inputs and hemisphere modes

- Consume a completed object Parquet/SpatialSignal-sidecar pair for a channel
  or materialized population, plus the selected successful registration and
  its transformed annotation. The object pair is the consumption boundary:
  do not require original detections, membership/edge tables, masks, detector
  inputs, or reconstructed extraction provenance for workflow 03.
- Resolve registration products through the registration integration layer.
  Workflow 03 never performs registration, creates hemisphere sources, or
  backfills missing transformed segmentations.
- SpatialSignal supports quantification with or without a hemisphere map.
  When used, the hemisphere map must occupy the exact annotation grid and
  every annotated voxel must carry `1 = left` or `2 = right`. An annotated
  midline cannot silently remain unassigned; its convention must be explicit.
- Shared configuration declares whether hemispheres are required. Glia
  requires them. `hemispheres_required=False` explicitly selects an unaware
  run; the runner does not auto-select a different mode based on available files.
  An explicitly hemisphere-unaware run produces bilateral
  measurements only, with no invented lateralized values. Missing required
  hemispheres make a subject unavailable; an invalid supplied map blocks it
  rather than silently falling back to a hemisphere-unaware result.
- Reuse must match the requested hemisphere mode. A bilateral-only report
  cannot satisfy a hemisphere-required run merely because lineage or
  optional processing parameters are absent.

### Atomic regional report

Use SpatialSignal's `quantify_objects_by_region()` and standard output writer.
The raw report has one row per non-background label present in the subject
annotation, including labels with zero assigned objects. It is unaggregated:
an anatomical parent label contains only its directly labelled voxels and
objects, never its descendants implicitly. Ontology IDs, names, acronyms, and
colors describe those rows; their addition does not aggregate measurements.
Ontology nodes absent from the annotation do not acquire fabricated rows.

For each reported region and each applicable scope (`bilateral`, and `left`
and `right` when hemispheres are used), the standardized core metrics are:

- `region_voxels`: number of directly labelled voxels in that scope;
- `region_volume_mm3`: voxel count times the subject annotation voxel volume,
  converted to mm3;
- `object_count`: one count per assigned object, not per detection;
- `object_density_per_mm3`: object count divided by that regional volume.

Metric names use SpatialSignal's scope prefixes, such as
`left_object_count` and `bilateral_region_volume_mm3`. Atlas-identification
columns, core column names/order, units, and missing-value meanings are a
SpatialSignal report contract, not project-specific CSV transformations.
Supported morphology/detection statistics retain SpatialSignal's definitions
and applicability rules; missing source attributes must not produce invented
measurements or different project-specific meanings for the same column.

A present region with positive volume and no objects has count/density zero.
A scope with zero regional volume has count zero and undefined density, not
zero density or infinity. For annotated regions, left plus right counts and
volumes equal the bilateral measurements, allowing numerical volume tolerance.
These equalities need not hold for background or out-of-grid special rows.

The assigned-object table retains all source objects and their identifiers,
with remapped coordinates and assignment status. Background and out-of-grid
objects remain explicitly identifiable; their inclusion as special CSV rows
follows the declared report settings and never changes the assigned table or
which objects enter count maps. Out-of-grid density is undefined. Record the
assigned/background/out-of-grid totals in the standard processing summary.

No hierarchy roll-up, major-region grouping, biological exclusion, tissue-loss
correction, contralateral estimation, or cohort aggregation occurs here.
Such derived reports belong to separately named screening/analysis outputs.

### Individual count maps

- Subject maps use the exact transformed-annotation sampling grid, including
  shape, orientation, voxel spacing, indexing, and physical affine.
- Reference maps transform object coordinates through the selected
  registration and voxelize them on the exact declared reference annotation
  grid. The normalized template image may serve as its grid reference only
  when those grids are verified to agree; a nominal resolution is not enough.
- Each in-grid object contributes one count. Preserve objects inside the
  image grid but outside annotated tissue. Do not apply an atlas mask,
  smoothing, hemisphere mirroring, averaging, density normalization, or
  Jacobian modulation. Report out-of-grid losses separately for each grid.
- The map sum equals the number of objects whose transformed/remapped
  coordinates sample inside that map's grid using SpatialSignal's sampling
  rules. Subject/reference sums may differ because their fields of view differ.
- Map generation uses all input objects, not just those represented by the
  regional CSV or assigned to annotated tissue. Transform points, not a
  previously voxelized count image, to construct the reference map.
- Honor subject/reference-map enable settings in both plan and apply.
  Disabled outputs are left untouched and do not determine run completion.
  Transform points monolithically by default; chunking is an explicit
  execution setting, not a different scientific map definition.

### Artifact sets and dependencies

Each output below has its own validation and publication boundary. Paths are
the canonical ones in section 2; no project-specific report layout is added.

| Artifact set | Required files | Direct scientific dependencies |
| --- | --- | --- |
| Raw regional quantification | Assigned-object Parquet, its SpatialSignal sidecar, atomic regional-summary CSV | Objects, subject annotation, hemisphere map when used, atlas/report settings |
| Region-assignment diagnostic | Existing `<ID>_quantification_qc.png` | Raw assigned objects and subject annotation |
| Subject count map | Count-map NIfTI and SpatialSignal sidecar | Objects and subject annotation grid |
| Reference count map | Reference count-map NIfTI and SpatialSignal sidecar | Objects, selected registration transforms/source geometry, reference grid |

The diagnostic is SpatialSignal's projection/slice-overlay image, including
assignment/background/out-of-grid totals. It is not biological screening, a
new regional CSV, or a pass/fail decision that changes scientific results.
It can be regenerated from saved assignments without repeating quantification.

Maps are parallel products of the object input, not descendants of the regional
CSV. A hemisphere/report-setting change does not alone invalidate maps. A
registration geometry change may affect regional assignments and both maps;
a reference-transform-only change affects the reference map. Dependency checks
must reflect the scientific inputs actually consumed, not just shared folders.

### Plan-time validation

Planning is read-only and records explicit actions for each enabled artifact:
reuse, write, or rebuild. Apply consumes that plan rather than independently
recomputing policy decisions. An execution-time incompatibility fails the item;
it does not silently expand the plan or choose a replacement registration.

- Resolve object/annotation/hemisphere/reference paths and required transform
  files once. Check object sidecars and Parquet schemas/footers, small regional
  CSV schemas/values, diagnostic PNG structure, NIfTI headers, representations,
  available scientific settings, and applicable identities. Do not scan point rows, load label/map
  voxel arrays, or transform coordinates merely to plan or reuse an output.
- Check exact grids from headers/metadata and spatial compatibility with the
  registered subject. Equal voxel spacing alone does not establish alignment.
- Validate the complete raw three-file set, including required scoped columns,
  region-ID uniqueness, count/volume/density coherence, and available footer/
  summary totals. Check map sidecars against their NIfTI grids as well as the
  requested grids. Missing files or authoritative operation markers are partial.
- Reuse compatible v0.1/no-lineage outputs without migration. Missing optional
  fields do not imply staleness; an observed contradiction, wrong report mode,
  malformed structure, or incompatible grid does. Never use modification times
  or path strings as proof of exact historical ancestry.
- Report missing prerequisite products as unavailable and malformed,
  contradictory, or incomplete supplied inputs as blocked. A blocking plan
  fails before execution or canonical output changes. Fully reusable subjects
  remain outside the execution queue.

### Apply-time validation and publication

Load only data needed by pending actions. Deeply validate object identifiers,
finite coordinates, and source-space bounds when consuming the object table.
Expected out-of-grid coordinates after remapping/transformation are assignment
or map-loss outcomes, not invalid original input coordinates. Validate label
values and hemisphere coverage when consuming those volumes.

Reuse in-memory objects, annotations, regional voxel counts, and remapped points
where actions share them. Do not reload an entire table only to validate data
already checked in memory. Verify that assignments preserve object identities
and row counts, report totals reconcile with assignments/annotation volumes,
and newly generated maps have finite nonnegative integer counts and reconcile
with their in-grid object totals.

Use section 6's staging, validation, atomic file replacement, and authoritative
operation markers separately for each artifact set. For raw quantification,
publish the table and CSV before the final sidecar. A diagnostic has no
scientific sidecar: validate its staged PNG and publish it atomically, with
operation state protecting replacements. Recheck published structure/metadata
before clearing markers; do not repeat the full scientific computation.

### Replacement, downstream protection, and restart

The existing `error`, `skip`, `repair`, and `overwrite` rules apply to each
enabled output set; workflow 03 never repairs/rebuilds upstream objects or
registration artifacts. A missing reference map does not force regional
quantification, diagnostics, or subject maps to run again.

If raw quantification will change, its diagnostic must be regenerated rather
than reused independently. Before publishing changed raw assignments, mark any
existing diagnostic as affected; clear that state only after its replacement
validates. An interruption between the two cannot make the old PNG reusable.
Disabled diagnostics, if supported, do not authorize clearing that state.

When raw quantification will change and affected `qc_screened/` outputs exist,
expose `DOWNSTREAM_OUTPUT_POLICY = "error" | "archive"` with default `error`.
Use section 7's exact, recoverable archive inventory and preserve unrelated
populations, lanes, maps, inputs, and prior archives. Include screened
descendants such as aggregated screened reports within the affected population/
lane. Rebuilding only a diagnostic or map does not archive screened regional
results. External analysis snapshots are not automatically discovered or
rewritten; projects explicitly regenerate those when needed.

On restart, `skip` reuses validated complete sets and writes absent sets but
blocks partial/stale/invalid sets. `repair` rebuilds those sets and any forced
in-workflow dependents, retaining independent valid products. Resume incomplete
archives before publishing affected replacements. Preserve successful artifact
sets if a later action fails; do not roll back an entire subject or rerun its
completed work. Independent subjects continue and failures are raised together
at the end. Workflow 03 never launches biological screening or project analysis.

These are known operational dependencies, not a mandatory historical lineage
graph. Without optional lineage, changes outside controlled workflows cannot
be inferred reliably; do not imply that structural validation proves ancestry.

### Workflow-03 acceptance cases

These cases are exercised by the v0.7.0 workflow-03 acceptance suite, not tests
already delivered in v0.6.0. Glia pilot validation is complete; migration of
other projects remains separate work.

| Scenario | Required result |
| --- | --- |
| Objects/registration exist but detections, masks, or memberships do not. | Quantification does not reopen or require those upstream products. |
| Hemisphere-aware and explicitly unaware runs. | Same atomic metric meanings; lateralized columns only in the aware mode. |
| Required hemisphere map is absent; supplied map has the wrong grid/coverage. | Missing prerequisite is unavailable; invalid input is blocked, never silently downgraded. |
| Direct parent label and its child are both present. | Separate non-overlapping direct-label measurements; no hierarchy roll-up. |
| Region has positive volume and zero objects; one hemisphere has zero volume. | Zero count/density for the former; undefined density for the zero-volume scope. |
| Objects lie in background or outside a destination grid. | Assignments retain them; maps include in-grid background and explicitly account for out-of-grid losses. |
| Planning a dense cohort or reusing complete outputs. | No point-row/voxel-array scan, point transformation, or scientific recomputation. |
| Quantification is complete but a map or diagnostic is missing. | Only the missing product is generated from its actual inputs. |
| A map is disabled. | No validation requirement, creation, replacement, or forced upstream recomputation for that output. |
| Raw replacement is interrupted before diagnostic regeneration. | Old diagnostic is not reusable; repair finishes it without rerunning valid independent maps. |
| Any raw/map publication stops with all filenames present. | In-progress marker prevents mixed old/new files from being reused. |
| Raw replacement would invalidate screened results. | Default blocks; explicit archive preserves affected screened products before publication. |
| Only hemisphere/report settings or only reference transforms change. | Invalidate the scientifically affected outputs, not every workflow-03 product. |
| Compatible no-lineage output exists; hemisphere-unaware output is offered to an aware run. | Reuse the former; reject/rebuild the structurally incompatible report under the selected policy. |
| One action or subject fails. | Keep completed products, attempt later independent subjects, and aggregate failures. |

## 11. Later stages and exclusions

Future biological screening writes beneath `qc_screened/` and preserves raw
regional measurements. Hierarchy aggregation, cohort snapshots/plots, average
heatmaps, optional atlas masking for display, and hemisphere mirroring belong
to separately named screening/analysis operations, not workflow 03.

This cleanup does not require biological screening, historical lineage
migration, automatic identities for segmentation or registration, or migration
of other projects. Report-schema changes, if needed to make the existing
SpatialSignal conventions explicit, belong in SpatialSignal rather than in
project-specific writers.

## Implementation checklist and acceptance cases

Implemented in v0.6.0:

1. Temporary staging, pre/post-publication validation, and authoritative
   in-progress markers, including point-cloud-to-object invalidation.
2. `DOWNSTREAM_OUTPUT_POLICY`: default `error`, explicit recoverable `archive`,
   permanent archive inventories, and no automatic downstream execution.
3. Shared spatial/footer/count checks and deep coordinate, ID, membership,
   object-count/plane, and accepted-edge relationship checks.
4. Exact ordered mask-list consumption, including the serial worker retry.
5. Acceptance of absent/null optional processing parameters and no-lineage
   historical sidecars, without timestamp checks or metadata migration.
6. Removal of obsolete enum/API/planning branches; local and HPC extraction
   and deduplication share validators, execution, and publication.

Completed validation: shared/project tests, isolated installed wheels,
operator-controlled LJS032 ALDH apply/restart, and completed-artifact reuse
checks. See [the release handoff](cell_quantification_hardening_v0.6.0.md).

Implemented in v0.7.0: shared object/registration resolution,
planning, report/map validation, SpatialSignal execution, per-artifact staged
publication, diagnostic invalidation, screened-only recoverable archiving, and
independent-subject failure collection. Glia delegates through the shared API.
The workflow-03 acceptance cases are listed in section 10. Glia operator
validation passed an IEB0099 ALDH fresh apply/restart and full available-cohort
plans, including reuse of 67 completed Sytox subjects. See
[the workflow-03 release handoff](cell_quantification_workflow03_v0.7.0.md).

Deferred: automatic SpatialSignal identity writing, inherited-ID corrections
for other derived writers, and formal lineage adoption/migration. These are
not required to use compatible existing data with the hardened workflow 01
or workflow 03; the raw-assignment writer already clears an
inherited source ID without generating new IDs.

Acceptance tests must include the normal fresh-run/restart case and:

| Scenario | Expected behavior |
| --- | --- |
| Interrupted replacement leaves every expected filename present. | In-progress state prevents reuse. |
| Point cloud published, then process stops before objects. | Point cloud can be reused; objects require repair. |
| Object replacement requested while regional outputs/maps exist; downstream policy omitted or `error`. | Plan blocks and lists conflicts before canonical outputs change. |
| Affected downstream outputs exist and downstream policy is `archive`. | Plan lists exact source/destination paths without writing; apply archives before upstream publication. |
| A downstream artifact set is partial. | Existing affected files are still blocked or archived; missing files do not hide it. |
| Archive fails or is interrupted. | Upstream replacement is not published; archived and remaining files are accounted for on recovery. |
| Upstream artifacts are reusable and downstream policy is `archive`. | Reuse leaves downstream outputs untouched. |
| Archive and upstream rebuilding succeed. | Other numbered workflows are not launched; downstream rebuilding requires an explicit run. |
| Unrelated artifacts or an earlier archive exist. | They remain unchanged and are never overwritten. |
| No-lineage historical artifact is coherent and compatible. | Reuse without migration. |
| Object space disagrees with its source point cloud. | Validation rejects it. |
| Membership count disagrees with source detections. | Footer/summary check rejects it without a coordinate scan. |
| Loaded IDs/memberships are inconsistent. | Deep validation rejects the affected data. |
| A mask is added after planning. | It does not enter the planned extraction. |
| A listed mask disappears. | Extraction fails for that subject. |
| Processing exists but parameters are omitted/null. | Input remains usable if required structural checks pass. |
| Source artifact has ID A and objects are written (deferred SpatialSignal test). | Object identity is absent or different; never copied from A. |
| One independent subject fails during apply. | Later subjects are attempted; failures are reported together. |
