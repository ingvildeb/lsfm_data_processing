# Cell Quantification Workflow Contract

## Purpose and implementation status

This is the behavioral reference for shared cell-quantification workflows,
following the role of [the registration contract](registration_workflow_contract.md).
It defines ownership, inputs, outputs, validation, replacement, and recovery.
Project READMEs describe how an operator runs the numbered scripts.

As of 2026-12-01, workflow 01 is shared in `lsfm_data_processing v0.6.0`.
SpatialSignal `v0.2.1` supports optional identity fields. Glia's ALDH fresh
extraction/deduplication and restart check succeeded for LJS032; existing
IEB0099 ALDH and EH0038 Sytox outputs also validated for reuse.
Workflow 03 still executes through Glia code.

Version 0.6.0 implements the workflow-01 hardening described below: staged
publication/recovery, explicit downstream protection/archiving, stronger
validation, and exact mask-inventory consumption. Local and HPC Glia callers
use the same shared execution operations. Installed-wheel and operator
validation are complete. SpatialSignal identity writing and workflow-03
extraction remain separate, deferred work.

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
   technical quantification QC, subject maps, and reference maps.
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
dataset must not copy A onto the object metadata. Until automatic identity
writing is implemented, a derived writer should leave the new artifact's ID
absent rather than inherit its source ID.

The following remain optional:

- a dataset's own ID;
- formal direct-input references;
- IDs for external inputs such as a segmentation_set or registration.

SpatialSignal v0.2.1 can read and round-trip these fields. Shared workflow-01
adoption and automatic ID generation are deferred. Existing v0.1 sidecars
remain usable as `no_lineage` without metadata migration or recomputation.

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

## 10. Later stages and exclusions

Regional quantification requires transformed labels and hemispheres on the
exact same subject grid. Hemisphere labels are `1 = left`, `2 = right`;
any midline convention must be explicit. Hemisphere sources are generated
and transformed by the registration workflow.

Subject maps use the exact transformed-annotation grid. Reference maps use
the exact declared reference/annotation grid and unmodulated counts with
weight 1 per object.

Future biological screening writes beneath `qc_screened/` and preserves raw
regional measurements. This cleanup does not require biological screening,
historical lineage migration, automatic identities for segmentation or
registration, or migration of other projects.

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

Deferred: SpatialSignal's inherited-ID/identity-writing correction, formal
lineage adoption/migration, and workflow-03 extraction. These are not required
to use compatible existing data with the hardened workflow 01.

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
