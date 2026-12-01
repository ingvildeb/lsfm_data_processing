# Workflow 03 release handoff: v0.7.0

Release pair: `lsfm_data_processing v0.7.0` and `spatialsignal v0.2.2`.
Prepared 2026-12-01. The scientific/workflow candidate and Glia operator checks
are complete; publication and tagged-install smoke checks remain deployment gates.

## Scope and ownership

SpatialSignal continues to own regional assignment, atomic report writing,
coordinate transformation, voxelization, and scientific metadata. Its patch
release adds finite destination-grid overflow handling, reference-transform
count accounting in map summaries, and prevention of inherited IDs on new
regional-assignment artifacts. Native validation remains strict. IDs are not
generated or required, and existing data is not migrated.

The shared workflow owns canonical work items, plans, policies, validation,
publication/restart, downstream protection, and cohort failure handling. Glia
supplies tracker-selected subjects, paths/settings, detector evidence, and
historical ALDH accommodations. Its local detector checks are separated from
the thin workflow adapters in `core/detector_inputs.py`.

## Shared API

- `resolve_quantification_work_item`
- `build_quantification_plan`
- `summarize_quantification_plan`
- `execute_quantification_plan_item`
- `apply_quantification_plan`
- Typed `QuantificationWorkItem`, `QuantificationPlanItem`, `QuantificationPlan`,
  `QuantificationExecutionSettings`, and `QuantificationExecutionResult`.
- `QuantificationPlanExecutionError` collects independent-subject failures.

Workflow 03 consumes completed objects and selected registration products only.
It publishes raw assignments/atomic CSV, an assignment diagnostic, and optionally
individual subject/reference maps as independently restartable artifacts.
No hierarchy aggregation, biological screening, atlas masking, averaging,
mirroring, smoothing, or volume modulation is performed. In-grid background
objects remain in maps; out-of-grid losses are explicitly accounted for.

See [the contract](cell_quantification_workflow_contract.md), especially section
10, for exact artifacts, dependencies, validation, and replacement/recovery rules.

## Completed candidate and operator validation

- The full SpatialSignal/shared suites and focused Glia workflow/HPC tests
  passed against isolated candidate wheels (398 tests and 4 subtests before
  the final Glia-only adapter cleanup).
- The final Glia adapter cleanup passed 61 tests and 6 subtests, including
  historical ALDH, source incompleteness/publication state, and workflow-03
  delegation.
- Final versioned release wheels, built through fresh source distributions and
  installed into an isolated target, passed all 413 combined SpatialSignal,
  shared, and focused Glia tests plus 6 subtests. Wheel source-content/version
  checks passed; the shared extra pins SpatialSignal v0.2.2, all three new
  workflow-03 modules are present, and retired workflow modules are absent.
  The operator's candidate environment was not replaced during these checks.
- Operator-installed candidate packages passed selected ALDH and Sytox plans.
- Fresh IEB0099 ALDH apply completed all four outputs: 716 atomic region rows,
  9,582,345 subject-map objects, and 9,582,225 reference-map objects. The 120
  reference out-of-grid objects reconcile exactly; voxelization dropped zero.
- The operator inspected the report/images. A direct read-only comparison with
  SING subject 100593's raw Iba1 report confirmed the same 29 ordered columns.
  IEB0099's 9,440,268 assigned plus 142,077 background objects reconcile with
  the source count; no out-of-grid assignments were present.
- IEB0099's restart plan reported zero pending and one validated complete subject.
- Full ALDH plan: two pending (IEB0078/LJS030), one complete (IEB0099), and
  LJS032 unavailable because no selected registration is installed.
- Full Sytox plan: 67 completed subjects reused, zero pending, and three
  unavailable registrations (LJS032, IEB0163, EH0044). LJS032 and EH0044 are known
  exclusions; IEB0163's registration status is separate from this release.

Plan validation checks report consistency, metadata, footers, and exact grids;
it does not rescan every object/voxel or prove historical ancestry. Compatible
existing outputs remain reusable and do not need regeneration for this cleanup.

## Publication and deployment order

1. Publish SpatialSignal's release commit and `v0.2.2` tag first. Verify the tag
   is accessible before publishing the shared release, whose extra pins it.
2. Publish the shared release commit and `v0.7.0` tag. Verify both remote tags
   before advancing Glia's requirement pins.
3. Update Glia's pins and candidate-only installation guidance/error message,
   preserving operator script settings and unrelated work.
4. In the existing `glia_mapping` environment, replace the candidates with the
   matching tagged packages, run `pip check`, and restart the kernel. A
   `--force-reinstall --no-deps` install is appropriate for these two packages
   in the already configured, validated environment; a fresh environment should
   resolve all extras normally.
5. Verify installed versions/sources and repeat selected ALDH IEB0099 and
   Sytox EH0038 read-only reuse plans. No further production recomputation is
   required for release validation.

Build source distributions and wheels from a clean scoped snapshot, not an
existing setuptools `build/` directory. Verify the wheel contains the new
workflow-03 modules and excludes retired `lineage.py`/`planning.py` modules.
Only isolated test targets should be installed during release preparation;
do not replace the operator's working candidate environment implicitly.
