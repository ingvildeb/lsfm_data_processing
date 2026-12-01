# Workflow-01 hardening: v0.6.0

Status: validated for the v0.6.0 release. Existing production artifacts were
not rebuilt, archived, or migrated during development. The operator completed
a fresh LJS032 ALDH extraction/deduplication with the candidate wheel.

## Scope

- Shared point-cloud/object publication uses staging and explicit completion
  markers. Interrupted replacements cannot masquerade as complete outputs.
- Downstream protection defaults to `error`; explicit `archive` records exact
  moves, preserves a permanent inventory, and resumes an interrupted operation.
- Plan mode reads metadata and Parquet footers only. Apply validates consumed
  coordinates/IDs and new deduplication relationships in memory.
- Extraction consumes the supplied ordered file list, not a fresh discovery.
- Scientific settings remain unchanged. Missing optional lineage/parameters
  remain compatible; historical timestamp signatures are ignored.
- Glia local and HPC extraction/deduplication call the same shared operations.
  Scheduler wrappers and detector evidence stay in Glia.

## Intentional Python API cleanup

Removed the unused generic `ArtifactRequest` / `WorkflowPlan` planner, the
`ArtifactState.LEGACY` alias, and lineage-named wrappers with ignored input-path
arguments. Maintained Glia callers/tests are updated together. Scientific
parameter helpers now live in `parameters.py`:

- `scientific_parameters`
- `validate_scientific_parameters`
- `validate_spatial_sidecar_parameters`

`validate_deduplicated_object_artifact` now receives a source point-cloud
artifact set explicitly so it can validate source space and footer counts.
No historical SpatialSignal files need conversion for these Python API changes.

## Release validation and deployment

Validation completed on 2026-12-01:

- Built `lsfm_data_processing-0.6.0-py3-none-any.whl` and installed it into an
  isolated target without replacing the operator's installed v0.5.2 package.
- The installed-wheel run passed 412 shared/Glia tests and 13 subtests when
  excluding the unrelated run-mode test module. Its two failing assertions
  require registration entry points to be in plan mode, whereas the existing
  registration refresh settings are in apply mode; those settings were preserved.
- The final focused local/HPC suite passed 37 tests and 7 subtests.
- The final unfiltered installed-wheel run passed 419 tests and 13 subtests;
  only the same two unrelated registration run-mode assertions failed.
- A final clean wheel built from an sdist (not the repository's old build
  cache) also passed all 211 shared/focused Glia/HPC tests and 7 subtests.
- Read-only plans using both the matching checkout and final installed wheel
  recognized IEB0099 ALDH and EH0038 Sytox as validated complete/reusable.
  Existing-data checks did not
  use the live tracker, scan point coordinates, or write to the data drive.

- Operator validation with the installed v0.6.0 candidate succeeded:
  - IEB0099 ALDH plan: already complete and excluded from execution.
  - LJS032 ALDH fresh apply: 238 masks, 3,312,148 detections, and 2,935,012 objects.
  - LJS032 restart plan: zero pending subjects, one validated complete subject.
- The final pre-release check against the operator's installed package passed
  all 211 shared/focused tests and 7 subtests; `pip check` reported no broken
  requirements.

All implementation validation gates are complete. Release/tag/pin
synchronization is the remaining deployment step. Synthetic ALDH apply/restart
and fault-injection recovery are also covered by automated tests.

1. Commit the coherent shared changes and publish one `v0.6.0` tag.
2. Verify the remote tag, then change Glia's requirement from `v0.5.2` to
   `v0.6.0`. Never pin a tag that has not been published.
3. Install the tagged package locally and in the HPC `spatialsignal`
   environment, and restart interactive kernels. Update maintained Glia callers
   together with the shared dependency because the Python API cleanup is
   intentional.
4. Confirm the installed package source/version and rerun a read-only reuse
   plan. Candidate-wheel users can use `--force-reinstall --no-deps` to replace
   the same-version local wheel with the tagged package without changing other
   dependencies.

Only one shared release is needed. SpatialSignal identity writing,
workflow-03 extraction, and scheduler redesign are outside this release.

Build the release wheel from a fresh source distribution/extraction. Reusing
an old setuptools `build/` directory can retain deleted Python modules. The
validated candidate wheel was checked to exclude the retired `lineage.py` and
`planning.py` modules; preserve that check when rebuilding the release.
