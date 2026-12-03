"""Execute only planned workflow-03 actions using SpatialSignal operations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .artifacts import ArtifactSet, PlannedAction, inspect_artifact_set
from .channel_validation import validate_loaded_point_dataset
from .downstream import apply_downstream_archive, downstream_files
from .paths import CanonicalLayout
from .publication import mark_in_progress, publish_artifact, stage_artifact
from .quantification_validation import require_same_grid, validate_atomic_summary, validate_object_input
from .quantification_work_items import (
    QuantificationPlan, QuantificationPlanItem, map_parameters,
    output_validator, quantification_parameters,
)


@dataclass(frozen=True)
class QuantificationExecutionSettings:
    reference_transform_chunk_size: int | None = None

    def __post_init__(self) -> None:
        value = self.reference_transform_chunk_size
        if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
            raise ValueError("reference_transform_chunk_size must be a positive integer or None")


@dataclass(frozen=True)
class QuantificationExecutionResult:
    completed: tuple[str, ...]
    failures: tuple[str, ...]
    already_complete: int


class QuantificationPlanExecutionError(RuntimeError):
    def __init__(self, result: QuantificationExecutionResult):
        self.result = result
        super().__init__("Quantification failures:\n" + "\n".join(result.failures))


def execute_quantification_plan_item(
    item: QuantificationPlanItem, *,
    execution_settings: QuantificationExecutionSettings = QuantificationExecutionSettings(),
    reporter: Callable[[str], None] | None = None,
) -> None:
    from spatialsignal.integration import (
        load_atlasspace_registration_folder, load_label_volume, load_nifti_space,
        transform_pointcloud_to_reference_space,
    )
    from spatialsignal.io import save_instance_region_quantification_outputs, save_voxel_map_outputs
    from spatialsignal.models import DatasetMetadata, PointCloudDataset, input_references
    from spatialsignal.quantification import (
        quantify_objects_by_region, remap_pointcloud_dataset_to_space, write_region_quantification_qc,
    )
    from spatialsignal.quantification.hemispheres import validate_hemisphere_volume
    from spatialsignal.voxelization import voxelize_to_space

    if not item.can_apply:
        raise RuntimeError("cannot execute a blocking quantification plan item")
    if item.complete:
        return
    assert item.downstream is not None  # established by can_apply
    work = item.work_item
    # Recheck cheap prerequisites, without replanning or selecting different inputs.
    if work.objects.completion_marker.exists() or validate_object_input(work.objects) != item.object_count:
        raise RuntimeError("object input changed after planning; plan again")
    registration = load_atlasspace_registration_folder(work.registration_dir)
    if registration.manifest != item.registration.manifest:
        raise RuntimeError("selected registration changed after planning; plan again")
    require_same_grid(load_nifti_space(item.annotation_path), item.annotation_space)
    if item.hemisphere_path:
        require_same_grid(load_nifti_space(item.hemisphere_path), item.annotation_space)
    for decision in item.decisions:
        artifact = decision.inspection.artifact_set
        current = inspect_artifact_set(artifact, validator=lambda a: output_validator(item, a))
        if current.state != decision.inspection.state:
            raise RuntimeError(f"{artifact.stage} changed after planning; plan again")

    def report(message: str) -> None:
        if reporter:
            reporter(message)

    objects = annotation = annotation_objects = assigned_objects = None

    def require_objects():
        nonlocal objects
        if objects is None:
            objects = PointCloudDataset.from_files(*work.objects.paths, subject_name=work.subject_id)
            validate_loaded_point_dataset(objects, require_detection_columns=False)
        return objects

    def require_annotation():
        nonlocal annotation
        if annotation is None:
            annotation = load_label_volume(item.annotation_path)
            values = annotation.data
            if values.dtype.kind not in "iuf":
                raise ValueError("annotation must contain numeric integer-valued labels")
            # Nearest-neighbour registration outputs may store integral labels
            # as floating point. Validate values without rejecting that storage
            # format or allocating another full-volume floating array.
            for plane in values:
                if (not np.isfinite(plane).all() or (plane < 0).any()
                        or (values.dtype.kind == "f" and not np.equal(plane, np.floor(plane)).all())):
                    raise ValueError("annotation must contain finite nonnegative integer-valued labels")
            if not values.any():
                raise ValueError("annotation contains no labelled tissue")
        return annotation

    def prepare_raw():
        downstream = item.downstream
        existing = set(downstream_files(
            CanonicalLayout(work.subject.analysis_root), work.subject_id,
            ((work.population_id, work.analysis_lane),), scope="quantification",
        ))
        expected = {s for s, _ in downstream.destinations if s.exists()}
        if existing != expected:
            raise RuntimeError("screened outputs changed after planning; plan again")
        # Mark before archive as well: an interruption must not hide a replacement.
        mark_in_progress(work.raw)
        mark_in_progress(work.diagnostic)
        apply_downstream_archive(downstream)

    def validate_written(artifact):
        return output_validator(item, artifact)

    for decision in item.decisions:
        artifact = decision.inspection.artifact_set
        if decision.action == PlannedAction.REUSE:
            report(f"    {artifact.stage}: reused")
            continue
        if decision.action not in {PlannedAction.WRITE, PlannedAction.REBUILD}:
            raise RuntimeError(f"unsupported planned action: {decision.action}")
        with stage_artifact(artifact) as staged:
            if artifact == work.raw:
                volume = require_annotation()
                hemisphere = load_label_volume(item.hemisphere_path) if item.hemisphere_path else None
                if hemisphere is not None:
                    validate_hemisphere_volume(hemisphere, volume)
                result = quantify_objects_by_region(
                    require_objects(), volume, hemisphere=hemisphere,
                    ontology_preset=item.settings.atlas_preset, region_id_space=item.settings.region_id_space,
                    include_background=item.settings.include_background,
                    include_out_of_bounds=item.settings.include_out_of_bounds,
                    generate_qc=False,
                )
                assigned = result.assigned_objects
                if not np.array_equal(assigned.object_id.to_numpy(), require_objects().points.object_id.to_numpy()):
                    raise ValueError("regional assignment changed object identities or row order")
                validate_atomic_summary(result.region_summary, hemispheres=hemisphere is not None)
                save_instance_region_quantification_outputs(
                    assigned, result.region_summary, result.remapped_objects.metadata,
                    staged.paths[0].parent, source_name=work.objects.paths[0].name,
                    parameters=quantification_parameters(item), output_stem=work.raw.paths[0].name.removesuffix("_objects_with_regions.parquet"),
                    write_qc=False, assigned_metadata=result.assigned_metadata,
                )
                assigned_objects = PointCloudDataset(
                    subject_name=work.subject_id, points=assigned,
                    metadata=DatasetMetadata.from_json(staged.paths[1]),
                )
                annotation_objects = result.remapped_objects
                publish_artifact(
                    staged, artifact, validator=validate_written, affected=(work.diagnostic,),
                    before_publish=prepare_raw,
                    after_publish=lambda: item.downstream.journal.unlink(missing_ok=True),
                )
                report(f"    Raw regional quantification complete: {len(result.region_summary):,} region rows")
                continue
            if artifact == work.diagnostic:
                # Keep all columns: SpatialSignal may prefer subvoxel coordinates.
                assigned = assigned_objects
                if assigned is None:
                    assigned = PointCloudDataset.from_files(*work.raw.paths[:2], subject_name=work.subject_id)
                write_region_quantification_qc(
                    assigned, require_annotation(), staged.paths[0],
                    title=f"{work.subject_id} {work.population_id}: region-assignment diagnostic",
                )
            else:
                reference = artifact == work.reference_map
                if reference:
                    transformed = transform_pointcloud_to_reference_space(
                        require_objects(), work.registration_dir,
                        chunk_size=execution_settings.reference_transform_chunk_size,
                    )
                    if transformed.non_finite_count:
                        raise ValueError("reference transform produced nonfinite coordinates")
                    points = transformed.dataset
                    target = load_nifti_space(item.reference_grid)
                    require_same_grid(points.space, target)
                else:
                    if annotation_objects is None:
                        annotation_objects = remap_pointcloud_dataset_to_space(
                            require_objects(), item.annotation_space, copy_source_coordinates=False,
                            allow_out_of_bounds=True,
                        )
                    points, target = annotation_objects, item.annotation_space
                voxel_map = voxelize_to_space(
                    points, target, subject_name=work.subject_id,
                    source_name=work.objects.paths[0].name,
                    processing_parameters=map_parameters(item, reference=reference),
                    allow_out_of_bounds=True,
                    inputs=input_references(source_objects=require_objects().metadata),
                )
                summary = voxel_map.metadata.processing.summary
                if (not np.issubdtype(voxel_map.data.dtype, np.integer)
                        or (np.issubdtype(voxel_map.data.dtype, np.signedinteger) and (voxel_map.data < 0).any())
                        or int(voxel_map.data.sum(dtype=np.uint64)) != summary["kept_points"]):
                    raise ValueError("count-map values do not reconcile with in-grid object counts")
                if reference:
                    if transformed.input_count != transformed.in_bounds_count + transformed.out_of_bounds_count:
                        raise ValueError("reference transform accounting does not reconcile")
                save_voxel_map_outputs(
                    voxel_map, staged.paths[0].parent,
                    name_suffix="reference_count_map" if reference else "count_map", formats=("nifti",),
                )
                report(f"    {artifact.stage}: total={summary['total_count']:,}; "
                       f"dropped={summary['dropped_points']:,}"
                       + (f"; transform out-of-grid={transformed.out_of_bounds_count:,}" if reference else ""))
            publish_artifact(staged, artifact, validator=validate_written)
            report(f"    {artifact.stage}: complete")


def apply_quantification_plan(
    plan: QuantificationPlan, *,
    execution_settings: QuantificationExecutionSettings = QuantificationExecutionSettings(),
    reporter: Callable[[str], None] | None = None,
) -> QuantificationExecutionResult:
    if not plan.can_apply:
        raise RuntimeError("Quantification plan contains blocking items:\n" + "\n".join(plan.blocking_reasons))
    completed, failures = [], []
    for index, item in enumerate(plan.pending, start=1):
        work = item.work_item
        if reporter:
            reporter(f"\n[{index}/{len(plan.pending)}] {work.subject_id} / {work.population_id}")
        try:
            execute_quantification_plan_item(item, execution_settings=execution_settings, reporter=reporter)
            completed.append(work.subject_id)
        except Exception as exc:
            message = f"{work.subject_id}: {type(exc).__name__}: {exc}"
            failures.append(message)
            if reporter:
                reporter(f"    FAILED: {message}")
    result = QuantificationExecutionResult(tuple(completed), tuple(failures), len(plan.complete))
    if reporter:
        reporter(f"\nQuantification run complete: {len(completed)}/{len(plan.pending)} pending subject(s) "
                 f"successful; {len(plan.complete)} already complete.")
    if failures:
        raise QuantificationPlanExecutionError(result)
    return result
