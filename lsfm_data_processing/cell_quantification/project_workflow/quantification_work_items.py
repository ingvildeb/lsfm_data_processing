"""Typed workflow-03 inputs, read-only planning, and pure reporting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .artifacts import (
    ArtifactSet, ArtifactState, ExistingOutputPolicy, PlannedAction,
    PolicyDecision, decide_existing_output, inspect_artifact_set,
)
from .downstream import DownstreamOutputPolicy, DownstreamPlan, plan_downstream
from .grids import NiftiGrid, grids_match
from .models import QuantificationSettings, VoxelizationSettings
from .paths import CanonicalLayout
from .quantification_validation import (
    inspect_diagnostic, inspect_map_output, inspect_regional_output,
    require_same_grid, validate_object_input,
)
from .work_items import SubjectWorkInput


@dataclass(frozen=True)
class QuantificationWorkItem:
    subject: SubjectWorkInput
    population_id: str
    analysis_lane: str
    objects: ArtifactSet
    registration_dir: Path
    raw: ArtifactSet
    diagnostic: ArtifactSet
    subject_map: ArtifactSet
    reference_map: ArtifactSet

    @property
    def subject_id(self) -> str:
        return self.subject.subject_id


def resolve_quantification_work_item(
    *, subject: SubjectWorkInput, population_id: str, analysis_lane: str,
    objects: ArtifactSet | None = None, registration_dir: Path | None = None,
) -> QuantificationWorkItem:
    """Resolve canonical products; materialized populations may supply their pair."""
    layout = CanonicalLayout(subject.analysis_root)
    source = objects or layout.objects(subject.subject_id, population_id, analysis_lane)
    # Memberships/edges belong to object building, not the consumption boundary.
    source = ArtifactSet("objects", source.paths[:2])
    return QuantificationWorkItem(
        subject, population_id, analysis_lane, source,
        Path(registration_dir) if registration_dir is not None else layout.registration_dir,
        layout.raw_quantification(subject.subject_id, population_id, analysis_lane),
        layout.quantification_qc(subject.subject_id, population_id, analysis_lane),
        layout.subject_count_map(subject.subject_id, population_id, analysis_lane),
        layout.reference_count_map(subject.subject_id, population_id, analysis_lane),
    )


@dataclass(frozen=True)
class QuantificationPlanItem:
    work_item: QuantificationWorkItem
    settings: QuantificationSettings
    registration: Any
    annotation_path: Path
    hemisphere_path: Path | None
    reference_grid: Path | None
    annotation_space: Any
    object_count: int
    decisions: tuple[PolicyDecision, ...]
    downstream: DownstreamPlan | None = None

    @property
    def can_apply(self) -> bool:
        return (self.downstream is not None and self.downstream.can_apply
                and all(d.action != PlannedAction.STOP for d in self.decisions))

    @property
    def complete(self) -> bool:
        return self.can_apply and all(d.action == PlannedAction.REUSE for d in self.decisions)


@dataclass(frozen=True)
class QuantificationPlan:
    items: tuple[QuantificationPlanItem, ...]
    unavailable: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()

    @property
    def can_apply(self) -> bool:
        return not self.blocked and all(item.can_apply for item in self.items)

    @property
    def complete(self) -> tuple[QuantificationPlanItem, ...]:
        return tuple(item for item in self.items if item.complete)

    @property
    def pending(self) -> tuple[QuantificationPlanItem, ...]:
        return tuple(item for item in self.items if item.can_apply and not item.complete)

    @property
    def blocking_reasons(self) -> tuple[str, ...]:
        reasons = list(self.blocked)
        for item in self.items:
            for decision in item.decisions:
                if decision.action == PlannedAction.STOP:
                    reasons.append(f"{item.work_item.subject_id}: {decision.inspection.artifact_set.stage}: "
                                   + "; ".join((*decision.inspection.reasons, decision.reason)))
            if item.downstream is not None:
                reasons.extend(f"{item.work_item.subject_id}: downstream output conflicts: {p}"
                               for p in item.downstream.conflicts)
        return tuple(reasons)


def quantification_parameters(item: QuantificationPlanItem) -> dict[str, Any]:
    settings = item.settings
    return {
        "channel_id": item.work_item.population_id,
        "registration_dir": str(item.work_item.registration_dir),
        "annotation_path": str(item.annotation_path),
        "hemisphere_path": str(item.hemisphere_path) if item.hemisphere_path else None,
        "ontology_preset": settings.atlas_preset, "region_id_space": settings.region_id_space,
        "include_background": settings.include_background,
        "include_out_of_bounds": settings.include_out_of_bounds,
    }


def map_parameters(item: QuantificationPlanItem, *, reference: bool) -> dict[str, Any]:
    parameters = {"space_kind": "reference_annotation_grid" if reference else "subject_annotation_grid",
                  "point_weight": 1.0, "modulation": "none"}
    if reference:
        parameters.update({
            "registration_forward_transforms": [p.name for p in item.registration.forward_transforms],
            "registration_inverse_transforms": [p.name for p in item.registration.inverse_transforms],
        })
    return parameters


def output_validator(item: QuantificationPlanItem, artifact: ArtifactSet):
    stage = artifact.stage
    if stage == item.work_item.raw.stage:
        return inspect_regional_output(
            artifact, parameters=quantification_parameters(item), annotation_space=item.annotation_space,
            hemispheres=item.hemisphere_path is not None, object_count=item.object_count,
            source=item.work_item.objects, registration=item.registration.manifest,
        )
    if stage == item.work_item.diagnostic.stage:
        return inspect_diagnostic(artifact)
    if stage not in {item.work_item.subject_map.stage, item.work_item.reference_map.stage}:
        raise ValueError(f"unknown quantification artifact stage: {stage}")
    reference = stage == item.work_item.reference_map.stage
    return inspect_map_output(
        artifact, parameters=map_parameters(item, reference=reference),
        grid=item.reference_grid if reference else item.annotation_path,
        object_count=item.object_count, reference=reference,
        source=item.work_item.objects, registration=item.registration.manifest,
    )


def _reference_grid(registration: Any, settings: QuantificationSettings) -> Path:
    """Resolve the exact reference grid, accounting for registration normalization."""
    try:
        from atlasspace.config.space_models import SpaceDefinition as RegistrationSpace
        from atlasspace.image.reorientation import reorient_space_to_match
    except ModuleNotFoundError as exc:
        raise RuntimeError("Reference count maps require the registration extra and AtlasSpace runtime") from exc
    from spatialsignal.integration import load_nifti_space
    image = registration.moving_normalized_image_path
    if image is None:
        raise FileNotFoundError("registration has no normalized reference grid image")
    for path in (registration.fixed_normalized_image_path, image, *registration.forward_transforms):
        if path is None or not path.is_file():
            raise FileNotFoundError(f"reference-transform input is missing: {path}")
    if not registration.forward_transforms:
        raise ValueError("reference maps require the selected registration's transforms")
    observed = load_nifti_space(image)
    declared = registration.manifest.get("effective_moving_space", {})
    for key, actual in (("shape", observed.shape), ("resolution_um", observed.resolution_um)):
        if declared.get(key) is not None:
            import numpy as np
            if not np.allclose(declared[key], actual):
                raise ValueError(f"reference image disagrees with declared registration {key}")
    if declared.get("orientation", observed.orientation).lower() != observed.orientation.lower():
        raise ValueError("reference image disagrees with declared registration orientation")
    source = registration.manifest["moving_image"].get("segmentations", {}).get(settings.annotation_name)
    source_shape = None
    if source:
        source = Path(source)
        source = source if source.is_absolute() else registration.registration_dir / source
        if source.is_file():
            source_shape = NiftiGrid.from_path(source).shape
    original = registration.manifest["moving_image"].get("space")
    if original:
        original = RegistrationSpace.model_validate(original)
        if source_shape is not None:
            if original.shape is not None and tuple(original.shape) != source_shape:
                raise ValueError("reference annotation shape differs from the declared template")
            original = original.model_copy(update={"shape": source_shape})
        prepared = reorient_space_to_match(
            original, RegistrationSpace.model_validate(observed.to_dict()),
        )
        if prepared.shape is not None and tuple(prepared.shape) != tuple(observed.shape):
            raise ValueError("reference annotation grid differs after registration orientation alignment")
        import numpy as np
        if not np.allclose(prepared.resolution_um, observed.resolution_um):
            raise ValueError("reference annotation spacing differs after registration orientation alignment")
        # Normalization may rebase physical origins. The selected normalized
        # image is the exact declared output grid, including its actual affine;
        # do not fabricate a zero-origin affine from orientation/resolution alone.
    elif source_shape is not None and not grids_match(NiftiGrid.from_path(source), NiftiGrid.from_path(image)):
        raise ValueError("reference annotation and normalized template grids differ")
    return image


def build_quantification_plan(
    *, work_items: Sequence[QuantificationWorkItem],
    settings: QuantificationSettings = QuantificationSettings(),
    voxelization: VoxelizationSettings = VoxelizationSettings(),
    policy: ExistingOutputPolicy | str = "skip",
    downstream_policy: DownstreamOutputPolicy | str = "error",
) -> QuantificationPlan:
    from dataclasses import replace
    from inspect import signature
    from spatialsignal.integration import load_atlasspace_registration_folder, load_nifti_space
    from spatialsignal.quantification.instance_regions import validate_subject_space_match
    from spatialsignal.quantification import remap_pointcloud_dataset_to_space
    from spatialsignal.voxelization import voxelize_to_space
    from .channel_validation import inspect_point_dataset_metadata, inspect_point_dataset_footer

    for operation in (remap_pointcloud_dataset_to_space, voxelize_to_space):
        if "allow_out_of_bounds" not in signature(operation).parameters:
            raise RuntimeError(
                "Workflow 03 requires the matching SpatialSignal target-grid boundary API; "
                "tagged v0.2.1 does not provide it. Install both candidate wheels for validation."
            )
    policy, downstream_policy = ExistingOutputPolicy(policy), DownstreamOutputPolicy(downstream_policy)
    items, unavailable, blocked = [], [], []
    seen = set()
    for work in work_items:
        key = (work.subject.analysis_root.resolve(), work.population_id, work.analysis_lane)
        if key in seen:
            raise ValueError("duplicate quantification output scope")
        seen.add(key)
        try:
            state = inspect_artifact_set(work.objects, validator=_object_inspection)
            if state.state == ArtifactState.ABSENT:
                unavailable.append(f"{work.subject_id}: complete objects are unavailable")
                continue
            if not state.reusable:
                raise ValueError("object input is not reusable: " + "; ".join(state.reasons))
            if not work.registration_dir.is_dir():
                unavailable.append(f"{work.subject_id}: selected registration is not available")
                continue
            registration = load_atlasspace_registration_folder(work.registration_dir)
            annotation = registration.transformed_segmentations.get(settings.annotation_name)
            hemisphere = registration.transformed_segmentations.get(settings.hemisphere_name) if settings.hemispheres_required else None
            if annotation is None or (settings.hemispheres_required and hemisphere is None):
                missing = [name for name, path in (
                    (settings.annotation_name, annotation),
                    (settings.hemisphere_name, hemisphere),
                ) if path is None and (name == settings.annotation_name or settings.hemispheres_required)]
                unavailable.append(f"{work.subject_id}: registration is missing required transformed segmentation(s): "
                                   + ", ".join(missing))
                continue
            for path in (annotation, *((hemisphere,) if hemisphere else ())):
                if not path.is_file():
                    raise FileNotFoundError(f"declared transformed segmentation is missing: {path}")
            space = load_nifti_space(annotation)
            if hemisphere:
                require_same_grid(load_nifti_space(hemisphere), space)
            metadata = inspect_point_dataset_metadata(work.objects.paths[1], expected_representation="cleaned_objects")
            validate_subject_space_match(metadata.space, space)
            count = inspect_point_dataset_footer(work.objects.paths[0], metadata, required_columns=("object_id",))
            reference = _reference_grid(registration, settings) if voxelization.reference_map_enabled else None
            item = QuantificationPlanItem(work, settings, registration, annotation, hemisphere, reference, space, count, ())
            outputs = [work.raw, work.diagnostic]
            if voxelization.subject_map_enabled:
                outputs.append(work.subject_map)
            if voxelization.reference_map_enabled:
                outputs.append(work.reference_map)
            decisions = []
            for artifact in outputs:
                inspection = inspect_artifact_set(artifact, validator=lambda a: output_validator(item, a))
                # A new raw report makes its old diagnostic obsolete in this operation.
                raw_changes = bool(decisions) and decisions[0].action in {PlannedAction.WRITE, PlannedAction.REBUILD}
                if (artifact == work.diagnostic and raw_changes and inspection.state != ArtifactState.ABSENT
                        and policy != ExistingOutputPolicy.ERROR):
                    decision = decide_existing_output(inspection, "overwrite")
                else:
                    decision = decide_existing_output(inspection, policy)
                decisions.append(decision)
            downstream = plan_downstream(
                analysis_root=work.subject.analysis_root, subject_id=work.subject_id,
                channel_id=work.population_id, lane=work.analysis_lane, dependent_populations=(),
                changing=decisions[0].action in {PlannedAction.WRITE, PlannedAction.REBUILD},
                policy=downstream_policy, scope="quantification",
            )
            items.append(replace(item, decisions=tuple(decisions), downstream=downstream))
        except Exception as exc:
            blocked.append(f"{work.subject_id}: {type(exc).__name__}: {exc}")
    return QuantificationPlan(tuple(items), tuple(unavailable), tuple(blocked))


def _object_inspection(artifact: ArtifactSet):
    from .artifacts import ArtifactInspection
    try:
        validate_object_input(artifact)
        return ArtifactInspection(artifact, ArtifactState.NO_LINEAGE)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return ArtifactInspection(artifact, ArtifactState.INVALID, (str(exc),))


def summarize_quantification_plan(plan: QuantificationPlan) -> str:
    lines = [f"Quantification preflight: {len(plan.pending)} pending subject(s), "
             f"{len(plan.complete)} already complete, {len(plan.unavailable)} unavailable."]
    lines.extend(f"  unavailable: {message}" for message in plan.unavailable)
    if plan.complete:
        lines.append("  already complete (validated; excluded from run queue): "
                     + ", ".join(item.work_item.subject_id for item in plan.complete))
    for item in plan.pending:
        lines.append(f"  pending: {item.work_item.subject_id} {item.work_item.subject.age}; " + ", ".join(
            f"{d.inspection.artifact_set.stage}={d.action.value}" for d in item.decisions))
        lines.extend(f"    archive: {source} -> {destination}" for source, destination in item.downstream.destinations)
    lines.extend(f"  blocked: {message}" for message in plan.blocking_reasons)
    return "\n".join(lines)
