"""Workflow-03 boundary checks; scientific reporting remains in SpatialSignal."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
from nibabel.filebasedimages import ImageFileError

from .artifacts import ArtifactInspection, ArtifactSet, ArtifactState
from .channel_validation import inspect_point_dataset, inspect_point_dataset_footer
from .grids import NiftiGrid, grids_match
from .parameters import validate_scientific_parameters


def validate_optional_inputs(artifact: ArtifactSet, metadata: Any, *, source: ArtifactSet,
                             registration: Mapping[str, Any]) -> ArtifactInspection | None:
    """Check verifiable standard references, without requiring/adopting lineage."""
    from spatialsignal.models import DatasetMetadata
    processing = metadata.processing
    references = processing.inputs or () if processing else ()
    for reference in references:
        if reference.role == "source_objects":
            upstream = DatasetMetadata.from_json(source.paths[1])
            identity, schema = upstream.artifact_id, upstream.schema_name
        elif reference.role == "registration":
            identity, schema = registration.get("artifact_id"), registration.get("schema_name")
        else:
            continue
        if identity is not None and (
            reference.artifact_id != identity
            or (reference.schema_name is not None and schema is not None and reference.schema_name != schema)
        ):
            return ArtifactInspection(artifact, ArtifactState.STALE,
                                      (f"recorded {reference.role} identity differs from actual input",))
    return None


def require_same_grid(actual: Any, expected: Any) -> None:
    """Check SpatialSignal spaces without requiring equal provenance names."""
    from spatialsignal.voxelization import build_nifti_ras_affine
    if (actual.indexing != expected.indexing or actual.axis_labels != expected.axis_labels
            or not grids_match(
                NiftiGrid(tuple(actual.shape), tuple(map(tuple, build_nifti_ras_affine(actual)))),
                NiftiGrid(tuple(expected.shape), tuple(map(tuple, build_nifti_ras_affine(expected)))))):
        raise ValueError("spatial metadata differs from the exact annotation grid")


def validate_object_input(artifact: ArtifactSet) -> int:
    metadata = inspect_point_dataset(
        *artifact.paths, expected_representation="cleaned_objects",
        required_columns=("object_id",),
    )
    count = inspect_point_dataset_footer(artifact.paths[0], metadata, required_columns=("object_id",))
    summary = metadata.processing.summary if metadata.processing is not None else None
    if summary and "n_objects" in summary and summary["n_objects"] != count:
        raise ValueError("object footer count disagrees with its processing summary")
    return count


def validate_atomic_summary(frame: Any, *, hemispheres: bool) -> None:
    """Validate core metric meanings, not a project-specific report variant."""
    import pandas as pd
    identifiers = {"region_id", "allen_region_id", "region_acronym", "region_name", "region_color"}
    scopes = ("bilateral", "left", "right") if hemispheres else ("bilateral",)
    required = identifiers | {
        f"{scope}_{metric}" for scope in scopes
        for metric in ("region_voxels", "region_volume_mm3", "object_count", "object_density_per_mm3")
    }
    if missing := required.difference(frame.columns):
        raise ValueError(f"atomic regional report is missing columns: {sorted(missing)}")
    if frame.region_id.isna().any() or frame.region_id.duplicated().any():
        raise ValueError("atomic region IDs must be present and unique")
    ids = pd.to_numeric(frame.region_id, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(ids).all() or not np.equal(ids, np.floor(ids)).all():
        raise ValueError("region IDs must be finite integers")
    if ((ids < 0) & (ids != -1)).any():
        raise ValueError("only -1 is a supported out-of-grid region ID")
    if not hemispheres and any(c.startswith(("left_", "right_")) for c in frame.columns):
        raise ValueError("hemisphere-aware report does not match the requested unaware mode")
    for scope in scopes:
        counts = pd.to_numeric(frame[f"{scope}_object_count"], errors="raise").to_numpy(dtype=float)
        voxels = pd.to_numeric(frame[f"{scope}_region_voxels"], errors="raise").to_numpy(dtype=float)
        volume = pd.to_numeric(frame[f"{scope}_region_volume_mm3"], errors="raise").to_numpy(dtype=float)
        density = pd.to_numeric(frame[f"{scope}_object_density_per_mm3"], errors="raise").to_numpy(dtype=float)
        # Out-of-grid rows have no lateralized measurements.
        applicable = ids >= 0 if scope != "bilateral" else np.ones(len(ids), dtype=bool)
        for values in (counts, voxels, volume):
            if not np.isfinite(values[applicable]).all() or (values[applicable] < 0).any():
                raise ValueError("regional counts/volumes must be finite and nonnegative")
        if any(not np.equal(v[applicable], np.floor(v[applicable])).all() for v in (counts, voxels)):
            raise ValueError("regional object/voxel counts must be integers")
        positive = applicable & (volume > 0)
        if not np.allclose(density[positive], counts[positive] / volume[positive], rtol=1e-6):
            raise ValueError("regional density is inconsistent with count/volume")
        if not np.isnan(density[applicable & (volume == 0)]).all():
            raise ValueError("density must be undefined for zero-volume scopes")
        if (counts[applicable & (ids > 0) & (volume == 0)] != 0).any():
            raise ValueError("annotated zero-volume scope contains objects")
    if hemispheres:
        tissue = ids > 0
        for metric in ("object_count", "region_voxels", "region_volume_mm3"):
            if not np.allclose(
                frame.loc[tissue, f"bilateral_{metric}"],
                frame.loc[tissue, f"left_{metric}"] + frame.loc[tissue, f"right_{metric}"],
                rtol=1e-6, atol=1e-12,
            ):
                raise ValueError(f"left/right {metric} do not reconcile with bilateral")


def inspect_regional_output(
    artifact: ArtifactSet, *, parameters: Mapping[str, Any], annotation_space: Any,
    hemispheres: bool, object_count: int, source: ArtifactSet, registration: Mapping[str, Any],
) -> ArtifactInspection:
    import pandas as pd
    try:
        metadata = inspect_point_dataset(
            artifact.paths[0], artifact.paths[1],
            expected_representation="objects_with_region_ids",
            required_columns=("object_id", "region_id", *(("hemisphere_id",) if hemispheres else ())),
        )
        count = inspect_point_dataset_footer(artifact.paths[0], metadata)
        require_same_grid(metadata.space, annotation_space)
        if count != object_count:
            raise ValueError("assigned-object footer count differs from source objects")
        summary = pd.read_csv(artifact.paths[2])
        validate_atomic_summary(summary, hemispheres=hemispheres)
        voxel_volume_mm3 = float(np.prod(annotation_space.resolution_um)) / 1e9
        for scope in (("bilateral", "left", "right") if hemispheres else ("bilateral",)):
            rows = summary.region_id >= 0
            if not np.allclose(
                summary.loc[rows, f"{scope}_region_volume_mm3"],
                summary.loc[rows, f"{scope}_region_voxels"] * voxel_volume_mm3,
                rtol=1e-6, atol=1e-12,
            ):
                raise ValueError("regional volume disagrees with the annotation voxel size")
        processing = metadata.processing
        if processing is not None and processing.stage != "assign_objects_to_regions":
            raise ValueError("incorrect assigned-object processing stage")
        totals = processing.summary or {} if processing is not None else {}
        for key in ("n_objects", "n_assigned", "n_background", "n_out_of_bounds"):
            if key in totals and (not isinstance(totals[key], (int, float))
                                  or not np.isfinite(totals[key]) or totals[key] < 0
                                  or totals[key] != int(totals[key])):
                raise ValueError("assigned processing counts must be nonnegative integers")
        expected_totals = {"n_objects": count}
        for key, value in expected_totals.items():
            if key in totals and totals[key] != value:
                raise ValueError(f"assigned processing summary differs: {key}")
        if all(k in totals for k in ("n_assigned", "n_background", "n_out_of_bounds")):
            if sum(totals[k] for k in ("n_assigned", "n_background", "n_out_of_bounds")) != count:
                raise ValueError("assigned/background/out-of-grid totals do not reconcile")
            tissue_count = summary.loc[summary.region_id > 0, "bilateral_object_count"].sum()
            if tissue_count != totals["n_assigned"]:
                raise ValueError("regional summary differs from assigned processing totals")
        lineage = validate_optional_inputs(artifact, metadata, source=source, registration=registration)
        return lineage or validate_scientific_parameters(artifact, processing.parameters if processing else None, parameters)
    except (OSError, ValueError, TypeError, KeyError, ImageFileError) as exc:
        return ArtifactInspection(artifact, ArtifactState.INVALID, (str(exc),))


def inspect_map_output(
    artifact: ArtifactSet, *, parameters: Mapping[str, Any], grid: Path,
    object_count: int, reference: bool, source: ArtifactSet, registration: Mapping[str, Any],
) -> ArtifactInspection:
    from spatialsignal.models import DatasetMetadata
    from spatialsignal.integration import load_nifti_space
    try:
        metadata = DatasetMetadata.from_json(artifact.paths[1])
        if (metadata.representation.kind != "voxel_map"
                or metadata.representation.representation_type != "count_map"):
            raise ValueError("map representation must be count_map")
        require_same_grid(metadata.space, load_nifti_space(artifact.paths[0]))
        require_same_grid(metadata.space, load_nifti_space(grid))
        if metadata.processing is not None and metadata.processing.stage != "voxelize_to_space":
            raise ValueError("incorrect count-map processing stage")
        processing = metadata.processing
        totals = processing.summary or {} if processing else {}
        source_count_key = "reference_input_objects" if reference else "input_points"
        if source_count_key in totals and totals[source_count_key] != object_count:
            raise ValueError("map input count disagrees with source objects")
        if any(not isinstance(v, (int, float)) or not np.isfinite(v) or v < 0 or v != int(v)
               for k, v in totals.items() if k in {
                   "input_points", "kept_points", "dropped_points", "total_count", "nonzero_voxels",
                   "reference_input_objects", "reference_out_of_bounds_objects", "reference_non_finite_objects",
               }):
            raise ValueError("map processing counts must be nonnegative integers")
        if all(k in totals for k in ("input_points", "kept_points", "dropped_points")):
            if totals["input_points"] != totals["kept_points"] + totals["dropped_points"]:
                raise ValueError("map point accounting is inconsistent")
        if "total_count" in totals and "kept_points" in totals and totals["total_count"] != totals["kept_points"]:
            raise ValueError("map total count differs from kept objects")
        lineage = validate_optional_inputs(artifact, metadata, source=source, registration=registration)
        return lineage or validate_scientific_parameters(artifact, processing.parameters if processing else None, parameters)
    except (OSError, ValueError, TypeError, KeyError, ImageFileError) as exc:
        return ArtifactInspection(artifact, ArtifactState.INVALID, (str(exc),))


def inspect_diagnostic(artifact: ArtifactSet) -> ArtifactInspection:
    from PIL import Image
    try:
        with Image.open(artifact.paths[0]) as image:
            if image.format != "PNG" or min(image.size) < 1:
                raise ValueError("diagnostic must be a nonempty PNG")
            image.verify()
        return ArtifactInspection(artifact, ArtifactState.NO_LINEAGE)
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        return ArtifactInspection(artifact, ArtifactState.INVALID, (str(exc),))
