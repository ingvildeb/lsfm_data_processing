"""Canonical shallow and deep validation for workflow-01 point datasets."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

import numpy as np

from .artifacts import ArtifactInspection, ArtifactSet, ArtifactState
from .parameters import validate_metadata_lineage
from .models import SourceKind

if TYPE_CHECKING:
    from .work_items import ChannelObjectWorkItem


def _spatialsignal_models() -> tuple[type[Any], type[Any]]:
    try:
        from spatialsignal.models import DatasetMetadata, PointCloudDataset
    except ImportError as exc:
        raise RuntimeError(
            "Point-dataset validation requires the lsfm-data-processing "
            "cell-quantification extra."
        ) from exc
    return DatasetMetadata, PointCloudDataset


def inspect_point_dataset_metadata(
    metadata_path: Path,
    *,
    expected_representation: str,
) -> Any:
    """Validate a SpatialSignal sidecar without loading Parquet rows."""

    DatasetMetadata, _ = _spatialsignal_models()
    metadata = DatasetMetadata.from_json(metadata_path)
    representation = metadata.representation
    if (
        representation.kind != "point_cloud"
        or representation.representation_type != expected_representation
    ):
        raise ValueError(
            "point-dataset representation differs: "
            f"{representation.kind}/{representation.representation_type}"
        )
    space = metadata.space
    if set(space.axis_labels) != {"x", "y", "z"} or len(space.axis_labels) != 3:
        raise ValueError(f"point-dataset axis labels are invalid: {space.axis_labels}")
    shape = tuple(int(value) for value in space.shape)
    if len(shape) != 3 or any(value < 1 for value in shape) or list(shape) != space.shape:
        raise ValueError(f"point-dataset space shape is invalid: {shape}")
    resolution = tuple(float(value) for value in space.resolution_um)
    if (
        len(resolution) != 3
        or not all(np.isfinite(value) for value in resolution)
        or any(value <= 0 for value in resolution)
    ):
        raise ValueError(f"point-dataset resolution is invalid: {resolution}")
    if space.indexing not in {"zero_based", "one_based"}:
        raise ValueError(f"point-dataset indexing is invalid: {space.indexing!r}")
    if space.units != "voxel":
        raise ValueError("workflow point datasets require voxel units")
    orientation = str(space.orientation).lower()
    if len(orientation) != 3 or any(
        sum(letter in group for letter in orientation) != 1
        for group in ("lr", "ap", "si")
    ):
        raise ValueError("point-dataset orientation is invalid")
    if space.affine_ras_mm is not None:
        affine = np.asarray(space.affine_ras_mm, dtype=float)
        if affine.shape != (4, 4) or not np.isfinite(affine).all():
            raise ValueError("point-dataset affine must be a finite 4x4 matrix")
    if metadata.processing is not None:
        for name in ("parameters", "summary"):
            value = getattr(metadata.processing, name)
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"processing.{name} must be an object when present")
    return metadata


def inspect_point_dataset_footer(
    table_path: Path,
    metadata: Any,
    *,
    required_columns: Sequence[str] = (),
) -> int:
    """Validate Parquet schema and footer without loading point rows."""

    try:
        from pyarrow import parquet
    except ImportError as exc:
        raise RuntimeError(
            "Point-dataset validation requires the lsfm-data-processing "
            "cell-quantification extra."
        ) from exc
    if not table_path.is_file() or table_path.stat().st_size <= 0:
        raise ValueError(f"point-dataset Parquet is missing or empty: {table_path}")
    parquet_file = parquet.ParquetFile(table_path)
    observed = set(parquet_file.schema_arrow.names)
    required = {*metadata.space.axis_labels, *required_columns}
    missing = sorted(required.difference(observed))
    if missing:
        raise ValueError(f"point-dataset Parquet is missing columns: {missing}")
    _check_column_types(parquet_file, required)
    return int(parquet_file.metadata.num_rows)


def inspect_parquet_footer(
    table_path: Path,
    *,
    required_columns: Sequence[str] = (),
) -> int:
    """Validate a non-spatial Parquet artifact without loading its rows."""

    try:
        from pyarrow import parquet
    except ImportError as exc:
        raise RuntimeError(
            "Parquet validation requires the lsfm-data-processing "
            "cell-quantification extra."
        ) from exc
    if not table_path.is_file() or table_path.stat().st_size <= 0:
        raise ValueError(f"Parquet artifact is missing or empty: {table_path}")
    parquet_file = parquet.ParquetFile(table_path)
    observed = set(parquet_file.schema_arrow.names)
    missing = sorted(set(required_columns).difference(observed))
    if missing:
        raise ValueError(f"Parquet artifact is missing columns: {missing}")
    _check_column_types(parquet_file, required_columns)
    return int(parquet_file.metadata.num_rows)


def _check_column_types(parquet_file: Any, required: Sequence[str]) -> None:
    from pyarrow import types
    for name in required:
        kind = parquet_file.schema_arrow.field(name).type
        if parquet_file.metadata.num_rows == 0 and types.is_null(kind):
            continue
        integer = name.endswith("_id") or name in {"seg_num", "n_detections", "n_planes"}
        numeric = types.is_integer(kind) or types.is_floating(kind)
        if not numeric or (integer and not types.is_integer(kind)):
            raise ValueError(f"column {name!r} has incompatible type {kind}")


def inspect_point_dataset(
    table_path: Path,
    metadata_path: Path,
    *,
    expected_representation: str,
    required_columns: Sequence[str] = (),
    inspect_footer: bool = True,
) -> Any:
    """Perform plan-safe sidecar and optional Parquet-footer validation."""

    metadata = inspect_point_dataset_metadata(
        metadata_path,
        expected_representation=expected_representation,
    )
    if inspect_footer:
        inspect_point_dataset_footer(
            table_path,
            metadata,
            required_columns=required_columns,
        )
    return metadata


def validate_loaded_point_dataset(
    dataset: Any,
    *,
    require_detection_columns: bool,
) -> None:
    """Deeply validate coordinates after rows are loaded for apply mode."""

    _, PointCloudDataset = _spatialsignal_models()
    if not isinstance(dataset, PointCloudDataset):
        raise TypeError("dataset must be a SpatialSignal PointCloudDataset")
    if require_detection_columns:
        dataset.validate()
    else:
        dataset.validate_spatial_points()
    if dataset.points.empty:
        identity = "detection_id" if require_detection_columns else "object_id"
        if identity not in dataset.points:
            raise ValueError(f"missing required identifier {identity}")
        return
    for axis_label in dataset.space.axis_labels:
        values = dataset.points[axis_label].to_numpy(copy=False)
        try:
            finite = np.isfinite(values)
        except TypeError as exc:
            raise ValueError(
                f"point coordinate column {axis_label!r} is not numeric"
            ) from exc
        if not bool(finite.all()):
            raise ValueError(
                f"point coordinate column {axis_label!r} contains non-finite values"
            )
        if not np.equal(values, np.floor(values)).all():
            raise ValueError(f"point coordinate {axis_label!r} must be integral")
        floating_column = f"{axis_label}_float"
        if floating_column in dataset.points:
            floating = dataset.points[floating_column].to_numpy(copy=False)
            offset = 1 if dataset.space.indexing == "one_based" else 0
            bound = dataset.space.shape[dataset.space.axis_labels.index(axis_label)] - 1 + offset
            if not np.isfinite(floating).all() or (floating < offset).any() or (floating > bound).any():
                raise ValueError(f"floating coordinate {floating_column!r} is non-finite or out of bounds")
    from pandas.api.types import is_integer_dtype
    identity = "detection_id" if require_detection_columns else "object_id"
    if identity not in dataset.points:
        raise ValueError(f"missing required identifier {identity}")
    ids = dataset.points[identity]
    if len(ids) and (not is_integer_dtype(ids) or ids.isna().any() or ids.duplicated().any()):
        raise ValueError(f"{identity} must contain unique non-null integer IDs")
    if require_detection_columns:
        segments = dataset.points["seg_num"]
        if len(segments) and (not is_integer_dtype(segments) or segments.isna().any() or (segments <= 0).any()):
            raise ValueError("seg_num must contain positive integer segmentation labels")
    elif {"n_detections", "n_planes", "z_min", "z_max"}.issubset(dataset.points.columns):
        points = dataset.points
        for column in ("n_detections", "n_planes", "z_min", "z_max"):
            if len(points) and (not is_integer_dtype(points[column]) or points[column].isna().any()):
                raise ValueError(f"object column {column} must be integral")
        if ((points.n_detections < 1).any() or (points.n_detections != points.n_planes).any()
                or (points.z_min > points.z).any() or (points.z_max < points.z).any()):
            raise ValueError("object counts or plane bounds are inconsistent")


def pointcloud_parameters_for_work_item(
    item: ChannelObjectWorkItem,
) -> dict[str, Any]:
    """Return scientific parameters for point-cloud extraction."""

    settings = item.pointcloud_settings
    if settings is None:
        raise ValueError("mask-derived point clouds require extraction settings")
    return {
        "signal_id": item.signal_id,
        "input_type": item.input_type,
        "resolution_um": [float(value) for value in item.resolution_um],
        "space_name": settings.space_name,
        "orientation": settings.orientation,
        "indexing": settings.indexing,
        "mask_prefix": settings.mask_prefix,
    }


def deduplication_parameters_for_work_item(
    item: ChannelObjectWorkItem,
) -> dict[str, Any]:
    """Return scientific parameters for deduplication."""

    return deduplication_parameters(
        item.channel.deduplication, signal_id=item.signal_id,
        input_type=item.input_type, resolution_um=item.resolution_um,
    )


def deduplication_parameters(settings: Any, *, signal_id: str, input_type: str,
                             resolution_um: Sequence[float]) -> dict[str, Any]:
    """Construct scientific settings for shared, project, and HPC consumers."""
    return {
        "signal_id": signal_id,
        "input_type": input_type,
        "resolution_um": [float(value) for value in resolution_um],
        "max_plane_offset": int(settings.max_plane_offset),
        "max_xy_distance_um": float(settings.max_xy_distance_um),
        "max_n_planes": (
            int(settings.max_n_planes)
            if settings.max_n_planes is not None
            else None
        ),
    }


def validate_deduplicated_object_artifact(
    *,
    artifact_set: ArtifactSet,
    source_pointcloud: ArtifactSet,
    expected_parameters: Mapping[str, Any],
    allow_in_progress: bool = False,
) -> ArtifactInspection:
    """Validate saved objects against source space/counts without loading rows."""

    if len(artifact_set.paths) not in {3, 4}:
        return ArtifactInspection(
            artifact_set,
            ArtifactState.INVALID,
            ("deduplication artifact set must contain three or four files",),
        )

    try:
        if not allow_in_progress and artifact_set.completion_marker.exists():
            raise ValueError("object publication is incomplete; repair is required")
        if source_pointcloud.completion_marker.exists():
            raise ValueError("source point-cloud publication is incomplete")
        metadata = inspect_point_dataset_metadata(
            artifact_set.paths[1],
            expected_representation="cleaned_objects",
        )
        source = inspect_point_dataset_metadata(
            source_pointcloud.paths[1], expected_representation="point_centroids",
        )
        if metadata.space.to_dict() != source.space.to_dict():
            raise ValueError("object space differs from its source point cloud")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return ArtifactInspection(
            artifact_set,
            ArtifactState.INVALID,
            (f"deduplication metadata cannot be read: {exc}",),
        )
    processing = metadata.processing
    if processing is None or processing.stage != "deduplicate_across_planes":
        actual: object = None if processing is None else processing.stage
        return ArtifactInspection(
            artifact_set,
            ArtifactState.INVALID,
            (
                "complete deduplication output has incompatible processing "
                f"metadata: stage={actual!r}; "
                "expected='deduplicate_across_planes'",
            ),
        )
    try:
        object_count = inspect_point_dataset_footer(
            artifact_set.paths[0],
            metadata,
            required_columns=(
                "object_id",
                "n_detections",
                "n_planes",
                "z_min",
                "z_max",
            ),
        )
        membership_count = inspect_parquet_footer(
            artifact_set.paths[2],
            required_columns=("object_id", "detection_id"),
        )
        source_count = inspect_point_dataset_footer(
            source_pointcloud.paths[0], source,
            required_columns=("detection_id", "seg_num"),
        )
        if membership_count != source_count or object_count > source_count:
            raise ValueError("object/membership row count disagrees with source detections")
        edge_count = None
        if len(artifact_set.paths) > 3:
            edge_count = inspect_parquet_footer(
                artifact_set.paths[3],
                required_columns=(
                    "source_detection_id",
                    "target_detection_id",
                    "source_z", "target_z", "plane_offset",
                ),
            )
        for key, count in (("input_detections", source_count),
                           ("cleaned_objects", object_count), ("accepted_edges", edge_count)):
            summary = processing.summary or {}
            if count is not None and key in summary and summary[key] != count:
                raise ValueError(f"recorded summary {key!r} disagrees with Parquet footer")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return ArtifactInspection(
            artifact_set,
            ArtifactState.INVALID,
            (f"deduplication Parquet footer is invalid: {exc}",),
        )
    return validate_metadata_lineage(
        artifact_set, metadata,
        expected_parameters=expected_parameters,
        inputs={"source_pointcloud": source},
    )


def validate_channel_pointcloud(
    item: ChannelObjectWorkItem,
    artifact: ArtifactSet,
    *, allow_in_progress: bool = False,
) -> ArtifactInspection:
    """Plan-safe canonical validator for a workflow-01 point cloud."""

    try:
        if not allow_in_progress and artifact.completion_marker.exists():
            raise ValueError("point-cloud publication is incomplete; repair is required")
        metadata = inspect_point_dataset_metadata(
            artifact.paths[1],
            expected_representation="point_centroids",
        )
        count = inspect_point_dataset_footer(
            artifact.paths[0], metadata, required_columns=("detection_id", "seg_num"),
        )
        observed_resolution = tuple(
            float(value) for value in metadata.space.resolution_um
        )
        if observed_resolution != item.resolution_um:
            raise ValueError(
                "point-cloud resolution differs: "
                f"{observed_resolution} != {item.resolution_um}"
            )
        summary = {} if metadata.processing is None else (metadata.processing.summary or {})
        if "n_detections" in summary and summary["n_detections"] != count:
            raise ValueError("recorded n_detections disagrees with Parquet footer")
        if item.channel.source_kind is SourceKind.INSTANCE_MASKS:
            settings = item.pointcloud_settings
            if settings is None:
                raise ValueError("mask-derived point cloud has no extraction settings")
            observed_space = (
                str(metadata.space.space_name),
                str(metadata.space.orientation),
                str(metadata.space.indexing),
            )
            expected_space = (
                settings.space_name,
                settings.orientation,
                settings.indexing,
            )
            if observed_space != expected_space:
                raise ValueError(
                    f"point-cloud space differs: {observed_space} != {expected_space}"
                )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        return ArtifactInspection(
            artifact,
            ArtifactState.INVALID,
            (f"invalid point cloud: {exc}",),
        )
    if item.channel.source_kind is SourceKind.EXISTING_POINTCLOUD:
        # The workflow does not know this external producer's input identities.
        return ArtifactInspection(artifact, ArtifactState.NO_LINEAGE)
    return validate_metadata_lineage(
        artifact, metadata,
        expected_parameters=pointcloud_parameters_for_work_item(item),
        inputs={"segmentation_set": None},
    )


def validate_channel_objects(
    item: ChannelObjectWorkItem,
    artifact: ArtifactSet,
    *, allow_in_progress: bool = False,
) -> ArtifactInspection:
    """Plan-safe canonical validator for workflow-01 deduplicated objects."""

    return validate_deduplicated_object_artifact(
        artifact_set=artifact,
        source_pointcloud=item.pointcloud_outputs,
        expected_parameters=deduplication_parameters_for_work_item(item),
        allow_in_progress=allow_in_progress,
    )


def validate_deduplication_relationships(pointcloud: Any, result: Any, max_n_planes: int | None) -> None:
    """Check in-memory output relationships once, before writing new objects."""
    import pandas as pd
    from pandas.api.types import is_integer_dtype

    objects, membership, edges = result.objects, result.membership, result.edges
    for table, columns in ((objects, ("object_id", "n_detections", "n_planes", "z_min", "z_max")),
                           (membership, ("detection_id", "object_id")),
                           (edges, ("source_detection_id", "target_detection_id"))):
        for column in columns:
            if column not in table or (len(table) and (not is_integer_dtype(table[column]) or table[column].isna().any())):
                raise ValueError(f"deduplication relationship column {column!r} must be non-null integer")
    if objects.object_id.duplicated().any():
        raise ValueError("duplicate object IDs")
    source_ids = pd.Index(pointcloud.points.detection_id)
    if len(membership) != len(source_ids) or membership.detection_id.duplicated().any():
        raise ValueError("each source detection must have exactly one membership")
    source_indices = source_ids.get_indexer(membership.detection_id)
    object_ids = pd.Index(objects.object_id)
    object_indices = object_ids.get_indexer(membership.object_id)
    if (source_indices < 0).any() or (object_indices < 0).any():
        raise ValueError("membership refers to unknown detection or object IDs")
    z = pointcloud.points.z.to_numpy(copy=False)[source_indices]
    # Sort integer arrays, not a second full detection dataframe.
    order = np.lexsort((z, object_indices))
    grouped_objects, grouped_z = object_indices[order], z[order]
    if len(order):
        if ((grouped_objects[1:] == grouped_objects[:-1]) & (grouped_z[1:] == grouped_z[:-1])).any():
            raise ValueError("object contains multiple detections from one plane")
        starts = np.r_[0, np.flatnonzero(np.diff(grouped_objects)) + 1]
        ends = np.r_[starts[1:], len(order)]
        if len(starts) != len(objects):
            raise ValueError("objects without membership assignments")
        rows = objects.iloc[grouped_objects[starts]]
        counts = ends - starts
        if (not np.array_equal(rows.n_detections, counts)
                or not np.array_equal(rows.n_planes, counts)
                or not np.array_equal(rows.z_min, grouped_z[starts])
                or not np.array_equal(rows.z_max, grouped_z[ends - 1])):
            raise ValueError("object counts or plane bounds disagree with memberships")
        if max_n_planes is not None and (counts > max_n_planes).any():
            raise ValueError("object exceeds maximum number of planes")
    elif len(objects):
        raise ValueError("objects without detections")
    if len(edges):
        by_detection = pd.Index(membership.detection_id)
        left = by_detection.get_indexer(edges.source_detection_id)
        right = by_detection.get_indexer(edges.target_detection_id)
        if (left < 0).any() or (right < 0).any():
            raise ValueError("edge refers to unknown detections")
        assigned = membership.object_id.to_numpy(copy=False)
        if (assigned[left] != assigned[right]).any() or (left == right).any():
            raise ValueError("edge crosses object groups or joins a detection to itself")
        source_z = z[left]
        target_z = z[right]
        if (not np.array_equal(edges.source_z, source_z)
                or not np.array_equal(edges.target_z, target_z)
                or not np.array_equal(edges.plane_offset, target_z - source_z)
                or (target_z <= source_z).any()):
            raise ValueError("edge planes disagree with source detections")
