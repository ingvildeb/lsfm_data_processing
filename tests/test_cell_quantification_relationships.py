from dataclasses import replace

import pytest

pytest.importorskip("spatialsignal")

from spatialsignal.models import PointCloudDataset
from spatialsignal.pointcloud import deduplicate_across_planes
from lsfm_data_processing.cell_quantification.project_workflow import (
    validate_deduplication_relationships, build_channel_object_plan,
    apply_channel_object_plan, PointCloudExecutionSettings, SourceKind,
)
from test_cell_quantification_channel_execution import _execute_initial_workflow, _item, _write_masks


@pytest.mark.parametrize("fault", ["duplicate_membership", "unknown_detection", "unknown_object",
                                  "wrong_count", "wrong_bounds", "edge_self", "edge_plane"])
def test_relationship_validation_rejects_corrupt_results(tmp_path, fault):
    item, _ = _execute_initial_workflow(tmp_path)
    source = PointCloudDataset.from_files(*item.pointcloud_outputs.paths)
    result = deduplicate_across_planes(source.points, source.space,
                                      max_plane_offset=1, max_xy_distance_um=3, max_n_planes=2)
    if fault == "duplicate_membership":
        result.membership.loc[1, "detection_id"] = result.membership.loc[0, "detection_id"]
    elif fault == "unknown_detection":
        result.membership.loc[0, "detection_id"] = 999
    elif fault == "unknown_object":
        result.membership.loc[0, "object_id"] = 999
    elif fault == "wrong_count":
        result.objects.loc[0, "n_planes"] = 99
    elif fault == "wrong_bounds":
        result.objects.loc[0, "z_min"] = 99
    elif fault == "edge_self":
        result.edges.loc[0, "target_detection_id"] = result.edges.loc[0, "source_detection_id"]
    else:
        result.edges.loc[0, "source_z"] = 999
    with pytest.raises(ValueError):
        validate_deduplication_relationships(source, result, 2)


def test_serial_retry_consumes_the_same_validated_mask_list(tmp_path, monkeypatch):
    import spatialsignal.pointcloud
    _write_masks(tmp_path)
    item = _item(tmp_path, SourceKind.INSTANCE_MASKS)
    plan = build_channel_object_plan(work_items=(item,), policy="skip")
    original = spatialsignal.pointcloud.extract_centroids_from_mask_stack
    calls = []
    def controlled(files, **kwargs):
        calls.append((tuple(files), kwargs["max_workers"]))
        if len(calls) == 1:
            raise RuntimeError("Parallel centroid extraction failed")
        return original(files, **kwargs)
    monkeypatch.setattr(spatialsignal.pointcloud, "extract_centroids_from_mask_stack", controlled)
    apply_channel_object_plan(plan, extraction_settings=PointCloudExecutionSettings(max_workers=2))
    assert calls == [(item.mask_files, 2), (item.mask_files, 1)]
