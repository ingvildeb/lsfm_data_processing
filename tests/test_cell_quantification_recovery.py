"""Acceptance cases for shared workflow-01 publication and downstream safety."""

from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("spatialsignal")

from lsfm_data_processing.cell_quantification.project_workflow import (
    CanonicalLayout, apply_channel_object_plan, build_channel_object_plan,
    execute_channel_object_plan_item, inspect_artifact_set, ArtifactState,
    validate_channel_objects, validate_loaded_point_dataset,
)
from lsfm_data_processing.cell_quantification.project_workflow import publication, downstream
from test_cell_quantification_channel_execution import _execute_initial_workflow, _item, _write_masks
from lsfm_data_processing.cell_quantification.project_workflow import SourceKind


def _downstream_file(item, population=None):
    layout = CanonicalLayout(item.subject.analysis_root)
    path = layout.raw_quantification(item.subject_id, population or item.channel_id, item.analysis_lane).paths[2]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"valuable old results")
    return path


def test_default_error_blocks_even_partial_downstream_and_does_not_write(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    path = _downstream_file(item)
    before = {p: p.read_bytes() for p in item.pointcloud_outputs.paths}
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite")
    assert not plan.can_apply
    assert str(path) in " ".join(plan.blocking_reasons)
    with pytest.raises(RuntimeError, match="blocking"):
        apply_channel_object_plan(plan)
    assert all(p.read_bytes() == content for p, content in before.items())
    assert not (item.subject.analysis_root / "archived_runs").exists()


def test_archive_plan_is_read_only_then_archives_only_affected_outputs(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    affected = _downstream_file(item)
    unrelated = _downstream_file(item, "ch2_other")
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    pairs = plan.items[0].downstream.destinations
    assert len(pairs) == 1 and pairs[0][0] == affected
    assert affected.exists() and not pairs[0][1].exists()
    apply_channel_object_plan(plan)
    assert not affected.exists() and pairs[0][1].read_bytes() == b"valuable old results"
    assert unrelated.exists()
    archive = pairs[0][1].parents[4]
    assert (archive / "archive_inventory.json").is_file()
    assert not plan.items[0].downstream.journal.exists()
    # No workflow03 was launched to regenerate the archived regional summary.
    assert len(build_channel_object_plan(work_items=(item,), policy="skip").complete) == 1


def test_archive_finalization_interruption_still_requires_repair(tmp_path, monkeypatch):
    item, _ = _execute_initial_workflow(tmp_path)
    _downstream_file(item)
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    original_unlink = Path.unlink
    journal = plan.items[0].downstream.journal
    def interrupted(path, *args, **kwargs):
        if path == journal:
            raise OSError("archive finalization interrupted")
        return original_unlink(path, *args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", interrupted)
        with pytest.raises(RuntimeError, match="archive finalization interrupted"):
            apply_channel_object_plan(plan)
    assert item.deduplication_outputs.completion_marker.exists()
    restart = build_channel_object_plan(work_items=(item,), policy="repair", downstream_policy="archive")
    apply_channel_object_plan(restart)
    assert len(build_channel_object_plan(work_items=(item,), policy="skip").complete) == 1


def test_colocalized_dependents_are_protected_but_other_subjects_are_not_moved(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    item = replace(item, dependent_populations=(("aldh_sytox", "cell_bodies"),))
    path = _downstream_file(item, "aldh_sytox")
    other = path.with_name("OTHER_region_summary.csv")
    other.write_bytes(b"other subject")
    blocked = build_channel_object_plan(work_items=(item,), policy="overwrite")
    assert not blocked.can_apply
    archived = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    assert {p for p, _ in archived.items[0].downstream.destinations} == {path}
    apply_channel_object_plan(archived)
    assert other.exists()


def test_reuse_does_not_archive_downstream_even_when_option_is_archive(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    path = _downstream_file(item)
    plan = build_channel_object_plan(work_items=(item,), policy="skip", downstream_policy="archive")
    assert len(plan.complete) == 1
    assert plan.items[0].downstream.destinations == ()
    apply_channel_object_plan(plan)
    assert path.exists()


@pytest.mark.parametrize("failure_index", [0, 1, 2])
def test_interrupted_object_publication_requires_repair_even_with_all_filenames(tmp_path, monkeypatch, failure_index):
    item, _ = _execute_initial_workflow(tmp_path)
    source = _item(tmp_path, SourceKind.EXISTING_POINTCLOUD)
    plan = build_channel_object_plan(work_items=(source,), policy="overwrite")
    original_replace = publication.os.replace
    calls = 0

    def interrupted(source_path, destination):
        nonlocal calls
        if Path(destination) in item.deduplication_outputs.paths:
            if calls == failure_index:
                raise OSError("simulated interrupted publication")
            calls += 1
        return original_replace(source_path, destination)

    with monkeypatch.context() as patch:
        patch.setattr(publication.os, "replace", interrupted)
        with pytest.raises(RuntimeError, match="simulated interrupted"):
            apply_channel_object_plan(plan)
    assert all(p.exists() for p in item.deduplication_outputs.paths)
    assert not build_channel_object_plan(work_items=(source,), policy="skip").can_apply
    assert not validate_channel_objects(source, source.deduplication_outputs).reusable
    apply_channel_object_plan(build_channel_object_plan(work_items=(source,), policy="repair"))
    assert len(build_channel_object_plan(work_items=(source,), policy="skip").complete) == 1


def test_pointcloud_published_then_failure_does_not_reuse_old_objects(tmp_path, monkeypatch):
    item, _ = _execute_initial_workflow(tmp_path)
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite")
    def fail(*args, **kwargs):
        raise RuntimeError("deduplication interrupted")
    with monkeypatch.context() as patch:
        patch.setattr("lsfm_data_processing.cell_quantification.project_workflow.channel_execution._write_objects", fail)
        with pytest.raises(RuntimeError, match="deduplication interrupted"):
            apply_channel_object_plan(plan)
    assert not item.pointcloud_outputs.completion_marker.exists()
    assert item.deduplication_outputs.completion_marker.exists()
    assert not build_channel_object_plan(work_items=(item,), policy="skip").can_apply
    repaired = build_channel_object_plan(work_items=(item,), policy="repair")
    assert repaired.items[0].actions == {"point cloud": "reuse", "deduplication": "rebuild"}
    apply_channel_object_plan(repaired)


def test_archive_failure_blocks_publication_and_resumes_without_losing_files(tmp_path, monkeypatch):
    item, _ = _execute_initial_workflow(tmp_path)
    first = _downstream_file(item)
    second = first.with_name(f"{item.subject_id}_quantification_qc.png")
    second.write_bytes(b"QC")
    original_pointcloud = item.pointcloud_outputs.paths[0].read_bytes()
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    pairs = plan.items[0].downstream.destinations
    original_replace = downstream.os.replace
    def interrupted(source, destination):
        if Path(source) == pairs[1][0]:
            raise OSError("archive interrupted")
        return original_replace(source, destination)
    with monkeypatch.context() as patch:
        patch.setattr(downstream.os, "replace", interrupted)
        with pytest.raises(RuntimeError, match="archive interrupted"):
            apply_channel_object_plan(plan)
    assert item.pointcloud_outputs.paths[0].read_bytes() == original_pointcloud
    assert pairs[0][1].exists() and pairs[1][0].exists()
    assert not build_channel_object_plan(work_items=(item,), policy="repair").can_apply
    restart = build_channel_object_plan(work_items=(item,), policy="repair", downstream_policy="archive")
    assert restart.items[0].downstream.resuming
    apply_channel_object_plan(restart)
    assert all(not source.exists() and dest.exists() for source, dest in pairs)
    assert len(build_channel_object_plan(work_items=(item,), policy="skip").complete) == 1


def test_existing_archive_is_never_overwritten(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    affected = _downstream_file(item)
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    dest = plan.items[0].downstream.destinations[0][1]
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"prior archive")
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        apply_channel_object_plan(plan)
    assert affected.exists() and dest.read_bytes() == b"prior archive"


def test_new_downstream_file_after_plan_blocks_before_publication(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite", downstream_policy="archive")
    path = _downstream_file(item)
    with pytest.raises(RuntimeError, match="changed after planning"):
        apply_channel_object_plan(plan)
    assert path.exists()


def test_mask_added_after_plan_is_not_rediscovered(tmp_path):
    _write_masks(tmp_path)
    item = _item(tmp_path, SourceKind.INSTANCE_MASKS)
    plan = build_channel_object_plan(work_items=(item,), policy="skip")
    tifffile.imwrite(item.mask_dir / "masks_plane_0002.tif", np.ones((8, 8), dtype=np.uint16))
    result = execute_channel_object_plan_item(plan.items[0])
    assert result.n_detections == 2


def test_missing_listed_mask_fails_without_modifying_old_canonical_outputs(tmp_path):
    item, _ = _execute_initial_workflow(tmp_path)
    plan = build_channel_object_plan(work_items=(item,), policy="overwrite")
    before = tuple(p.read_bytes() for p in item.pointcloud_outputs.paths)
    item.mask_files[-1].unlink()
    with pytest.raises(RuntimeError):
        apply_channel_object_plan(plan)
    assert tuple(p.read_bytes() for p in item.pointcloud_outputs.paths) == before


@pytest.mark.parametrize("column,value", [("x_float", float("nan")), ("x_float", 99.0), ("detection_id", 1.5)])
def test_deep_validation_checks_floating_coordinates_and_identifier_types(tmp_path, column, value):
    from spatialsignal.models import PointCloudDataset
    item, _ = _execute_initial_workflow(tmp_path)
    dataset = PointCloudDataset.from_files(*item.pointcloud_outputs.paths)
    dataset.points[column] = value
    with pytest.raises(ValueError):
        validate_loaded_point_dataset(dataset, require_detection_columns=True)


def test_plan_reads_only_sidecars_and_footers_and_checks_source_space(tmp_path, monkeypatch):
    item, _ = _execute_initial_workflow(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(pd, "read_parquet", lambda *a, **k: pytest.fail("plan loaded rows"))
        assert build_channel_object_plan(work_items=(item,), policy="skip").can_apply
        payload = json.loads(item.deduplication_outputs.paths[1].read_text())
        payload["space"]["shape"][0] += 1
        item.deduplication_outputs.paths[1].write_text(json.dumps(payload))
        plan = build_channel_object_plan(work_items=(item,), policy="skip")
        assert not plan.can_apply
        assert "object space differs" in " ".join(plan.blocking_reasons)
