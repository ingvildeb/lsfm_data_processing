"""Acceptance tests for the shared workflow-03 vertical slice."""

import json
from pathlib import Path
import os
from types import SimpleNamespace
from unittest.mock import patch

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
import pytest

from spatialsignal.integration import load_label_volume
from spatialsignal.models import DatasetMetadata, DataRepresentation, SpaceDefinition
from spatialsignal.voxelization import build_nifti_ras_affine
from lsfm_data_processing.cell_quantification.project_workflow import (
    QuantificationExecutionSettings, QuantificationPlanExecutionError,
    QuantificationSettings, SubjectWorkInput, VoxelizationSettings,
    apply_quantification_plan, build_quantification_plan,
    resolve_quantification_work_item, summarize_quantification_plan,
)
from lsfm_data_processing.cell_quantification.project_workflow.publication import mark_in_progress


def make_work(root, subject_id="S1", *, empty=False):
    subject = SubjectWorkInput(subject_id, "P4", root, root / "_analysis")
    work = resolve_quantification_work_item(subject=subject, population_id="ch0_cells", analysis_lane="cell_bodies")
    space = SpaceDefinition("native", "las", ["x", "y", "z"], "zero_based", "voxel", [4, 4, 4], [10., 10., 10.])
    work.objects.paths[0].parent.mkdir(parents=True)
    table = pd.DataFrame({
        "object_id": pd.Series([] if empty else [1, 2, 3], dtype="int64"),
        "x": pd.Series([] if empty else [1, 2, 0], dtype="int64"),
        "y": pd.Series([] if empty else [1, 2, 1], dtype="int64"),
        "z": pd.Series([] if empty else [1, 2, 1], dtype="int64"),
        "n_detections": pd.Series([] if empty else [1, 2, 3], dtype="int64"),
    })
    table.to_parquet(work.objects.paths[0], index=False)
    DatasetMetadata("spatialsignal.dataset_metadata", "0.1.0", space,
                    DataRepresentation("point_cloud", "cleaned_objects")).to_json(work.objects.paths[1])
    registration = work.registration_dir
    registration.mkdir()
    labels = np.zeros((4, 4, 4), dtype=np.uint16)
    labels[1], labels[2], labels[3] = 8, 567, 343
    hemispheres = np.ones_like(labels)
    hemispheres[2:] = 2
    affine = build_nifti_ras_affine(space)
    for name, data in (("labels", labels), ("hemispheres", hemispheres), ("fixed", labels), ("reference", labels)):
        nib.save(nib.Nifti1Image(data, affine), registration / f"{name}.nii.gz")
    (registration / "forward.mat").write_text("identity", encoding="utf-8")
    manifest = {
        "schema_version": 1, "success": True,
        "fixed_image": {"image": "fixed.nii.gz", "normalized_image": "fixed.nii.gz"},
        "moving_image": {"image": "reference.nii.gz", "normalized_image": "reference.nii.gz", "segmentations": {"labels": "reference.nii.gz"}},
        "effective_fixed_space": space.to_dict(), "effective_moving_space": space.to_dict(),
        "forward_transforms": ["forward.mat"], "inverse_transforms": [],
        "transformed_segmentations": {"labels": "labels.nii.gz", "hemispheres": "hemispheres.nii.gz"},
    }
    (registration / "registration_result.json").write_text(json.dumps(manifest), encoding="utf-8")
    return work


def plan(work, **kwargs):
    return build_quantification_plan(
        work_items=(work,), settings=kwargs.pop("settings", QuantificationSettings(region_id_space="allen")),
        **kwargs,
    )


def diagnostic(assigned, annotation, path, **kwargs):
    Image.new("RGB", (10, 10)).save(path)


def identity_reference(objects, registration_dir, *, chunk_size):
    from spatialsignal.models import ProcessingProvenance
    from spatialsignal.quantification import remap_pointcloud_dataset_to_space
    assert chunk_size is None
    reference = load_label_volume(Path(registration_dir) / "reference.nii.gz")
    points = remap_pointcloud_dataset_to_space(objects, reference.space)
    points.metadata.processing = ProcessingProvenance(
        stage="transform_pointcloud_to_reference_space",
        summary={"input_points": len(points.points), "out_of_bounds_points": 0, "non_finite_points": 0},
    )
    return SimpleNamespace(dataset=points, input_count=len(points.points), in_bounds_count=len(points.points),
                           out_of_bounds_count=0, non_finite_count=0)


def apply(planned):
    assert planned.can_apply, planned.blocking_reasons
    with patch("spatialsignal.quantification.write_region_quantification_qc", side_effect=diagnostic), patch(
        "spatialsignal.integration.transform_pointcloud_to_reference_space", side_effect=identity_reference,
    ):
        return apply_quantification_plan(planned)


def test_fresh_apply_restart_atomic_report_and_unit_maps(tmp_path):
    work = make_work(tmp_path)
    # No source point cloud, masks, memberships, edges, or detector records exist.
    before = set(tmp_path.rglob("*"))
    with patch("pandas.read_parquet", side_effect=AssertionError("plan read rows")), patch(
        "spatialsignal.integration.load_label_volume", side_effect=AssertionError("plan loaded voxels"),
    ):
        planned = plan(work)
    assert set(tmp_path.rglob("*")) == before
    assert len(planned.pending) == 1
    apply(planned)
    summary = pd.read_csv(work.raw.paths[2]).set_index("region_id")
    assert summary.loc[8, "bilateral_object_count"] == 1
    assert summary.loc[567, "bilateral_object_count"] == 1  # parent is not a roll-up
    assert summary.loc[343, "bilateral_object_count"] == 0
    assert summary.loc[343, "bilateral_object_density_per_mm3"] == 0
    assert np.isnan(summary.loc[8, "right_object_density_per_mm3"])
    assert summary.loc[8, "right_object_count"] == 0
    assert summary.loc[8, "bilateral_region_volume_mm3"] == pytest.approx(16e-6)
    for artifact in (work.subject_map, work.reference_map):
        image = nib.load(artifact.paths[0])
        assert image.shape == (4, 4, 4)
        assert np.asarray(image.dataobj).sum() == 3  # includes background; not detection count 6
        assert np.asarray(image.dataobj)[0, 1, 1] == 1
    with patch("pandas.read_parquet", side_effect=AssertionError("reuse read point rows")):
        restarted = plan(work)
        assert len(restarted.complete) == 1
        assert "already complete" in summarize_quantification_plan(restarted)
        assert apply_quantification_plan(restarted).already_complete == 1


@pytest.mark.parametrize("empty", [False, True])
def test_unaware_mode_and_zero_objects(tmp_path, empty):
    work = make_work(tmp_path, empty=empty)
    settings = QuantificationSettings(region_id_space="allen", hemispheres_required=False)
    work.registration_dir.joinpath("hemispheres.nii.gz").unlink()
    apply(plan(work, settings=settings, voxelization=VoxelizationSettings(reference_map_enabled=False)))
    frame = pd.read_csv(work.raw.paths[2])
    assert not any(column.startswith(("left_", "right_")) for column in frame)
    assert frame.bilateral_object_count.sum() == (0 if empty else 2)
    assert np.asarray(nib.load(work.subject_map.paths[0]).dataobj).sum() == (0 if empty else 3)


def test_missing_hemispheres_and_wrong_grid(tmp_path):
    work = make_work(tmp_path)
    manifest_path = work.registration_dir / "registration_result.json"
    payload = json.loads(manifest_path.read_text())
    payload["transformed_segmentations"].pop("hemispheres")
    manifest_path.write_text(json.dumps(payload))
    missing = plan(work)
    assert len(missing.unavailable) == 1
    assert not missing.blocked
    payload["transformed_segmentations"]["hemispheres"] = "hemispheres.nii.gz"
    manifest_path.write_text(json.dumps(payload))
    image = nib.load(work.registration_dir / "hemispheres.nii.gz")
    affine = image.affine.copy()
    affine[0, 3] += 1
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj), affine), work.registration_dir / "hemispheres.nii.gz")
    assert not plan(work).can_apply


def test_missing_map_only_and_disabled_outputs(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    for path in work.reference_map.paths:
        path.unlink()
    with patch("spatialsignal.quantification.quantify_objects_by_region", side_effect=AssertionError("raw recomputed")):
        apply(plan(work))
    for path in work.subject_map.paths:
        path.write_bytes(b"invalid disabled output")
    disabled = plan(work, voxelization=VoxelizationSettings(subject_map_enabled=False))
    assert len(disabled.complete) == 1
    assert work.subject_map.paths[0].read_bytes() == b"invalid disabled output"


def test_interrupted_raw_replacement_invalidates_diagnostic_only(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    original_map = work.subject_map.paths[0].read_bytes()
    work.raw.paths[2].write_text("invalid report")
    with patch("spatialsignal.quantification.write_region_quantification_qc", side_effect=RuntimeError("interrupted")):
        with pytest.raises(QuantificationPlanExecutionError):
            apply_quantification_plan(plan(work, policy="repair"))
    assert work.diagnostic.completion_marker.exists()
    assert not work.raw.completion_marker.exists()
    assert not plan(work).can_apply
    restarted = plan(work, policy="repair")
    assert restarted.items[0].decisions[0].action.value == "reuse"
    apply(restarted)
    assert not work.diagnostic.completion_marker.exists()
    assert work.subject_map.paths[0].read_bytes() == original_map


def test_screened_outputs_default_block_archive_and_no_archive_for_map(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    screened = work.raw.paths[0].parent.parent / "qc_screened" / "S1_full_ontology_summary.csv"
    screened.parent.mkdir()
    screened.write_text("screened")
    work.raw.paths[2].write_text("invalid report")
    assert not plan(work, policy="repair").can_apply
    archived = plan(work, policy="repair", downstream_policy="archive")
    assert screened.exists()  # planning never moves anything
    assert archived.items[0].downstream.destinations
    apply(archived)
    assert not screened.exists()
    assert next(work.subject.analysis_root.glob("archived_runs/*/archive_inventory.json"))
    screened.write_text("new screened")
    work.reference_map.paths[0].unlink()
    apply(plan(work, policy="repair"))
    assert screened.read_text() == "new screened"


def test_partial_publication_and_invalid_coordinates_are_not_reused(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    mark_in_progress(work.subject_map)
    assert not plan(work).can_apply
    apply(plan(work, policy="repair"))
    table = pd.read_parquet(work.objects.paths[0])
    table.loc[0, "x"] = 99
    table.to_parquet(work.objects.paths[0], index=False)
    work.subject_map.paths[0].unlink()
    with pytest.raises(QuantificationPlanExecutionError, match="bound"):
        apply(plan(work, policy="repair"))


def test_cohort_failure_does_not_stop_independent_subject(tmp_path):
    bad = make_work(tmp_path / "bad", "BAD")
    good = make_work(tmp_path / "good", "GOOD")
    frame = pd.read_parquet(bad.objects.paths[0])
    frame.loc[0, "x"] = 99
    frame.to_parquet(bad.objects.paths[0], index=False)
    planned = build_quantification_plan(work_items=(bad, good), settings=QuantificationSettings(region_id_space="allen"))
    with patch("spatialsignal.quantification.write_region_quantification_qc", side_effect=diagnostic), patch(
        "spatialsignal.integration.transform_pointcloud_to_reference_space", side_effect=identity_reference,
    ), pytest.raises(QuantificationPlanExecutionError) as error:
        apply_quantification_plan(planned)
    assert error.value.result.completed == ("GOOD",)
    assert len(error.value.result.failures) == 1
    assert good.raw.paths[2].is_file()


def test_reference_grid_mismatch_and_chunk_setting(tmp_path):
    work = make_work(tmp_path)
    reference_labels = work.registration_dir / "original_labels.nii.gz"
    nib.save(nib.Nifti1Image(np.zeros((2, 4, 4), dtype=np.uint16), np.eye(4)), reference_labels)
    manifest_path = work.registration_dir / "registration_result.json"
    payload = json.loads(manifest_path.read_text())
    payload["moving_image"]["segmentations"]["labels"] = reference_labels.name
    manifest_path.write_text(json.dumps(payload))
    assert not plan(work).can_apply
    assert plan(work, voxelization=VoxelizationSettings(reference_map_enabled=False)).can_apply
    assert QuantificationExecutionSettings().reference_transform_chunk_size is None
    with pytest.raises(ValueError):
        QuantificationExecutionSettings(reference_transform_chunk_size=True)


@pytest.mark.parametrize("hemispheres", [True, False])
def test_zero_object_reports_match_spatialsignal_directly(tmp_path, hemispheres):
    from spatialsignal.models import PointCloudDataset
    from spatialsignal.quantification import quantify_objects_by_region
    work = make_work(tmp_path, empty=True)
    settings = QuantificationSettings(region_id_space="allen", hemispheres_required=hemispheres)
    apply(plan(work, settings=settings))
    objects = PointCloudDataset.from_files(*work.objects.paths, subject_name="S1")
    annotation = load_label_volume(work.registration_dir / "labels.nii.gz")
    hemisphere = load_label_volume(work.registration_dir / "hemispheres.nii.gz") if hemispheres else None
    expected = quantify_objects_by_region(objects, annotation, hemisphere=hemisphere, region_id_space="allen", generate_qc=False)
    actual = pd.read_csv(work.raw.paths[2])
    pd.testing.assert_frame_equal(actual, expected.region_summary, check_dtype=False)


def test_hemisphere_mode_and_report_changes_do_not_rebuild_maps(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    old_map = work.subject_map.paths[0].read_bytes()
    unaware = QuantificationSettings(region_id_space="allen", hemispheres_required=False)
    assert not plan(work, settings=unaware).can_apply
    apply(plan(work, settings=unaware, policy="repair"))
    assert work.subject_map.paths[0].read_bytes() == old_map
    assert "left_object_count" not in pd.read_csv(work.raw.paths[2])
    assert not plan(work).can_apply
    apply(plan(work, policy="repair"))
    assert "left_object_count" in pd.read_csv(work.raw.paths[2])
    assert work.subject_map.paths[0].read_bytes() == old_map


def test_reference_transform_list_change_only_rebuilds_reference_map(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    manifest_path = work.registration_dir / "registration_result.json"
    payload = json.loads(manifest_path.read_text())
    payload["forward_transforms"] = ["replacement.mat"]
    (work.registration_dir / "replacement.mat").write_text("transform")
    manifest_path.write_text(json.dumps(payload))
    assert not plan(work).can_apply
    repaired = plan(work, policy="repair")
    assert [d.action.value for d in repaired.items[0].decisions] == ["reuse", "reuse", "reuse", "rebuild"]
    apply(repaired)


@pytest.mark.parametrize("policy,action", [("skip", "reuse"), ("repair", "reuse"), ("overwrite", "rebuild"), ("error", "stop")])
def test_existing_output_policy_matrix(tmp_path, policy, action):
    work = make_work(tmp_path)
    apply(plan(work))
    planned = plan(work, policy=policy)
    assert planned.items[0].decisions[0].action.value == action
    assert planned.can_apply == (policy != "error")


def test_compatible_no_lineage_and_missing_optional_parameters_reuse(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    for artifact in (work.raw, work.subject_map, work.reference_map):
        sidecar = artifact.paths[1]
        payload = json.loads(sidecar.read_text())
        payload["processing"].pop("parameters")
        payload["processing"]["inputs"] = []
        sidecar.write_text(json.dumps(payload))
    assert len(plan(work).complete) == 1


def test_interrupt_with_all_raw_filenames_present_is_detected(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    work.raw.paths[2].write_text("invalid report")
    real_replace = os.replace

    def interrupt_sidecar(source, destination):
        if Path(destination) == work.raw.paths[1]:
            raise RuntimeError("publication interrupted")
        return real_replace(source, destination)

    with patch("os.replace", side_effect=interrupt_sidecar), pytest.raises(QuantificationPlanExecutionError):
        apply(plan(work, policy="repair"))
    assert all(path.is_file() for path in work.raw.paths)
    assert work.raw.completion_marker.exists()
    assert not plan(work).can_apply
    apply(plan(work, policy="repair"))
    assert len(plan(work).complete) == 1


def test_archive_interruption_resumes_exact_inventory(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    screened = work.raw.paths[0].parent.parent / "qc_screened"
    screened.mkdir()
    first, second = screened / "S1_region_summary.csv", screened / "S1_full_ontology_summary.csv"
    first.write_text("first")
    second.write_text("second")
    work.raw.paths[2].write_text("invalid report")
    real_replace = os.replace
    moved = []

    def interrupt_archive(source, destination):
        if Path(source) in {first, second}:
            if moved:
                raise RuntimeError("archive interrupted")
            moved.append(Path(source))
        return real_replace(source, destination)

    with patch("os.replace", side_effect=interrupt_archive), pytest.raises(QuantificationPlanExecutionError):
        apply(plan(work, policy="repair", downstream_policy="archive"))
    assert work.raw.completion_marker.exists()
    assert len(moved) == 1
    resumed = plan(work, policy="repair", downstream_policy="archive")
    assert resumed.items[0].downstream.resuming
    apply(resumed)
    receipts = list(work.subject.analysis_root.glob("archived_runs/*/archive_inventory.json"))
    assert len(receipts) == 1
    assert not first.exists() and not second.exists()
    assert len(plan(work).complete) == 1


def test_plan_change_is_rejected_without_replanning(tmp_path):
    work = make_work(tmp_path)
    planned = plan(work)
    work.raw.paths[0].parent.mkdir(parents=True)
    work.raw.paths[0].write_bytes(b"appeared after planning")
    with pytest.raises(QuantificationPlanExecutionError, match="changed after planning"):
        apply(planned)
    assert work.raw.paths[0].read_bytes() == b"appeared after planning"


def test_verifiable_optional_input_identity_mismatch_is_stale(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    source = json.loads(work.objects.paths[1].read_text())
    source["artifact_id"] = "actual-objects"
    work.objects.paths[1].write_text(json.dumps(source))
    output = json.loads(work.raw.paths[1].read_text())
    output["processing"]["inputs"] = [{"role": "source_objects", "artifact_id": "other-objects"}]
    work.raw.paths[1].write_text(json.dumps(output))
    planned = plan(work)
    assert not planned.can_apply
    assert planned.items[0].decisions[0].inspection.state.value == "stale"


def test_actual_spatialsignal_diagnostic_can_publish_and_reuse(tmp_path):
    work = make_work(tmp_path)
    planned = plan(work, voxelization=VoxelizationSettings(subject_map_enabled=False, reference_map_enabled=False))
    apply_quantification_plan(planned)
    with Image.open(work.diagnostic.paths[0]) as image:
        assert image.format == "PNG" and min(image.size) > 100
    assert len(plan(work, voxelization=VoxelizationSettings(subject_map_enabled=False, reference_map_enabled=False)).complete) == 1


def test_actual_reference_integration_records_transform_losses(tmp_path):
    work = make_work(tmp_path)

    def shifted(indices, registration_dir, *, chunk_size):
        assert chunk_size is None
        return indices + [2, 0, 0]

    with patch("spatialsignal.quantification.write_region_quantification_qc", side_effect=diagnostic), patch(
        "spatialsignal.integration.reference_space._transform_registration_indices", side_effect=shifted,
    ):
        apply_quantification_plan(plan(work))
    metadata = json.loads(work.reference_map.paths[1].read_text())
    assert metadata["processing"]["summary"]["reference_input_objects"] == 3
    assert metadata["processing"]["summary"]["reference_out_of_bounds_objects"] == 1
    assert np.asarray(nib.load(work.reference_map.paths[0]).dataobj).sum() == 2
    assert np.asarray(nib.load(work.subject_map.paths[0]).dataobj).sum() == 3


def test_subject_map_explicitly_remaps_different_native_orientation(tmp_path):
    from spatialsignal.models import PointCloudDataset
    from spatialsignal.quantification import remap_pointcloud_dataset_to_space
    from spatialsignal.voxelization import voxelize_to_space
    work = make_work(tmp_path)
    payload = json.loads(work.objects.paths[1].read_text())
    payload["space"]["orientation"] = "asl"
    work.objects.paths[1].write_text(json.dumps(payload))
    apply(plan(work))
    objects = PointCloudDataset.from_files(*work.objects.paths, subject_name="S1")
    annotation = load_label_volume(work.registration_dir / "labels.nii.gz")
    expected_points = remap_pointcloud_dataset_to_space(objects, annotation.space)
    expected = voxelize_to_space(expected_points, annotation.space)
    np.testing.assert_array_equal(np.asarray(nib.load(work.subject_map.paths[0]).dataobj), expected.data)


def test_diagnostic_restart_reads_saved_assignments_not_source_objects(tmp_path):
    from spatialsignal.models import PointCloudDataset
    work = make_work(tmp_path)
    apply(plan(work))
    work.diagnostic.paths[0].unlink()
    original = PointCloudDataset.from_files

    def read(table, *args, **kwargs):
        assert Path(table) != work.objects.paths[0]
        return original(table, *args, **kwargs)

    with patch.object(PointCloudDataset, "from_files", side_effect=read):
        apply(plan(work))


def test_valid_native_objects_outside_smaller_annotation_are_reported_and_dropped_from_subject_map(tmp_path):
    work = make_work(tmp_path)
    metadata = json.loads(work.objects.paths[1].read_text())
    metadata["space"]["resolution_um"][0] = 9.9
    work.objects.paths[1].write_text(json.dumps(metadata))
    table = pd.read_parquet(work.objects.paths[0])
    table.loc[0, "x"] = 3
    table.to_parquet(work.objects.paths[0], index=False)
    for name in ("labels.nii.gz", "hemispheres.nii.gz", "fixed.nii.gz"):
        path = work.registration_dir / name
        image = nib.load(path)
        nib.save(nib.Nifti1Image(np.asarray(image.dataobj)[:3].copy(), image.affine), path)
    manifest_path = work.registration_dir / "registration_result.json"
    payload = json.loads(manifest_path.read_text())
    payload["effective_fixed_space"]["shape"] = [3, 4, 4]
    manifest_path.write_text(json.dumps(payload))
    settings = QuantificationSettings(region_id_space="allen", include_out_of_bounds=True)
    apply(plan(work, settings=settings))
    assigned = pd.read_parquet(work.raw.paths[0])
    assert len(assigned) == 3
    assert (assigned.assignment_status == "out_of_bounds").sum() == 1
    summary = pd.read_csv(work.raw.paths[2]).set_index("region_id")
    assert summary.loc[-1, "bilateral_object_count"] == 1
    assert np.isnan(summary.loc[-1, "bilateral_object_density_per_mm3"])
    assert np.asarray(nib.load(work.subject_map.paths[0]).dataobj).sum() == 2
    assert np.asarray(nib.load(work.reference_map.paths[0]).dataobj).sum() == 3


def test_reference_grid_check_uses_registration_normalization_not_raw_header_identity(tmp_path):
    work = make_work(tmp_path)
    original = SpaceDefinition("original", "asl", ["x", "y", "z"], "zero_based", "voxel", [4, 4, 4], [10., 10., 10.])
    source = work.registration_dir / "original_labels.nii.gz"
    nib.save(nib.Nifti1Image(np.full((4, 4, 4), 8, dtype=np.uint16), build_nifti_ras_affine(original)), source)
    manifest_path = work.registration_dir / "registration_result.json"
    payload = json.loads(manifest_path.read_text())
    payload["moving_image"]["space"] = original.to_dict()
    payload["moving_image"]["segmentations"]["labels"] = source.name
    manifest_path.write_text(json.dumps(payload))
    assert plan(work).can_apply
    source.unlink()  # original HPC template paths need not remain mounted locally
    assert plan(work).can_apply


def test_repair_rebuilds_corrupt_map_and_diagnostic_without_quantification(tmp_path):
    work = make_work(tmp_path)
    apply(plan(work))
    work.subject_map.paths[0].write_bytes(b"not a NIfTI file")
    work.diagnostic.paths[0].write_bytes(work.diagnostic.paths[0].read_bytes()[:-10])
    assert not plan(work).can_apply
    repaired = plan(work, policy="repair")
    assert repaired.can_apply, repaired.blocking_reasons
    assert [d.action.value for d in repaired.items[0].decisions] == ["reuse", "rebuild", "rebuild", "reuse"]
    with patch("spatialsignal.quantification.quantify_objects_by_region", side_effect=AssertionError("recomputed raw")):
        apply(repaired)


def test_integer_valued_float_annotation_storage_is_compatible(tmp_path):
    work = make_work(tmp_path)
    path = work.registration_dir / "labels.nii.gz"
    image = nib.load(path)
    nib.save(nib.Nifti1Image(np.asarray(image.dataobj).astype(np.float32), image.affine), path)
    apply(plan(work))
    assert len(plan(work).complete) == 1
