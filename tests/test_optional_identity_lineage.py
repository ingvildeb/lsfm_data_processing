"""Optional direct lineage augments, never replaces, structural validation."""

from copy import deepcopy

import pytest

from spatialsignal.models import (
    ArtifactReference, DataRepresentation, DatasetMetadata,
    ProcessingProvenance, SpaceDefinition, new_dataset_metadata,
)
from lsfm_data_processing.cell_quantification.project_workflow import ArtifactSet, ArtifactState
from lsfm_data_processing.cell_quantification.project_workflow.parameters import validate_metadata_lineage


def metadata():
    return new_dataset_metadata(
        space=SpaceDefinition("native", "las", ["x", "y", "z"], "zero_based", "voxel", [4, 4, 4], [1., 1., 1.]),
        representation=DataRepresentation("point_cloud", "cleaned_objects"),
        processing=ProcessingProvenance("deduplicate_across_planes", parameters={"distance": 3.}),
        inputs=[ArtifactReference("source_pointcloud", "source", "spatialsignal.dataset_metadata")],
    )


@pytest.mark.parametrize("change,expected", [
    ("matching", ArtifactState.VALID),
    ("old_schema", ArtifactState.NO_LINEAGE),
    ("no_own_id", ArtifactState.NO_LINEAGE),
    ("no_inputs", ArtifactState.NO_LINEAGE),
    ("upstream_no_id", ArtifactState.NO_LINEAGE),
    ("missing_parameter", ArtifactState.NO_LINEAGE),
    ("missing_required_role", ArtifactState.NO_LINEAGE),
    ("unverifiable_extra_role", ArtifactState.NO_LINEAGE),
    ("wrong_source_id", ArtifactState.STALE),
    ("wrong_schema", ArtifactState.STALE),
    ("wrong_parameter", ArtifactState.STALE),
    ("wrong_source_and_missing_other_role", ArtifactState.STALE),
    ("duplicate_role", ArtifactState.INVALID),
])
def test_optional_lineage_states_do_not_rewrite_metadata(tmp_path, change, expected):
    output = metadata()
    inputs = {"source_pointcloud": {"artifact_id": "source", "schema_name": "spatialsignal.dataset_metadata"}}
    if change == "old_schema":
        output.schema_version, output.artifact_id, output.processing.inputs = "0.1.0", None, None
    elif change == "no_own_id":
        output.artifact_id = None
    elif change == "no_inputs":
        output.processing.inputs = None
    elif change == "upstream_no_id":
        inputs["source_pointcloud"]["artifact_id"] = None
    elif change == "missing_parameter":
        output.processing.parameters = None
    elif change == "missing_required_role":
        inputs["registration"] = None
    elif change == "unverifiable_extra_role":
        output.processing.inputs.append(ArtifactReference("registration", "unknown"))
    elif change in {"wrong_source_id", "wrong_source_and_missing_other_role"}:
        inputs["source_pointcloud"]["artifact_id"] = "replacement"
        if change == "wrong_source_and_missing_other_role":
            inputs["registration"] = None
    elif change == "wrong_schema":
        inputs["source_pointcloud"]["schema_name"] = "other.schema"
    elif change == "wrong_parameter":
        output.processing.parameters["distance"] = 2.
    elif change == "duplicate_role":
        output.processing.inputs.append(ArtifactReference("source_pointcloud", "another"))
    before = deepcopy(output.to_dict())
    artifact = ArtifactSet("objects", (tmp_path / "objects.parquet",))
    inspection = validate_metadata_lineage(artifact, output, expected_parameters={"distance": 3.}, inputs=inputs)
    assert inspection.state is expected
    assert inspection.reusable == (expected in {ArtifactState.NO_LINEAGE, ArtifactState.VALID})
    assert output.to_dict() == before


def test_identified_workflow01_detects_same_count_source_replacement(tmp_path):
    from test_cell_quantification_channel_execution import _execute_initial_workflow
    from lsfm_data_processing.cell_quantification.project_workflow import validate_channel_objects, build_channel_object_plan
    item, _ = _execute_initial_workflow(tmp_path)
    source = DatasetMetadata.from_json(item.pointcloud_outputs.paths[1])
    objects = DatasetMetadata.from_json(item.deduplication_outputs.paths[1])
    assert source.artifact_id and objects.artifact_id != source.artifact_id
    assert validate_channel_objects(item, item.deduplication_outputs).state is ArtifactState.VALID
    assert len(build_channel_object_plan(work_items=(item,), policy="skip").complete) == 1
    source.artifact_id = "recomputed-source-same-rows"
    source.to_json(item.pointcloud_outputs.paths[1])
    assert validate_channel_objects(item, item.deduplication_outputs).state is ArtifactState.STALE


def test_workflow03_references_saved_objects_not_temporary_remaps(tmp_path):
    from test_population_quantification_workflow import make_work, plan, apply
    work = make_work(tmp_path)
    source = DatasetMetadata.from_json(work.objects.paths[1])
    source.artifact_id, source.schema_version = "persisted-objects", "0.2.0"
    source.to_json(work.objects.paths[1])
    apply(plan(work))
    identities = {source.artifact_id}
    for artifact in (work.raw, work.subject_map, work.reference_map):
        output = DatasetMetadata.from_json(artifact.paths[1])
        assert output.artifact_id and output.artifact_id not in identities
        identities.add(output.artifact_id)
        assert [(ref.role, ref.artifact_id) for ref in output.processing.inputs] == [("source_objects", source.artifact_id)]
    restarted = plan(work)
    assert len(restarted.complete) == 1
    # Registration IDs are deferred; known SpatialSignal relationships still check.
    source.artifact_id = "replacement"
    source.to_json(work.objects.paths[1])
    assert not plan(work).can_apply
