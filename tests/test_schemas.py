import json

import pytest

from cadinspect.config import load_manifest
from cadinspect.dataset import load_components
from cadinspect.schemas import ComponentDefinition, InspectionStatus


def test_valid_component_json(dataset_files):
    _, _, _, mapping, _ = dataset_files
    cover, bolt = load_components(mapping, "mask.bmp")
    assert cover == ComponentDefinition(0, "cover", 9)
    assert bolt == ComponentDefinition(0, "bolt", 250)
    assert {status.value for status in InspectionStatus} == {
        "PRESENT", "ABSENT", "UNCERTAIN", "NOT_ASSESSABLE"
    }


@pytest.mark.parametrize("value", [0, -1, 256, 1.0, True, "9", None])
def test_invalid_stencil_value(value, dataset_files):
    _, _, _, mapping, components = dataset_files
    components["mask.bmp"][0]["StencilValue"] = value
    mapping.write_text(json.dumps(components), encoding="utf-8")
    with pytest.raises(ValueError, match="StencilValue"):
        load_components(mapping, "mask.bmp")


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [("StencilValue", 9, "duplicate stencil ID"), ("Name", "cover", "duplicate component name")],
)
def test_duplicate_component_identifiers(field, value, error, dataset_files):
    _, _, _, mapping, components = dataset_files
    components["mask.bmp"][1][field] = value
    mapping.write_text(json.dumps(components), encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        load_components(mapping, "mask.bmp")


def test_missing_component_field(dataset_files):
    _, _, _, mapping, components = dataset_files
    del components["mask.bmp"][0]["NodeId"]
    mapping.write_text(json.dumps(components), encoding="utf-8")
    with pytest.raises(ValueError, match="NodeId"):
        load_components(mapping, "mask.bmp")


@pytest.mark.parametrize(("field", "value"), [
    ("real", "../outside.png"), ("real", "D:/outside.png"), ("id", ""),
    ("override_reason", "Missing override field"),
])
def test_invalid_manifest_assembly(field, value, dataset_files):
    _, manifest, document, _, _ = dataset_files
    document["assemblies"][0][field] = value
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match=r"assemblies\[0\]"):
        load_manifest(manifest)


def test_duplicate_manifest_identifier(dataset_files):
    _, manifest, document, _, _ = dataset_files
    document["photo_variants"][0]["id"] = "sample"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate identifier"):
        load_manifest(manifest)


def test_unknown_variant_parent(dataset_files):
    _, manifest, document, _, _ = dataset_files
    document["photo_variants"][0]["assembly_id"] = "unknown"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown assembly_id"):
        load_manifest(manifest)
