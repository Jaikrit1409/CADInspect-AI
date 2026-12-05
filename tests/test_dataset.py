import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import pytest

from cadinspect.dataset import Dataset


ROOT = Path(__file__).resolve().parents[1]


def test_zero_area_components_are_preserved(dataset_files):
    _, manifest, _, _, _ = dataset_files
    result = Dataset.from_manifest(manifest).validate()
    assert result.ok
    sample = result.assemblies[0]
    assert [part.stencil_value for part in sample.components] == [9, 250]
    assert sample.zero_area_ids == [250]
    assert sample.mask_pixel_counts == {0: 4, 9: 2}
    assert not sample.unmapped_non_background_ids
    assert "alignment" not in sample.images


def test_missing_files(dataset_files):
    root, manifest, _, mapping, _ = dataset_files
    mapping.unlink()
    (root / "real.png").unlink()
    result = Dataset.from_manifest(manifest).validate()
    assert not result.ok
    assert len(result.assemblies[0].errors) == 2
    assert any("real.png" in error for error in result.assemblies[0].errors)
    assert any("map.json" in error for error in result.assemblies[0].errors)


def test_explicit_override(dataset_files):
    _, manifest, document, mapping, components = dataset_files
    mapping.write_text(json.dumps({"external.bmp": components["mask.bmp"]}), encoding="utf-8")
    assert not Dataset.from_manifest(manifest).validate().ok
    document["assemblies"][0].update(
        mask_reference_override="external.bmp", override_reason="Synthetic export mismatch"
    )
    manifest.write_text(json.dumps(document), encoding="utf-8")
    validated = Dataset.from_manifest(manifest).validate()
    assert validated.ok
    assert any("override" in warning for warning in validated.assemblies[0].warnings)


def test_dimension_differences(dataset_files):
    root, manifest, _, _, _ = dataset_files
    Image.new("RGB", (5, 2)).save(root / "cad.png")
    sample = Dataset.from_manifest(manifest).validate().assemblies[0]
    assert any("CAD/mask dimension mismatch" in error for error in sample.errors)
    assert any("Real/CAD dimensions differ" in warning for warning in sample.warnings)


def test_unmapped_non_background_ids(dataset_files):
    root, manifest, _, _, _ = dataset_files
    Image.new("RGB", (3, 2), (12, 0, 0)).save(root / "mask.bmp")
    result = Dataset.from_manifest(manifest).validate()
    assert not result.ok
    assert result.assemblies[0].unmapped_non_background_ids == [12]


@pytest.mark.parametrize("associated", [True, False])
def test_photo_variant(dataset_files, associated):
    _, manifest, document, _, _ = dataset_files
    if not associated:
        document["photo_variants"][0].update(assembly_id=None, association_evidence=None)
        manifest.write_text(json.dumps(document), encoding="utf-8")
    dataset = Dataset.from_manifest(manifest)
    variant, = dataset.manifest.variants
    assert variant.assembly_id == ("sample" if associated else None)
    metadata = dataset.load_variant_image(variant)[1]
    assert metadata.alpha_range == (100, 100)
    result = dataset.validate()
    assert result.ok
    assert len(result.variants) == 1
    variant_result = result.variants[0]
    assert variant_result.kind == "photo_variant"
    assert variant_result.components == ()
    assert any("unresolved" in text for text in variant_result.warnings) is not associated


@pytest.mark.parametrize("missing_file", [False, True])
def test_cli_success_and_failure(dataset_files, missing_file):
    root, manifest, _, _, _ = dataset_files
    if missing_file:
        (root / "mask.bmp").unlink()
    report = manifest.with_name("report.json")
    process = subprocess.run(
        [sys.executable, str(ROOT / "scripts/validate_dataset.py"),
         "--manifest", str(manifest), "--dataset-root", str(root), "--output", str(report)],
        capture_output=True, text=True, check=False,
    )
    assert process.returncode == int(missing_file), process.stderr
    assert f"Errors ({int(missing_file)})" in process.stdout
    assert "Warnings (" in process.stdout
    assert json.loads(report.read_text(encoding="utf-8"))["ok"] is not missing_file


def test_supplied_dataset_when_available():
    data = ROOT / "data/raw"
    if not data.is_dir() or not any(data.iterdir()):
        pytest.skip("Supplied raw data is not present")
    dataset = Dataset.from_manifest(ROOT / "configs/dataset_manifest.json", data)
    result = dataset.validate()
    assert result.ok, result
    assert [(part.id, len(part.components), len(part.zero_area_ids)) for part in result.assemblies] == [
        ("AI_sample_CAD", 32, 3), ("TestCase2", 32, 10)
    ]
    assert len(result.variants) == 3
    assert all(variant.assembly_id == "AI_sample_CAD" for variant in dataset.manifest.variants)
    assert result.variants[1].images["photo"].alpha_range == (0, 255)
