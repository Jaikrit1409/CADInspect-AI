"""Ollama and AI evidence tests use deterministic mocked requests."""

from dataclasses import asdict, replace
from io import BytesIO
import json
from urllib.error import URLError

import numpy as np
from PIL import Image
import pytest

from cadinspect.ai_evidence import parse_observation, response_schema
from cadinspect.ai_inputs import INVALID, fit_native, prepare_inputs
from cadinspect.ai_inspection import cache_key, eligibility, infer_component
from cadinspect.ollama_client import InferenceSettings, ModelInfo, OllamaClient, OllamaError
from scripts import inspect_components_ai


MODEL = ModelInfo("fixture", "digest", "mock", ("vision",), "Q4", "2B")
SETTINGS = InferenceSettings()
PROMPT = {"version": "v1", "instructions": "Observe the target."}
ID = "photo--009"


def observation(**changes):
    return {
        "component_id": ID, "status": "UNCERTAIN", "visible_evidence": "An edge is visible.",
        "expected_shape": "Circular ring.", "observed_shape": "Curved edge.",
        "occlusion": False, "image_quality_limitation": False, "repeated_component_ambiguity": True,
        "manual_review": True, **changes,
    }


def test_loopback_only_no_proxy_or_external_targets():
    for endpoint in ("https://example.com", "http://192.168.1.1", "http://localhost@host", "http://localhost/api"):
        with pytest.raises(ValueError, match="loopback"):
            OllamaClient(endpoint)
    assert OllamaClient("http://[::1]:11434").endpoint == "http://[::1]:11434"


def test_model_verification_and_request_payload(monkeypatch):
    client = OllamaClient(timeout=9)
    captured = []
    def open_request(request, *, timeout):
        token = request.full_url.split("/api/")[-1]
        body = json.loads(request.data) if request.data else None
        captured.append((token, body, timeout))
        data = {
            "version": {"version": "mock"},
            "tags": {"models": [{"name": "fixture", "digest": "digest"}]},
            "show": {"capabilities": ["vision"], "details": {"quantization_level": "Q4", "parameter_size": "2B"}},
            "generate": {"done": True, "response": json.dumps(observation())},
        }
        return BytesIO(json.dumps(data[token]).encode())
    monkeypatch.setattr(client._opener, "open", open_request)
    assert client.verify_model("fixture") == MODEL
    assert captured[2] == ("show", {"model": "fixture"}, 9)
    result = client.generate("fixture", "Read", [b"abc"], response_schema(ID), SETTINGS)
    assert parse_observation(result["response"], ID).component_id == ID
    _, body, timeout = captured[-1]
    assert timeout == 9 and body["images"] == ["YWJj"]
    assert body["stream"] is False and body["think"] is False
    assert body["format"] == response_schema(ID)
    assert body["options"] == asdict(SETTINGS)


@pytest.mark.parametrize(("error", "code"), [
    (TimeoutError("late"), "timeout"),
    (URLError(ConnectionRefusedError("service unavailable")), "unavailable"),
    (URLError(TimeoutError("late")), "timeout"),
])
def test_unavailable_service_and_timeout(monkeypatch, error, code):
    client = OllamaClient()
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(client._opener, "open", fail)
    with pytest.raises(OllamaError) as caught:
        client.verify_model("fixture")
    assert caught.value.code == code


@pytest.mark.parametrize(("entries", "capabilities", "code"), [
    ([], None, "model_unavailable"),
    ([{"name": "fixture", "digest": "digest"}], ["completion"], "not_vision_model"),
])
def test_model_unavailable_or_lacks_vision(monkeypatch, entries, capabilities, code):
    client = OllamaClient()
    data = {"/api/version": {"version": "v"}, "/api/tags": {"models": entries},
            "/api/show": {"capabilities": capabilities}}
    monkeypatch.setattr(client, "_request", lambda path, payload=None: data[path])
    with pytest.raises(OllamaError) as result:
        client.verify_model("fixture")
    assert result.value.code == code


@pytest.mark.parametrize("value", [
    "garbage", "[]", "{}", json.dumps(observation(status="NOT_ASSESSABLE")),
    json.dumps(observation(component_id="wrong")), json.dumps(observation(manual_review="yes")),
    json.dumps(observation(self_reported_confidence=float("nan"))),
    json.dumps(observation(self_reported_confidence=True)),
    json.dumps(observation())[:-1] + ', "status": "PRESENT"}',
])
def test_strict_structured_response(value):
    with pytest.raises(ValueError):
        parse_observation(value, ID)


def test_ai_evidence_round_trip_with_optional_self_report():
    value = observation(self_reported_confidence=.3)
    assert asdict(parse_observation(json.dumps(value), ID)) == value
    assert parse_observation(json.dumps(observation()), ID).self_reported_confidence is None


@pytest.fixture
def prepared_fixture(tmp_path):
    cad = Image.new("RGBA", (100, 50), (35, 65, 85, 255))
    photo = Image.new("RGBA", (80, 30), (80, 50, 10, 255))
    valid = Image.new("1", photo.size, 1)
    valid.putpixel((40, 20), 0)
    expected = Image.new("1", (15, 15), 1)
    assets = {"cad_reference": cad, "real_context": photo, "valid_alpha": valid, "expected_mask": expected}
    names = {}
    for role, image in assets.items():
        names[role] = role + ".png"
        image.save(tmp_path / names[role])
    row = {"artifacts": names, "cad_crop_origin_xy": [0, 0], "expected_bbox": [14, 26, 29, 41],
           "search_bbox": [10, 20, 90, 50], "stencil_value": 9, "cad_area_px": 225, "valid_fraction": .99}
    stencil = np.zeros((50, 100, 3), dtype=np.uint8)
    stencil[5:20, 5:20, 0] = 9
    return row, tmp_path, stencil


def test_aspect_ratio_no_upscaling_and_invalid_alpha(prepared_fixture):
    row, folder, stencil = prepared_fixture
    a = prepare_inputs(folder, row, stencil, max_side=64)
    assert a.input_sizes == ((64, 32), (64, 24))
    assert a.invalid_fraction == pytest.approx(1/2400)
    assert len(a.sha256) == 2
    b = prepare_inputs(folder, row, stencil, max_side=512)
    assert b.input_sizes == ((100, 50), (80, 30))
    with Image.open(BytesIO(b.images[1])) as photo:
        assert photo.getpixel((40, 20)) == INVALID
    control = prepare_inputs(folder, row, stencil, max_side=512, layout="side_by_side", target_overlay=False)
    assert len(control.images) == 1
    assert control.native_sha256 == b.native_sha256 and control.sha256 != b.sha256
    assert fit_native(Image.new("RGB", (180, 90)), 50).size == (50, 25)


def test_zero_area_and_missing_crop_excluded(prepared_fixture):
    row, _, _ = prepared_fixture
    assert eligibility(row) is None
    assert eligibility({**row, "cad_area_px": 0})[0] == "NOT_ASSESSABLE"
    assert eligibility({**row, "artifacts": {}})[0] == "NOT_ASSESSABLE"


def test_cache_key_invalidation(prepared_fixture):
    row, folder, stencil = prepared_fixture
    prepared = prepare_inputs(folder, row, stencil)
    base = (MODEL, "v1", "p", prepared, ID, SETTINGS)
    key = cache_key(*base)
    for index, value in enumerate((replace(MODEL, digest="new"), "v2", "new prompt",
                                   replace(prepared, sha256=("changed",)), "photo--001",
                                   replace(SETTINGS, num_predict=128))):
        revised = list(base)
        revised[index] = value
        assert cache_key(*revised) != key
    assert cache_key(*base) == key


def test_structured_retry_resume_and_repeat(prepared_fixture, monkeypatch):
    row, folder, stencil = prepared_fixture
    prepared = prepare_inputs(folder, row, stencil)
    calls = []
    client = OllamaClient()
    def generate(*args):
        calls.append(args)
        return {"done": True, "response": "invalid" if len(calls) == 1 else json.dumps(observation())}
    monkeypatch.setattr(client, "generate", generate)
    args = (client, MODEL, prepared, ID, "part", PROMPT, SETTINGS, folder/"cache")
    first = infer_component(*args)
    assert first["outcome"] == "VALID" and len(first["attempts"]) == 2
    assert infer_component(*args)["cached"]
    assert len(calls) == 2
    assert not infer_component(*args, repeat=True)["cached"]
    assert len(calls) == 3


def test_failed_inference_stays_explicit_and_uncached(prepared_fixture, monkeypatch):
    row, folder, stencil = prepared_fixture
    client = OllamaClient()
    def generate(*args):
        raise OllamaError("timeout", "deadline")
    monkeypatch.setattr(client, "generate", generate)
    result = infer_component(client, MODEL, prepare_inputs(folder, row, stencil), ID,
                             "part", PROMPT, SETTINGS, folder/"cache")
    assert result["outcome"] == "FAILED" and result["observation"] is None
    assert len(result["attempts"]) == 1 and result["attempts"][0]["code"] == "timeout"
    assert not (folder/"cache").exists()


@pytest.mark.parametrize("available", [True, False])
def test_cli_check_success_and_failure(monkeypatch, capsys, available):
    def verify(self, model):
        if not available:
            raise OllamaError("unavailable", "connection refused")
        return MODEL
    monkeypatch.setattr(OllamaClient, "verify_model", verify)
    assert inspect_components_ai.main(["--check", "--model", "fixture"]) == (0 if available else 2)
    result = capsys.readouterr()
    if available:
        assert json.loads(result.out)["digest"] == "digest"
    else:
        assert "connection refused" in result.err



@pytest.mark.parametrize("available", [True, False])
def test_pilot_keeps_annotation_and_evidence_when_service_is_unavailable(
    dataset_files, prepared_fixture, tmp_path, monkeypatch, available,
):
    dataset_root, manifest, _, _, _ = dataset_files
    row, folder, stencil = prepared_fixture
    Image.fromarray(stencil).save(dataset_root / "mask.bmp")

    def index(dataset, *args):
        return {("sample", 9): (dataset.manifest.assemblies[0], "sample", folder,
                                {**row, "name": "cover", "region_count": 1})}

    def verify(self, model):
        if not available:
            raise OllamaError("unavailable", "offline")
        return MODEL

    def generate(self, model, prompt, images, schema, settings):
        identifier = schema["properties"]["component_id"]["enum"][0]
        return {"done": True, "response": json.dumps(observation(component_id=identifier))}

    monkeypatch.setattr(inspect_components_ai, "load_index", index)
    monkeypatch.setattr(OllamaClient, "verify_model", verify)
    monkeypatch.setattr(OllamaClient, "generate", generate)
    plan = tmp_path / "pilot.json"
    plan.write_text(json.dumps({"version": 1, "selection": [
        {"photo": "sample", "stencil": 9, "layout": "separate", "reason": "synthetic"}]}))
    output = tmp_path / "output"
    code = inspect_components_ai.main(["--pilot", "--manifest", str(manifest),
                                       "--pilot-config", str(plan), "--output-dir", str(output)])
    assert code == (0 if available else 2)
    result = json.loads((output / "pilot_results.json").read_text())["results"][0]
    assert result["outcome"] == ("VALID" if available else "FAILED")
    assert bool(result["observation"]) is available
    annotations = json.loads((output / "annotation_template.json").read_text())
    assert annotations["entries"][0]["physical_label"] is None
    assert (output / "pilot_contact_sheet.png").is_file()


def test_zero_area_cli_does_not_contact_model(dataset_files, tmp_path, monkeypatch):
    root, manifest, _, _, _ = dataset_files
    row = {"cad_area_px": 0, "name": "bolt", "region_count": 0}
    def index(dataset, *args):
        return {("sample", 250): (dataset.manifest.assemblies[0], "sample", root, row)}
    def unexpected(*args):
        pytest.fail("zero-area entries require no model calls")
    monkeypatch.setattr(inspect_components_ai, "load_index", index)
    monkeypatch.setattr(OllamaClient, "verify_model", unexpected)
    out = tmp_path / "zero"
    assert inspect_components_ai.main(["--full", "--photo", "sample", "--component", "250",
                                       "--manifest", str(manifest), "--output-dir", str(out)]) == 0
    record = json.loads((out/"inference_results.json").read_text())["results"][0]
    assert record["outcome"] == "NOT_ASSESSABLE"
    assert record["observation"] is None
