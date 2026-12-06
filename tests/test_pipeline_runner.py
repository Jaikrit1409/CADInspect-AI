import json
from pathlib import Path
import subprocess

import pytest
from streamlit.testing.v1 import AppTest

from cadinspect import pipeline_runner as runner


ROOT = Path(__file__).resolve().parents[1]


def write(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


@pytest.fixture
def mocked_run(tmp_path, monkeypatch):
    checkpoint = tmp_path / runner.INSPECTION
    records = [{"component_id": "synthetic_fixture--001", "final_status": "UNCERTAIN"}]
    write(checkpoint, {"records": records})
    inputs = {"case_ids": ["synthetic_fixture"], "input_fingerprints": {}, "reused_preparation": {}}
    calls = []
    monkeypatch.setattr(runner, "inspect_inputs", lambda _root: inputs)
    monkeypatch.setattr(runner, "_seed", lambda *_args: None)
    monkeypatch.setattr(runner, "_stage_commands",
                        lambda _root: {name: [(None, [name])] for name in runner.STAGES})

    def execute(workspace, args, log, timeout):
        assert workspace.parent == tmp_path / runner.RUNS and timeout > 0
        calls.append(args[0])
        log.write_text("Synthetic command log", encoding="utf-8")
        return 1024

    def validate(workspace, cases):
        assert cases == ["synthetic_fixture"]
        write(workspace / runner.VISUAL, {"image_artifact_count": 21})
        write(workspace / runner.REPORT_MANIFEST, {"artifacts": [{}]})
        return {"records": records}

    monkeypatch.setattr(runner, "_execute", execute)
    monkeypatch.setattr(runner, "validate_outputs", validate)
    return tmp_path, checkpoint, checkpoint.read_bytes(), calls


def test_run_manifest_order_unique_isolation_and_frozen_input(mocked_run):
    root, checkpoint, original, calls = mocked_run
    progress = []
    first = runner.run_inspection(root, on_update=lambda doc: progress.append(doc["status"]))
    second = runner.run_inspection(root)
    assert first["run_id"] != second["run_id"]
    assert calls == list(runner.STAGES) * 2
    assert progress[0] == "running" and progress[-1] == "succeeded"
    history = runner.discover_runs(root)
    assert set(history) == {first["run_id"], second["run_id"]}
    for result in history.values():
        assert result["status"] == "succeeded"
        assert all(stage["status"] == "succeeded" and stage["runtime_seconds"] >= 0
                   for stage in result["stages"])
        assert result["artifact_counts"]["component_records"] == 1
        assert result["frozen_comparison"]["status_differences_from_frozen"] == 0
        assert result["output_paths"]["dataset_report"] == runner.REPORT.as_posix()
    assert checkpoint.read_bytes() == original
    assert not (root / runner.RUNS / ".active").exists()


@pytest.mark.parametrize("kind", ["subprocess", "timeout", "report", "missing_input"])
def test_failed_run_preserves_error_and_skips_publication(mocked_run, monkeypatch, kind):
    root, _, _, _ = mocked_run
    if kind in {"missing_input", "report"}:
        def fail(*_args):
            raise runner.PipelineError("Missing upstream file or invalid generated report")
        monkeypatch.setattr(runner, "inspect_inputs" if kind == "missing_input" else "validate_outputs", fail)
    else:
        def fail_command(workspace, args, log, timeout):
            log.write_text("partial stderr", encoding="utf-8")
            if kind == "timeout":
                raise subprocess.TimeoutExpired(args, timeout)
            raise runner.PipelineError("Command failed")
        monkeypatch.setattr(runner, "_execute", fail_command)
    result = runner.run_inspection(root)
    assert result["status"] == "failed" and not result["output_paths"]
    assert runner.discover_runs(root)[result["run_id"]]["error"] == result["error"]
    assert not (root / runner.RUNS / ".active").exists()
    if kind in {"timeout", "subprocess"}:
        path = root / runner.RUNS / result["run_id"] / result["stages"][0]["logs"][0]
        assert path.read_text() == "partial stderr"
        assert result["stages"][0]["status"] == "failed"
    if kind == "timeout":
        assert "timed out" in result["error"]["message"]


def test_duplicate_execution_refused(tmp_path):
    (tmp_path / runner.RUNS / ".active").mkdir(parents=True)
    with pytest.raises(runner.PipelineError, match="already running"):
        runner.run_inspection(tmp_path)
    assert not runner.discover_runs(tmp_path)


def test_invalid_custom_input():
    with pytest.raises(runner.PipelineError, match="Supply"):
        runner.validate_custom_inputs({})
    files = {role: ("a.png", b"invalid image") for role in ("cad", "photo", "stencil")}
    files["mapping"] = ("a.json", b"{}")
    with pytest.raises(ValueError):
        runner.validate_custom_inputs(files)
    files["cad"] = ("../a.png", b"")
    with pytest.raises(runner.PipelineError, match="filename"):
        runner.validate_custom_inputs(files)


def test_app_execution_controls(tmp_path):
    script = "; ".join(("from pathlib import Path", "from dashboard.execution import run_section",
                        f"run_section(Path({str(tmp_path)!r}))"))
    app = AppTest.from_string(script, default_timeout=20).run()
    assert not app.exception and app.button(key="start_inspection").disabled
    app.button(key="validate_supported").click().run()
    assert app.error and app.button(key="start_inspection").disabled
    (tmp_path / runner.RUNS / ".active").mkdir(parents=True)
    app.run()
    assert any("inspection is running" in item.value for item in app.info)
    app.radio(key="execution_mode").set_value("Custom input validation").run()
    assert not app.exception and any("Custom validation" in item.value for item in app.info)


def test_completed_real_run_reports_discover_and_reconcile():
    history = runner.discover_runs(ROOT)
    completed = [key for key, value in history.items() if value["status"] == "succeeded"]
    if not completed:
        pytest.skip("No completed actual inspection run in this workspace")
    manifest = history[completed[0]]
    workspace = ROOT / runner.RUNS / completed[0]
    assert len(runner.validate_outputs(workspace, manifest["inputs"]["case_ids"])["records"]) == 160
    app = AppTest.from_file(ROOT / "dashboard/app.py", default_timeout=20).run()
    app.selectbox(key="results_source").set_value(completed[0]).run()
    assert not app.exception and not app.error and len(app.get("image")) == 2
    app.radio(key="section").set_value("Downloads").run()
    assert len(app.get("download_button")) == 7
