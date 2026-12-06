"""Summarize saved experiments with their original tasks and denominators."""

from collections import Counter
import hashlib
import json


def source_reference(workspace, path):
    asset = workspace / path
    if not asset.is_file():
        return {"path": path, "sha256": None, "available": False}
    with asset.open("rb") as stream:
        return {"path": path, "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
                "available": True}


def _read(workspace, path):
    p = workspace / path
    return json.loads(p.read_text(encoding="utf-8-sig")) if p.is_file() else None


def _size(document, field):
    rows = (document or {}).get(field)
    return len(rows) if rows is not None else None


def experimental_comparison(workspace, localization, recognition):
    experiments = []

    def add(name, task, conditions, sample_size, unit, metrics, *paths):
        experiments.append({
            "experiment": name, "task": task, "conditions": conditions,
            "sample_size": sample_size, "sample_unit": unit, "measurements": metrics,
            "measurement_state": "available" if metrics is not None else "unavailable",
            "sources": [source_reference(workspace, path) for path in paths],
        })

    classical = sorted(workspace.glob("outputs/inspection_cv/*/inspection.json"))
    classical_paths = [path.relative_to(workspace).as_posix() for path in classical]
    counts = Counter()
    matches = 0
    match_reports = 0
    for path in classical_paths:
        document = _read(workspace, path)
        counts.update(document["status_counts"])
        if (count := document.get("statistics", {}).get("matches_with_candidates")) is not None:
            matches += count
            match_reports += 1
    add("Classical CV baseline", "Heuristic status and local matching",
        "Saved full-photo cases; no independent physical labels.",
        sum(counts.values()) if classical else None, "component-image records",
        {"status_counts": dict(counts), "matches": matches if match_reports else None,
         "photos_with_match_counts": match_reports, "photo_count": len(classical)}
        if classical else None, *classical_paths, "docs/classical_cv_baseline.md")

    path = "outputs/inspection_ai/inference_metrics.json"
    qwen = _read(workspace, path)
    trials_path = "outputs/inspection_ai/pilot_results.json"
    trials = _read(workspace, trials_path)
    statuses = Counter(row["observation"]["status"] for row in trials["results"]
                       if row.get("observation") is not None) if trials else None
    add("Qwen vision pilot", "Structured response reliability and exploratory vision observations",
        "Historical local pilot with early stopping, withheld trials and retries.",
        qwen.get("live_trials") if qwen else None, "completed trials",
        {"outcomes": qwen.get("outcomes"), "completed_api_attempts": qwen.get("completed_api_attempts"),
         "valid_first_attempts": qwen.get("first_attempt_valid"),
         "statuses_among_valid_observations": dict(statuses) if statuses is not None else None}
        if qwen else None, path, trials_path, "docs/ollama_integration.md")

    path = "outputs/step7a/dinov2/pilot_results.json"
    dino = _read(workspace, path)
    metrics = None
    if dino and "cases" in dino:
        matches_448 = [res["cad_to_photo"] for case in dino["cases"] for res in case["resolutions"]
                       if res["input_cap"] == 448]
        searchable = [pair for pair in matches_448 if pair.get("displacement_native_xy") is not None]
        metrics = {
            "masked_cosine_available_448": sum(pair.get("masked_cosine") is not None for pair in matches_448),
            "searchable_448": len(searchable),
            "ambiguous_searchable_448": sum(pair["spatial_at_best"]["ambiguous"] for pair in searchable),
            "historical_wall_seconds": dino.get("wall_seconds"),
            "historical_peak_working_set_bytes": dino.get("peak_working_set_bytes"),
        }
    add("DINOv2 pilot", "Local appearance and bounded spatial matching",
        "Saved CPU feature pilot. Similarity diagnostics do not establish recognition accuracy.",
        _size(dino, "cases"), "pilot cases", metrics,
        path, "docs/dinov2_pilot_evaluation.md")

    path = "outputs/step7b/structural/structural_evidence.json"
    structural = _read(workspace, path)
    add("Structural inspection", "CAD-aligned outline and hardware cue extraction",
        "Automatic pilot crops with optional saved DINOv2 context; no specific hardware established.",
        _size(structural, "cases"), "pilot cases",
        {"cue_counts": structural.get("summary_counts"),
         "historical_wall_seconds": structural.get("wall_seconds")} if structural else None,
        path, "docs/structural_inspection.md")

    path = "outputs/step7b/fusion/development_evaluation.json"
    fusion = _read(workspace, path)
    add("Mounting evidence fusion", "Reviewed development component decisions",
        "Earlier review with four definitive labels; unresolved predictions are separate.",
        _size(fusion, "rows"), "reviewed classifications",
        {key: value for key, value in fusion.items() if key != "rows"} if fusion else None,
        path, "docs/evidence_fusion.md")

    path = "outputs/step7c/local_registration/evaluation.json"
    local = _read(workspace, path)
    add("Local registration", "Automatic native-center localization",
        "Accepted Step 7C.2 estimates, excluding oracle recognition probes.",
        local.get("verified_count") if local else None, "verified development centers",
        local.get("summary", {}).get("local") if local else None, path, "docs/local_registration.md")

    path = "outputs/step7c/structural_recovery/oracle_recognition.json"
    structure = _read(workspace, path)
    oracle_summary = (structure or {}).get("summary")
    add("Human-center structural recognition", "Fixed-center occupancy",
        "Human-center oracle. Automatic evaluation was withheld after the gate failed.",
        oracle_summary.get("sites") if oracle_summary else None, "verified development centers",
        oracle_summary | {"gate_passed": structure.get("gate_passed")} if oracle_summary else None,
        path, "docs/structural_recognition_recovery.md")

    path = "outputs/step7d/dominant_stencil/evaluation.json"
    guarded = _read(workspace, path)
    guarded_summary = (guarded or {}).get("summary") or {}
    add("Guarded stencil localization", "Automatic center choice and localization",
        "Step 7D.1 Strategy F in the identity/global grids. Closest-candidate oracle excluded.",
        _size(guarded, "entries"), "verified development centers",
        {space: guarded_summary.get(space, {}).get("F") for space in ("identity", "global")}
        if guarded_summary else None,
        path, "docs/dominant_stencil_localization.md")

    path = "outputs/step7d/hardware_matching/oracle_evaluation.json"
    compatible = _read(workspace, path)
    compatible_summaries = (compatible or {}).get("summaries")
    add("Compatible hardware matching", "Occupancy with reference support",
        "Annotation-assisted human-center modes; automatic-center evaluation withheld.",
        compatible_summaries.get("cad_only_at_human_center", {}).get("sites") if compatible_summaries else None,
        "verified development centers", compatible_summaries,
        path, "docs/compatible_hardware_matching.md")

    add("Corrected hybrid pipeline", "Component decisions, occupancy and localization",
        "Frozen decision pipeline, evaluated on the reviewed development subset.",
        recognition["component_identity"]["reviewed_count"], "reviewed classifications",
        {"component_identity": recognition["component_identity"],
         "occupancy_diagnostic": recognition["occupancy_diagnostic"],
         "guarded_stencil_localization": localization["automatic_summary"]["guarded_stencil"]},
        "outputs/step7d/hybrid_corrected/inspection.json",
        "outputs/step7d/hybrid_corrected/evaluation.json", "docs/hybrid_inspection.md")
    return {
        "schema_version": 1, "experiments": experiments,
        "comparison_policy": "Sample units, annotation assistance, coverage and tasks differ. "
                             "Measurements are reported in their original context without an accuracy ranking.",
        "limitations": ["Missing saved measurements are null.",
                        "Saved Qwen and DINOv2 results are archival. No inference was rerun.",
                        "Reviewed development results provide no independent generalization estimate."],
    }
