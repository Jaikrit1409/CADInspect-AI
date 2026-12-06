"""Streamlit views of frozen reports, visual evidence, and evaluation artifacts."""

from hashlib import sha256

import streamlit as st

from cadinspect.schemas import InspectionStatus
from cadinspect.visualization import INSPECTION_COLORS
from dashboard.artifacts import (
    ArtifactError, EVALUATION, REPORTS, components_matching, crop_component, display_measurement,
    download_contents, expected_box,
)


STATUS_STYLES = {
    "PRESENT": "Present",
    "ABSENT": "Absent",
    "UNCERTAIN": "Uncertain",
    "NOT_ASSESSABLE": "Not assessable",
}


def _status(status):
    st.html(f'<strong style="color:{INSPECTION_COLORS[status]}">{STATUS_STYLES[status]}</strong>')


def _dimensions(dimensions):
    return " × ".join(map(str, dimensions)) + " px"


def _download(label, path, mime, key):
    st.download_button(label, data=lambda: download_contents(path), file_name=path.name,
                       mime=mime, on_click="ignore", key=key)


def _reference(report, role, annotated):
    if annotated:
        return report["visualization_artifacts"].get(f"annotated_{role}.png")
    return report["sources"][role]


def _image_pair(repository, report, *, annotated, namespace, native=False):
    for panel, role, label in zip(st.columns(2), ("cad", "photo"), ("CAD reference", "Photograph"), strict=True):
        reference = _reference(report, role, annotated)
        with panel:
            st.markdown(f"**{label}**")
            try:
                image = repository.image(reference)
                st.image(str(image), width="stretch")
                st.caption(_dimensions(reference["dimensions_wh"]))
                if native:
                    native_label = "CAD reference" if role == "cad" else "photograph"
                    _download(f"Download native {native_label}", image, "image/png", f"{namespace}_{role}")
            except ArtifactError as error:
                st.warning(str(error))


def overview(repository, report):
    st.header(report["case_id"])
    conclusion = report["overall_conclusion"]
    if conclusion == "INCONCLUSIVE":
        st.warning("**INCONCLUSIVE** · Unresolved components prevent a definitive inspection conclusion.")
    elif conclusion == "FAIL":
        st.error("**FAIL** · The report contains at least one confirmed absence.")
    else:
        st.success("**PASS** · All required components are confirmed present.")
    columns = st.columns(5)
    with columns[0]:
        with st.container(border=True):
            st.markdown("**Total components**")
            st.subheader(str(report["component_count"]))
    for column, (status, count) in zip(columns[1:], report["status_counts"].items(), strict=True):
        with column:
            with st.container(border=True):
                _status(status)
                st.subheader(str(count))
    if not report["confirmed_missing_components"] and conclusion == "INCONCLUSIVE":
        st.caption("Zero confirmed absences. Unresolved components may still be missing.")
    _image_pair(repository, report, annotated=True, namespace="overview")


def _component_choice(rows, *, key):
    if not rows:
        st.info("No components match the current selection. Change the filters or clear the search.")
        return None
    by_id = {row["component_id"]: row for row in rows}
    # A new result set needs a fresh widget so its browser value follows the filters.
    option_id = sha256("\n".join(by_id).encode()).hexdigest()[:12]
    selected = st.selectbox("Component", by_id, key=f"{key}_{option_id}",
                            format_func=lambda value: f"{value} · {by_id[value]['component_name']}")
    return by_id.get(selected)


def _crops(repository, report, component, *, annotated):
    observed = component.get("observed_geometry")
    regions = [("Expected CAD stencil bounds", "cad", expected_box(component, "cad"), None),
               ("Expected photo projection", "photo", expected_box(component, "photo"), None)]
    if observed:
        regions.append(("Observed structural candidate · tentative", "photo", None, observed.get("center_xy")))
    for column, (label, role, box, center) in zip(st.columns(len(regions)), regions, strict=True):
        with column:
            st.markdown(f"**{label}**")
            if box is None and center is None:
                st.caption("Unavailable")
                continue
            try:
                path = repository.image(_reference(report, role, annotated))
                image = crop_component(path, box=box, center=center)
                if image is None:
                    st.caption("No visible crop in this image.")
                else:
                    st.image(image, width=min(image.width, 540))
                    st.caption(f"{_dimensions(image.size)} native crop")
            except ArtifactError as error:
                st.warning(str(error))


def visual_workspace(repository, report):
    st.header("Visual inspection")
    selected = st.radio("Image layer", ("Annotated", "Original"), horizontal=True, key="visual_layer")
    annotated = selected == "Annotated"
    _image_pair(repository, report, annotated=annotated, namespace="visual", native=True)
    for column, role, label in zip(st.columns(2), ("cad", "photo"), ("CAD legend", "Photograph legend"), strict=True):
        with column:
            with st.expander(label):
                try:
                    path = repository.image(report["visualization_artifacts"].get(f"{role}_legend.png"))
                    st.image(str(path), width="stretch")
                except ArtifactError as error:
                    st.warning(str(error))
    st.subheader("Component crops")
    st.caption("Photo outlines mark expected geometry. A cross identifies a saved tentative candidate.")
    row = _component_choice(report["component_results"], key=f"visual_component_{report['case_id']}")
    if row is not None:
        _crops(repository, report, row, annotated=annotated)


def _geometry_available(row):
    labels = ["CAD"] if expected_box(row, "cad") else []
    if expected_box(row, "photo"):
        labels.append("Expected photo")
    if row.get("observed_geometry"):
        labels.append("Observed candidate")
    return ", ".join(labels) or "Unavailable"


def _evidence(label, evidence):
    with st.expander(label):
        if evidence is None:
            st.caption("Unavailable")
        else:
            st.json(evidence, expanded=1)


def components(repository, report):
    st.header("Component evidence")
    rows = report["component_results"]
    controls = st.columns((2, 1, 1))
    query = controls[0].text_input("Search components", placeholder="Component ID, name or stencil")
    statuses = controls[1].multiselect("Status", [status.value for status in InspectionStatus],
                                       format_func=STATUS_STYLES.__getitem__)
    families = sorted({row.get("component_family") or "Unavailable" for row in rows})
    selected_families = controls[2].multiselect("Component family", families,
                                               key=f"family_{report['case_id']}")
    matching = components_matching(rows, query, statuses, selected_families)
    if matching:
        st.dataframe([{
            "Component ID": row["component_id"], "Name": row["component_name"],
            "Stencil": row["stencil_value"], "Family": row.get("component_family") or "Unavailable",
            "Status": row["final_status"], "Decision rationale": row["decision_rationale"],
            "Geometry": _geometry_available(row),
        } for row in matching], hide_index=True, width="stretch", column_config={
            "Decision rationale": st.column_config.TextColumn(width="medium"),
            "Geometry": st.column_config.TextColumn(width="medium"),
        })
    row = _component_choice(matching, key=f"evidence_component_{report['case_id']}")
    if row is None:
        return
    st.subheader(row["component_name"])
    _status(row["final_status"])
    st.write(row["decision_rationale"])
    _crops(repository, report, row, annotated=False)
    expected = row["expected_geometry"]
    st.caption(f"CAD stencil area · {expected['cad_stencil']['area_px']} px")
    provenance = row.get("evidence_provenance") or {}
    match = provenance.get("classical_match") or {}
    best = match.get("best") or {}
    measurements = {label: display_measurement(best.get(field), 3) for field, label in (
        ("edge_similarity", "Edge similarity"), ("structural_similarity", "Structural similarity"),
        ("orientation_similarity", "Orientation similarity"), ("score", "Classical match score"),
    )}
    _evidence("Local comparison measurements", measurements)
    with st.expander("Advanced evidence"):
        st.json({label: row.get(key) if row.get(key) is not None else "Unavailable"
                 for label, key in (
                     ("Expected geometry", "expected_geometry"), ("Observed candidate", "observed_geometry"),
                     ("Occupancy diagnostic", "occupancy_evidence"), ("Component identity evidence", "component_identity_evidence"),
                     ("Localization and ambiguity", "localization"), ("Image validity", "image_validity"),
                     ("Evidence provenance", "evidence_provenance"), ("Reference-assisted evidence", "reference_assisted_evidence"),
                 )}, expanded=1)


def evaluation(repository):
    st.header("Evaluation and benchmarking")
    st.info("Development examples were used during implementation. Independent generalization remains unmeasured.")
    documents, notices = repository.evaluation()
    for notice in notices:
        st.warning(notice)
    if summary := documents.get("evaluation_summary.json"):
        st.caption(f"{summary.get('reviewed_classifications', 'Unavailable')} reviewed classifications · "
                   f"{summary.get('verified_localization_centers', 'Unavailable')} verified localization sites")
    if localization := documents.get("localization_comparison.json"):
        st.subheader("Automatic localization")
        pairs = {row["candidate_method"]: row for row in localization["paired_comparisons"]
                 if row["baseline_method"] == "identity"}
        st.dataframe([{
            "Method": {"classical_cv": "Classical CV", "dinov2_448": "DINOv2 448"}.get(
                name, name.replace("_", " ").title()),
            "Verified coverage": f"{stats['count']}/{stats['verified_denominator']}",
            "Mean (px)": display_measurement(stats["mean_px"]),
            "Median (px)": display_measurement(stats["median_px"]),
            "Maximum (px)": display_measurement(stats["maximum_px"]),
            "Paired sites vs identity": str(pairs[name]["paired_count"]) if name in pairs else "—",
            "Paired improvement (%)": display_measurement(pairs.get(name, {}).get("mean_improvement_percent")),
        } for name, stats in localization["automatic_summary"].items()], hide_index=True, width="stretch")
        _evidence("Per-site estimates and paired comparisons", {
            "Automatic estimates": localization["automatic_per_case"],
            "Paired comparisons": localization["paired_comparisons"],
        })
        _evidence("Human-center diagnostics", localization.get("human_center_oracle_diagnostics"))
        st.caption("Verified bounding-box IoU is unavailable. Pairwise improvements use shared sites.")
    if recognition := documents.get("recognition_evaluation.json"):
        st.subheader("Reviewed recognition")
        identity = recognition["component_identity"]
        occupancy = recognition["occupancy_diagnostic"]
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.markdown("**Component identity**")
                st.metric("Definitive coverage",
                          f"{identity['definitive_calls_on_definitive_labels']}/{identity['reviewed_definitive']}")
                st.write(f"{identity['abstentions']} abstentions on definitive reviews")
                st.caption(f"Committed FP {identity['false_positives']} · FN {identity['false_negatives']}")
                for metric in ("accuracy", "precision", "recall"):
                    st.write(f"Decided-only {metric} · {display_measurement(identity.get(f'decided_only_{metric}'))}")
        with right:
            with st.container(border=True):
                st.markdown("**Occupancy diagnostic**")
                st.metric("Agreement with definitive review proxies",
                          f"{occupancy['correct_definitive']}/{occupancy['reviewed_definitive']}")
                st.write(f"{occupancy['abstentions']} abstentions")
                st.caption("The review proxy concerns site occupancy. Component identity is evaluated separately.")
    if performance := documents.get("performance_benchmark.json"):
        st.subheader("CPU benchmark")
        rollup = performance["rollup"]
        columns = st.columns(3)
        columns[0].metric("Median end-to-end (s)", display_measurement(rollup["measured_median_seconds"]))
        peak = rollup["max_peak_working_set_bytes"]
        columns[1].metric("Peak subprocess (MiB)", display_measurement(peak / 2**20 if peak is not None else None))
        columns[2].metric("Measured repetitions", rollup["measured_repetitions"])
        st.dataframe([{
            "Stage": name.replace("_", " ").title(),
            "Initial (s)": display_measurement(stats["initial_seconds"]),
            "Measured median (s)": display_measurement(stats["measured_median_seconds"]),
        } for name, stats in rollup["stage_runtime"].items()], hide_index=True, width="stretch")
        st.caption(performance["scope"])
        st.caption(performance["cache_conditions"])
        if performance.get("runs"):
            _evidence("Reused preparation inputs", performance["runs"][0]["reused_inputs_sha256"])
    if experimental := documents.get("experimental_comparison.json"):
        st.subheader("Saved experiments")
        st.caption(experimental["comparison_policy"])
        st.dataframe([{
            "Experiment": row["experiment"], "Task": row["task"],
            "Sample": f"{row['sample_size']} {row['sample_unit']}" if row["sample_size"] is not None else "Unavailable",
            "Conditions": row["conditions"],
        } for row in experimental["experiments"]], hide_index=True, width="stretch")
        _evidence("Experimental measurements and provenance", experimental["experiments"])
    if summary := documents.get("benchmark_summary.md"):
        with st.expander("Saved benchmark summary"):
            st.code(summary, language="markdown", wrap_lines=True)


def downloads(repository, entry, report, *, evaluation_repository=None):
    st.header("Downloads")
    files = [
        ("Case JSON report", REPORTS / entry["report_path"], "application/json"),
        ("Aggregate dataset report", REPORTS / "dataset_report.json", "application/json"),
        ("Inspection summary", REPORTS / "inspection_summary.md", "text/markdown"),
        ("Evaluation summary", EVALUATION / "evaluation_summary.json", "application/json"),
        ("Benchmark summary", EVALUATION / "benchmark_summary.md", "text/markdown"),
        ("Annotated CAD", (_reference(report, "cad", True) or {}).get("path"), "image/png"),
        ("Annotated photograph", (_reference(report, "photo", True) or {}).get("path"), "image/png"),
    ]
    for index, (label, relative, mime) in enumerate(files):
        try:
            if relative is None:
                raise ArtifactError(f"{label} has no saved artifact reference.")
            source = evaluation_repository if index in (3, 4) and evaluation_repository else repository
            _download(label, source.existing(relative), mime, f"download_{index}")
        except ArtifactError as error:
            st.warning(str(error))
