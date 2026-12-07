"""Experimental reference-assisted inspection dashboard."""

import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from uuid import uuid4

import streamlit as st


VARIANTS = ("TestImage", "TestImage2", "TestImage3")

STATUSES = (
    "SIGNIFICANT_CHANGE",
    "ALIGNMENT_SENSITIVE_CHANGE",
    "LIMITED_CHANGE",
    "NO_CHANGE_DETECTED",
    "INSUFFICIENT_EVIDENCE",
    "NOT_ASSESSABLE",
)


def run_inspection(root, variant, output):
    if variant not in VARIANTS:
        raise ValueError("Unknown dataset variant")

    raw = root / "data/raw/AI_sample_CAD"

    reference = raw / "BG_00.png"
    target = raw / f"BG_00_{variant}.png"
    stencil = raw / "Mask_00_00.bmp"
    mapping = raw / "0000.json"
    cad = raw / "FG_00.png"

    for path in (reference, target, stencil, mapping, cad):
        if not path.is_file():
            raise FileNotFoundError(str(path))

    commands = [
        [
            sys.executable,
            "-m",
            "scripts.reference_inspection",
            "--reference", str(reference),
            "--target", str(target),
            "--stencil", str(stencil),
            "--mapping", str(mapping),
            "--output", str(output),
        ],
        [
            sys.executable,
            "-m",
            "scripts.reference_visualization",
            "--cad", str(cad),
            "--reference", str(reference),
            "--photo", str(target),
            "--stencil", str(stencil),
            "--report", str(output / "inspection.json"),
            "--change", str(output / "change_mask.png"),
            "--output", str(output / "visualization"),
        ],
    ]

    logs = []

    for command in commands:
        result = subprocess.run(
            command,
            cwd=root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180,
            check=False,
        )

        logs.append(result.stdout)
        logs.append(result.stderr)

        if result.returncode != 0:
            raise RuntimeError("\n".join(logs))

    return "\n".join(logs)


def load_report(directory, variant):
    path = directory / "inspection.json"

    report = json.loads(
        path.read_text(encoding="utf-8")
    )

    entry = report["variants"][0]

    if entry["filename"] != f"BG_00_{variant}.png":
        raise ValueError("Report and selected variant differ")

    records = entry["components"]

    if len({row["id"] for row in records}) != len(records):
        raise ValueError("Duplicate component IDs")

    if any(
        row["anomaly_status"] not in STATUSES
        for row in records
    ):
        raise ValueError("Unknown anomaly status")

    return report, records


def show_image(path, caption):
    if path.is_file():
        st.image(str(path), caption=caption)
    else:
        st.info(f"Image unavailable: {path.name}")


def reference_section(root):
    root = Path(root).resolve()

    st.header("Reference-assisted inspection")

    st.warning(
        "Experimental mode. Requires a corresponding "
        "reference photograph. Visual changes do not "
        "confirm physical component absence. "
        "CAD alignment remains provisional."
    )

    variant = st.sidebar.selectbox(
        "Reference dataset variant",
        VARIANTS,
        key="reference_variant",
    )

    saved = (
        root / "outputs/step7f/reference_standalone"
        / variant
    )

    state_key = f"reference_run_{variant}"

    sources = ["Saved experimental results"]

    if state_key in st.session_state:
        sources.append("Latest executed inspection")

    if st.session_state.pop(
        f"reference_select_latest_{variant}", False
    ):
        st.session_state[
            f"reference_source_{variant}"
        ] = "Latest executed inspection"

    source = st.sidebar.radio(
        "Reference results source",
        sources,
        key=f"reference_source_{variant}",
    )

    if st.button(
        "Run reference inspection",
        type="primary",
        key="execute_reference",
    ):
        output = (
            root / "outputs/step7f/reference_runs"
            / uuid4().hex / variant
        )

        try:
            with st.spinner(
                "Comparing images and generating overlays..."
            ):
                logs = run_inspection(
                    root, variant, output
                )

                load_report(output, variant)

            st.session_state[state_key] = str(output)

            st.session_state[
                f"reference_logs_{variant}"
            ] = logs

            st.session_state[
                f"reference_select_latest_{variant}"
            ] = True

        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.TimeoutExpired,
        ) as error:
            st.error(f"Inspection failed: {error}")
            return

        st.rerun()

    directory = saved

    if source == "Latest executed inspection":
        directory = Path(st.session_state[state_key])

    try:
        report, records = load_report(directory, variant)

    except (
        OSError, ValueError, KeyError,
        IndexError, TypeError,
    ) as error:
        st.info("Reference inspection results unavailable.")
        st.caption(str(error))
        return

    counts = Counter(
        row["anomaly_status"] for row in records
    )

    validation = report["input_validation"]

    columns = st.columns(4)

    columns[0].metric("Components", len(records))

    columns[1].metric(
        "Significant changes",
        counts["SIGNIFICANT_CHANGE"],
    )

    columns[2].metric(
        "Alignment-sensitive",
        counts["ALIGNMENT_SENSITIVE_CHANGE"],
    )

    columns[3].metric(
        "Changed pixels",
        f"{validation['changed_pixels']:,}",
    )

    st.caption(
        "Exact photo correspondence: "
        f"{validation['exact_match_fraction']:.2%} | "
        "Translation trials: "
        f"{validation['translation_trials']} | "
        "Invalid pixels: "
        f"{validation['invalid_pixels']:,}"
    )

    visual, components, evaluation, downloads = st.tabs(
        [
            "Visual inspection",
            "Components",
            "Evidence",
            "Downloads",
        ]
    )

    with visual:
        left, right = st.columns(2)

        with left:
            show_image(
                directory / "visualization/cad_legend.png",
                "Expected CAD component locations",
            )

        with right:
            show_image(
                directory / "visualization/photo_legend.png",
                "Measured changes and projected locations",
            )

        with st.expander("Measured change mask"):
            show_image(
                directory / "change_mask.png",
                "Photo-to-photo pixel differences",
            )

    with components:
        selected = st.multiselect(
            "Filter anomaly status",
            STATUSES,
            default=[
                "SIGNIFICANT_CHANGE",
                "ALIGNMENT_SENSITIVE_CHANGE",
            ],
            key="reference_status_filter",
        )

        rows = [
            {
                "ID": row["id"],
                "Component": row["name"],
                "Anomaly": row["anomaly_status"],
                "Presence": row["presence_status"],
                "Identity coverage (%)":
                    row.get("identity_coverage_pct"),
                "Minimum coverage (%)":
                    row.get("min_coverage_pct"),
                "Maximum coverage (%)":
                    row.get("max_coverage_pct"),
            }
            for row in records
            if row["anomaly_status"] in selected
        ]

        st.dataframe(
            rows,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            f"Showing {len(rows)} of {len(records)} records"
        )

    with evaluation:
        st.subheader("Anomaly distribution")

        st.dataframe(
            [
                {"Status": status, "Count": counts[status]}
                for status in STATUSES
            ],
            hide_index=True,
            use_container_width=True,
        )

        st.subheader("Input validation")
        st.json(validation)

        st.info(
            "These are development anomaly measurements, "
            "not independently validated classification "
            "accuracy or physical absence measurements."
        )

        if source == "Latest executed inspection":
            with st.expander("Execution logs"):
                st.code(
                    st.session_state.get(
                        f"reference_logs_{variant}", ""
                    )
                )

    with downloads:
        artifacts = (
            ("inspection.json", "application/json"),
            ("change_mask.png", "image/png"),
            ("visualization/annotated_cad.png", "image/png"),
            ("visualization/annotated_photo.png", "image/png"),
            ("visualization/visualization_manifest.json",
             "application/json"),
        )

        for relative, mime in artifacts:
            path = directory / relative

            if path.is_file():
                st.download_button(
                    label=f"Download {path.name}",
                    data=path.read_bytes(),
                    file_name=f"{variant}_{path.name}",
                    mime=mime,
                    key=f"reference_download_{relative}",
                )
