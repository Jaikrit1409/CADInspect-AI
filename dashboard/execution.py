"""Streamlit controls for the supported dataset batch and custom validation."""

import streamlit as st

from cadinspect.pipeline_runner import (
    RUNS, discover_runs, inspect_inputs, run_inspection, validate_custom_inputs,
)
from dashboard.artifacts import ArtifactError, Repository, display_measurement


def _progress(root, manifest, *, show_logs):
    st.subheader(f"Run {manifest['run_id'][:12]}")
    rows = manifest["stages"]
    st.progress(sum(row["status"] == "succeeded" for row in rows) / len(rows))
    st.caption(f"{manifest['status'].capitalize()} · {display_measurement(manifest.get('runtime_seconds'))} s elapsed "
               "at the last completed update")
    st.dataframe([{
        "Stage": row["name"].replace("_", " ").title()
        .replace("Cad", "CAD").replace("Cv", "CV"),
        "Status": row["status"].capitalize(),
        "Seconds": display_measurement(row["runtime_seconds"]),
    } for row in rows], hide_index=True, width="stretch")
    if error := manifest.get("error"):
        st.error(error["message"])
    if manifest["status"] == "succeeded":
        st.success("Reports and annotated images are ready. Select this run under Results source in the sidebar.")
    if show_logs:
        options = [name for row in rows for name in row["logs"]]
        with st.expander("Execution logs"):
            if options:
                selected = st.selectbox("Command log", options, index=len(options) - 1,
                                        key=f"logs_{manifest['run_id']}")
                try:
                    repo = Repository((root / RUNS / manifest["run_id"]).resolve())
                    path = repo.existing(selected)
                    with path.open("rb") as stream:
                        stream.seek(max(0, path.stat().st_size - 24000))
                        detail = stream.read().decode("utf-8", errors="replace")
                    st.code(detail or "The command has not written a log yet.", wrap_lines=True)
                except (OSError, ArtifactError):
                    st.caption("The saved log is unavailable or the command is still starting.")
            else:
                st.caption("The execution has not started a command yet.")


def _custom_validation():
    st.info("Custom validation checks file structure and stencil mappings. Classification requires "
            "compatible registration and preparation for the uploaded images.")
    with st.form("custom_inputs"):
        inputs = {
            role: st.file_uploader(label, type=types, key=f"custom_{role}")
            for role, label, types in (
                ("cad", "CAD image", ["png", "bmp"]), ("photo", "Photograph", ["png", "bmp"]),
                ("stencil", "Stencil image", ["bmp", "png"]), ("mapping", "Component mapping", ["json"]),
            )
        }
        validate = st.form_submit_button("Validate custom inputs")
    if validate:
        try:
            result = validate_custom_inputs({role: (file.name, file.getvalue())
                                             for role, file in inputs.items() if file is not None})
        except (OSError, ValueError, KeyError, TypeError) as error:
            st.error(str(error))
        else:
            st.success("Input validation passed. The uploaded files were validated without classification.")
            st.json(result)


def run_section(root):
    st.header("Run inspection")
    mode = st.radio("Execution mode", ("Supported dataset inspection", "Custom input validation"),
                    horizontal=True, key="execution_mode")
    if mode == "Custom input validation":
        _custom_validation()
        return
    st.write("The supported CPU pipeline processes all five configured photographs and their two CAD assemblies "
             "as one batch. Runs use isolated output folders.")
    st.caption("Reuses the saved review index and five indexed images, automatic local predictions, "
               "and compatible-reference selections. Global, classical, and guarded preparation run again.")
    st.selectbox("Dataset selection", ["Original dataset · 5 cases"], key="execution_dataset")
    if st.button("Validate supported inputs", key="validate_supported"):
        try:
            inputs = inspect_inputs(root)
        except (OSError, ValueError, KeyError, TypeError) as error:
            st.session_state["validated_inputs"] = False
            st.error(str(error))
        else:
            st.session_state["validated_inputs"] = True
            st.success(f"Validated {len(inputs['case_ids'])} cases and their required inputs.")
    elif st.session_state.get("validated_inputs"):
        st.caption("Input validation passed in this session. Inputs are verified again on start.")
    active = (root / RUNS / ".active").is_dir()
    if active:
        st.info("An inspection is running. Refresh this section to check its recorded progress.")
    if st.button("Start inspection", type="primary", key="start_inspection",
                 disabled=active or not st.session_state.get("validated_inputs", False)):
        progress = st.empty()

        def update(manifest):
            with progress.container():
                _progress(root, manifest, show_logs=False)

        try:
            result = run_inspection(root, on_update=update)
        except (OSError, ValueError) as error:
            st.error(str(error))
        else:
            progress.empty()
            _progress(root, result, show_logs=True)
            if result["status"] == "succeeded":
                st.button("Refresh results sources")
        return
    st.button("Refresh run history")
    history = discover_runs(root)
    if history:
        selected = st.selectbox("Run history", history, format_func=lambda key:
                                f"{key[:12]} · {history[key]['status'].capitalize()}")
        if selected:
            _progress(root, history[selected], show_logs=True)
