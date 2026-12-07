"""Local CADInspect AI dashboard."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.artifacts import ArtifactError, EVALUATION, EVALUATION_FILES, Repository
from cadinspect.pipeline_runner import RUNS, discover_runs
from dashboard import execution, views, reference_views


SECTIONS = ("Overview", "Visual inspection", "Components", "Evaluation", "Downloads", "Run inspection")


def _available(repository, relative):
    if not relative:
        return False
    try:
        repository.existing(relative)
    except ArtifactError:
        return False
    return True


def _availability(repository, report, checkpoint):
    visual = report["visualization_artifacts"] if report else {}
    image_names = ("annotated_cad.png", "annotated_photo.png", "cad_legend.png", "photo_legend.png")
    images = sum(_available(repository, (visual.get(name) or {}).get("path")) for name in image_names)
    evaluation_files = sum(_available(checkpoint, EVALUATION / name) for name in EVALUATION_FILES)
    with st.sidebar:
        st.divider()
        st.markdown("**Saved artifacts**")
        st.caption(f"Case report · {'Available' if report else 'Unavailable'}")
        st.caption(f"Visualization · {images}/{len(image_names)} files available")
        st.caption(f"Evaluation · {evaluation_files}/{len(EVALUATION_FILES)} files available")


def main(root=ROOT):
    st.set_page_config(page_title="CADInspect AI", page_icon="◈", layout="wide",
                       initial_sidebar_state="expanded")
    root = Path(root).resolve()
    checkpoint = Repository(root)
    st.title("CADInspect AI")
    st.sidebar.markdown("### Inspection workspace")

    mode = st.sidebar.radio(
        "Inspection mode",
        ("CAD-only inspection", "Reference-assisted inspection"),
        key="inspection_mode",
    )

    if mode == "Reference-assisted inspection":
        reference_views.reference_section(root)
        return
    completed = {key: value for key, value in discover_runs(root).items() if value["status"] == "succeeded"}
    source = st.sidebar.selectbox("Results source", ["saved", *completed], key="results_source",
                                  format_func=lambda key: "Saved checkpoint" if key == "saved"
                                  else f"Executed run {key[:12]}")
    repository = checkpoint if source == "saved" else Repository((root / RUNS / source).resolve())
    dataset = report = entry = None
    try:
        dataset = repository.dataset()
    except ArtifactError as error:
        st.warning(str(error))
    if dataset is not None:
        cases = {case["case_id"]: case for case in dataset["cases"]}
        current = st.sidebar.selectbox("Dataset case", cases, key="case_id")
        entry = cases.get(current)
        if entry is not None:
            try:
                report = repository.case(entry)
            except ArtifactError as error:
                st.error(str(error))
    section = st.sidebar.radio("Section", SECTIONS, key="section")
    st.sidebar.caption("Inspection mode · Saved checkpoint" if source == "saved"
                       else f"Inspection mode · Executed run {source[:12]}")
    _availability(repository, report, checkpoint)

    try:
        if section == "Run inspection":
            execution.run_section(root)
        elif section == "Evaluation":
            if source != "saved":
                st.caption("Evaluation below comes from the saved development checkpoint.")
            views.evaluation(checkpoint)
        elif report is None:
            st.info("Restore the Step 9 dataset report and case JSON files to browse inspections.")
        elif section == "Overview":
            views.overview(repository, report)
        elif section == "Visual inspection":
            views.visual_workspace(repository, report)
        elif section == "Components":
            views.components(repository, report)
        else:
            views.downloads(repository, entry, report, evaluation_repository=checkpoint)
    except (ArtifactError, KeyError, TypeError, ValueError, AttributeError) as error:
        st.error("This section contains unreadable or incompatible saved data. Check the corresponding "
                 "Step 8–10 assets and reload the dashboard.")
        with st.expander("Artifact error details"):
            st.code(str(error))


if __name__ == "__main__":
    main()
