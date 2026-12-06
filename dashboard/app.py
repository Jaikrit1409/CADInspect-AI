"""Local CADInspect AI dashboard."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.artifacts import ArtifactError, EVALUATION, EVALUATION_FILES, Repository
from dashboard import views


SECTIONS = ("Overview", "Visual inspection", "Components", "Evaluation", "Downloads")


def _available(repository, relative):
    if not relative:
        return False
    try:
        repository.existing(relative)
    except ArtifactError:
        return False
    return True


def _availability(repository, report):
    visual = report["visualization_artifacts"] if report else {}
    image_names = ("annotated_cad.png", "annotated_photo.png", "cad_legend.png", "photo_legend.png")
    images = sum(_available(repository, (visual.get(name) or {}).get("path")) for name in image_names)
    evaluation_files = sum(_available(repository, EVALUATION / name) for name in EVALUATION_FILES)
    with st.sidebar:
        st.divider()
        st.markdown("**Saved artifacts**")
        st.caption(f"Case report · {'Available' if report else 'Unavailable'}")
        st.caption(f"Visualization · {images}/{len(image_names)} files available")
        st.caption(f"Evaluation · {evaluation_files}/{len(EVALUATION_FILES)} files available")


def main(root=ROOT):
    st.set_page_config(page_title="CADInspect AI", page_icon="◈", layout="wide",
                       initial_sidebar_state="expanded")
    repository = Repository(Path(root).resolve())
    st.title("CADInspect AI")
    st.sidebar.markdown("### Inspection workspace")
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
    st.sidebar.caption("Inspection mode · Read-only saved results")
    _availability(repository, report)

    try:
        if section == "Evaluation":
            views.evaluation(repository)
        elif report is None:
            st.info("Restore the Step 9 dataset report and case JSON files to browse inspections.")
        elif section == "Overview":
            views.overview(repository, report)
        elif section == "Visual inspection":
            views.visual_workspace(repository, report)
        elif section == "Components":
            views.components(repository, report)
        else:
            views.downloads(repository, entry, report)
    except (ArtifactError, KeyError, TypeError, ValueError, AttributeError) as error:
        st.error("This section contains unreadable or incompatible saved data. Check the corresponding "
                 "Step 8–10 assets and reload the dashboard.")
        with st.expander("Artifact error details"):
            st.code(str(error))


if __name__ == "__main__":
    main()
