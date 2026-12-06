"""Read-only access to saved inspection artifacts and native image crops."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from PIL import Image

from cadinspect.config import relative_path, resolve_input
from cadinspect.inspection_reporting import validate_case_report


REPORTS = Path("outputs/step9")
EVALUATION = Path("outputs/step10")
EVALUATION_FILES = (
    "evaluation_summary.json", "localization_comparison.json", "recognition_evaluation.json",
    "experimental_comparison.json", "performance_benchmark.json", "benchmark_summary.md",
)


class ArtifactError(ValueError):
    """An artifact is inaccessible or violates its saved contract."""


def _json(path: Path) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Cannot read {path.name}. Check that the saved artifact exists and contains valid JSON.") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"{path.name} must contain a JSON object.")
    return value


@dataclass(frozen=True)
class Repository:
    root: Path

    def path(self, value: str | Path) -> Path:
        try:
            return resolve_input(self.root, relative_path(Path(value).as_posix(), "Artifact path"))
        except (TypeError, ValueError, OSError) as error:
            raise ArtifactError("An artifact path is invalid or outside this workspace.") from error

    def existing(self, value: str | Path) -> Path:
        path = self.path(value)
        if not path.is_file():
            raise ArtifactError(f"{path.name} is unavailable. Restore the saved artifact in its original folder.")
        return path

    def dataset(self) -> dict:
        document = _json(self.path(REPORTS / "dataset_report.json"))
        if type(document.get("schema_version")) is not int or document["schema_version"] != 1:
            raise ArtifactError("Unsupported dataset report schema. Restore a Step 9 version 1 report.")
        cases = document.get("cases")
        if not isinstance(cases, list) or not cases:
            raise ArtifactError("The dataset report contains no inspection cases.")
        identifiers = set()
        for case in cases:
            if (not isinstance(case, dict) or not isinstance(case.get("case_id"), str)
                    or not case["case_id"] or case["case_id"] in identifiers
                    or not isinstance(case.get("report_path"), str)):
                raise ArtifactError("The dataset report contains an invalid or duplicate case entry.")
            identifiers.add(case["case_id"])
            try:
                relative_path(case["report_path"], "Case report path")
            except ValueError as error:
                raise ArtifactError("The dataset contains an invalid relative case report path.") from error
        return document

    def case_path(self, entry: dict) -> Path:
        return self.existing(REPORTS / entry["report_path"])

    def case(self, entry: dict) -> dict:
        report = _json(self.case_path(entry))
        if type(report.get("schema_version")) is not int or report["schema_version"] != 1:
            raise ArtifactError("Unsupported case report schema. Restore a Step 9 version 1 report.")
        try:
            validate_case_report(report)
            for field in ("case_id", "component_count", "status_counts", "overall_conclusion"):
                if report[field] != entry[field]:
                    raise ValueError(f"{field} disagrees with the dataset report")
            for role in ("cad", "photo"):
                source = report["sources"][role]
                self.path(source["path"])
                dimensions = source["dimensions_wh"]
                if len(dimensions) != 2 or any(type(value) is not int or value <= 0 for value in dimensions):
                    raise ValueError(f"Invalid {role} dimensions")
            if not isinstance(report["visualization_artifacts"], dict):
                raise ValueError("Invalid visualization references")
            for row in report["component_results"]:
                if not isinstance(row["component_name"], str) or not isinstance(row["decision_rationale"], str):
                    raise ValueError("Invalid component name or rationale")
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise ArtifactError(f"Invalid case report for {entry['case_id']}. Check the Step 9 report and its dataset entry.") from error
        return report

    def evaluation(self) -> tuple[dict[str, Any], list[str]]:
        documents = {}
        notices = []
        for name in EVALUATION_FILES:
            try:
                path = self.existing(EVALUATION / name)
                if path.suffix == ".md":
                    documents[name] = path.read_text(encoding="utf-8")
                else:
                    value = _json(path)
                    if type(value.get("schema_version")) is not int or value["schema_version"] != 1:
                        raise ArtifactError(f"Unsupported schema version in {name}. Restore the Step 10 version 1 artifact.")
                    documents[name] = value
            except (ArtifactError, OSError, UnicodeError) as error:
                notices.append(str(error))
        return documents, notices

    def image(self, reference: dict) -> Path:
        if not isinstance(reference, dict) or not reference.get("path"):
            raise ArtifactError("The report has no reference for this image.")
        path = self.existing(reference["path"])
        try:
            with Image.open(path) as image:
                if tuple(reference["dimensions_wh"]) != image.size:
                    raise ArtifactError(f"{path.name} dimensions disagree with the report.")
                image.verify()
        except (OSError, KeyError, TypeError) as error:
            raise ArtifactError(f"{path.name} cannot be opened. Restore the saved image.") from error
        return path


def components_matching(rows, query="", statuses=(), families=()):
    needle = query.strip().casefold()
    return [
        row for row in rows
        if (not statuses or row["final_status"] in statuses)
        and (not families or (row.get("component_family") or "Unavailable") in families)
        and (not needle or needle in f"{row['component_id']} {row['component_name']} {row['stencil_value']}".casefold())
    ]


def expected_box(component, role):
    geometry = component.get("expected_geometry") or {}
    if not (geometry.get("cad_stencil") or {}).get("area_px"):
        return None
    if role == "cad":
        return geometry["cad_stencil"].get("bbox")
    return (geometry.get("photo_projection") or {}).get("bbox_xyxy_exclusive")


def crop_component(path: Path, *, box=None, center=None, padding=24) -> Image.Image | None:
    """Crop native pixels in memory, retaining mode and alpha."""
    if box is None and center is None:
        return None
    try:
        with Image.open(path) as image:
            if box is None:
                x, y = map(round, center)
                box = (x - 40, y - 40, x + 41, y + 41)
            left, top, right, bottom = map(int, box)
            if left >= right or top >= bottom or right <= 0 or bottom <= 0 or left >= image.width or top >= image.height:
                return None
            bounds = (max(0, left - padding), max(0, top - padding),
                      min(image.width, right + padding), min(image.height, bottom + padding))
            return image.crop(bounds)
    except (OSError, TypeError, ValueError, OverflowError) as error:
        raise ArtifactError(f"Cannot crop {path.name}. Check the saved image and component geometry.") from error


def display_measurement(value, digits=2):
    return "Unavailable" if value is None else f"{value:.{digits}f}"


def download_contents(path: Path) -> bytes:
    return path.read_bytes()
