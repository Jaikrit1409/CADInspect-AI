"""Typed records for dataset configuration, image metadata and validation."""

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class InspectionStatus(StrEnum):
    PRESENT = "PRESENT"
    ABSENT = "ABSENT"
    UNCERTAIN = "UNCERTAIN"
    NOT_ASSESSABLE = "NOT_ASSESSABLE"


@dataclass(frozen=True)
class AssemblySample:
    id: str
    real: Path
    cad: Path
    mask: Path
    mapping: Path
    mask_reference_override: str | None = None
    override_reason: str | None = None


@dataclass(frozen=True)
class PhotoVariant:
    id: str
    photo: Path
    assembly_id: str | None
    association_evidence: str | None


@dataclass(frozen=True)
class ComponentDefinition:
    node_id: int
    name: str
    stencil_value: int

    def __post_init__(self) -> None:
        if type(self.node_id) is not int or self.node_id < 0:
            raise ValueError("NodeId must be a nonnegative integer")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Name must be a nonempty string")
        if type(self.stencil_value) is not int or not 1 <= self.stencil_value <= 255:
            raise ValueError("StencilValue must be an integer in 1–255; 0 is background")


@dataclass(frozen=True)
class ImageMetadata:
    width: int
    height: int
    format: str
    mode: str
    dtype: str
    alpha_range: tuple[int, int] | None = None

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


@dataclass
class SampleValidation:
    id: str
    kind: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    images: dict[str, ImageMetadata] = field(default_factory=dict)
    components: tuple[ComponentDefinition, ...] = ()
    mask_pixel_counts: dict[int, int] = field(default_factory=dict)
    zero_area_ids: list[int] = field(default_factory=list)
    unmapped_non_background_ids: list[int] = field(default_factory=list)


@dataclass
class DatasetValidationResult:
    assemblies: list[SampleValidation] = field(default_factory=list)
    variants: list[SampleValidation] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors and not any(
            result.errors for result in self.assemblies + self.variants
        )
