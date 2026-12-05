"""Load configured assets on demand and validate them one image at a time."""

from pathlib import Path

import numpy as np

from .config import DatasetManifest, load_manifest, read_json, require_fields, resolve_input
from .image_io import load_image, load_mask
from .schemas import AssemblySample, ComponentDefinition, DatasetValidationResult, PhotoVariant
from .schemas import SampleValidation


def load_components(path: Path, mask_filename: str, override: str | None = None
                    ) -> tuple[ComponentDefinition, ...]:
    document = read_json(path)
    key = override if override is not None else mask_filename
    if not isinstance(document, dict) or set(document) != {key}:
        raise ValueError(f"{path}: expected exactly one mapping for {key!r}; found {document.keys() if isinstance(document, dict) else type(document).__name__}")

    rows = document[key]
    if not isinstance(rows, list) or not rows:
        raise ValueError(f"{path}: {key!r} must map to a nonempty component array")
    components = []
    names = set()
    ids = set()
    for index, row in enumerate(rows):
        try:
            require_fields(row, ("NodeId", "Name", "StencilValue"))
            component = ComponentDefinition(row["NodeId"], row["Name"], row["StencilValue"])
            if component.stencil_value in ids:
                raise ValueError(f"duplicate stencil ID {component.stencil_value}")
            if component.name in names:
                raise ValueError(f"duplicate component name {component.name!r}")
        except ValueError as error:
            raise ValueError(f"{path}, component {index}: {error}") from error
        components.append(component)
        ids.add(component.stencil_value)
        names.add(component.name)
    return tuple(components)


class Dataset:
    def __init__(self, manifest: DatasetManifest):
        self.manifest = manifest

    @classmethod
    def from_manifest(cls, path: Path, dataset_root: Path | None = None) -> "Dataset":
        return cls(load_manifest(path, dataset_root))

    def load_components(self, sample: AssemblySample) -> tuple[ComponentDefinition, ...]:
        path = resolve_input(self.manifest.root, sample.mapping)
        return load_components(path, sample.mask.name, sample.mask_reference_override)

    def load_sample_image(self, sample: AssemblySample, role: str):
        """Load only the requested real, CAD or mask image."""
        if role not in {"real", "cad", "mask"}:
            raise ValueError(f"Unknown sample image role {role!r}")
        path = resolve_input(self.manifest.root, getattr(sample, role))
        return load_mask(path) if role == "mask" else load_image(path)

    def load_variant_image(self, variant: PhotoVariant):
        return load_image(resolve_input(self.manifest.root, variant.photo))

    def validate_sample(self, sample: AssemblySample) -> SampleValidation:
        result = SampleValidation(sample.id, "assembly")
        try:
            result.components = self.load_components(sample)
            if sample.mask_reference_override is not None:
                result.warnings.append(
                    f"Explicit mask reference override {sample.mask_reference_override!r} "
                    f"-> {sample.mask.name!r}. {sample.override_reason}"
                )
        except ValueError as error:
            result.errors.append(f"mapping: {error}")

        for role in ("real", "cad", "mask"):
            try:
                pixels, result.images[role] = self.load_sample_image(sample, role)
                if role == "mask":
                    counts = np.bincount(pixels[:, :, 0].ravel(), minlength=256)
                    result.mask_pixel_counts = {
                        value: int(count) for value, count in enumerate(counts) if count
                    }
                del pixels
            except ValueError as error:
                result.errors.append(f"{role}: {error}")

        images = result.images
        if {"cad", "mask"} <= images.keys() and images["cad"].size != images["mask"].size:
            result.errors.append(
                f"CAD/mask dimension mismatch: {images['cad'].size} vs {images['mask'].size}"
            )
        if {"real", "cad"} <= images.keys() and images["real"].size != images["cad"].size:
            result.warnings.append(
                f"Real/CAD dimensions differ: {images['real'].size} vs {images['cad'].size}"
            )
        if result.components and "mask" in images:
            defined_ids = {part.stencil_value for part in result.components}
            observed_ids = result.mask_pixel_counts.keys()
            result.zero_area_ids = sorted(defined_ids - observed_ids)
            result.unmapped_non_background_ids = sorted(observed_ids - defined_ids - {0})
            if result.zero_area_ids:
                result.warnings.append(f"Zero-area stencil IDs: {result.zero_area_ids}")
            if result.unmapped_non_background_ids:
                result.errors.append(
                    f"Unmapped non-background stencil IDs: {result.unmapped_non_background_ids}"
                )
        return result

    def validate_variant(self, variant: PhotoVariant) -> SampleValidation:
        result = SampleValidation(variant.id, "photo_variant")
        if variant.assembly_id is None:
            result.warnings.append("Assembly association is unresolved")
        try:
            _, metadata = self.load_variant_image(variant)
            result.images["photo"] = metadata
            if metadata.alpha_range is not None and metadata.alpha_range[0] < 255:
                result.warnings.append(f"Photo contains non-opaque pixels: {metadata.alpha_range}")
        except ValueError as error:
            result.errors.append(f"photo: {error}")
        return result

    def validate(self) -> DatasetValidationResult:
        return DatasetValidationResult(
            assemblies=[self.validate_sample(sample) for sample in self.manifest.assemblies],
            variants=[self.validate_variant(photo) for photo in self.manifest.variants],
        )
