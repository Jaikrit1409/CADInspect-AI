"""Read a manifest and resolve its explicit dataset paths."""

from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath, PureWindowsPath

from .schemas import AssemblySample, PhotoVariant


@dataclass(frozen=True)
class DatasetManifest:
    root: Path
    assemblies: tuple[AssemblySample, ...]
    variants: tuple[PhotoVariant, ...]


def read_json(path: Path) -> object:
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key!r}")
            result[key] = value
        return result

    try:
        return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def require_fields(record, required, optional=()):
    if not isinstance(record, dict):
        raise ValueError("expected an object")
    missing = set(required) - record.keys()
    extra = record.keys() - set(required) - set(optional)
    if missing or extra:
        raise ValueError(f"missing fields {sorted(missing)}; unexpected fields {sorted(extra)}")


def nonempty(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def relative_path(value, field):
    value = nonempty(value, field)
    win = PureWindowsPath(value)
    posix = PurePosixPath(value)
    if win.anchor or ":" in value or "\\" in value or not posix.parts or ".." in posix.parts:
        raise ValueError(f"{field} must be a dataset-relative path using forward slashes")
    return Path(value)


def resolve_input(root: Path, path: Path) -> Path:
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{path} resolves outside the dataset root")
    return resolved


def load_manifest(path: Path, dataset_root: Path | None = None) -> DatasetManifest:
    document = read_json(path)
    require_fields(document, ("version", "dataset_root", "assemblies", "photo_variants"))
    if type(document["version"]) is not int or document["version"] != 1:
        raise ValueError("expected manifest version 1")
    configured_root = nonempty(document["dataset_root"], "dataset_root")
    root = dataset_root if dataset_root is not None else path.parent / configured_root
    if not isinstance(document["assemblies"], list) or not document["assemblies"]:
        raise ValueError("assemblies must be a nonempty array")
    if not isinstance(document["photo_variants"], list):
        raise ValueError("photo_variants must be an array")

    assemblies = []
    used_ids = set()
    for index, row in enumerate(document["assemblies"]):
        try:
            roles = ("real", "cad", "mask", "mapping")
            require_fields(row, ("id", *roles), ("mask_reference_override", "override_reason"))
            identifier = nonempty(row["id"], "id")
            if identifier in used_ids:
                raise ValueError(f"duplicate identifier {identifier!r}")
            paths = {role: relative_path(row[role], role) for role in roles}
            override = row.get("mask_reference_override")
            reason = row.get("override_reason")
            if "mask_reference_override" in row or "override_reason" in row:
                reference = relative_path(override, "mask_reference_override")
                if reference.name != override or override == paths["mask"].name:
                    raise ValueError("mask_reference_override must name the mismatched JSON key")
                nonempty(reason, "override_reason")
            assemblies.append(AssemblySample(identifier, **paths,
                                             mask_reference_override=override,
                                             override_reason=reason))
            used_ids.add(identifier)
        except ValueError as error:
            raise ValueError(f"assemblies[{index}]: {error}") from error

    assembly_ids = used_ids.copy()
    variants = []
    for index, row in enumerate(document["photo_variants"]):
        try:
            require_fields(row, ("id", "photo", "assembly_id", "association_evidence"))
            identifier = nonempty(row["id"], "id")
            if identifier in used_ids:
                raise ValueError(f"duplicate identifier {identifier!r}")
            parent = row["assembly_id"]
            evidence = row["association_evidence"]
            if parent is not None:
                if nonempty(parent, "assembly_id") not in assembly_ids:
                    raise ValueError(f"unknown assembly_id {parent!r}")
                nonempty(evidence, "association_evidence")
            elif evidence is not None:
                raise ValueError("unresolved variants must use null association_evidence")
            variants.append(PhotoVariant(identifier, relative_path(row["photo"], "photo"),
                                         parent, evidence))
            used_ids.add(identifier)
        except ValueError as error:
            raise ValueError(f"photo_variants[{index}]: {error}") from error
    return DatasetManifest(root.resolve(), tuple(assemblies), tuple(variants))
