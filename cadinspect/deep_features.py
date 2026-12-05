"""Optional offline DINOv2-S/14 features. Core execution never imports PyTorch."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image


PATCH = 14
MEAN = np.array([.485, .456, .406], dtype=np.float32)
STD = np.array([.229, .224, .225], dtype=np.float32)


@dataclass(frozen=True)
class FeatureConfig:
    max_side: int = 336
    minimum_alpha: int = 255
    min_patch_validity: float = .80
    min_patch_occupancy: float = .10

    def __post_init__(self):
        if (self.max_side < PATCH or not 1 <= self.minimum_alpha <= 255
                or not 0 < self.min_patch_validity <= 1 or not 0 < self.min_patch_occupancy <= 1):
            raise ValueError("Invalid deep feature preprocessing configuration")


@dataclass(frozen=True)
class PreparedCrop:
    pixels: np.ndarray
    patch_valid: np.ndarray
    target_weights: np.ndarray
    scale_xy: tuple[float, float]


@dataclass(frozen=True)
class Embeddings:
    global_crop: np.ndarray
    patches: np.ndarray
    patch_valid: np.ndarray
    target_weights: np.ndarray
    scale_xy: tuple[float, float]

    def masked_global(self) -> np.ndarray | None:
        if not self.target_weights.any():
            return None
        result = np.einsum("hwd,hw->d", self.patches, self.target_weights)
        return unit_vectors(result) if np.linalg.norm(result) > 1e-8 else None


@dataclass(frozen=True)
class PatchMatch:
    offset_xy_patches: tuple[int, int]
    similarity: float
    valid_target_fraction: float
    comparable_patches: int
    ambiguous: bool


def unit_vectors(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    norm = np.linalg.norm(values, axis=-1, keepdims=True)
    return np.divide(values, norm, out=np.zeros_like(values), where=norm > 1e-8)


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float | None:
    if a is None or b is None:
        return None
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Cosine similarity requires equal-length vectors")
    if not np.any(a) or not np.any(b):
        return None
    return float(np.clip(unit_vectors(a) @ unit_vectors(b), -1, 1))


def prepare_crop(rgb: np.ndarray, target: np.ndarray | None = None,
                 valid: np.ndarray | None = None, config: FeatureConfig = FeatureConfig(),
                 *, scale: float | None = None) -> PreparedCrop:
    """Keep aspect ratio and native detail, padding bottom/right to the patch lattice."""
    if (rgb.ndim != 3 or rgb.shape[2] not in (3, 4) or rgb.dtype != np.uint8
            or min(rgb.shape[:2]) == 0):
        raise ValueError("Expected a nonempty uint8 RGB or RGBA crop")
    h, w = rgb.shape[:2]
    validity = np.ones((h, w), dtype=bool) if valid is None else np.asarray(valid, dtype=bool).copy()
    if validity.shape != (h, w) or target is not None and target.shape != (h, w):
        raise ValueError("Expected masks on the native crop grid")
    if rgb.shape[2] == 4:
        validity &= rgb[:, :, 3] >= config.minimum_alpha
    support = validity if target is None else validity & target.astype(bool, copy=False)
    common_scale = 1. if scale is None else scale
    if not math.isfinite(common_scale) or not 0 < common_scale <= 1:
        raise ValueError("Shared scale must be finite and in (0, 1]")
    factor = min(common_scale, config.max_side/max(h, w))
    size = max(1, round(w*factor)), max(1, round(h*factor))
    sw, sh = size
    patch_width, patch_height = math.ceil(sw/PATCH), math.ceil(sh/PATCH)
    ph, pw = patch_height*PATCH, patch_width*PATCH
    source = np.where(validity[:, :, None], rgb[:, :, :3], np.rint(255*MEAN).astype(np.uint8))
    resized = np.asarray(Image.fromarray(source).resize(size, Image.Resampling.LANCZOS))
    pixels = np.zeros((ph, pw, 3), dtype=np.float32)
    pixels[:sh, :sw] = (resized/255. - MEAN) / STD

    def occupancy(mask):
        encoded = Image.fromarray(mask.astype(np.uint8)*255).resize(size, Image.Resampling.BOX)
        canvas = np.zeros((ph, pw), dtype=np.float32)
        canvas[:sh, :sw] = np.asarray(encoded)/255.
        return canvas.reshape(patch_height, PATCH, patch_width, PATCH).mean(axis=(1,3))

    patch_valid = occupancy(validity) >= config.min_patch_validity
    observed = occupancy(support)
    weights = np.where(patch_valid & (observed >= config.min_patch_occupancy), observed, 0)
    return PreparedCrop(pixels, patch_valid, weights, (sw/w, sh/h))


def bounded_spatial_match(reference: Embeddings, search: Embeddings, anchor_xy: tuple[int, int],
                          radius_patches: int, min_patches: int = 3,
                          min_valid_fraction: float = .85, ambiguity_gap: float = .03) -> PatchMatch | None:
    """Search translated masked patches on a shared image scale, returning evidence only."""
    if (radius_patches < 0 or min_patches < 1 or not 0 < min_valid_fraction <= 1
            or not 0 <= ambiguity_gap <= 2):
        raise ValueError("Invalid bounded patch search settings")
    if not np.allclose(reference.scale_xy, search.scale_xy, rtol=.035, atol=.002):
        raise ValueError("Reference and search embeddings require matching physical patch scales")
    y, x = np.nonzero(reference.target_weights)
    if len(x) < min_patches:
        return None
    weights = reference.target_weights[y, x]
    source = reference.patches[y, x]
    height, width = search.patch_valid.shape
    ox, oy = anchor_xy
    candidates = []
    for dy in range(-radius_patches, radius_patches+1):
        for dx in range(-radius_patches, radius_patches+1):
            cx, cy = x+ox+dx, y+oy+dy
            inside = np.flatnonzero((cx >= 0) & (cx < width) & (cy >= 0) & (cy < height))
            keep = inside[search.patch_valid[cy[inside], cx[inside]]]
            fraction = float(weights[keep].sum()/weights.sum())
            if len(keep) < min_patches or fraction < min_valid_fraction:
                continue
            cosine = np.sum(source[keep]*search.patches[cy[keep], cx[keep]], axis=-1)
            score = float(np.clip(np.average(cosine, weights=weights[keep]), -1, 1))
            candidates.append((score, dx, dy, fraction, len(keep)))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (-item[0], math.hypot(item[1], item[2]), item[1:3]))
    score, dx, dy, fraction, comparable = candidates[0]
    ambiguous = any(score-other[0] <= ambiguity_gap and math.hypot(dx-other[1], dy-other[2]) >= 2
                    for other in candidates[1:])
    return PatchMatch((dx, dy), score, fraction, comparable, ambiguous)


class DinoV2:
    """Load reviewed local source and digest-verified weights once, without downloads."""

    def __init__(self, source: Path, weights: Path, source_revision: str, expected_sha256: str,
                 *, device: str = "cpu", config: FeatureConfig = FeatureConfig()):
        if not re.fullmatch(r"[0-9a-f]{40}", source_revision):
            raise ValueError("A pinned upstream source commit is required")
        if not (source/"hubconf.py").is_file() or not weights.is_file():
            raise ValueError("Local DINOv2 source and checkpoint files are required")
        try:
            version = subprocess.check_output(
                ["git", "-C", str(source), "rev-parse", "HEAD"], text=True, timeout=10).strip()
            changes = subprocess.check_output(
                ["git", "-C", str(source), "status", "--porcelain", "--untracked-files=all"],
                text=True, timeout=10).strip()
        except (OSError, subprocess.SubprocessError) as error:
            raise ValueError("DINOv2 source must be a local checkout of the approved revision") from error
        if version != source_revision or changes:
            raise ValueError("DINOv2 source checkout differs from the clean approved revision")
        with weights.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected_sha256:
            raise ValueError("DINOv2 checkpoint digest does not match the approved artifact")
        try:
            import torch
        except ImportError as error:
            raise RuntimeError("Use the optional PyTorch environment for DINOv2") from error
        if device not in {"cpu", "cuda"} or device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Requested PyTorch device is unavailable")
        model = torch.hub.load(str(source.resolve()), "dinov2_vits14", source="local", pretrained=False)
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        self.model = model.to(device).eval()
        self.torch, self.device, self.config = torch, device, config
        self.metadata = {"model": "dinov2_vits14", "source_revision": source_revision,
                         "checkpoint_sha256": digest, "settings": asdict(config), "preprocessing_version": 1,
                         "torch_version": str(torch.__version__), "device": device}

    def encode(self, crop: PreparedCrop) -> Embeddings:
        torch = self.torch
        pixels = torch.from_numpy(crop.pixels).permute(2, 0, 1)[None].to(self.device)
        with torch.inference_mode():
            features = self.model.forward_features(pixels)
            cls = features["x_norm_clstoken"][0].float().cpu().numpy()
            tokens = features["x_norm_patchtokens"][0].float().cpu().numpy()
        patches = unit_vectors(tokens.reshape(*crop.patch_valid.shape, -1))
        return Embeddings(unit_vectors(cls), patches, crop.patch_valid, crop.target_weights, crop.scale_xy)

    def reference(self, crop: PreparedCrop, cache: Path) -> Embeddings:
        digest = hashlib.sha256(json.dumps(self.metadata, sort_keys=True).encode())
        for array in (crop.pixels, crop.patch_valid, crop.target_weights):
            digest.update(str((array.shape, array.dtype)).encode())
            digest.update(array.tobytes())
        digest.update(repr(crop.scale_xy).encode())
        cache.mkdir(parents=True, exist_ok=True)
        path = cache/f"{digest.hexdigest()}.npz"
        if path.is_file():
            try:
                with np.load(path, allow_pickle=False) as data:
                    return Embeddings(data["global_crop"], data["patches"], crop.patch_valid,
                                      crop.target_weights, crop.scale_xy)
            except (OSError, ValueError, KeyError):
                pass
        result = self.encode(crop)
        with NamedTemporaryFile(dir=cache, delete=False) as staged:
            temporary = Path(staged.name)
            try:
                np.savez(staged, global_crop=result.global_crop, patches=result.patches)
            except BaseException:
                staged.close()
                temporary.unlink(missing_ok=True)
                raise
        try:
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return result
