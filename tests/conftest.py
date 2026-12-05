import json

import numpy as np
from PIL import Image
import pytest


@pytest.fixture
def dataset_files(tmp_path):
    root = tmp_path / "raw"
    root.mkdir()
    Image.new("RGBA", (3, 2), (17, 21, 12, 255)).save(root / "real.png")
    Image.new("RGB", (3, 2)).save(root / "cad.png")
    Image.new("RGBA", (3, 2), (17, 21, 12, 100)).save(root / "variant.png")
    mask = np.zeros((2, 3, 3), dtype=np.uint8)
    mask[0, :2, 0] = 9
    Image.fromarray(mask).save(root / "mask.bmp")
    components = {"mask.bmp": [
        {"NodeId": 0, "Name": "cover", "StencilValue": 9},
        {"NodeId": 0, "Name": "bolt", "StencilValue": 250},
    ]}
    mapping = root / "map.json"
    mapping.write_text(json.dumps(components), encoding="utf-8")
    document = {
        "version": 1, "dataset_root": "raw",
        "assemblies": [{
            "id": "sample", "real": "real.png", "cad": "cad.png",
            "mask": "mask.bmp", "mapping": "map.json",
        }],
        "photo_variants": [{
            "id": "variant", "photo": "variant.png",
            "assembly_id": "sample", "association_evidence": "Synthetic fixture",
        }],
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(document), encoding="utf-8")
    return root, manifest, document, mapping, components
