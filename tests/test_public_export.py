"""Redistributable analytic GLB verifies alpha policy without private assets."""
import json
import struct

import pytest
from neuralcarving.alpha import unpack
from neuralcarving.export import export_glb


def test_public_default_preserves_binary_and_historical_copy(tmp_path):
    document = {
        "asset": {"version": "2.0"},
        "materials": [{"alphaMode": "BLEND", "doubleSided": True}],
        "extras": {"fixture": "analytic"},
    }
    raw = json.dumps(document).encode()
    raw += b" " * (-len(raw) % 4)
    binary = bytes(range(256))
    chunks = (
        struct.pack("<II", len(raw), 0x4E4F534A)
        + raw
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )
    blob = struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks
    source = tmp_path / "source.glb"
    source.write_bytes(blob)
    opaque, historical = tmp_path / "opaque.glb", tmp_path / "historical.glb"
    export_glb(source, opaque)
    checked, payload, _, _ = unpack(opaque)
    assert checked["materials"][0].pop("alphaMode") == "OPAQUE"
    document["materials"][0].pop("alphaMode")
    assert checked == document and payload == binary
    export_glb(source, historical, alpha_mode="BLEND")
    assert historical.read_bytes() == blob == source.read_bytes()
    with pytest.raises(FileExistsError):
        export_glb(source, opaque)
    with pytest.raises(ValueError):
        export_glb(source, source)
    with pytest.raises(ValueError):
        export_glb(source, tmp_path / "invalid.glb", alpha_mode="MASK")
