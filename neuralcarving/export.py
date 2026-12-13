"""Public GLB alpha policy without rebaking geometry or texture payloads."""
from pathlib import Path
import shutil

from neuralcarving.alpha import derive, unpack
from neuralcarving.artifacts import sha, write_json


def export_glb(source, destination, *, alpha_mode="OPAQUE"):
    """Export a new public artifact; BLEND selects the historical render policy.

    Only material alphaMode changes. Texture alpha channels and all binary chunks
    remain untouched. An already matching source is copied byte for byte.
    """
    if alpha_mode not in ("OPAQUE", "BLEND"):
        raise ValueError("alpha_mode must be OPAQUE or BLEND")
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Public export must preserve its source artifact")
    if destination.exists():
        raise FileExistsError(destination)
    document, _, chunks, source_hash = unpack(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if all(
        m.get("alphaMode", "OPAQUE") == alpha_mode
        for m in document.get("materials", [])
    ):
        shutil.copyfile(source, destination)
        result = dict(
            source=str(source),
            source_sha256=source_hash,
            path=str(destination),
            sha256=sha(destination),
            changes=[],
            geometry_and_textures_byte_identical=True,
        )
    else:
        result = derive(source, destination, alpha_mode)
    checked, _, checked_chunks, _ = unpack(destination)
    assert checked_chunks[1:] == chunks[1:]
    assert all(
        m.get("alphaMode", "OPAQUE") == alpha_mode for m in checked.get("materials", [])
    )
    result["alpha_mode"] = alpha_mode
    write_json(destination.with_suffix(".json"), result)
    return result
