"""Lossless restricted synthetic GLB → triangle-corner dump (no Blender re-triangulation).

The strict exporter already bakes transforms. Its glTF Y-up arrays are rotated
once to Blender Z-up. UV remains V-up at the kernel; encoded PNG rows remain top
first. No repair, resampling, green flip, or inferred material semantics.
"""

from __future__ import annotations
import argparse
import hashlib
import io
import json
import pickle
from pathlib import Path

import numpy as np
from PIL import Image

SCHEMA = "inherited-uv-corners-v1"
CONVENTION = "gltf-w(1-v)-v1"
ROTATION = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float32)


from data_toolkit.profile_spans import profiled, read_bytes, span

@profiled("inherited_uv_dump.is_strict_glb")
def is_strict_glb(path):
    import struct

    path = Path(path)
    if path.suffix.lower() != ".glb":
        return False
    with span("file.glb_header_read", path=str(path)) as event:
        with path.open("rb") as f:
            header = f.read(20)
            event.update(bytes=len(header), read_calls=1)
            if len(header) != 20 or header[:4] != b"glTF":
                return False
            size = struct.unpack_from("<I", header, 12)[0]
            data = f.read(size)
            event.update(bytes=len(header)+len(data), read_calls=2)
            j = json.loads(data)
    return any(
        m.get("extras", {}).get("uv_policy") in ("inherited", "xatlas_regenerated", "xatlas_triplanar_baked") for m in j.get("meshes", [])
    )


@profiled("inherited_uv_dump.corner_hash")
def corner_hash(dump):
    h = hashlib.sha256()
    for o in dump["objects"]:
        for key in (
            "vertices",
            "faces",
            "normals",
            "uvs",
            "tangents",
            "mat_ids",
            "source_corners",
        ):
            a = np.ascontiguousarray(o[key])
            h.update(key.encode())
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
    for material in dump["materials"]:
        for key, value in sorted(material.items()):
            h.update(key.encode())
            if isinstance(value, dict):
                for field, v in sorted(value.items()):
                    h.update(field.encode())
                    h.update(
                        v
                        if isinstance(v, bytes)
                        else json.dumps(v, sort_keys=True).encode()
                    )
            else:
                h.update(json.dumps(value, sort_keys=True).encode())
    return h.hexdigest()


@profiled("inherited_uv_dump.field_identity")
def field_identity(dump, *, normal_encoding="absolute-ws-v1", resolution=1024):
    """Explicit cache identity; source bytes/frames stay independent of encoding."""
    if normal_encoding not in ("absolute-ws-v1", "ws-perturbation-v1"):
        raise ValueError("unknown normal encoding")
    validate_dump(dump)
    return dict(schema="strict-material-field-v1", normal_encoding=normal_encoding,
                source_sha256=dump["source_sha256"], corner_sha256=dump["corner_sha256"],
                frame_space=dump["frame_space"], tangent_convention=CONVENTION,
                resolution=resolution, sampling_offset=0.0)


@profiled("inherited_uv_dump.glb_to_dump")
def glb_to_dump(path):
    from data_toolkit.synthetic.inherited_uv_glb import (
        unpack,
        accessor,
        active_primitives,
        material_check,
        validate,
    )

    blob = read_bytes(path)
    from data_toolkit.synthetic.strict_uv_policy import policy_for_glb
    policy = policy_for_glb(blob)
    validate(blob, policy=policy)
    j, binary = unpack(blob)
    out = dict(
        schema=SCHEMA,
        uv_policy=policy.get("uv_policy", "inherited"),
        uv_policy_config=policy,
        tangent_convention=CONVENTION,
        frame_space="blender-z-up",
        uv_origin="bottom-left",
        image_origin="top-left",
        normal_map_convention="green-up",
        source_path=str(Path(path).resolve()),
        source_sha256=hashlib.sha256(blob).hexdigest(),
        spatial_transform=ROTATION.tolist(),
        normalization="already-normalized-source",
        objects=[],
        materials=[],
    )

    def texture(info, channels):
        if info is None:
            return None
        tex = j["textures"][info["index"]]
        img = j["images"][tex["source"]]
        if "bufferView" not in img:
            raise ValueError("strict dump requires embedded images")
        view = j["bufferViews"][img["bufferView"]]
        start = view.get("byteOffset", 0)
        data = bytes(binary[start : start + view["byteLength"]])
        with span("dump.image_decode_channel_encode"):
            im = Image.open(io.BytesIO(data)).convert("RGBA")
            a = np.asarray(im)[..., channels]
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, format="PNG")
        sampler = j.get("samplers", [])[tex["sampler"]] if "sampler" in tex else {}
        # The kernel supports these exact synthetic sampler modes only.
        if (
            sampler.get("magFilter", 9729) != 9729
            or sampler.get("minFilter", 9987) != 9987
        ):
            raise ValueError("unsupported strict sampler filtering")
        return dict(
            image=buf.getvalue(),
            interpolation="Closest" if sampler.get("magFilter") == 9728 else "Linear",
            extension="REPEAT",
        )

    for mesh, prim in active_primitives(j):
        extra = mesh.get("extras", {})
        if (
            extra.get("uv_policy") not in ("inherited", "xatlas_regenerated", "xatlas_triplanar_baked")
            or extra.get("tangent_convention") != CONVENTION
        ):
            raise ValueError("missing strict tangent provenance")
        mat = material_check(j, prim)
        if (
            mat.get("extensions")
            or mat.get("emissiveTexture")
            or any(mat.get("emissiveFactor", [0, 0, 0]))
        ):
            raise ValueError("unsupported strict material semantics")
        pbr = mat["pbrMetallicRoughness"]
        factor = pbr.get("baseColorFactor", [1, 1, 1, 1])
        out["materials"].append(
            dict(
                baseColorFactor=factor[:3],
                alphaFactor=factor[3],
                metallicFactor=pbr.get("metallicFactor", 1),
                roughnessFactor=pbr.get("roughnessFactor", 1),
                alphaMode=mat.get("alphaMode", "OPAQUE"),
                alphaCutoff=mat.get("alphaCutoff", 0.5),
                normalScale=1.0,
                baseColorTexture=texture(pbr.get("baseColorTexture"), [0, 1, 2]),
                normalTexture=texture(mat.get("normalTexture"), [0, 1, 2]),
                metallicTexture=texture(pbr.get("metallicRoughnessTexture"), 2),
                roughnessTexture=texture(pbr.get("metallicRoughnessTexture"), 1),
                alphaTexture=texture(pbr.get("baseColorTexture"), 3)
                if mat.get("alphaMode", "OPAQUE") != "OPAQUE"
                else None,
            )
        )
        with span("dump.corner_extraction_rotation_copies"):
            attrs = {
                k: accessor(j, binary, prim["attributes"][k])
                for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
            }
            f = accessor(j, binary, prim["indices"]).reshape(-1, 3).astype(np.int32)
            uv = attrs["TEXCOORD_0"][f].copy()
            uv[..., 1] = 1 - uv[..., 1]
            t = attrs["TANGENT"][f].copy()
            t[..., :3] = t[..., :3] @ ROTATION.T
            out["objects"].append(
                dict(
                    vertices=(attrs["POSITION"] @ ROTATION.T).astype(np.float32),
                    faces=f,
                    normals=(attrs["NORMAL"][f] @ ROTATION.T).astype(np.float32),
                    uvs=uv,
                    tangents=t,
                    mat_ids=np.full(len(f), len(out["materials"]) - 1, np.int32),
                    source_corners=f.copy(),
                    source_part_id=extra["source_part_id"],
                    source_component_ids=extra["source_component_ids"],
                )
            )
    out["corner_sha256"] = corner_hash(out)
    validate_dump(out)
    return out


@profiled("inherited_uv_dump.validate_dump")
def validate_dump(dump):
    if (
        dump.get("schema"),
        dump.get("tangent_convention"),
        dump.get("frame_space"),
        dump.get("uv_origin"),
        dump.get("image_origin"),
        dump.get("normal_map_convention"),
    ) != (SCHEMA, CONVENTION, "blender-z-up", "bottom-left", "top-left", "green-up"):
        raise ValueError("invalid strict dump conventions/schema")
    if not dump.get("source_sha256") or corner_hash(dump) != dump.get("corner_sha256"):
        raise ValueError("strict dump source/corner identity mismatch")
    for o in dump["objects"]:
        f = np.asarray(o["faces"])
        n = np.asarray(o["normals"])
        t = np.asarray(o["tangents"])
        uv = np.asarray(o["uvs"])
        if (
            n.shape != (len(f), 3, 3)
            or t.shape != (len(f), 3, 4)
            or uv.shape != (len(f), 3, 2)
        ):
            raise ValueError("strict corner shape mismatch")
        if any(
            not np.isfinite(o[k]).all()
            for k in ("vertices", "normals", "tangents", "uvs")
        ):
            raise ValueError("nonfinite strict corner")
        if (
            np.max(np.abs(np.linalg.norm(n, axis=-1) - 1)) > 0.002
            or np.max(np.abs(np.linalg.norm(t[..., :3], axis=-1) - 1)) > 0.002
            or np.max(np.abs(np.sum(n * t[..., :3], axis=-1))) > 0.002
            or not np.all(np.abs(t[..., 3]) == 1)
            or not np.all(t[..., 3] == t[:, :1, 3])
        ):
            raise ValueError("invalid strict tangent frame")
        if np.min(o["mat_ids"]) < 0 or np.max(o["mat_ids"]) >= len(dump["materials"]):
            raise ValueError("invalid strict material correspondence")
    if any(m.get("normalScale") != 1 for m in dump["materials"]):
        raise ValueError("strict normal strength must be one")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--object", required=True)
    p.add_argument("--output_path", required=True)
    a = p.parse_args()
    out = Path(a.output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("wb") as f:
        pickle.dump(glb_to_dump(a.object), f)


if __name__ == "__main__":
    main()
