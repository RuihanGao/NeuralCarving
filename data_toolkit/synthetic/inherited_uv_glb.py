"""Accessor-aware strict GLB export/reload, independent of trimesh tangent loading."""

from __future__ import annotations

import json
import ctypes
import hashlib
from pathlib import Path
import struct

import numpy as np
import trimesh

from data_toolkit.synthetic.inherited_uv_contract import (
    audit_mesh,
    require_pass,
    check_tangents,
    load_policy,
)
from eval.lib.normal_frames import uv_tangent_frame
from eval.lib import normal_frames


from data_toolkit.profile_spans import profiled

@profiled("inherited_uv_glb.unpack")
def unpack(blob):
    if len(blob) < 20 or struct.unpack_from("<4sII", blob) != (b"glTF", 2, len(blob)):
        raise ValueError("invalid GLB header")
    chunks, offset = {}, 12
    while offset < len(blob):
        size, kind = struct.unpack_from("<II", blob, offset)
        if kind in chunks or offset + 8 + size > len(blob):
            raise ValueError("invalid GLB chunks")
        chunks[kind] = blob[offset + 8 : offset + 8 + size]
        offset += 8 + size
    j = json.loads(chunks[0x4E4F534A])
    binary = chunks.get(0x004E4942, b"")
    if len(j.get("buffers", [])) != 1 or "uri" in j["buffers"][0]:
        raise ValueError("strict GLB requires one embedded buffer")
    return j, bytearray(binary)


def pack(j, binary):
    j["buffers"] = [{"byteLength": len(binary)}]
    encoded = json.dumps(j, separators=(",", ":"), allow_nan=False).encode()
    encoded += b" " * (-len(encoded) % 4)
    binary = bytes(binary) + b"\0" * (-len(binary) % 4)
    return (
        struct.pack("<4sII", b"glTF", 2, 28 + len(encoded) + len(binary))
        + struct.pack("<II", len(encoded), 0x4E4F534A)
        + encoded
        + struct.pack("<II", len(binary), 0x004E4942)
        + binary
    )


@profiled("inherited_uv_glb.accessor")
def accessor(j, binary, index):
    a = j["accessors"][index]
    if a.get("sparse") or a.get("normalized"):
        raise ValueError("unsupported sparse/normalized strict accessor")
    view = j["bufferViews"][a["bufferView"]]
    if view.get("buffer", 0) != 0:
        raise ValueError("external buffer")
    dtype = np.dtype(
        {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
    )
    width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
    start = view.get("byteOffset", 0) + a.get("byteOffset", 0)
    stride = view.get("byteStride", dtype.itemsize * width)
    end = (
        start
        + max(a["count"] - 1, 0) * stride
        + (dtype.itemsize * width if a["count"] else 0)
    )
    if (
        a["count"] <= 0
        or stride < dtype.itemsize * width
        or start < 0
        or end > len(binary)
        or end > view.get("byteOffset", 0) + view["byteLength"]
    ):
        raise ValueError("accessor bounds")
    return np.ndarray(
        (a["count"], width),
        dtype=dtype,
        buffer=binary,
        offset=start,
        strides=(stride, dtype.itemsize),
    ).copy()


@profiled("inherited_uv_glb.load_source")
def load_source(path, *, require_uv=True, generate_missing_normals=False):
    """Decode inherited corner attributes directly; never concatenate/pack UV atlases.

    Reject unsupported transforms/primitive encodings rather than guessing a repair.
    Source scene instances remain distinct in the recorded corner provenance.
    """
    j, binary = unpack(Path(path).read_bytes())
    positions, normals, uvs, faces, origins = [], [], [], [], []
    seen, offset = set(), 0

    def visit(index, parent):
        nonlocal offset
        if index in seen:
            raise ValueError("GEO-1:duplicate_or_cyclic_node")
        seen.add(index)
        node = j["nodes"][index]
        if "skin" in node:
            raise ValueError("GEO-1:skinned_source_unsupported")
        if "matrix" in node:
            local = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            q = node.get("rotation", [0, 0, 0, 1])
            local = trimesh.transformations.quaternion_matrix([q[3], q[0], q[1], q[2]])
            local[:3, :3] = local[:3, :3] @ np.diag(node.get("scale", [1, 1, 1]))
            local[:3, 3] = node.get("translation", [0, 0, 0])
        transform = parent @ local
        if (
            not np.isfinite(transform).all()
            or not np.allclose(transform[3], [0, 0, 0, 1])
            or abs(np.linalg.det(transform[:3, :3])) < 1e-15
        ):
            raise ValueError("GEO-1:singular_node_transform")
        if "mesh" in node:
            for pi, prim in enumerate(j["meshes"][node["mesh"]]["primitives"]):
                if prim.get("mode", 4) != 4 or prim.get("targets"):
                    raise ValueError("GEO-1:unsupported_primitive")
                attributes = prim["attributes"]
                required = {"POSITION"} | (set() if generate_missing_normals else {"NORMAL"}) | ({"TEXCOORD_0"} if require_uv else set())
                if not required <= set(attributes):
                    raise ValueError("GEO-1/UV-0:missing_authored_corner_attribute")
                p = accessor(j, binary, attributes["POSITION"]).astype(float)
                generated = "NORMAL" not in attributes
                if generated:
                    source_f = (accessor(j, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
                                if "indices" in prim else np.arange(len(p)).reshape(-1, 3))
                    if not len(source_f) or source_f.min() < 0 or source_f.max() >= len(p):
                        raise ValueError("GEO-1:invalid_indices")
                    area_normal = np.cross(p[source_f[:, 1]]-p[source_f[:, 0]], p[source_f[:, 2]]-p[source_f[:, 0]])
                    n = np.zeros_like(p)
                    for corner in range(3):
                        np.add.at(n, source_f[:, corner], area_normal)
                    length = np.linalg.norm(n, axis=1)
                    if np.any(length == 0):
                        raise ValueError("GEO-1:undefined_generated_normal")
                    n /= length[:, None]
                else:
                    n = accessor(j, binary, attributes["NORMAL"]).astype(float)
                uv = (accessor(j, binary, attributes["TEXCOORD_0"]).astype(float)
                      if require_uv else np.zeros((len(p), 2)))
                if (
                    p.shape != n.shape
                    or p.shape[1] != 3
                    or uv.shape != (len(p), 2)
                    or not np.isfinite(n).all()
                    or np.any(
                        np.abs(np.linalg.norm(n, axis=1) - 1)
                        > load_policy()["normal_unit_tolerance"]
                    )
                ):
                    raise ValueError("GEO-1/UV-0:invalid_authored_corner_attribute")
                f = (
                    accessor(j, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
                    if "indices" in prim
                    else np.arange(len(p)).reshape(-1, 3)
                )
                if not len(f) or f.min() < 0 or f.max() >= len(p):
                    raise ValueError("GEO-1:invalid_indices")
                reflected = np.linalg.det(transform[:3, :3]) < 0
                if reflected:
                    f = f[
                        :, [0, 2, 1]
                    ]  # Bake glTF negative-determinant front-face convention.
                p = trimesh.transform_points(p, transform)
                n = n @ np.linalg.inv(transform[:3, :3])
                n /= np.linalg.norm(n, axis=1, keepdims=True)
                uv[:, 1] = 1 - uv[:, 1]
                positions.append(p)
                normals.append(n)
                uvs.append(uv)
                faces.append(f + offset)
                origins.append(
                    dict(
                        component_id=f"node:{index}/mesh:{node['mesh']}/primitive:{pi}",
                        face_count=len(f),
                        normals_provenance="generated-area-weighted" if generated else "authored",
                        reflected_node_winding_applied=bool(reflected),
                        corner_source_indices=f.tolist(),
                        transform=transform.tolist(),
                    )
                )
                offset += len(p)
        for child in node.get("children", []):
            visit(child, transform)

    for index in j["scenes"][j.get("scene", 0)]["nodes"]:
        visit(index, np.eye(4))
    if not faces:
        raise ValueError("GEO-1:empty_source")
    mesh = trimesh.Trimesh(
        np.concatenate(positions), np.concatenate(faces), process=False
    )
    mesh.vertex_normals = np.concatenate(normals)
    if require_uv:
        mesh.visual = trimesh.visual.TextureVisuals(uv=np.concatenate(uvs))
    return mesh, origins


def active_primitives(j):
    seen = set()

    def visit(i):
        if i in seen:
            raise ValueError("duplicate/cyclic node")
        seen.add(i)
        node = j["nodes"][i]
        if any(k in node for k in ("skin", "translation", "rotation", "scale")):
            raise ValueError("strict export must bake transforms")
        if "matrix" in node and not np.allclose(
            node["matrix"], np.eye(4).ravel(), atol=1e-12
        ):
            raise ValueError("strict export has nonidentity transform")
        if "mesh" in node:
            mesh = j["meshes"][node["mesh"]]
            for prim in mesh["primitives"]:
                if prim.get("mode", 4) != 4 or prim.get("targets"):
                    raise ValueError("strict export requires static triangles")
                yield mesh, prim
        for child in node.get("children", []):
            yield from visit(child)

    for node in j["scenes"][j.get("scene", 0)]["nodes"]:
        yield from visit(node)


def material_check(j, prim):
    mat = j["materials"][prim["material"]]
    pbr = mat.get("pbrMetallicRoughness", {})
    textures = [
        pbr.get("baseColorTexture"),
        pbr.get("metallicRoughnessTexture"),
        mat.get("normalTexture"),
        mat.get("occlusionTexture"),
    ]
    if textures[0] is None or textures[2] is None:
        raise ValueError("MAT-1:missing_basecolor_or_normal")
    if mat.get("normalTexture", {}).get("scale", 1) != 1:
        raise ValueError("MAT-1:normal_strength_not_one")
    for tex in filter(None, textures):
        if tex.get("texCoord", 0) != 0 or tex.get("extensions"):
            raise ValueError("MAT-1:inconsistent_uv_mapping")
        t = j["textures"][tex["index"]]
        sampler = j.get("samplers", [])[t["sampler"]] if "sampler" in t else {}
        if sampler.get("wrapS", 10497) != 10497 or sampler.get("wrapT", 10497) != 10497:
            raise ValueError("MAT-1:nonrepeat_sampler")
    return mat


@profiled("inherited_uv_glb.validate")
def validate(blob, expected=None, policy=None):
    cfg = policy or load_policy()
    if cfg.get("uv_policy") == "xatlas_triplanar_baked":
        from data_toolkit.synthetic.triplanar_glb import validate as validate_baked
        return validate_baked(blob, expected, cfg)
    regenerated = cfg.get("uv_policy") == "xatlas_regenerated"
    numeric = load_policy() if regenerated else cfg
    j, binary = unpack(blob)
    results, found = {}, set()
    for mesh, prim in active_primitives(j):
        ident = mesh.get("extras", {}).get("source_part_id")
        if not ident or ident in found:
            raise ValueError("UV-3:missing_or_duplicate_part_identity")
        found.add(ident)
        attrs = {
            k: accessor(j, binary, prim["attributes"][k])
            for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
        }
        f = accessor(j, binary, prim["indices"]).reshape(-1, 3).astype(np.int64)
        p, n, uv, t = (
            attrs[k] for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
        )
        if (
            any(not np.isfinite(v).all() for v in attrs.values())
            or any(len(v) != len(p) for v in attrs.values())
            or f.min() < 0
            or f.max() >= len(p)
            or np.any(
                np.abs(np.linalg.norm(n, axis=1) - 1) > numeric["normal_unit_tolerance"]
            )
        ):
            raise ValueError("UV-3:invalid_corner_arrays")
        internal_uv = uv.copy()
        internal_uv[:, 1] = 1 - internal_uv[:, 1]
        check_mesh = trimesh.Trimesh(p, f, process=False)
        check_mesh.vertex_normals = n
        check_mesh.visual = trimesh.visual.TextureVisuals(uv=internal_uv)
        extras = mesh.get("extras", {})
        if extras.get("uv_policy") != ("xatlas_regenerated" if regenerated else "inherited"):
            raise ValueError("UV-3:policy_mismatch")
        if regenerated:
            from data_toolkit.synthetic.xatlas_uv_contract import audit_mesh as xatlas_audit
            context = extras.get("xatlas_context", {})
            charts = np.asarray(context.get("chart_ids", []), dtype=np.int64)
            if charts.shape != (len(f),) or context.get("policy") != cfg:
                raise ValueError("UV-3:missing_xatlas_lineage")
            report = xatlas_audit(check_mesh, charts, "X3", context.get("solver"), cfg)
            require_pass(report["anchor_aware"])
        else:
            require_pass(audit_mesh(check_mesh, cfg))
        result = check_tangents(p, f, uv, n, t, numeric)
        material = material_check(j, prim)
        if expected is not None:
            e = expected[ident]
            # Export adapter preserves triangle order. Vertex splitting/reindexing
            # is allowed: comparisons dereference the indices to face corners.
            for key, arr in attrs.items():
                if arr[f].shape != e[key].shape or not np.allclose(
                    arr[f], e[key], atol=numeric["roundtrip_atol"], rtol=0
                ):
                    raise ValueError("UV-3:corner_mismatch:" + key)
            if material != e["material"]:
                raise ValueError("MAT-1:material_assignment_mismatch")
        result.update(
            glb_roundtrip_uv_pass=True,
            glb_roundtrip_tangent_pass=True,
            material_pass=True,
        )
        results[ident] = result
    if not found or (expected is not None and found != set(expected)):
        raise ValueError("UV-3:part_inventory_mismatch")
    return results


def mikk_identity():
    normal_frames._load_mikktspace()
    fn = normal_frames._MIKK_LIB.inherited_uv_mikk_source_sha256
    fn.restype = ctypes.c_char_p
    source = Path(__file__).resolve().parents[2] / "third_party/mikktspace"
    expected = hashlib.sha256(
        b"".join(
            (source / n).read_bytes()
            for n in ("mikktspace.c", "mikktspace.h", "mikk_wrapper.c")
        )
    ).hexdigest()
    if fn().decode() != expected:
        raise ValueError(
            "loaded MikkTSpace binary differs from pinned sources; rebuild"
        )
    return dict(mikk_source_sha256=expected)


def export(meshes, parts, policy=None, *, failure_path=None):
    """Export final corner Mikk frames, sharing only identical full attribute records.

    Trimesh holds V-up UVs and serializes V-down glTF. Generate on its internal
    UV (flip_v=False), equivalent to helper flip_v=True on the written accessor.
    """
    identity = mikk_identity()
    scene, expected, tangents = trimesh.Scene(), {}, {}
    for i, (mesh, part) in enumerate(zip(meshes, parts)):
        p, f, n, uv = mesh.vertices, mesh.faces, mesh.vertex_normals, mesh.visual.uv
        t, w = uv_tangent_frame(p, f, uv, n, flip_v=False)
        tangent = (
            np.concatenate([t, w[..., None]], axis=-1).reshape(-1, 4).astype("<f4")
        )
        ident = part["source_part_id"]
        part.update(identity)
        # Preserve adjacency when *every* serialized corner attribute agrees.
        # Unconditional expansion makes Blender regenerate triangle-local tangents
        # on import. Never merge merely by position or average a tangent seam.
        records = np.concatenate(
            [p[f].reshape(-1, 3), n[f].reshape(-1, 3), uv[f].reshape(-1, 2), tangent],
            axis=1,
        ).astype("<f4")
        _, keep, inverse = np.unique(
            records, axis=0, return_index=True, return_inverse=True
        )
        m = trimesh.Trimesh(
            vertices=records[keep, :3],
            faces=inverse.reshape(-1, 3),
            process=False,
        )
        m.vertex_normals = records[keep, 3:6]
        m.visual = trimesh.visual.TextureVisuals(
            uv=records[keep, 6:8], material=mesh.visual.material
        )
        m.metadata.update(
            source_part_id=ident,
            source_component_ids=[c["id"] for c in part["components"]],
            uv_policy=(policy or {}).get("uv_policy", "inherited"),
            tangent_convention="gltf-w(1-v)-v1",
        )
        if (policy or {}).get("uv_policy") == "xatlas_regenerated":
            m.metadata["xatlas_context"] = part["xatlas_context"]
        if (policy or {}).get("uv_policy") == "xatlas_triplanar_baked":
            m.metadata["triplanar_context"] = part["triplanar_context"]
        scene.add_geometry(m, geom_name=f"part_{i:04d}", node_name=f"part_{i:04d}")
        stored_uv = uv[f].copy()
        stored_uv[..., 1] = 1 - stored_uv[..., 1]
        expected[ident] = dict(
            POSITION=p[f],
            NORMAL=n[f],
            TEXCOORD_0=stored_uv,
            TANGENT=tangent.reshape(-1, 3, 4),
        )
        tangents[ident] = tangent[keep]
        part["assembled_vertices"], part["assembled_faces"] = (
            len(m.vertices),
            len(m.faces),
        )
        from data_toolkit.synthetic.assembly_audit import triangle_digest

        part["export_geometry_sha256"] = triangle_digest(m, export_precision=True)
    j, binary = unpack(scene.export(file_type="glb"))
    for mesh, prim in active_primitives(j):
        ident = mesh["extras"]["source_part_id"]
        binary.extend(b"\0" * (-len(binary) % 4))
        start = len(binary)
        binary.extend(tangents[ident].tobytes())
        view = len(j["bufferViews"])
        j["bufferViews"].append(
            dict(
                buffer=0, byteOffset=start, byteLength=len(binary) - start, target=34962
            )
        )
        prim["attributes"]["TANGENT"] = len(j["accessors"])
        j["accessors"].append(
            dict(
                bufferView=view,
                componentType=5126,
                count=len(tangents[ident]),
                type="VEC4",
            )
        )
        expected[ident]["material"] = j["materials"][prim["material"]]
    if (policy or {}).get("uv_policy") == "xatlas_triplanar_baked":
        from data_toolkit.synthetic.triplanar_glb import seal
        seal(j, binary)
    blob = pack(j, binary)
    try:
        reports = validate(blob, expected, policy)
    except Exception:
        if failure_path is not None:
            Path(failure_path).write_bytes(blob)
        raise
    return blob, reports
