"""B2 transport validation: final atlas, baked maps and reference Mikk frames."""

import hashlib
import io
import numpy as np
from PIL import Image
from data_toolkit.synthetic import inherited_uv_glb as glb
from data_toolkit.synthetic.triplanar_bake import validate_uv, check_policy
from data_toolkit.synthetic.xatlas_uv_unwrap import make_mesh
from eval.lib.normal_frames import uv_tangent_frame
from data_toolkit.synthetic.triplanar_rejections import GeometryValidationError


from data_toolkit.profile_spans import profiled, span

@profiled("triplanar_glb.corner_digest")
def corner_digest(attrs, faces):
    h = hashlib.sha256()
    for key in sorted(attrs):
        h.update(key.encode())
        h.update(np.asarray(attrs[key][faces], dtype="<f4").tobytes())
    return h.hexdigest()


@profiled("triplanar_glb.texture_identity")
def texture_identity(j, binary, material):
    pbr = material["pbrMetallicRoughness"]
    result = {}
    for key, info in [
        ("basecolor", pbr["baseColorTexture"]),
        ("normal", material["normalTexture"]),
        ("metallic_roughness", pbr["metallicRoughnessTexture"]),
    ]:
        tex = j["textures"][info["index"]]
        image = j["images"][tex["source"]]
        if "bufferView" not in image:
            raise ValueError("B2 requires embedded maps")
        view = j["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        data = bytes(binary[start : start + view["byteLength"]])
        with span("glb.embedded_image_decode", buffer_view=image["bufferView"], encoded_bytes=len(data)) as event:
            im = Image.open(io.BytesIO(data))
            im.load()
            result[key] = dict(sha256=hashlib.sha256(data).hexdigest(), size=list(im.size))
            event.update(image_sha256=result[key]["sha256"], dimensions=list(im.size))
    return result


@profiled("triplanar_glb.arrays")
def arrays(j, binary, prim):
    attrs = {
        k: glb.accessor(j, binary, prim["attributes"][k])
        for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
    }
    faces = glb.accessor(j, binary, prim["indices"]).reshape(-1, 3).astype(int)
    return attrs, faces


@profiled("triplanar_glb.seal")
def seal(j, binary):
    for mesh, prim in glb.active_primitives(j):
        attrs, faces = arrays(j, binary, prim)
        ctx = mesh["extras"]["triplanar_context"]
        ctx["serialized_corners_sha256"] = corner_digest(attrs, faces)
        ctx["serialized_maps"] = texture_identity(
            j, binary, j["materials"][prim["material"]]
        )


@profiled("triplanar_glb.validate")
def validate(blob, expected, cfg):
    check_policy(cfg)
    j, binary = glb.unpack(blob)
    results = {}
    chart_groups = {}
    for mesh, prim in glb.active_primitives(j):
        extra = mesh.get("extras", {})
        ident = extra.get("source_part_id")
        ctx = extra.get("triplanar_context", {})
        if (
            not ident
            or ident in results
            or extra.get("uv_policy") != "xatlas_triplanar_baked"
            or ctx.get("policy") != cfg
        ):
            raise ValueError("B2 policy/part identity mismatch")
        attrs, f = arrays(j, binary, prim)
        p, n, uv, t = (
            attrs[k] for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
        )
        if (
            not len(f)
            or any(not np.isfinite(a).all() for a in attrs.values())
            or any(len(a) != len(p) for a in attrs.values())
            or f.min() < 0
            or f.max() >= len(p)
        ):
            raise GeometryValidationError("glb_export", "B2 invalid arrays")
        if corner_digest(attrs, f) != ctx.get("serialized_corners_sha256"):
            raise ValueError("B2 stale corner evidence")
        charts = np.asarray(ctx.get("chart_ids", []))
        original = np.asarray(ctx.get("original_face_ids", []))
        cleanup = ctx["cleanup"]
        removed = np.asarray(cleanup["removed_face_ids"])
        if (
            charts.shape != (len(f),)
            or np.any(charts < 0)
            or original.shape != (len(f),)
            or len(np.unique(original)) != len(f)
            or sorted(original.tolist() + removed.tolist())
            != list(range(cleanup["input_faces"]))
            or ctx["bake"]["uncovered_faces"]
            or ctx["bake"]["conflicting_samples"]
            or ctx["bake"]["tangent_regeneration"] != "exact"
        ):
            raise ValueError("B2 incomplete source/atlas/bake correspondence")
        for chart in np.unique(charts):
            if chart in chart_groups and chart_groups[chart] != ident:
                raise ValueError("B2 chart crosses part")
            chart_groups[chart] = ident
        internal = uv.astype(float)
        internal[:, 1] = 1 - internal[:, 1]
        validate_uv(make_mesh(p, f, n, internal), cfg, charts)
        # B2 validates the final reference-Mikk convention directly. Legacy
        # per-face derivative tests are inappropriate across authored normal seams.
        ref_t, ref_w = uv_tangent_frame(p, f, uv, n)
        if (
            np.max(np.abs(np.linalg.norm(n, axis=1) - 1)) > 0.002
            or np.max(np.abs(np.linalg.norm(t[:, :3], axis=1) - 1)) > 0.002
            or np.max(np.abs(np.sum(n * t[:, :3], axis=1))) > 0.002
            or np.max(np.abs(np.linalg.norm(ref_t, axis=-1) - 1)) > 0.002
            or not np.isin(t[:, 3], [-1, 1]).all()
            or np.any(np.ptp(t[f, 3], axis=1))
            or not np.array_equal(t[f, 3], ref_w)
            or not np.allclose(
                t[f, :3], ref_t, atol=cfg["validation"]["tangent_atol"], rtol=0
            )
        ):
            raise GeometryValidationError("export_tangent", "B2 invalid or stale final Mikk tangents")
        material = glb.material_check(j, prim)
        maps = texture_identity(j, binary, material)
        if maps != ctx.get("serialized_maps") or any(
            m["size"] != [ctx["atlas"]["width"], ctx["atlas"]["height"]]
            for m in maps.values()
        ):
            raise ValueError("B2 stale baked maps")
        if expected is not None:
            e = expected[ident]
            for key, arr in attrs.items():
                if arr[f].shape != e[key].shape or not np.allclose(
                    arr[f], e[key], atol=cfg["validation"]["roundtrip_atol"], rtol=0
                ):
                    raise GeometryValidationError("glb_export", "B2 export corner mismatch")
            if material != e["material"]:
                raise ValueError("B2 material mismatch")
        results[ident] = dict(
            glb_roundtrip_uv_pass=True,
            glb_roundtrip_tangent_pass=True,
            material_pass=True,
            source_correspondence_pass=True,
        )
    if not results or (expected is not None and set(results) != set(expected)):
        raise ValueError("B2 part inventory mismatch")
    return results
