"""One supplied-mesh + WS PBR voxel -> textured GLB implementation.

Input mesh and voxel field share the explicit input frame and normalization.
No geometry extraction, remeshing, decimation, normal smoothing or projection.
UVs are trimesh/Blender V-up; output GLB UVs are V-down. Normal channels are Raw
encoded WS vectors. Mikk is evaluated in the final GLB frame with w(1-v).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image
import trimesh

from data_toolkit.synthetic import inherited_uv_glb as glb

POLICY = "supplied-mesh-voxel-bake-v1"
ALPHA_POLICY = "predicted-alpha-mode-v1"
Z_TO_Y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], np.float32)
LAYOUT = dict(base_color=slice(0, 3), metallic=slice(3, 4), roughness=slice(4, 5),
              alpha=slice(5, 6), normal=slice(6, 9))


from data_toolkit.profile_spans import profiled, read_bytes

def is_current_bake(path, *, normal_encoding="absolute-ws-v1", alpha_mode=None):
    """Do not silently reuse a legacy reconstruction after this method change."""
    try:
        path = Path(path)
        with path.open("rb") as stream:
            header = stream.read(20)
            magic, version, size, count, kind = struct.unpack("<4sIIII", header)
            if magic != b"glTF" or version != 2 or size != path.stat().st_size or kind != 0x4E4F534A:
                return False
            if count > size-20:
                return False
            document = json.loads(stream.read(count))
        audits = [m.get("extras", {}).get("voxel_bake", {}) for m in document.get("meshes", [])]
        return any(a.get("policy") == POLICY
                   and a.get("normal_encoding", "absolute-ws-v1") == normal_encoding
                   and a.get("alpha_policy") == ALPHA_POLICY
                   and a.get("alpha_mode") == resolve_alpha_mode(
                       {"alpha": True} if a.get("alpha_source") == "field" else {}, alpha_mode)
                   and all(m.get("alphaMode", "OPAQUE") == a["alpha_mode"]
                           for m in document.get("materials", []))
                   for a in audits)
    except (OSError, ValueError, struct.error):
        return False


def resolve_alpha_mode(layout, alpha_mode=None):
    """Honor a supplied alpha field by default, without consulting source materials.

    Explicit overrides support diagnostic/legacy opaque exports. Missing alpha is
    baked as constant one. MASK is intentionally not inferred from alpha values.
    """
    if alpha_mode is None:
        return "BLEND" if "alpha" in layout else "OPAQUE"
    if alpha_mode not in ("BLEND", "OPAQUE"):
        raise ValueError("alpha_mode must be None, 'BLEND', or 'OPAQUE'")
    return alpha_mode


def sample_voxel_field(features, coords, positions, *, origin, voxel_size, shape,
                       sampling_offset=0., chunk_size=262144, feature_gradient_policy="native"):
    """Shared differentiable WS lookup for training rendering and GLB baking.

    Feature values retain autograd; the native backend does not differentiate
    query positions. Color and WS-normal encoding are unchanged; this function
    only maps the supplied physical frame to sparse grid units.
    """
    import torch
    from flex_gemm.ops.grid_sample import grid_sample_3d
    if feature_gradient_policy == "ws-perturbation-v1":
        from data_toolkit.ws_perturbation import sample_with_feature_gradients
        sampler = sample_with_feature_gradients
    elif feature_gradient_policy == "native":
        def sampler(feats, coords, shape, grid):
            return grid_sample_3d(feats, coords, shape=shape, grid=grid, mode="trilinear")
    else:
        raise ValueError("unknown feature gradient policy")
    origin = torch.as_tensor(origin, dtype=positions.dtype, device=positions.device)
    voxel_size = torch.as_tensor(voxel_size, dtype=positions.dtype, device=positions.device)
    grid = ((positions-origin)/voxel_size+sampling_offset).reshape(1, -1, 3)
    if coords.shape[-1] == 3:
        coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], -1)
    return torch.cat([sampler(features, coords, shape=shape, grid=g)
                      for g in grid.split(chunk_size, dim=1)], dim=1)


def sample_perturbation_field(residual, coords, positions, *, origin, voxel_size,
                              resolution, sampling_offset=0.0):
    """Sample decoded D-N plus support without changing spatial weights.

    The existing backend normalizes weights over present neighbors. Sampling
    ones reports supported/unsupported queries, not unnormalized weight mass.
    """
    import torch
    if (residual.ndim != 2 or residual.shape[1] != 3 or not residual.is_floating_point()
            or not bool(torch.isfinite(residual).all())):
        raise ValueError("residual field must be finite decoded N,3 floating point")
    lookup = sample_voxel_field(
        torch.cat([residual, torch.ones_like(residual[:, :1])], -1), coords, positions,
        origin=origin, voxel_size=voxel_size,
        shape=torch.Size([1, 4, resolution, resolution, resolution]),
        sampling_offset=sampling_offset, feature_gradient_policy="ws-perturbation-v1")[0]
    return lookup[:, :3], lookup[:, 3]


@profiled("mesh_voxel_bake.mesh_from_dump")
def mesh_from_dump(dump):
    """Keep evaluated pose, corner normals and UVs from the voxelization input."""
    positions, normals, uvs = [], [], []
    have_uv = all(o.get("uvs") is not None for o in dump["objects"])
    for obj in dump["objects"]:
        f = np.asarray(obj["faces"])
        positions.append(np.asarray(obj["vertices"])[f].reshape(-1, 3))
        n = np.asarray(obj["normals"])
        normals.append((n if n.ndim == 3 else n[f]).reshape(-1, 3))
        if have_uv:
            uv = np.asarray(obj["uvs"])
            uvs.append((uv if uv.ndim == 3 else uv[f]).reshape(-1, 2))
    p, n = np.concatenate(positions), np.concatenate(normals)
    # Exact attributes only: no averaging of authored normals or rounded weld.
    records = np.concatenate([p, n] + ([np.concatenate(uvs)] if have_uv else []), axis=1)
    unique, inverse = np.unique(records, axis=0, return_inverse=True)
    mesh = trimesh.Trimesh(vertices=unique[:, :3], faces=inverse.reshape(-1, 3),
                           vertex_normals=unique[:, 3:6], process=False)
    if have_uv:
        mesh.visual = trimesh.visual.TextureVisuals(uv=unique[:, 6:8])
    return mesh


@profiled("mesh_voxel_bake.load_source_mesh")
def load_source_mesh(path, *, normalize=True):
    """GLB Y-up -> voxelization Z-up, preserving scene transforms and attributes.

    For skinned/evaluated inputs use mesh_from_dump on the actual voxelization
    dump instead; a bind-pose GLB is not a substitute for that pose.
    """
    from data_toolkit.inherited_uv_dump import is_strict_glb, glb_to_dump
    if is_strict_glb(path):
        dump = glb_to_dump(path)  # already normalized
        j, binary = glb.unpack(read_bytes(path))
        for obj, (_, prim) in zip(dump["objects"], glb.active_primitives(j)):
            uv = glb.accessor(j, binary, prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
            uv[:, 1] = 1-uv[:, 1]
            obj["uvs"] = uv[obj["faces"]]
        return mesh_from_dump(dump)
    if Path(path).suffix.lower() == ".glb":
        metadata, _ = glb.unpack(read_bytes(path))
        if metadata.get("skins"):
            raise ValueError("skinned source requires its evaluated voxelization dump")
    scene = trimesh.load(path, force="scene", process=False)
    meshes = list(scene.dump())
    if any(getattr(m.visual, "uv", None) is None for m in meshes):
        for m in meshes:
            m.visual = trimesh.visual.ColorVisuals()
    # concatenate may repack multi-material UVs; carry corner arrays ourselves.
    dump = {"objects": [dict(vertices=m.vertices, faces=m.faces,
                            normals=m.vertex_normals, uvs=getattr(m.visual, "uv", None))
                         for m in meshes]}
    mesh = mesh_from_dump(dump)
    p, n = np.asarray(mesh.vertices).copy(), np.asarray(mesh.vertex_normals).copy()
    if normalize:
        center = (p.min(0) + p.max(0)) / 2
        p = (p - center) * (0.99999 / np.ptp(p, axis=0).max())
    mesh.vertices = p @ Z_TO_Y
    mesh.vertex_normals = n @ Z_TO_Y
    return mesh


def bake_file(source, voxel, output, *, resolution=1024, texture_size=4096, dump_path=None,
              debug_dir=None, uv_policy="auto", alpha_mode=None):
    """File adapter shared by curation CLIs; prefer the evaluated voxelization pose."""
    import torch
    import o_voxel
    if Path(output).exists() and not is_current_bake(output, alpha_mode=alpha_mode):
        raise ValueError("legacy/unknown output exists; use a fresh output directory to preserve it")
    if dump_path is not None and Path(dump_path).is_file():
        mesh = load_voxelization_mesh(dump_path)
    else:
        mesh = load_source_mesh(source)
    coords, data = o_voxel.io.read_vxz(str(voxel), num_threads=2)
    if "ws_perturbation_v1" in data or "ws_surface_gradient_v1" in data:
        raise ValueError("residual VXZ requires read_field and explicit WS perturbation bake mode")
    layout = {k: v for k, v in LAYOUT.items() if k in data}
    features = torch.cat([data[k].float() for k in layout], -1).cuda()/255
    return bake_mesh(mesh, features, coords.cuda(), resolution=resolution, texture_size=texture_size,
                     attr_layout=layout, uv_policy=uv_policy, debug_dir=debug_dir,
                     out_glb_path=output, alpha_mode=alpha_mode)


def load_voxelization_mesh(dump_path):
    """Load the evaluated Z-up surface using the PBR voxelizer's normalization."""
    import pickle
    with Path(dump_path).open("rb") as stream:
        dump = pickle.load(stream)
    if not dump.get("objects"):
        raise ValueError("expected evaluated PBR dump with objects/corner normals; ambiguous legacy geometry dump")
    if not dump.get("schema", "").startswith("inherited-uv-corners"):
        # Match data_toolkit/voxelize_pbr.py's float32 normalization exactly.
        p = np.concatenate([o["vertices"] for o in dump["objects"]]).astype(np.float32)
        center = (p.min(0) + p.max(0))/np.float32(2)
        scale = np.float32(.99999)/np.ptp(p, axis=0).max()
        dump = dict(dump, objects=[dict(o, vertices=(np.asarray(o["vertices"], np.float32)-center)*scale)
                                   for o in dump["objects"]])
    return mesh_from_dump(dump)


def uv_issue(vertices, faces, uv):
    """Only a one-to-one atlas can encode arbitrary per-surface voxel values."""
    if uv is None:
        return "missing"
    uv = np.asarray(uv, dtype=np.float64)
    if uv.shape != (len(vertices), 2) or not np.isfinite(uv).all():
        return "invalid shape/nonfinite"
    if uv.min() < 0 or uv.max() > 1:
        return "repeating/outside unit tile"
    t = uv[faces]
    a, b = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    if np.any(np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) < 1e-15):
        return "degenerate"
    from data_toolkit.synthetic.triplanar_bake import overlapping_charts
    if overlapping_charts(t, np.arange(len(t))):
        return "overlapping surface triangles"
    return None


def prepare_mesh(mesh, *, input_frame="blender-z-up", uv_policy="auto", texture_size=2048):
    """Prepare charts and canonical corner tangents without changing surface data."""
    from eval.lib.normal_frames import uv_tangent_frame
    from data_toolkit.synthetic.xatlas_conditioning import chart_scale
    p = np.asarray(mesh.vertices, np.float32).copy()
    f = np.asarray(mesh.faces, np.int32).copy()
    n = np.asarray(mesh.vertex_normals, np.float32).copy()
    if input_frame not in ("blender-z-up", "gltf-y-up"):
        raise ValueError("explicit supported input_frame required")
    if uv_policy not in ("auto", "preserve", "xatlas"):
        raise ValueError("unknown UV policy")
    if not len(f) or not np.isfinite(p).all() or not np.isfinite(n).all():
        raise ValueError("empty/nonfinite source mesh")
    if np.max(np.abs(np.linalg.norm(n, axis=-1) - 1)) > .002:
        raise ValueError("invalid authored source normals")
    from data_toolkit.synthetic.reconstruction_frames import positive_faces
    if not positive_faces(p, f).all():
        raise ValueError("source contains zero-area triangles; preprocess explicitly")
    original_p, original_n = p[f].copy(), n[f].copy()
    uv = getattr(mesh.visual, "uv", None)
    issue = uv_issue(p, f, uv) if uv_policy != "xatlas" else "explicit xatlas"
    if issue and uv_policy == "preserve":
        raise ValueError("input UV cannot encode voxel field: " + issue)
    if issue:
        import xatlas
        # Chart on exact position+normal adjacency, retaining every corner's N.
        records, inv = np.unique(np.concatenate([p, n], axis=1), axis=0, return_inverse=True)
        p, n, f = records[:, :3], records[:, 3:6], inv[f].astype(np.int32)
        conditioning = chart_scale([p[f]])
        atlas = xatlas.Atlas()
        atlas.add_mesh(p * conditioning["scale"], f.astype(np.uint32), normals=n)
        pack = xatlas.PackOptions()
        pack.resolution, pack.padding = texture_size, 8
        atlas.generate(pack_options=pack)
        if atlas.atlas_count != 1:
            raise ValueError("xatlas produced multiple atlases")
        xref, nf, uv = atlas[0]
        from data_toolkit.synthetic.triplanar_bake import correspondence
        ids, corners = correspondence(f, xref, nf)
        # Restore original face and corner order; xatlas only supplies UV splits.
        reordered = np.empty_like(nf)
        for k in range(3):
            reordered[ids, corners[:, k]] = nf[:, k]
        p, n, f = p[xref], n[xref], reordered.astype(np.int32)
        if uv_issue(p, f, uv):
            raise ValueError("xatlas failed one-to-one UV validation")
    uv = np.asarray(uv, np.float64).copy()
    np.testing.assert_array_equal(p[f], original_p)
    np.testing.assert_array_equal(n[f], original_n)
    rotation = Z_TO_Y if input_frame == "blender-z-up" else np.eye(3, dtype=np.float32)
    ep, en = p @ rotation.T, n @ rotation.T
    stored_uv = uv.astype(np.float64)
    stored_uv[:, 1] = 1 - stored_uv[:, 1]
    stored_uv = stored_uv.astype(np.float32)
    t, w = uv_tangent_frame(ep, f, stored_uv, en, flip_v=True)
    if (not np.isfinite(t).all() or np.max(abs(np.linalg.norm(t, axis=-1)-1)) > .002
            or not np.isin(w, [-1, 1]).all() or np.any(np.ptp(w, axis=1))):
        raise ValueError("invalid source Mikk frame; authored normals unchanged")
    # Split only vertices whose canonical face-corner T differs. No smoothing.
    records = np.concatenate([f.reshape(-1, 1), t.reshape(-1, 3), w.reshape(-1, 1)], axis=1)
    unique, inverse = np.unique(records, axis=0, return_inverse=True)
    idx = unique[:, 0].astype(int)
    tangent = unique[:, 1:].astype(np.float32)
    audit = dict(policy=POLICY, input_frame=input_frame, output_frame="gltf-y-up",
                 input_faces=len(f), output_faces=len(f), uv_action="xatlas" if issue else "preserved",
                 uv_reason=issue, geometry_corners_exact=True, authored_normals_exact=True,
                 normal_frame="canonical glTF Mikk w(1-v)", texture_size=texture_size)
    return dict(vertices=p[idx], faces=inverse.reshape(-1, 3).astype(np.int32),
                normals=n[idx], uvs=stored_uv[idx], tangents=tangent,
                export_vertices=ep[idx], export_normals=en[idx], rotation=rotation, audit=audit)


class BakedMesh(trimesh.Trimesh):
    """Trimesh-compatible return value whose GLB export always includes TANGENT."""

    def export(self, file_obj=None, file_type=None, **kwargs):
        kind = file_type or (Path(file_obj).suffix[1:] if isinstance(file_obj, (str, Path)) else "glb")
        if kind != "glb":
            return super().export(file_obj=file_obj, file_type=file_type, **kwargs)
        # prepare_mesh already validates authored unit normals. Trimesh's
        # float64 unitization can move valid float32 components by one ULP,
        # breaking exact preservation after our source-corner assertions.
        kwargs["unitize_normals"] = False
        blob = super().export(file_type="glb", **kwargs)
        j, binary = glb.unpack(blob)
        tangent = np.ascontiguousarray(self.bake_tangents, np.float32)
        binary.extend(b"\0" * (-len(binary) % 4))
        offset = len(binary)
        binary.extend(tangent.tobytes())
        view = len(j["bufferViews"])
        j["bufferViews"].append(dict(buffer=0, byteOffset=offset, byteLength=tangent.nbytes, target=34962))
        accessor = len(j["accessors"])
        j["accessors"].append(dict(bufferView=view, componentType=5126, count=len(tangent), type="VEC4"))
        primitives = [p for _, p in glb.active_primitives(j)]
        if len(primitives) != 1:
            raise ValueError("baker exporter expected one primitive")
        primitives[0]["attributes"]["TANGENT"] = accessor
        j["samplers"] = [dict(wrapS=33071, wrapT=33071, magFilter=9729, minFilter=9987)]
        for tex in j.get("textures", []):
            tex["sampler"] = 0
        blob = glb.pack(j, binary)
        if file_obj is None:
            return blob
        if hasattr(file_obj, "write"):
            file_obj.write(blob)
        else:
            path = Path(file_obj)
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(path.suffix + ".partial")
            temp.write_bytes(blob)
            temp.replace(path)
        return blob


def bake_mesh(mesh, feats, coords, *, resolution=1024, texture_size=2048,
              attr_layout=None, input_frame="blender-z-up", uv_policy="auto",
              aabb=((-0.5,)*3, (0.5,)*3), debug_dir=None, out_glb_path=None,
              normal_field=None, sampling_offset=0.0, normal_encoding="absolute-ws-v1",
              alpha_mode=None):
    """Bake [0,1] PBR/Raw WS attributes; normal_field can have separate support.

    coords are (N,3) or single-batch (N,4), feats (N,C). No geometric operation
    depends on voxels. sampling_offset is diagnostic-only until measured.
    alpha_mode=None selects BLEND when attr_layout supplies alpha, else OPAQUE;
    an explicit BLEND/OPAQUE overrides this policy without changing texture data.
    """
    import torch
    import nvdiffrast.torch as dr
    from scipy.ndimage import distance_transform_edt
    from data_toolkit.ws_perturbation import ENCODING, compose_normal
    from data_toolkit.ws_surface_gradient import ENCODING as GRADIENT, PROJECTION
    from data_toolkit.ws_surface_gradient import compose_normal as resolve_gradient
    if normal_encoding not in ("absolute-ws-v1", ENCODING, GRADIENT):
        raise ValueError("unknown normal encoding")
    residual_mode = normal_encoding == ENCODING
    gradient_mode = normal_encoding == GRADIENT
    detail_mode = residual_mode or gradient_mode
    if detail_mode and (normal_field is None or input_frame != "blender-z-up"):
        raise ValueError("WS perturbation requires a separate decoded Z-up residual field")
    layout = attr_layout or {k: v for k, v in LAYOUT.items() if v.stop <= feats.shape[-1]}
    resolved_alpha_mode = resolve_alpha_mode(layout, alpha_mode)
    prep = prepare_mesh(mesh, input_frame=input_frame, uv_policy=uv_policy, texture_size=texture_size)
    device = feats.device
    if device.type != "cuda":
        raise ValueError("voxel bake requires CUDA tensors")
    def tensor(a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=device)
    def batched(c):
        c = c.to(device=device, dtype=torch.int32)
        if c.shape[-1] == 3:
            c = torch.cat([torch.zeros_like(c[:, :1]), c], -1)
        if c.shape[-1] != 4 or torch.any(c[:, 0] != 0):
            raise ValueError("bake expects exactly one voxel batch")
        return c
    coords = batched(coords)
    f, p, uv = tensor(prep["faces"], torch.int32), tensor(prep["vertices"]), tensor(prep["uvs"])
    n, tangents = tensor(prep["normals"]), tensor(prep["tangents"])
    # Raster row zero and PNG row zero both address stored GLB v=0.
    clip = torch.cat([uv*2-1, torch.zeros_like(uv[:, :1]), torch.ones_like(uv[:, :1])], -1)
    rast, _ = dr.rasterize(dr.RasterizeCudaContext(), clip[None], f, [texture_size]*2)
    mask = rast[0, ..., 3] > 0
    pos = dr.interpolate(p[None], rast, f)[0][0]
    lo, hi = tensor(aabb)
    def sample(values, coordinates):
        return sample_voxel_field(values.float(), coordinates, pos[mask], origin=lo,
            voxel_size=(hi-lo)/resolution,
            shape=torch.Size([1, values.shape[1], resolution, resolution, resolution]),
            sampling_offset=sampling_offset)[0]
    sampled = sample(feats, coords)
    attrs = torch.zeros((*mask.shape, feats.shape[1]), device=device)
    attrs[mask] = sampled
    valid = mask & (attrs.abs().sum(-1) > 1e-8)
    if not bool(valid.any()):
        raise ValueError("mesh does not intersect voxel support")
    maps = {}
    normal_audit = {}
    for key in ("base_color", "metallic", "roughness", "alpha"):
        value = attrs[..., layout[key]] if key in layout else torch.ones((*mask.shape, 1), device=device)
        maps[key] = (value.clamp(0, 1)*255).round().byte().cpu().numpy()
    if "normal" in layout or normal_field is not None:
        raw = attrs[..., layout["normal"]] if normal_field is None else torch.zeros((*mask.shape, 3), device=device)
        if normal_field is not None:
            values = normal_field[0][:, :3]
            if detail_mode:
                # Keep existing valid-neighbor normalization. Sampling ones
                # reports coverage, not the unnormalized interpolation mass.
                raw[mask], support = sample_perturbation_field(
                    values, batched(normal_field[1]), pos[mask], origin=lo,
                    voxel_size=(hi-lo)/resolution, resolution=resolution,
                    sampling_offset=sampling_offset)
            else:
                raw[mask] = sample(values, batched(normal_field[1]))
        N = torch.nn.functional.normalize(dr.interpolate(n[None], rast, f)[0][0], dim=-1)
        # Canonical T is in output Y-up; inverse-rotate for the voxel input frame.
        T0 = tangents[:, :3] @ tensor(prep["rotation"])
        T = dr.interpolate(T0.contiguous()[None], rast, f)[0][0]
        T = torch.nn.functional.normalize(T-(T*N).sum(-1, keepdim=True)*N, dim=-1)
        fi = (rast[0, ..., 3].long()-1).clamp(min=0)
        w = tangents[f[fi, 0].long(), 3:4]
        B = w * torch.cross(N, T, dim=-1)
        if detail_mode:
            ws = N.clone()
            resolve = resolve_gradient if gradient_mode else compose_normal
            ws[mask], flags = resolve(N[mask], raw[mask], support)
            normal_audit = {k + "_samples": int(v.sum()) for k, v in flags.items()}
            normal_audit.update(normalized_support_min=float(support.min()),
                                normalized_support_mean=float(support.mean()),
                                supported_fraction=float((support > 1e-8).float().mean()),
                                sampling_weights="existing-valid-neighbor-normalized")
        else:
            ws = torch.nn.functional.normalize(raw*2-1, dim=-1)
            normal_valid = mask & (raw.abs().sum(-1) > 1e-8)
            ws = torch.where(normal_valid[..., None], ws, N)
        ts = torch.stack([(ws*T).sum(-1), (ws*B).sum(-1), (ws*N).sum(-1)], -1)
        maps["normal"] = ((ts*.5+.5).clamp(0, 1)*255).round().byte().cpu().numpy()
        if debug_dir:
            Path(debug_dir).mkdir(parents=True, exist_ok=True)
            debug_ws = ws*.5+.5 if detail_mode else raw
            Image.fromarray((debug_ws.clamp(0, 1)*255).round().byte().cpu().numpy()).save(Path(debug_dir)/"raw_normal_ws.png")
    # Padding copies valid texels; no image diffusion across chart boundaries.
    valid_np = valid.cpu().numpy()
    nearest = distance_transform_edt(~valid_np, return_distances=False, return_indices=True)
    for key, value in maps.items():
        filename = "basecolor" if key == "base_color" else key
        if debug_dir:
            Path(debug_dir).mkdir(parents=True, exist_ok=True)
            Image.fromarray(value[..., 0] if value.shape[-1] == 1 else value).save(Path(debug_dir)/("raw_"+filename+".png"))
        value[~valid_np] = value[nearest[0][~valid_np], nearest[1][~valid_np]]
        if debug_dir:
            Image.fromarray(value[..., 0] if value.shape[-1] == 1 else value).save(Path(debug_dir)/("post_"+filename+".png"))
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(np.concatenate([maps["base_color"], maps["alpha"]], -1)),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(maps["metallic"]), maps["roughness"], maps["metallic"]], -1)),
        normalTexture=Image.fromarray(maps["normal"]) if "normal" in maps else None,
        baseColorFactor=[255]*4, metallicFactor=1, roughnessFactor=1,
        alphaMode=resolved_alpha_mode, doubleSided=True)
    uv_export = prep["uvs"].astype(np.float64)
    uv_export[:, 1] = 1-uv_export[:, 1]
    out = BakedMesh(vertices=prep["export_vertices"], faces=prep["faces"],
                    vertex_normals=prep["export_normals"], process=False,
                    visual=trimesh.visual.TextureVisuals(uv=uv_export, material=material))
    out.bake_tangents = prep["tangents"]
    out.metadata["voxel_bake"] = dict(prep["audit"], voxel_resolution=resolution,
        covered_texels=int(mask.sum()), unsupported_texels=int((mask & ~valid).sum()), sampling_offset=sampling_offset,
        alpha_policy=ALPHA_POLICY, alpha_mode=resolved_alpha_mode,
        alpha_source="field" if "alpha" in layout else "constant_one")
    if detail_mode:
        out.metadata["voxel_bake"].update(normal_encoding=normal_encoding,
            normal_composition=(PROJECTION if gradient_mode else "normalize(N_exact+sample(D-N))"),
            normal_support=normal_audit)
    if debug_dir:
        directory = Path(debug_dir)
        (directory/"bake_audit.json").write_text(json.dumps(out.metadata["voxel_bake"], indent=2))
        Image.fromarray(mask.cpu().numpy().astype(np.uint8)*255).save(directory/"uv_mask.png")
    if out_glb_path:
        out.export(out_glb_path)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=Path, required=True, help="Source mesh in glTF Y-up; normalized by the file adapter")
    parser.add_argument("--voxels", type=Path, required=True, help="PBR VXZ in normalized Blender Z-up")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dump", type=Path, help="Actual evaluated voxelization input, preferred when available")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--texture-size", type=int, default=4096)
    parser.add_argument("--uv-policy", choices=("auto", "preserve", "xatlas"), default="auto")
    parser.add_argument("--alpha-mode", choices=("BLEND", "OPAQUE"), default=None,
                        help="Default: BLEND with an alpha field, otherwise OPAQUE")
    parser.add_argument("--debug-dir", type=Path)
    args = parser.parse_args()
    bake_file(args.mesh, args.voxels, args.output, resolution=args.resolution,
              texture_size=args.texture_size, dump_path=args.dump,
              debug_dir=args.debug_dir, uv_policy=args.uv_policy, alpha_mode=args.alpha_mode)
