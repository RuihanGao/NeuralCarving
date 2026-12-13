"""B2 shared destination atlas and exact original-surface texture bake.

No nearest-surface search, inherited UV hints, remeshing or post-pack UV scaling.
Only zero-area faces are removed; charting units protect positive-area faces.
"""

from __future__ import annotations
import copy
import importlib.metadata
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from data_toolkit.synthetic.xatlas_uv_unwrap import make_mesh, instrument
from data_toolkit.synthetic.triplanar_material import evaluate, unit, linear_to_srgb
from eval.lib.normal_frames import uv_tangent_frame
from data_toolkit.synthetic.triplanar_rejections import GeometryValidationError

POLICY = Path(__file__).with_name("triplanar_bake_policy.json")


from data_toolkit.profile_spans import profiled, span

def load_policy(path=None, *, resolution=None):
    cfg = json.loads(Path(path or POLICY).read_text())
    if resolution is not None:
        cfg["pack_options"].update(
            resolution=resolution, padding=max(4, resolution // 256)
        )
        cfg["test_resolution_override"] = resolution
    check_policy(cfg)
    return cfg


def check_policy(cfg):
    if (
        cfg["uv_policy"] != "xatlas_triplanar_baked"
        or cfg["version"] not in ("original-surface-triplanar-xatlas-v1", "original-surface-triplanar-xatlas-v2")
        or cfg["material"]["scale"] <= 0
        or cfg["material"]["blend_exponent"] < 1
        or cfg["chart_options"]["use_input_mesh_uvs"]
        or not cfg["chart_options"]["fix_winding"]
        or cfg["bake"]["tangent"] != "gltf-w(1-v)-v1"
    ):
        raise ValueError("unsupported B2 policy")
    if cfg["version"].endswith("-v2") and (
        cfg["geometry"]["area_min"] != 0
        or cfg["geometry"]["chart_conditioning"] != "power-of-two-area-margin-v1"
    ):
        raise ValueError("unsupported B2 coordinate conditioning")


def prepare(sources, cfg):
    bounds = np.array([m.bounds for m in sources])
    lo, hi = bounds[:, 0].min(0), bounds[:, 1].max(0)
    extent = np.max(hi - lo)
    if not np.isfinite(bounds).all() or extent <= 0:
        raise ValueError("invalid whole asset bounds")
    center = (hi + lo) / 2
    scale = 0.99999 / extent
    clean, lineage = [], []
    for source in sources:
        p = (source.vertices - center) * scale
        f = np.asarray(source.faces, dtype=np.int64)
        n = np.asarray(source.vertex_normals, dtype=float)
        if (
            not len(f)
            or len(f) > cfg["validation"]["max_faces"]
            or f.min() < 0
            or f.max() >= len(p)
            or not np.isfinite(p).all()
            or not np.isfinite(n).all()
            or np.max(np.abs(np.linalg.norm(n, axis=1) - 1)) > 0.002
        ):
            raise ValueError("invalid source geometry")
        triangles = p.astype(np.float32)[f]
        areas = np.linalg.norm(
            np.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            ),
            axis=1,
        ) * np.float32(0.5)
        keep = areas > cfg["geometry"]["area_min"]
        ratio = float(
            areas[~keep].astype(float).sum() / max(areas.astype(float).sum(), 1e-30)
        )
        if not keep.any() or ratio > cfg["geometry"]["max_removed_area_ratio"]:
            raise ValueError("cleanup loses part or too much source area")
        clean.append(make_mesh(p, f[keep], n, np.zeros((len(p), 2))))
        lineage.append(
            dict(
                original_face_ids=np.flatnonzero(keep),
                removed_face_ids=np.flatnonzero(~keep),
                input_faces=len(f),
                retained_faces=int(keep.sum()),
                removed_area=float(areas[~keep].sum()),
                removed_area_ratio=ratio,
                reason=cfg["geometry"]["area_rule"],
            )
        )
    return (
        clean,
        lineage,
        dict(
            center=center.tolist(),
            scale=float(scale),
            bounds=[lo.tolist(), hi.tolist()],
            formula="(source - whole_asset_center) * scale; float32 charting only",
            complete=True,
        ),
    )


def correspondence(source_faces, xref, destination_faces):
    """Match by source vertex IDs, accepting face and corner permutation only."""
    mapped = xref[destination_faces]
    if mapped.shape != source_faces.shape:
        raise GeometryValidationError("atlas_uv", "correspondence face count")
    if np.array_equal(mapped, source_faces):
        return np.arange(len(mapped)), np.broadcast_to(
            np.arange(3), mapped.shape
        ).copy()
    lookup = {}
    for i, face in enumerate(source_faces):
        key = tuple(sorted(face))
        if key in lookup:
            raise GeometryValidationError("atlas_uv", "ambiguous source face correspondence")
        lookup[key] = i
    ids, corners = [], []
    for face in mapped:
        key = tuple(sorted(face))
        if key not in lookup:
            raise GeometryValidationError("atlas_uv", "missing source face correspondence")
        idx = lookup.pop(key)
        ids.append(idx)
        corners.append([int(np.flatnonzero(source_faces[idx] == v)[0]) for v in face])
    if lookup:
        raise GeometryValidationError("atlas_uv", "incomplete correspondence")
    return np.asarray(ids), np.asarray(corners)


def unwrap(sources, cfg, *, isolated=None, partitions=None):
    import xatlas

    if importlib.metadata.version("xatlas") != cfg["xatlas_version"]:
        raise ValueError("xatlas version mismatch")
    start = time.monotonic()
    atlas = xatlas.Atlas()
    chart, pack = xatlas.ChartOptions(), xatlas.PackOptions()
    for obj, options in ((chart, cfg["chart_options"]), (pack, cfg["pack_options"])):
        if set(options) != {k for k in dir(obj) if not k.startswith("_")}:
            raise ValueError("xatlas option schema changed")
        for k, v in options.items():
            setattr(obj, k, v)
    isolated = isolated or [set() for _ in sources]
    groups = []
    for source_index, source in enumerate(sources):
        rest = np.array(
            [i for i in range(len(source.faces)) if i not in isolated[source_index]],
            dtype=int,
        )
        subsets = ([rest] if len(rest) else []) + [
            np.array([i]) for i in sorted(isolated[source_index])
        ]
        if partitions is not None:
            subsets = partitions[source_index]
        for ids in subsets:
            used, indices = np.unique(source.faces[ids], return_inverse=True)
            groups.append(
                (
                    source_index,
                    ids,
                    make_mesh(
                        source.vertices[used],
                        indices.reshape(-1, 3),
                        source.vertex_normals[used],
                        np.zeros((len(used), 2)),
                    ),
                )
            )
    conditioning = dict(scale=1.0, rule="legacy normalized chart coordinates")
    if cfg["geometry"].get("chart_conditioning") == "power-of-two-area-margin-v1":
        from data_toolkit.synthetic.xatlas_conditioning import chart_scale
        conditioning = chart_scale(source.vertices[source.faces] for source in sources)
    for _, _, source in groups:
        atlas.add_mesh(
            np.asarray(source.vertices, np.float32) * conditioning["scale"],
            np.asarray(source.faces, np.uint32),
            normals=np.asarray(source.vertex_normals, np.float32),
        )
    atlas.generate(chart_options=chart, pack_options=pack)
    if (
        atlas.atlas_count != 1
        or min(atlas.width, atlas.height) <= 0
        or max(atlas.width, atlas.height) > cfg["validation"]["max_atlas_side"]
    ):
        raise GeometryValidationError("atlas_uv", "unsupported atlas count/dimensions")
    result, mappings = [], []
    chart_offset = 0
    group_sources = []
    for group, (source_index, face_subset, source) in enumerate(groups):
        xref, f, uv = atlas[group]
        xref = xref.astype(np.int64)
        f = f.astype(np.int64)
        if (
            not len(xref)
            or xref.min() < 0
            or xref.max() >= len(source.vertices)
            or f.min() < 0
            or f.max() >= len(xref)
        ):
            raise GeometryValidationError("atlas_uv", "invalid xatlas xref")
        original_faces, corners = correspondence(source.faces, xref, f)
        charts = np.full(len(f), -1, np.int32)
        for i in range(atlas.get_mesh_chart_count(group)):
            faces = np.asarray(atlas.get_mesh_chart(group, i).faces, dtype=int)
            if np.any(charts[faces] != -1):
                raise GeometryValidationError("atlas_uv", "duplicate chart assignment")
            charts[faces] = chart_offset + i
        chart_offset += atlas.get_mesh_chart_count(group)
        if np.any(charts < 0):
            raise GeometryValidationError("atlas_uv", "missing chart assignment")
        if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
            raise GeometryValidationError("atlas_uv", "UV units or bounds invalid")
        # Binding returns normalized UVs. Keep these final coordinates unchanged.
        indices = np.arange(f.size).reshape(-1, 3)
        mesh = make_mesh(
            source.vertices[xref[f]].reshape(-1, 3),
            indices,
            source.vertex_normals[xref[f]].reshape(-1, 3),
            uv[f].reshape(-1, 2),
        )
        validate_uv(mesh, cfg, charts)
        mapped = source.faces[original_faces[:, None], corners]
        np.testing.assert_array_equal(
            mesh.vertices[mesh.faces], source.vertices[mapped]
        )
        np.testing.assert_array_equal(
            mesh.vertex_normals[mesh.faces], source.vertex_normals[mapped]
        )
        mappings.append(
            dict(
                clean_face_ids=face_subset[original_faces],
                corner_permutation=corners,
                chart_ids=charts,
                xref=xref,
                output_indices=f,
                input_vertex_count=len(source.vertices),
                atlas_vertex_count=len(xref),
            )
        )
        result.append(mesh)
        group_sources.append(source_index)
    if len(groups) != len(sources):
        joined, joined_maps = [], []
        for source_index, source in enumerate(sources):
            chosen = [i for i, g in enumerate(group_sources) if g == source_index]
            positions = np.concatenate([result[i].vertices for i in chosen])
            normals = np.concatenate([result[i].vertex_normals for i in chosen])
            uvs = np.concatenate([result[i].visual.uv for i in chosen])
            joined.append(
                make_mesh(
                    positions, np.arange(len(positions)).reshape(-1, 3), normals, uvs
                )
            )
            combined = {
                k: np.concatenate([mappings[i][k] for i in chosen])
                for k in ("clean_face_ids", "corner_permutation", "chart_ids")
            }
            combined.update(
                input_vertex_count=len(source.vertices),
                atlas_vertex_count=sum(
                    mappings[i]["atlas_vertex_count"] for i in chosen
                ),
            )
            if sorted(combined["clean_face_ids"]) != list(range(len(source.faces))):
                raise GeometryValidationError("atlas_uv", "partition lost source faces")
            joined_maps.append(combined)
        result, mappings = joined, joined_maps
    canvas = 1 << (max(atlas.width, atlas.height) - 1).bit_length()
    for mesh in result:
        # Pure change of atlas canvas coordinates; each chart keeps the identical
        # pixel location and size. Final tangents are generated after this step.
        uv = mesh.visual.uv.copy()
        uv[:, 0] *= atlas.width / canvas
        uv[:, 1] = 1 - (1 - uv[:, 1]) * atlas.height / canvas
        mesh.visual.uv = uv
    info = dict(
        atlas_count=atlas.atlas_count,
        width=canvas,
        height=canvas,
        packed_width=atlas.width,
        packed_height=atlas.height,
        chart_count=chart_offset,
        utilization=atlas.utilization,
        texels_per_unit=atlas.texels_per_unit,
        source_texels_per_unit=atlas.texels_per_unit * conditioning["scale"],
        coordinate_conditioning=conditioning,
        padding=cfg["pack_options"]["padding"],
        elapsed_seconds=time.monotonic() - start,
        instrument=instrument(),
        geometry_groups=len(groups),
        isolated_faces=[sorted(x) for x in isolated],
    )
    return result, mappings, info


@profiled("triplanar_bake.validate_uv")
def validate_uv(mesh, cfg, charts=None):
    uv = mesh.visual.uv[mesh.faces]
    det = np.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])
    if (
        not np.isfinite(uv).all()
        or uv.min() < 0
        or uv.max() > 1
        or np.any(np.abs(det) <= cfg["validation"]["uv_area_min"])
    ):
        raise GeometryValidationError("atlas_uv", "invalid atlas UV triangles")
    if charts is not None:
        for chart in np.unique(charts):
            signs = det[charts == chart]
            if np.any(signs > 0) and np.any(signs < 0):
                raise GeometryValidationError("atlas_uv", "inconsistent winding within chart")
    return det


def charts_debug(charts, old, face):
    return [charts[old].tolist(), int(charts[face])]


@profiled("triplanar_bake.rasterize")
def rasterize(uv, chart_ids, width, height, offset, conflicts=None):
    """Pixel-center barycentrics; shared edges deterministic, interior overlap fatal."""
    points = uv * np.array([width, -height]) + [0, height]
    owner = np.full((height, width), -1, np.int32)
    bary = np.zeros((height, width, 3), np.float32)
    for fi, tri in enumerate(points):
        lo = np.maximum(0, np.ceil(tri.min(0) - offset).astype(int))
        hi = np.minimum(
            [width - 1, height - 1], np.floor(tri.max(0) - offset).astype(int)
        )
        if np.any(hi < lo):
            continue
        yy, xx = np.mgrid[lo[1] : hi[1] + 1, lo[0] : hi[0] + 1]
        d = np.stack([xx + offset[0] - tri[0, 0], yy + offset[1] - tri[0, 1]], -1)
        a, b = tri[1] - tri[0], tri[2] - tri[0]
        determinant = np.cross(a, b)
        if abs(determinant) < 1e-14:
            raise GeometryValidationError("atlas_uv", "degenerate raster triangle")
        u = np.cross(d, b) / determinant
        v = np.cross(a, d) / determinant
        bc = np.stack([1 - u - v, u, v], -1)
        inside = np.min(bc, -1) >= -1e-9
        iy, ix = yy[inside], xx[inside]
        values = bc[inside]
        previous = owner[iy, ix]
        conflict = previous >= 0
        if conflict.any():
            old_bary = bary[iy[conflict], ix[conflict]]
            interior = (values[conflict].min(-1) > 1e-6) & (old_bary.min(-1) > 1e-6)
            if np.any(interior) or np.any(
                chart_ids[previous[conflict]] != chart_ids[fi]
            ):
                if conflicts is None:
                    raise GeometryValidationError("atlas_uv",
                        f"destination atlas overlap face={fi} previous={previous[conflict].tolist()} charts={charts_debug(chart_ids, previous[conflict], fi)} bary={values[conflict].tolist()} old_bary={old_bary.tolist()}"
                    )
                conflicts.update(chart_ids[previous[conflict]].tolist())
                conflicts.add(int(chart_ids[fi]))
        free = ~conflict
        owner[iy[free], ix[free]] = fi
        bary[iy[free], ix[free]] = values[free]
    return owner, bary


@profiled("triplanar_bake.bake")
def bake(sources, destinations, mappings, materials, atlas, cfg, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    width, height = atlas["width"], atlas["height"]
    uv = np.concatenate([m.visual.uv[m.faces] for m in destinations])
    charts = np.concatenate([m["chart_ids"] for m in mappings])
    # Source arrays in destination corner order: exact index correspondence.
    source_p, source_n, ts, ws, groups, face_ids = [], [], [], [], [], []
    for group, (source, dest, mapping) in enumerate(
        zip(sources, destinations, mappings)
    ):
        faces = source.faces[
            mapping["clean_face_ids"][:, None], mapping["corner_permutation"]
        ]
        source_p.append(source.vertices[faces])
        source_n.append(source.vertex_normals[faces])
        t, w = uv_tangent_frame(
            dest.vertices, dest.faces, dest.visual.uv, dest.vertex_normals, flip_v=False
        )
        if (
            np.max(np.abs(np.linalg.norm(t, axis=-1) - 1)) > 0.002
            or not np.isin(w, [-1, 1]).all()
            or np.any(np.ptp(w, axis=1))
        ):
            raise GeometryValidationError("bake_tangent", "invalid bake Mikk frame")
        ts.append(t)
        ws.append(w)
        groups.extend([group] * len(faces))
        face_ids.extend(mapping["clean_face_ids"])
    source_p = np.concatenate(source_p)
    source_n = np.concatenate(source_n)
    ts = np.concatenate(ts)
    ws = np.concatenate(ws)
    groups = np.asarray(groups)
    face_ids = np.asarray(face_ids)
    channels = {"basecolor": 3, "roughness": 1, "metallic": 1, "normal": 3}
    accum = {
        key: np.zeros((height, width, size), np.float32)
        for key, size in channels.items()
    }
    coverage = np.zeros((height, width), np.float32)
    chart_owner = np.full((height, width), -1, np.int32)
    counts = np.zeros(len(uv), np.int64)

    def shade(iy, ix, ids, weights, contribution):
        # Bounded chunks avoid multi-gigabyte float64 temporary material arrays.
        for start in range(0, len(ids), 100000):
            sl = slice(start, start + 100000)
            fi = ids[sl]
            bc = weights[sl]
            with span("bake.barycentric_frame_preparation"):
                p = np.einsum("ij,ijk->ik", bc, source_p[fi])
                n = unit(np.einsum("ij,ijk->ik", bc, source_n[fi]))
                tangent = np.einsum("ij,ijk->ik", bc, ts[fi])
                tangent = unit(tangent - n * np.sum(n * tangent, axis=1, keepdims=True))
                bitangent = ws[fi, 0, None] * np.cross(n, tangent)
            rows, cols = iy[sl], ix[sl]
            c = np.broadcast_to(contribution, (len(ids),))[sl]
            for group in np.unique(groups[fi]):
                mask = groups[fi] == group
                values = evaluate(p[mask], n[mask], materials[group], cfg["material"])
                with span("bake.normal_frame_transform_accumulation"):
                    normal = values["normal"]
                    values["normal"] = np.stack(
                        [
                            np.sum(normal * tangent[mask], -1),
                            np.sum(normal * bitangent[mask], -1),
                            np.sum(normal * n[mask], -1),
                        ],
                        -1,
                    )
                    for key, value in values.items():
                        np.add.at(
                            accum[key], (rows[mask], cols[mask]), value * c[mask, None]
                        )
            np.add.at(coverage, (rows, cols), c)
            chart_owner[rows, cols] = charts[fi]
        np.add.at(counts, ids, 1)

    for sample, offset in enumerate(cfg["bake"]["samples"]):
        owner, bary = rasterize(uv, charts, width, height, offset)
        with span("bake.covered_texels_chart_validation"):
            iy, ix = np.nonzero(owner >= 0)
            ids = owner[iy, ix]
            bc = bary[iy, ix]
            old = chart_owner[iy, ix]
            clash = (old >= 0) & (old != charts[ids])
            if clash.any():
                raise GeometryValidationError("atlas_uv", "multiple charts share destination pixel")
        shade(iy, ix, ids, bc, 1 / len(cfg["bake"]["samples"]))
        np.savez_compressed(
            output / f"samples_{sample}.npz",
            triangle=owner,
            barycentric=bary,
            offset=offset,
            group=groups,
            clean_face_id=face_ids,
        )
    # A subpixel face may miss every quadrature point. Its centroid contributes
    # area-weighted to its containing texel, only within the same chart. Record
    # these additional original-surface samples explicitly (never a ray fallback).
    missing = np.flatnonzero(counts == 0)
    supplemental = []
    for fi in missing:
        pixel = uv[fi].mean(0) * [width, -height] + [0, height]
        x, y = np.floor(pixel).astype(int)
        x = int(np.clip(x, 0, width - 1))
        y = int(np.clip(y, 0, height - 1))
        if chart_owner[y, x] not in (-1, charts[fi]):
            raise GeometryValidationError("atlas_uv", "subpixel chart collision")
        area = (
            abs(np.cross(uv[fi, 1] - uv[fi, 0], uv[fi, 2] - uv[fi, 0]))
            * 0.5
            * width
            * height
        )
        supplemental.append((fi, y, x, min(float(area), 1.0)))
    if supplemental:
        s = np.asarray(supplemental)
        shade(
            s[:, 1].astype(int),
            s[:, 2].astype(int),
            s[:, 0].astype(int),
            np.full((len(s), 3), 1 / 3),
            s[:, 3],
        )
    np.savez_compressed(
        output / "supplemental.npz",
        samples=np.asarray(supplemental),
        barycentric=np.full((len(supplemental), 3), 1 / 3),
    )
    valid = coverage > 0
    if not valid.any() or np.any(counts == 0):
        raise GeometryValidationError("atlas_uv", "uncovered atlas/face")
    with span("bake.dilation_chart_ownership"):
        nearest = distance_transform_edt(
            ~valid, return_distances=False, return_indices=True
        )
        fill = ~valid
        owner_dilated = chart_owner.copy()
        owner_dilated[fill] = chart_owner[nearest[0][fill], nearest[1][fill]]
    maps = {}
    with span("bake.normalization_dilation_serialization"):
        for key, a in accum.items():
            a[valid] /= coverage[valid, None]
            if key == "normal":
                a[valid] = unit(a[valid]) * 0.5 + 0.5
            elif key == "basecolor":
                a[valid] = linear_to_srgb(a[valid])
            before = a[valid].copy()
            a[fill] = a[nearest[0][fill], nearest[1][fill]]
            if key == "normal":
                a[~(valid | fill)] = [0.5, 0.5, 1]
            np.testing.assert_array_equal(a[valid], before)
            encoded = np.round(np.clip(a, 0, 1) * 255).astype(np.uint8)
            image = Image.fromarray(encoded[..., 0] if encoded.shape[-1] == 1 else encoded)
            image.save(output / (key + ".png"))
            maps[key] = image
        np.savez_compressed(
            output / "coverage.npz",
            coverage=coverage,
            chart=chart_owner,
            padded_chart=owner_dilated,
            face_sample_counts=counts,
        )
    for dest, t, w in zip(
        destinations, ts_split(ts, destinations), ts_split(ws, destinations)
    ):
        t2, w2 = uv_tangent_frame(
            dest.vertices, dest.faces, dest.visual.uv, dest.vertex_normals, flip_v=False
        )
        np.testing.assert_array_equal(t, t2)
        np.testing.assert_array_equal(w, w2)
    return maps, dict(
        surface_pixels=int(valid.sum()),
        padded_pixels=int(fill.sum()),
        uncovered_faces=int((counts == 0).sum()),
        supplemental_subpixel_faces=len(supplemental),
        conflicting_samples=0,
        tangent_regeneration="exact",
        sampling="2x2 quadrature plus recorded subpixel centroid area contributions",
    )


def ts_split(array, destinations):
    return np.split(array, np.cumsum([len(m.faces) for m in destinations])[:-1])


def attach_material(destinations, maps):
    import trimesh

    mr = np.zeros((*np.asarray(maps["roughness"]).shape, 3), np.uint8)
    mr[..., 0] = 255
    mr[..., 1] = np.asarray(maps["roughness"])
    mr[..., 2] = np.asarray(maps["metallic"])
    material = trimesh.visual.material.PBRMaterial(
        name="B2 baked original-surface field",
        baseColorTexture=maps["basecolor"],
        normalTexture=maps["normal"],
        metallicRoughnessTexture=Image.fromarray(mr),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        baseColorFactor=[255, 255, 255, 255],
    )
    for mesh in destinations:
        mesh.visual = trimesh.visual.TextureVisuals(
            uv=copy.deepcopy(mesh.visual.uv), material=material
        )


def unwrap_nonoverlapping(sources, cfg, output, *, timing=None):
    """Conservative regrouping changes chart boundaries, never source geometry."""
    from data_toolkit.synthetic.assembly_audit import atomic_json

    isolated = [set() for _ in sources]
    attempts = []
    partitions = None
    mark = timing or (lambda stage: None)
    for attempt in range(cfg["atlas_storage"]["max_attempts"]):
        mark(f"xatlas_pack_attempt_{attempt}")
        dest, mappings, atlas = unwrap(
            sources, cfg, isolated=isolated, partitions=partitions
        )
        mark(f"xatlas_overlap_audit_attempt_{attempt}")
        uv = np.concatenate([m.visual.uv[m.faces] for m in dest])
        charts = np.concatenate([m["chart_ids"] for m in mappings])
        conflicts = overlapping_charts(uv, charts)
        for offset in cfg["bake"]["samples"]:
            rasterize(uv, charts, atlas["width"], atlas["height"], offset, conflicts)
        attempts.append(
            dict(attempt=attempt, conflicting_charts=sorted(conflicts), atlas=atlas)
        )
        atomic_json(Path(output) / "chart_partition_attempts.json", attempts)
        if not conflicts:
            atlas["partition_attempts"] = len(attempts)
            mark(None)
            return dest, mappings, atlas
        mark(f"xatlas_repartition_attempt_{attempt}")
        np.savez_compressed(
            Path(output) / f"overlap_attempt_{attempt}.npz",
            uv=uv,
            charts=charts,
            conflicting_charts=sorted(conflicts),
        )
        partitions = []
        for i, m in enumerate(mappings):
            subsets = []
            for chart in np.unique(m["chart_ids"]):
                ids = m["clean_face_ids"][m["chart_ids"] == chart]
                if chart in conflicts:
                    isolated[i].update(ids.tolist())
                    subsets.extend(np.array([face]) for face in sorted(ids))
                else:
                    subsets.append(ids)
            partitions.append(subsets)
    raise GeometryValidationError("atlas_uv", "atlas overlap persists after source-triangle partition")


def overlapping_charts(uv, chart_ids, bins=128):
    """Continuous triangle SAT audit, including overlaps smaller than one texel.

    A uniform broad phase avoids all-pairs work; strict positive intersection
    excludes shared edges/vertices. The tolerance is 1e-12 normalized UV units.
    """
    buckets = {}
    for i, tri in enumerate(uv):
        lo = np.clip(np.floor(tri.min(0) * bins).astype(int), 0, bins - 1)
        hi = np.clip(np.floor(tri.max(0) * bins).astype(int), 0, bins - 1)
        for y in range(lo[1], hi[1] + 1):
            for x in range(lo[0], hi[0] + 1):
                buckets.setdefault((y, x), []).append(i)
    pairs = set()
    for faces in buckets.values():
        for i, first in enumerate(faces):
            pairs.update((first, second) for second in faces[i + 1 :])
    result = set()
    pairs = np.asarray(sorted(pairs), dtype=int)
    for start in range(0, len(pairs), 50000):
        indices = pairs[start : start + 50000]
        a = uv[indices[:, 0]]
        b = uv[indices[:, 1]]
        edges = np.concatenate([a[:, [1, 2, 0]] - a, b[:, [1, 2, 0]] - b], axis=1)
        axes = np.stack([-edges[..., 1], edges[..., 0]], -1)
        axes /= np.maximum(np.linalg.norm(axes, axis=-1, keepdims=True), 1e-30)
        pa = np.einsum("nvd,nad->nva", a, axes)
        pb = np.einsum("nvd,nad->nva", b, axes)
        overlap = np.minimum(pa.max(1), pb.max(1)) - np.maximum(pa.min(1), pb.min(1))
        interior = np.all(overlap > 1e-12, axis=1)
        result.update(chart_ids[indices[interior].ravel()].tolist())
    return result
