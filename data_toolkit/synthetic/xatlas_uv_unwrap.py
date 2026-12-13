"""Controlled xatlas 0.0.11 adapter; no source UV hints or geometry repair."""

from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import numpy as np
import trimesh
from data_toolkit.synthetic.assembly_audit import sha_file

POLICY = Path(__file__).with_name("xatlas_uv_policy.json")


def load_policy(path=None):
    cfg = json.loads(Path(path or POLICY).read_text())
    if (
        cfg["uv_policy"] != "xatlas_regenerated"
        or cfg["chart_options"]["use_input_mesh_uvs"]
        or not cfg["chart_options"]["fix_winding"]
    ):
        raise ValueError("unsupported xatlas policy")
    if (
        cfg["pack_options"]["rotate_charts"]
        or cfg["pack_options"]["rotate_charts_to_axis"]
    ):
        raise ValueError("xatlas rotations must be disabled")
    return cfg


def instrument():
    import xatlas

    return dict(
        version=importlib.metadata.version("xatlas"),
        binary_sha256=sha_file(xatlas.__file__),
        python=platform.python_version(),
        numpy=np.__version__,
    )


def make_mesh(p, f, n, uv):
    m = trimesh.Trimesh(p, f, process=False)
    m._cache["vertex_normals"] = np.array(n, copy=True)
    m.visual = trimesh.visual.TextureVisuals(uv=np.array(uv, copy=True))
    return m


def unwrap(source, cfg=None):
    import xatlas

    cfg = cfg or load_policy()
    if importlib.metadata.version("xatlas") != cfg["xatlas_version"]:
        raise ValueError("xatlas version mismatch")
    c, p = xatlas.ChartOptions(), xatlas.PackOptions()
    for obj, options in ((c, cfg["chart_options"]), (p, cfg["pack_options"])):
        if set(options) != {k for k in dir(obj) if not k.startswith("_")}:
            raise ValueError("xatlas option schema changed")
        for k, v in options.items():
            setattr(obj, k, v)
    atlas = xatlas.Atlas()
    atlas.add_mesh(
        np.asarray(source.vertices, dtype=np.float32),
        np.asarray(source.faces, dtype=np.uint32),
        normals=np.asarray(source.vertex_normals, dtype=np.float32),
    )
    atlas.generate(chart_options=c, pack_options=p)
    xref, faces, normalized = atlas[0]
    xref, faces = xref.astype(np.int64), faces.astype(np.int64)
    if (
        faces.shape != source.faces.shape
        or xref.min() < 0
        or xref.max() >= len(source.vertices)
        or faces.max() >= len(xref)
    ):
        raise ValueError("XATLAS:invalid_mapping")
    if not np.array_equal(xref[faces], source.faces):
        raise ValueError("XATLAS:face_corner_mapping_changed")
    chart = np.full(len(faces), -1, np.int64)
    for i in range(atlas.get_mesh_chart_count(0)):
        ff = np.asarray(atlas.get_mesh_chart(0, i).faces, dtype=np.int64)
        if np.any(chart[ff] != -1):
            raise ValueError("XATLAS:duplicate_chart_membership")
        chart[ff] = i
    if np.any(chart < 0) or atlas.width <= 0 or atlas.height <= 0:
        raise ValueError("XATLAS:missing_chart")
    # Recover isotropic pixel coordinates. The binding normalizes axes separately.
    uv = np.asarray(normalized, dtype=float) * [atlas.width, atlas.height]
    if not np.isfinite(uv).all():
        raise ValueError("XATLAS:nonfinite_uv")
    # Expanded corners keep each chart independent, including authored normal seams.
    indices = np.arange(faces.size).reshape(-1, 3)
    mesh = make_mesh(
        source.vertices[xref[faces]].reshape(-1, 3),
        indices,
        source.vertex_normals[xref[faces]].reshape(-1, 3),
        uv[faces].reshape(-1, 2),
    )
    arrays = dict(
        positions=np.asarray(mesh.vertices),
        normals=np.asarray(mesh.vertex_normals),
        faces=indices,
        uv=np.asarray(mesh.visual.uv),
        chart_ids=chart,
        xref=xref,
        output_indices=faces,
        source_faces=np.asarray(source.faces),
        atlas_dimensions=np.array([atlas.width, atlas.height]),
    )
    return mesh, arrays


def array_digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        a = np.ascontiguousarray(arrays[key])
        h.update(key.encode())
        h.update(a.dtype.str.encode())
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()
