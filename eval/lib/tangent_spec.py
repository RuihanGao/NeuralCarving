"""tangent_spec.py — glTF `TANGENT.w` spec compliance: check, and repair.

WHICH HANDEDNESS IS THE RIGHT ONE
    glTF defines the shading bitangent as `B = w * cross(N, T)`, so a shipped `w`
    is only meaningful RELATIVE TO THE UV STORED ALONGSIDE IT. The non-obvious part
    is which UV orientation that comparison has to be made in.

    glTF stores UV top-down — `v = 0` is the TOP row of the image — while normal
    maps follow the OpenGL "+Y up" convention, where the green channel points toward
    the top of the image. Top-of-image is the `-v` direction, so the bitangent the
    green channel addresses is `dP/d(1-v)`, not `dP/dv`. Blender reaches the same
    frame by a different route: its glTF importer flips V on load and then recomputes
    mikktspace on the flipped UV. `recompute_handedness` therefore derives `w` from
    `1 - v` by default; `flip_v=False` gives the raw `dP/dv` handedness, which is the
    quantity the bake's own atlas rasterisation works in and is NOT what ships.

HISTORY — THREE CONVENTIONS SHIPPED, ONE OF THEM CORRECT
    Pinning this down took two referents that disagree unless the convention is right:
    the Blender sphere round-trip (Blender ignores the TANGENT accessor entirely and
    sees only the stored UV) and `eval/lib/tbn_selfcheck` (three.js semantics: reads
    the accessor verbatim and never consults the UV). Neither alone is sufficient.

        bake tangents on   shipped w      selfcheck   Blender sphere
        1 - uv             w(1-uv)          0.43 deg     1.707   <- correct
        1 - uv             w(uv)           40.49 deg     1.714   <- df30e85, 2026-08-03
        uv                 w(uv)            0.43 deg    30.113   <- reverted 2026-08-18

    `df30e85` rewrote `w` to `w(uv)` on the reasoning that the exporter writes the
    unflipped UV, which is true but immaterial: both consumers want the `1 - v`
    handedness anyway. It broke three.js and left Blender untouched. The 2026-08-18
    change then moved the bake's tangents to match that `w`, which fixed three.js and
    broke Blender. Only moving both back satisfies each. Full write-up:
    `_plans/week_20260813_experiment_plan.md` WS1 Phase 4e.

WHY THE REPAIR RECOMPUTES RATHER THAN NEGATES
    Blanket-negating `w` would fix today's files and silently corrupt any GLB that was
    already compliant — including, eventually, output from a fixed writer. Deriving
    `w` from the file's own (POSITION, NORMAL, TEXCOORD_0, indices) is what a
    spec-compliant consumer does, so the repair converges to the same answer no matter
    how many times it runs, and is a no-op on a correct file.

Pure numpy + pygltflib. No torch / cumesh / nvdiffrast, so it is importable from the
uv venv as well as from inside the container.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

_COMPONENT_DTYPE = {5120: "i1", 5121: "u1", 5122: "i2", 5123: "u2", 5125: "u4", 5126: "f4"}
_NUM_COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _normalize(a: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), eps)


def _accessor_array(gltf, blob: bytes, idx: int) -> np.ndarray:
    """Read accessor `idx` as (count, ncomp) float64, honouring byteStride."""
    acc = gltf.accessors[idx]
    bv = gltf.bufferViews[acc.bufferView]
    offset = (bv.byteOffset or 0) + (acc.byteOffset or 0)
    n = acc.count
    ncomp = _NUM_COMPONENTS[acc.type]
    dt = np.dtype("<" + _COMPONENT_DTYPE[acc.componentType])
    stride = bv.byteStride or (ncomp * dt.itemsize)
    raw = np.frombuffer(blob, np.uint8, count=stride * n, offset=offset).reshape(n, stride)
    out = np.zeros((n, ncomp), dtype=dt)
    for c in range(ncomp):
        s = c * dt.itemsize
        out[:, c] = raw[:, s:s + dt.itemsize].copy().view(dt).ravel()
    return out.astype(np.float64)


def read_primitive_attrs(glb_path) -> list[dict]:
    """One dict per primitive: POSITION / NORMAL / TEXCOORD_0 / indices / TANGENT.

    Missing attributes are absent from the dict rather than zero-filled — a caller
    that silently treats a missing NORMAL as (0,0,0) would compute a handedness of
    +1 everywhere and call the file compliant.
    """
    from pygltflib import GLTF2

    gltf = GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""
    out = []
    for mesh_i, mesh in enumerate(gltf.meshes or []):
        for prim_i, prim in enumerate(mesh.primitives or []):
            attrs = prim.attributes
            d: dict = {"mesh": mesh_i, "prim": prim_i}
            for name in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT"):
                idx = getattr(attrs, name, None)
                if idx is not None:
                    d[name] = _accessor_array(gltf, blob, idx)
            if prim.indices is not None:
                d["indices"] = _accessor_array(
                    gltf, blob, prim.indices).astype(np.int64).ravel().reshape(-1, 3)
            out.append(d)
    return out


def recompute_handedness(positions: np.ndarray, normals: np.ndarray,
                         uvs: np.ndarray, faces: np.ndarray,
                         flip_v: bool = True) -> np.ndarray:
    """Per-vertex glTF handedness `w in {-1,+1}` implied by (P, N, UV, F).

    Area-free accumulation of the per-face dP/du, dP/dv basis over incident faces,
    Gram-Schmidt of T against N, then `w = sign(dot(cross(N,T), B_acc))` — the
    inverse of the spec's `B = w * cross(N, T)`. Vertices whose accumulated basis is
    degenerate (zero-area UV, unreferenced vertex) get +1, matching the glTF default
    and the convention standard exporters use for isolated vertices.

    `flip_v=True` (the default, and the only thing that should ever ship) takes the
    Jacobian on `1 - v`, because that is the bitangent the normal map's green channel
    addresses under glTF's top-down UV and OpenGL "+Y up" texture convention — see
    the module docstring. `flip_v=False` gives the raw `dP/dv` handedness; only code
    reasoning about an atlas in its own rasterisation order wants that. A V-only flip
    leaves the tangent DIRECTION untouched and negates `w`, so the two differ by
    exactly a global sign.
    """
    P = np.asarray(positions, dtype=np.float64)
    N = _normalize(np.asarray(normals, dtype=np.float64))
    UV = np.asarray(uvs, dtype=np.float64)
    if flip_v:
        UV = UV.copy()
        UV[:, 1] = 1.0 - UV[:, 1]
    F = np.asarray(faces, dtype=np.int64)

    e1 = P[F[:, 1]] - P[F[:, 0]]
    e2 = P[F[:, 2]] - P[F[:, 0]]
    d1 = UV[F[:, 1]] - UV[F[:, 0]]
    d2 = UV[F[:, 2]] - UV[F[:, 0]]

    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    # Degenerate UV triangles contribute nothing rather than exploding the accumulator.
    inv = np.where(np.abs(det) < 1e-20, 0.0, 1.0 / np.where(det == 0.0, 1.0, det))
    t_face = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv[:, None]
    b_face = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv[:, None]

    T_acc = np.zeros_like(P)
    B_acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(T_acc, F[:, k], t_face)
        np.add.at(B_acc, F[:, k], b_face)

    T = _normalize(T_acc - N * np.sum(T_acc * N, axis=1, keepdims=True))
    w = np.where(np.sum(np.cross(N, T) * B_acc, axis=1) < 0.0, -1.0, 1.0)
    return w


def check_tangent_spec(glb_path, agree_threshold: float = 0.99) -> list[dict]:
    """Per-primitive compliance report.

    `frac_w_agree` is the fraction of vertices whose stored `w` matches the
    handedness implied by the file's own UV. `tangent_angle_median_deg` is reported
    alongside it because the two failure modes are different repairs: a wrong `w`
    with a correct direction is the V-flip bug this module fixes, whereas a large
    angle means the tangent xyz itself is wrong and negating `w` would only hide it.
    """
    reports = []
    for d in read_primitive_attrs(glb_path):
        rep = {"mesh": d["mesh"], "prim": d["prim"], "has_tangent": "TANGENT" in d,
               "n_verts": int(len(d["POSITION"])) if "POSITION" in d else 0,
               "frac_w_agree": None, "tangent_angle_median_deg": None, "ok": True}
        need = ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT", "indices")
        if not all(k in d for k in need):
            rep["ok"] = True          # nothing shipped, nothing to contradict
            rep["reason"] = "no TANGENT accessor" if "TANGENT" not in d \
                else "missing POSITION/NORMAL/TEXCOORD_0/indices"
            reports.append(rep)
            continue
        w_true = recompute_handedness(d["POSITION"], d["NORMAL"],
                                      d["TEXCOORD_0"], d["indices"])
        stored = d["TANGENT"]
        agree = float(np.mean(np.sign(stored[:, 3]) == w_true))
        ang = np.degrees(np.arccos(np.clip(np.sum(
            _normalize(stored[:, :3]) * _normalize(_tangent_dirs(d)), axis=1), -1, 1)))
        rep["frac_w_agree"] = agree
        rep["tangent_angle_median_deg"] = float(np.nanmedian(ang))
        rep["ok"] = agree >= agree_threshold
        reports.append(rep)
    return reports


def _tangent_dirs(d: dict) -> np.ndarray:
    """Recomputed tangent xyz for the same primitive (direction only)."""
    P, UV, F = d["POSITION"], d["TEXCOORD_0"], d["indices"]
    N = _normalize(d["NORMAL"])
    e1 = P[F[:, 1]] - P[F[:, 0]]
    e2 = P[F[:, 2]] - P[F[:, 0]]
    d1 = UV[F[:, 1]] - UV[F[:, 0]]
    d2 = UV[F[:, 2]] - UV[F[:, 0]]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    inv = np.where(np.abs(det) < 1e-20, 0.0, 1.0 / np.where(det == 0.0, 1.0, det))
    t_face = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv[:, None]
    T_acc = np.zeros_like(P)
    for k in range(3):
        np.add.at(T_acc, F[:, k], t_face)
    return T_acc - N * np.sum(T_acc * N, axis=1, keepdims=True)


def write_tangent_accessor(glb_path, tangents_v4: np.ndarray) -> None:
    """Append (or overwrite) a vec4 float32 TANGENT accessor on every primitive.

    Used by the tests to plant a known-bad accessor, and by `repair_tangent_handedness`
    to write the corrected one. Always appends a fresh bufferView rather than editing
    in place: the existing one may be shared, interleaved, or shorter than the new data.
    """
    from pygltflib import GLTF2, Accessor, BufferView

    glb_path = Path(glb_path)
    arr = np.ascontiguousarray(np.asarray(tangents_v4, dtype=np.float32))
    if arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"tangents must be (V, 4); got {arr.shape}")
    raw = arr.tobytes()

    gltf = GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""
    pad = (-len(blob)) % 4
    offset = len(blob) + pad
    new_blob = blob + (b"\x00" * pad) + raw

    gltf.bufferViews.append(BufferView(buffer=0, byteOffset=offset,
                                       byteLength=len(raw), target=34962))
    gltf.accessors.append(Accessor(bufferView=len(gltf.bufferViews) - 1, byteOffset=0,
                                   componentType=5126, count=arr.shape[0], type="VEC4"))
    idx = len(gltf.accessors) - 1
    for mesh in gltf.meshes or []:
        for prim in mesh.primitives or []:
            prim.attributes.TANGENT = idx
    gltf.buffers[0].byteLength = len(new_blob)
    gltf.set_binary_blob(new_blob)
    gltf.save(str(glb_path))


def repair_tangent_handedness(glb_path, out_path: Optional[Path] = None) -> int:
    """Rewrite TANGENT.w to the handedness the file's own UV implies.

    "Implies" means `recompute_handedness`'s default, i.e. the Jacobian on `1 - v`,
    which is the frame both Blender and a spec-conforming glTF renderer build (module
    docstring). This is also the migration path for GLBs baked between 2026-08-03 and
    2026-08-18, which shipped the negation: run it on the file and `w` converges to
    the right sign without re-baking. It rewrites only `w`, so the normal texture,
    the geometry and the tangent directions are all bit-identical afterwards.

    Returns the number of vertices whose `w` changed — 0 means the file was already
    compliant, which makes this safe to call unconditionally and safe to re-run.
    Tangent xyz is passed through untouched: it is invariant under the V-flip that
    causes the bug, and rewriting it would change the shipped frame for reasons this
    function has not verified.
    """
    glb_path = Path(glb_path)
    if out_path is not None and Path(out_path) != glb_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(glb_path.read_bytes())
        glb_path = out_path

    prims = read_primitive_attrs(glb_path)
    usable = [d for d in prims
              if all(k in d for k in ("POSITION", "NORMAL", "TEXCOORD_0",
                                      "TANGENT", "indices"))]
    if not usable:
        return 0
    if len(usable) > 1:
        # Every writer in this repo shares ONE tangent accessor across all primitives
        # (see `write_tangent_accessor`). Rewriting per-primitive frames needs a
        # per-primitive accessor layout, which no caller produces today — refuse rather
        # than write the last primitive's tangents onto all of them.
        raise NotImplementedError(
            f"{glb_path}: {len(usable)} primitives carry TANGENT; per-primitive repair "
            f"is not implemented (all writers here share a single accessor)")

    d = usable[0]
    w_true = recompute_handedness(d["POSITION"], d["NORMAL"],
                                  d["TEXCOORD_0"], d["indices"])
    stored = d["TANGENT"].copy()
    n_changed = int(np.sum(np.sign(stored[:, 3]) != w_true))
    if n_changed == 0:
        return 0
    stored[:, 3] = w_true
    write_tangent_accessor(glb_path, stored)
    return n_changed


def negate_tangent_w(glb_path, out_path: Optional[Path] = None) -> int:
    """Negate `TANGENT.w`, leaving tangent xyz and everything else untouched.

    NOT A REPAIR PATH. This is the *inverse* of `repair_tangent_handedness`, and its
    one legitimate use is reconstructing a pre-repair referent: the 2026-08-18
    campaign repair rewrote 410 GLBs in place, so the shipped "before" files no
    longer exist to compare a viewer's before/after panes against. Because the
    repair moved nothing but the sign of `w`, negating `w` on a repaired file
    reproduces the pre-repair frame exactly — which is what makes a reconstructed
    before-pane an honest referent rather than a re-bake that would differ in atlas
    resampling and UV layout as well.

    Unlike the repair this is *not* convergent: it is its own inverse and carries no
    marker, so running it twice returns the file to compliance and running it once on
    an already-broken file makes it compliant. Never point it at a pool.

    Returns the number of vertices whose `w` changed, or 0 if the file carries no
    usable TANGENT accessor.
    """
    glb_path = Path(glb_path)
    if out_path is not None and Path(out_path) != glb_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(glb_path.read_bytes())
        glb_path = out_path

    prims = [d for d in read_primitive_attrs(glb_path) if "TANGENT" in d]
    if not prims:
        return 0
    if len(prims) > 1:
        raise NotImplementedError(
            f"{glb_path}: {len(prims)} primitives carry TANGENT; per-primitive "
            f"rewriting is not implemented")

    stored = prims[0]["TANGENT"].copy()
    stored[:, 3] = -stored[:, 3]
    write_tangent_accessor(glb_path, stored)
    return int(len(stored))


def negate_normal_texture_green(glb_path, out_path: Optional[Path] = None) -> int:
    """Negate the green channel of every embedded normal texture, in place.

    NOT A REPAIR PATH — DO NOT USE ON CAMPAIGN ASSETS. This was written on
    2026-08-18 to migrate legacy bakes, on the premise that the shipped atlas was
    encoded in the wrong tangent-space y sign. That premise was wrong: the atlas is
    correct and it was `TANGENT.w` that was negated (module docstring, "three
    conventions shipped"). Negating green would make the file self-consistent again
    while leaving both it and every consumer one sign away from the truth, and it is
    lossy — an 8-bit round trip through PNG re-encode, per texture. The real
    migration is `repair_tangent_handedness`, which rewrites 4 bytes per vertex and
    touches no pixels; the driver is
    `tools/experiments/normal_debug/repair_legacy_normal_green.py`.

    Kept because it is the cleanest way to synthesise a green-negated GLB as a TEST
    FIXTURE, and because the repack it does (rewriting one bufferView's contents
    without disturbing any accessor index) is exercised by tests that would
    otherwise have no subject.

    Returns the number of images rewritten; 0 means the file has no embedded
    normal texture and nothing was touched. The operation is its own inverse, so
    a double application is a no-op rather than a corruption — but it is NOT
    idempotent, and there is no marker in the file saying it has been applied.

    The whole binary chunk is repacked so the rewritten PNG can change size; every
    bufferView keeps its index, so accessors, images and the TANGENT accessor all
    stay valid. Images referenced by `uri` instead of a bufferView are refused
    rather than silently skipped.
    """
    import io

    from PIL import Image
    from pygltflib import GLTF2

    glb_path = Path(glb_path)
    if out_path is not None and Path(out_path) != glb_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(glb_path.read_bytes())
        glb_path = out_path

    gltf = GLTF2().load(str(glb_path))
    blob = gltf.binary_blob() or b""

    img_idx = set()
    for mat in gltf.materials or []:
        nt = getattr(mat, "normalTexture", None)
        if nt is None:
            continue
        img_idx.add(gltf.textures[nt.index].source)
    if not img_idx:
        return 0

    replacement: dict[int, bytes] = {}
    for i in sorted(img_idx):
        image = gltf.images[i]
        if image.bufferView is None:
            raise NotImplementedError(
                f"{glb_path}: normal texture image {i} is referenced by uri "
                f"({image.uri!r}), not an embedded bufferView")
        bv = gltf.bufferViews[image.bufferView]
        s = bv.byteOffset or 0
        arr = np.asarray(Image.open(io.BytesIO(blob[s:s + bv.byteLength])).convert("RGB"))
        arr = arr.copy()
        arr[..., 1] = 255 - arr[..., 1]
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="PNG")
        replacement[image.bufferView] = buf.getvalue()
        image.mimeType = "image/png"

    # Repack: bufferView indices are preserved, only offsets/lengths move.
    out = bytearray()
    for bi, bv in enumerate(gltf.bufferViews or []):
        data = replacement.get(bi)
        if data is None:
            s = bv.byteOffset or 0
            data = blob[s:s + bv.byteLength]
        out += b"\x00" * ((-len(out)) % 4)
        bv.byteOffset = len(out)
        bv.byteLength = len(data)
        out += data

    gltf.buffers[0].byteLength = len(out)
    gltf.set_binary_blob(bytes(out))
    gltf.save(str(glb_path))
    return len(replacement)
