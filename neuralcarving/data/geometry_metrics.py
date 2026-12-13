"""Authenticated source/reconstruction geometry measurements."""
import numpy as np
FLOOR_SEED_OFFSET = 104729

def load_scene_mesh(path, process: bool = False):
    """Every primitive of a GLB, each under its own node transform.

    `trimesh.load(..., force='mesh')` was drawing only the first geometry of
    some assembled scenes, which made a multi-part asset look like a one-part
    one. This walks `scene.graph.nodes_geometry` instead, so an instanced
    geometry referenced by two nodes contributes twice, as it should.

    Lived in `ws1_q_recon_integrity.py` as a local `load()`; folded in here so
    the probes import it rather than each re-deriving it.
    """
    import trimesh
    s = trimesh.load(path, force='scene', process=process)
    V, F, off = [], [], 0
    for node in s.graph.nodes_geometry:
        Tm, gname = s.graph[node]
        g = s.geometry.get(gname)
        if not isinstance(g, trimesh.Trimesh) or not len(g.faces):
            continue
        v = trimesh.transform_points(np.asarray(g.vertices, float), Tm)
        V.append(v)
        F.append(np.asarray(g.faces, np.int64) + off)
        off += len(v)
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.concatenate(V), np.concatenate(F)

def normalize_unit_box(v, extent: float = 0.99999):
    """Centre on the aabb centre and scale UNIFORMLY by the longest axis.

    Uniform is the load-bearing word. Per-axis normalisation folds the thing
    being measured into the normalisation -- that was instrument bug 3, where a
    per-mesh bounding-box normalisation ended up inside the voxel-spacing
    statistic and then inside G2's grid-plane residual.

    Lived in `ws1_q_recon_integrity.py` as a local `norm()`.
    """
    v = np.asarray(v, float)
    if len(v) == 0:
        return v
    lo, hi = v.min(0), v.max(0)
    span = float((hi - lo).max())
    if span <= 0:
        return v - (lo + hi) / 2.0
    return (v - (lo + hi) / 2.0) * (extent / span)

def _face_normals_areas(v, f):
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    cr = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    area = 0.5 * np.linalg.norm(cr, axis=-1)
    n = cr / np.maximum(np.linalg.norm(cr, axis=-1, keepdims=True), 1e-30)
    return n, area

def _ortho_silhouette(v, f, axis, res):
    """Rasterise an orthographic silhouette down `axis` into a res x res mask."""
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    keep = [i for i in range(3) if i != axis]
    p = v[:, keep]
    return p, f

def _splat_mask(pts, keep, lo, span, res):
    """Area-weighted point splat of one mesh's samples into a res x res mask."""
    q = (pts[:, keep] - lo[keep]) / span[keep] * (res - 1)
    mask = np.zeros((res, res), bool)
    if len(q):
        ij = np.clip(np.rint(q).astype(np.int64), 0, res - 1)
        mask[ij[:, 1], ij[:, 0]] = True
        # a point splat leaves pinholes where the sample density is thin; one
        # binary closing fills them without growing the silhouette, which is
        # what keeps the IoU comparable
        mask = _close_mask(mask)
    return mask

def _mask_iou(ma, mb):
    """IoU of two silhouette masks, or NaN when neither drew anything.

    NaN and not 1.0. An empty union means the axis carries no information --
    two zero-area meshes, or a mesh too small to reach a pixel of the shared
    frame -- and 1.0 there reads as a perfect match with zero deficit, which is
    the strongest possible claim made from no evidence at all.
    """
    union = float((ma | mb).sum())
    if union <= 0:
        return float('nan')
    return float((ma & mb).sum()) / union

def silhouette_iou(v_a, f_a, v_b, f_b, res: int = 256, axes=(0, 1, 2),
                   bounds=None, n_samples: int | None = None,
                   seed: int = 0) -> dict:
    """Mean IoU of orthographic silhouettes over `axes`, in a SHARED frame.

    The two meshes are rasterised into one common bounding box (the union of
    theirs unless `bounds` is given), so a difference in scale or centring
    shows up as a lower IoU instead of being normalised away -- that is what
    makes this the discriminator for G5.

    `n_samples` swaps the exact per-triangle rasterisation for an
    area-weighted point splat of that many samples per mesh. `_raster_mask` is
    a Python loop over FACES, so on a RAW dual-grid extraction at 1024 --
    millions of triangles before any decimation -- the exact path is the whole
    runtime of a population sweep. Agreement with the exact path is pinned by
    tier-1 (`test_sampled_silhouette_*`).

    Returns a dict, not a float, because the sampled path DOES NOT REACH 1.0
    against an identical mesh: two independent draws disagree on the boundary
    pixels, and the self-IoU sits around 0.998 at 200k samples and res 256.
    Reading the value against 1.0 instead of against that was instrument bug 1,
    and it is the reason `deficit` -- not `iou` -- is the number to compare
    across assets. On the exact path the floor is 1.0 by construction (the two
    masks are built from the same triangles), and it is returned as such rather
    than recomputed.

      iou         the measurement
      self_floor  mesh A against an INDEPENDENT draw of itself, same frame
      deficit     self_floor - iou; zero when B is indistinguishable from A
    """
    va = np.asarray(v_a, float).reshape(-1, 3)
    vb = np.asarray(v_b, float).reshape(-1, 3)
    if len(va) == 0 or len(vb) == 0 or len(np.asarray(f_a)) == 0 \
            or len(np.asarray(f_b)) == 0:
        # an empty mesh has no silhouette and no bounding box. NaN, not 1.0:
        # two empty meshes are not "identical", they are unmeasured, and a 1.0
        # here would read as a perfect match in a sweep.
        return {'iou': float('nan'), 'self_floor': float('nan'),
                'deficit': float('nan'),
                'floor': {'kind': 'self_sample', 'self_iou': float('nan'),
                          'exact': n_samples is None, 'n_samples': n_samples,
                          'res': int(res), 'axes': list(axes),
                          'empty_input': True}}
    if bounds is None:
        lo = np.minimum(va.min(0), vb.min(0))
        hi = np.maximum(va.max(0), vb.max(0))
    else:
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
    span = np.maximum(hi - lo, 1e-12)

    pts_a = pts_b = pts_a2 = None
    if n_samples is not None:
        rng = np.random.default_rng(seed)
        pts_a = sample_surface(va, f_a, n_samples, rng)
        pts_b = sample_surface(vb, f_b, n_samples, rng)
        pts_a2 = sample_surface(
            va, f_a, n_samples, np.random.default_rng(seed + FLOOR_SEED_OFFSET))

    ious, floors = [], []
    for axis in axes:
        keep = [i for i in range(3) if i != axis]
        if n_samples is not None:
            ma = _splat_mask(pts_a, keep, lo, span, res)
            mb = _splat_mask(pts_b, keep, lo, span, res)
            ma2 = _splat_mask(pts_a2, keep, lo, span, res)
            ious.append(_mask_iou(ma, mb))
            floors.append(_mask_iou(ma, ma2))
        else:
            m = []
            for v, f in ((va, f_a), (vb, f_b)):
                p2, ff = _ortho_silhouette(v, f, axis, res)
                q = (p2 - lo[keep]) / span[keep] * (res - 1)
                m.append(_raster_mask(q, np.asarray(ff, np.int64), res))
            ious.append(_mask_iou(m[0], m[1]))
            # the exact path rasterises the SAME triangles twice, so A-vs-A is
            # bit-identical and its IoU is exactly 1.0; computing it would cost
            # three more full rasterisations to learn nothing
            floors.append(1.0)

    # average the value and the floor over the SAME axes, or the deficit is a
    # difference between two different measurements
    ious = np.asarray(ious, float)
    floors = np.asarray(floors, float)
    ok = np.isfinite(ious) & np.isfinite(floors)
    iou = float(ious[ok].mean()) if ok.any() else float('nan')
    floor = float(floors[ok].mean()) if ok.any() else float('nan')
    return {
        'iou': iou,
        'self_floor': floor,
        'deficit': floor - iou,
        'floor': {
            'kind': 'self_sample',
            'self_iou': floor,
            'exact': n_samples is None,
            'n_samples': n_samples,
            'res': int(res),
            'axes': list(axes),
            'n_axes_measured': int(ok.sum()),
        },
    }

def _close_mask(mask: np.ndarray) -> np.ndarray:
    """One 3x3 binary closing: dilate then erode, so pinholes fill and the
    outline does not move."""
    def _dil(m):
        out = m.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                out |= np.roll(np.roll(m, dy, axis=0), dx, axis=1)
        return out
    return ~_dil(~_dil(mask))

def _raster_mask(p2, f, res):
    """Scanline-free barycentric rasterisation of a triangle soup into a mask."""
    mask = np.zeros((res, res), bool)
    for tri in f:
        a, b, c = p2[tri[0]], p2[tri[1]], p2[tri[2]]
        x0 = max(int(np.floor(min(a[0], b[0], c[0]))), 0)
        x1 = min(int(np.ceil(max(a[0], b[0], c[0]))), res - 1)
        y0 = max(int(np.floor(min(a[1], b[1], c[1]))), 0)
        y1 = min(int(np.ceil(max(a[1], b[1], c[1]))), res - 1)
        if x1 < x0 or y1 < y0:
            continue
        det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        if abs(det) < 1e-12:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        w0 = ((b[0] - X) * (c[1] - Y) - (c[0] - X) * (b[1] - Y)) / det
        w1 = ((c[0] - X) * (a[1] - Y) - (a[0] - X) * (c[1] - Y)) / det
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if inside.any():
            mask[Y[inside], X[inside]] = True
    return mask

def sample_surface(v, f, n, rng):
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    _, area = _face_normals_areas(v, f)
    if area.sum() <= 0:
        return np.zeros((0, 3))
    idx = rng.choice(len(f), size=n, p=area / area.sum())
    u = rng.random((n, 1))
    w = rng.random((n, 1))
    su = np.sqrt(u)
    a, b, c = v[f[idx, 0]], v[f[idx, 1]], v[f[idx, 2]]
    return (1 - su) * a + su * (1 - w) * b + su * w * c

def _chamfer_pair(pa, pb) -> dict:
    from scipy.spatial import cKDTree
    da, _ = cKDTree(pb).query(pa)
    db, _ = cKDTree(pa).query(pb)
    return {
        'chamfer_mean': float(0.5 * (da.mean() + db.mean())),
        'chamfer_p95': float(max(np.percentile(da, 95), np.percentile(db, 95))),
        'chamfer_max': float(max(da.max(), db.max())),
    }

def chamfer(v_a, f_a, v_b, f_b, n: int = 20000, seed: int = 0) -> dict:
    """Symmetric chamfer distance between two surfaces, in mesh units.

    Carries its own floor, because reading this against 0 was instrument bug 2:
    two INDEPENDENT draws of the same surface are already a finite distance
    apart -- roughly half the sample spacing, so the floor grows as the mesh
    gets bigger and shrinks as `n` goes up. `chamfer_ratio` is the number that
    is comparable across assets; the absolute `chamfer_mean` is scale-dependent
    and the WS1 filter table marks it "do not use" for exactly that reason.

      chamfer_mean        the measurement, in mesh units
      chamfer_self_floor  mesh A against an INDEPENDENT draw of itself
      chamfer_ratio       chamfer_mean / chamfer_self_floor; ~1.0 when B is
                          indistinguishable from A
    """
    rng = np.random.default_rng(seed)
    pa = sample_surface(v_a, f_a, n, rng)
    pb = sample_surface(v_b, f_b, n, rng)
    pa2 = sample_surface(v_a, f_a, n,
                         np.random.default_rng(seed + FLOOR_SEED_OFFSET))
    if len(pa) == 0 or len(pb) == 0:
        nan = float('nan')
        return {'chamfer_mean': nan, 'chamfer_p95': nan, 'chamfer_max': nan,
                'chamfer_self_floor': nan, 'chamfer_ratio': nan,
                'floor': {'kind': 'self_sample', 'chamfer_mean': nan,
                          'n_samples': int(n), 'seed': int(seed)}}
    out = _chamfer_pair(pa, pb)
    fl = _chamfer_pair(pa, pa2)
    out['chamfer_self_floor'] = fl['chamfer_mean']
    out['chamfer_ratio'] = (out['chamfer_mean'] / fl['chamfer_mean']
                            if fl['chamfer_mean'] > 0 else float('inf'))
    out['floor'] = {'kind': 'self_sample', 'n_samples': int(n),
                    'seed': int(seed), **fl}
    return out
