"""Array-only conventions. Internal undefined arrays use NaN; JSON uses null."""
import numpy as np


def normalize(v, tolerance=1e-12):
    v = np.asarray(v, dtype=np.float64)
    if v.shape[-1:] != (3,):
        raise ValueError('normals must end in dimension 3')
    # Scaling avoids overflow for finite but very large input vectors.
    scale = np.max(np.abs(v), axis=-1)
    finite = np.all(np.isfinite(v), axis=-1)
    safe = np.where(finite & (scale > 0), scale, 1.)
    scaled = np.where(finite[..., None], v, 0.) / safe[..., None]
    length = np.linalg.norm(scaled, axis=-1)
    good = finite & (scale > tolerance / np.maximum(length, 1.))
    out = scaled / np.maximum(length[..., None], 1e-300)
    return np.where(good[..., None], out, np.nan), good


def decode_rgb(rgb):
    return normalize(2 * np.asarray(rgb, dtype=np.float64) - 1)


def angle(a, b):
    a, va = normalize(a)
    b, vb = normalize(b)
    result = np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1),
                                  np.sum(a * b, axis=-1)))
    return np.where(va & vb, result, np.nan)


def support(shape, valid=None, weights=None, checks=None):
    mask = np.ones(shape, bool) if valid is None else np.asarray(valid, bool)
    w = np.ones(shape, np.float64) if weights is None else np.asarray(weights, np.float64)
    if mask.shape != tuple(shape) or w.shape != tuple(shape):
        raise ValueError('mask/weights shape mismatch')
    if np.any(~np.isfinite(w)) or np.any(w < 0):
        raise ValueError('weights must be finite and nonnegative')
    good = mask.copy()
    reasons = {'masked': int(np.count_nonzero(~mask))}
    for name, check in (checks or {}).items():
        check = np.asarray(check, bool)
        if check.shape != tuple(shape):
            raise ValueError('validity shape mismatch')
        reasons[name] = int(np.count_nonzero(good & ~check))
        good &= check
    reasons['zero_weight'] = int(np.count_nonzero(good & (w == 0)))
    good &= w > 0
    count = int(good.sum())
    total = int(good.size)
    area = float(w[good].sum())
    return good, w, dict(status='ok' if area > 0 else 'undefined_empty_support',
                         valid_count=count, candidate_count=total, valid_weight=area,
                         coverage=count / total if total else 0.,
                         exclusions=reasons)


def mean(values, good, weights):
    return float(np.sum(np.asarray(values)[good] * weights[good]) / weights[good].sum()) if np.any(good) else None


def quantile(values, good, weights, fraction):
    """Weighted inverse empirical CDF; zero weights excluded; no interpolation."""
    if not np.any(good):
        return None
    x, w = np.asarray(values)[good], weights[good]
    order = np.argsort(x)
    return float(x[order][np.searchsorted(np.cumsum(w[order]), fraction * w.sum(), side='left')])


def minimal_rotation(source, target):
    s, vs = normalize(source)
    t, vt = normalize(target)
    s, t = np.broadcast_arrays(s, t)
    c = np.sum(s * t, axis=-1)
    good = vs & vt & (1 + c > 1e-8)
    v = np.cross(s, t)
    V = np.zeros(v.shape[:-1] + (3, 3))
    V[..., 0, 1], V[..., 0, 2] = -v[..., 2], v[..., 1]
    V[..., 1, 0], V[..., 1, 2] = v[..., 2], -v[..., 0]
    V[..., 2, 0], V[..., 2, 1] = -v[..., 1], v[..., 0]
    # Equivalent Rodrigues coefficient: 1/(1+c)=(1-c)/||v||².
    # For c<0 this avoids catastrophic cancellation in 1+c near antipodes.
    # Keep the specified eligibility test above; no threshold relaxation.
    coefficient = 1 / np.where(good, 1 + c, 1)
    alternate = (1 - c) / np.maximum(np.sum(v * v, axis=-1), 1e-300)
    coefficient = np.where(good & (c < 0), alternate, coefficient)
    R = np.eye(3) + V + (V @ V) * coefficient[..., None, None]
    return np.where(good[..., None, None], R, np.nan), good


def validate_edges(edges, n):
    e = np.asarray(edges)
    if e.size == 0:
        return np.empty((0, 2), dtype=int)
    if e.ndim != 2 or e.shape[1] != 2 or not np.issubdtype(e.dtype, np.integer):
        raise ValueError('edges must be integer (E,2)')
    if np.any(e < 0) or np.any(e >= n) or np.any(e[:, 0] == e[:, 1]):
        raise ValueError('invalid endpoint or self edge')
    if len(np.unique(np.sort(e, axis=1), axis=0)) != len(e):
        raise ValueError('duplicate undirected edges')
    return e


def grid_edges(shape, periodic=False):
    h, w = shape
    ids = np.arange(h * w).reshape(shape)
    pairs = [np.stack([ids[:, :-1].ravel(), ids[:, 1:].ravel()], axis=1),
             np.stack([ids[:-1].ravel(), ids[1:].ravel()], axis=1)]
    if periodic:
        if w > 2:
            pairs.append(np.stack([ids[:, -1], ids[:, 0]], axis=1))
        if h > 2:
            pairs.append(np.stack([ids[-1], ids[0]], axis=1))
    return np.concatenate(pairs)


def grid_interfaces(shape, dx=1., dy=1.):
    spacing(dx, dy)
    h, w = shape
    return np.r_[np.full(h * (w - 1), dy), np.full((h - 1) * w, dx)]


def spacing(dx, dy):
    if not np.isfinite(dx) or not np.isfinite(dy) or min(dx, dy) <= 0:
        raise ValueError('physical spacing must be finite and positive')


def json_safe(value):
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [json_safe(v) for v in value]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value
