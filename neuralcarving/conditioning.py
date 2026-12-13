"""Raw Blender Z-up normal conversions; no display transforms or image inference."""
import numpy as np

SLOPE_RANGE = 1.0
FRAME_TOL = 1e-3
DOT_TOL = 1e-4


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.isfinite(v).all() or np.any(length < 1e-12):
        raise ValueError('Nonfinite or zero vector')
    return v / length


def angle(a, b):
    return np.degrees(np.arccos(np.clip(np.sum(a*b, axis=-1), -1, 1)))


def camera_axes(matrix):
    m = np.asarray(matrix, dtype=float)
    if m.shape != (4, 4) or not np.isfinite(m).all():
        raise ValueError('Expected finite Blender camera-to-world 4x4')
    if not np.allclose(m[3], [0, 0, 0, 1]):
        raise ValueError('Not affine')
    rot = m[:3, :3]
    if not np.allclose(rot.T@rot, np.eye(3), atol=2e-6) or np.linalg.det(rot) < .99999:
        raise ValueError('Camera must be a proper rigid transform')
    # Columns are Blender camera +X right, +Y up, +Z backward.
    return tuple(unit(rot[:, i]) for i in range(3))


def camera_frame(n, matrix, tol=FRAME_TOL):
    n = unit(n)
    right, up, _ = camera_axes(matrix)
    raw = right - np.sum(n*right, axis=-1, keepdims=True)*n
    length = np.linalg.norm(raw, axis=-1)
    valid = length >= tol
    fallback = np.cross(up, n)
    selected = np.where(valid[..., None], raw, fallback)
    t = unit(selected)
    b = unit(np.cross(n, t))
    # Fallback yields a deterministic frame, but production uses geometry there.
    return t, b, valid


def decode_slopes(channels, scale=SLOPE_RANGE):
    c = np.asarray(channels, dtype=float)
    if not np.isfinite(c).all() or np.any((c < 0) | (c > 255)):
        raise ValueError('Invalid slope channels')
    return scale*(c-128)/np.where(c >= 128, 127., 128.)


def encode_slopes(slopes, scale=SLOPE_RANGE):
    s = np.clip(np.asarray(slopes, dtype=float)/scale, -1, 1)
    if not np.isfinite(s).all():
        raise ValueError('Invalid slopes')
    return np.rint(128+s*np.where(s >= 0, 127., 128.)).astype(np.uint8)


def decode_b(rgb, n, matrix):
    t, b, valid = camera_frame(n, matrix)
    slopes = decode_slopes(np.asarray(rgb)[..., :2])
    p = unit(n+slopes[..., 0:1]*t+slopes[..., 1:2]*b)
    return np.where(valid[..., None], p, n), valid


def oracle_b(g, n, matrix):
    t, b, frame_valid = camera_frame(n, matrix)
    d = np.sum(g*n, axis=-1)
    hemisphere_valid = d > DOT_TOL
    safe_d = np.where(hemisphere_valid, d, 1)
    slopes = np.stack([np.sum(g*t, axis=-1)/safe_d,
                       np.sum(g*b, axis=-1)/safe_d], axis=-1)
    saturated = np.any(np.abs(slopes) > SLOPE_RANGE, axis=-1) & hemisphere_valid
    valid = frame_valid & hemisphere_valid
    rgb = np.full(n.shape, 255, dtype=np.uint8)
    rgb[..., :2] = encode_slopes(np.where(valid[..., None], slopes, 0))
    return rgb, {'frame_valid': frame_valid, 'hemisphere_valid': hemisphere_valid,
                 'saturated': saturated, 'representable': valid & ~saturated}


def decode_ws(rgb, fallback=None, tol=.01):
    c = np.asarray(rgb)
    if c.ndim < 2 or c.shape[-1] != 3 or not np.isfinite(c).all():
        raise ValueError('Expected finite RGB')
    if np.any((c < 0) | (c > 255)):
        raise ValueError('RGB outside byte range')
    v = c.astype(float)/127.5-1
    mag = np.linalg.norm(v, axis=-1)
    valid = mag >= tol
    if not valid.all() and fallback is None:
        raise ValueError('Near-zero decoded normal')
    p = v/np.maximum(mag[..., None], 1e-12)
    if fallback is not None:
        p = np.where(valid[..., None], p, fallback)
    return p, valid


def encode_ws(v, alpha):
    v = unit(v)
    rgb = np.clip(np.rint(255*(v*.5+.5)), 0, 255).astype(np.uint8)
    out = np.concatenate([rgb, np.asarray(alpha, dtype=np.uint8)[..., None]], axis=-1)
    out[np.asarray(alpha) == 0, :3] = 0
    return out


def slerp(n, p, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError('Strength outside [0,1]')
    if alpha == 0:
        return n.copy()
    if alpha == 1:
        return p.copy()
    dot = np.clip(np.sum(n*p, axis=-1, keepdims=True), -1, 1)
    v = p-dot*n
    length = np.linalg.norm(v, axis=-1, keepdims=True)
    # Same fixed world-Y/fallback-X antipodal policy as historical attenuate().
    raw = np.cross([0, 1, 0], n)
    raw = np.where((np.linalg.norm(raw, axis=-1) < 1e-4)[..., None], np.cross([1, 0, 0], n), raw)
    direction = np.where(length > 1e-10, v/np.maximum(length, 1e-10), unit(raw))
    theta = np.arccos(dot)
    return unit(np.cos(alpha*theta)*n+np.sin(alpha*theta)*direction)
