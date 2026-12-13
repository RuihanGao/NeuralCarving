"""Original-surface signed triplanar field, independent of destination UVs.

Each projection uses a right-handed signed plane. Shortest-arc rotation takes
that plane's normal to the original shading normal before weighted blending.
Thus a flat tile recovers the shading normal on every octant and transition.
Input color is linear; normal/scalar channels are Raw. Images have top-first rows.
"""

from pathlib import Path
import numpy as np
from PIL import Image


from data_toolkit.profile_spans import profiled, span

def unit(a):
    a = np.asarray(a, dtype=np.float64)
    lengths = np.linalg.norm(a, axis=-1, keepdims=True)
    if not np.isfinite(a).all() or np.any(lengths < 1e-12):
        raise ValueError("invalid normal/vector")
    return a / lengths


def srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)


def load_material(directory):
    result = {}
    for name in ("basecolor", "normal", "roughness", "metallic"):
        path = Path(directory) / (name + ".png")
        with Image.open(path) as image:
            a = (
                np.asarray(
                    image.convert("RGB" if name in ("basecolor", "normal") else "L"),
                    dtype=float,
                )
                / 255
            )
        if a.ndim == 2:
            a = a[..., None]
        if name == "basecolor":
            a = srgb_to_linear(a)
        if name == "normal":
            a = unit(a * 2 - 1)
            if np.any(a[..., 2] <= 0):
                raise ValueError("unsupported source normal hemisphere")
        result[name] = a
    return result


@profiled("triplanar_material.sample_repeat")
def sample_repeat(image, uv):
    """Bilinear repeat with GL pixel centers and top-first PNG rows."""
    uv = np.asarray(uv, dtype=float)
    h, w = image.shape[:2]
    x = np.mod(uv[..., 0], 1) * w - 0.5
    y = np.mod(1 - uv[..., 1], 1) * h - 0.5
    ix, iy = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - ix)[..., None], (y - iy)[..., None]
    return (1 - fy) * (
        (1 - fx) * image[iy % h, ix % w] + fx * image[iy % h, (ix + 1) % w]
    ) + fy * (
        (1 - fx) * image[(iy + 1) % h, ix % w] + fx * image[(iy + 1) % h, (ix + 1) % w]
    )


@profiled("triplanar_material.evaluate")
def evaluate(position, normal, maps, cfg):
    n = unit(normal)
    p = (np.asarray(position) - cfg["origin"]) * cfg["scale"]
    weights = np.abs(n) ** cfg["blend_exponent"]
    weights /= weights.sum(-1, keepdims=True)
    out = {key: np.zeros((len(p), image.shape[-1])) for key, image in maps.items()}
    axes = np.eye(3)
    for axis in range(3):
        sign = np.where(n[:, axis] < 0, -1.0, 1.0)
        t = np.broadcast_to(axes[(axis + 1) % 3], n.shape)
        b = sign[:, None] * axes[(axis + 2) % 3]
        z = sign[:, None] * axes[axis]
        with span("material.triplanar_coordinates"):
            uv = np.stack([np.sum(p * t, -1), np.sum(p * b, -1)], -1) + cfg["phase"]
        weight = weights[:, axis, None]
        for key, image in maps.items():
            sampled = sample_repeat(image, uv)
            if key == "normal":
                with span("material.normal_rotation"):
                    detail = unit(sampled)
                    v = detail[:, :1] * t + detail[:, 1:2] * b + detail[:, 2:3] * z
                    # Rodrigues without an angle: z.n >= 0 for the signed plane.
                    cross = np.cross(z, n)
                    v = (
                        v
                        + np.cross(cross, v)
                        + np.cross(cross, np.cross(cross, v))
                        / (1 + np.sum(z * n, -1, keepdims=True))
                    )
                    sampled = v
            out[key] += sampled * weight
    out["normal"] = unit(out["normal"])
    if any(not np.isfinite(v).all() for v in out.values()):
        raise ValueError("nonfinite triplanar field")
    return out
