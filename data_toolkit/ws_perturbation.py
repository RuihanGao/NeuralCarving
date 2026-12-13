"""Experimental direct D-N field v1: codec, persistence and differentiable decode.

Residuals are training Z-up vectors, never unit normals or display RGB. Decode
before interpolation and retain the backend's existing valid-neighbor weight
normalization. Wholly unsupported queries return zero residual. The byte codec
uses round-to-nearest, ties-to-even (numpy.rint).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

ENCODING = "ws-perturbation-v1"
BYTE_CODEC = "ws-perturbation-u8-r2-rne-v1"
FLOAT_CODEC = "ws-perturbation-f32-v1"
KEY = "ws_perturbation_v1"
RANGE_TOLERANCE = 2e-5


def validate_residual(residual):
    r = np.asarray(residual)
    if r.ndim != 2 or r.shape[1] != 3 or not len(r):
        raise ValueError("residual requires nonempty N,3")
    if not np.isfinite(r).all():
        raise ValueError("nonfinite residual")
    excess = np.maximum(np.abs(r) - 2, 0)
    audit = dict(min=float(r.min()), max=float(r.max()),
                 range_violations=int((excess > 0).sum()),
                 range_tolerance=RANGE_TOLERANCE,
                 max_range_excess=float(excess.max()))
    if excess.max() > RANGE_TOLERANCE:
        raise ValueError(f"residual outside theoretical range: {audit}")
    return audit


def encode_byte(residual):
    r = np.asarray(residual, dtype=np.float32)
    audit = validate_residual(r)
    # Float64 arithmetic makes the specified tie rounding independent of the
    # float32 multiply's rounding. No clipping and no fitted per-asset scale.
    q = 128 + np.rint(127 * r.astype(np.float64) / 2)
    if not ((q >= 1) & (q <= 255)).all():
        raise ValueError("quantized residual outside 1..255")
    q = q.astype(np.uint8)
    error = decode_byte(q).astype(np.float64) - r
    audit.update(codec=BYTE_CODEC, rounding="nearest-ties-to-even",
                 max_abs_error=float(np.abs(error).max()),
                 mean_abs_error=float(np.abs(error).mean()),
                 rms_error=float(np.sqrt(np.mean(error ** 2))))
    return q, audit


def decode_byte(encoded):
    q = np.asarray(encoded)
    if q.dtype != np.uint8 or q.ndim != 2 or q.shape[1] != 3 or (q == 0).any():
        raise ValueError("encoded residual requires N,3 uint8 in 1..255")
    return (q.astype(np.float32) - 128) * np.float32(2 / 127)


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def coordinate_order(coords):
    c = np.asarray(coords)
    if c.ndim != 2 or c.shape[1] != 3 or c.dtype.kind not in "iu":
        raise ValueError("coordinates require integer N,3")
    order = np.lexsort(c.T[::-1])
    if len(c) > 1 and np.any(np.all(c[order][1:] == c[order][:-1], axis=1)):
        raise ValueError("duplicate sparse coordinates")
    return order


def write_field(path, coords, residual, pbr, *, precision, identity):
    """Fresh artifact only. Byte VXZ has an unambiguous residual attribute key."""
    path = Path(path)
    side = Path(str(path) + ".json")
    if path.exists() or side.exists():
        raise FileExistsError(path)
    coordinate_order(coords)
    c = np.asarray(coords, dtype=np.int32)
    if not np.array_equal(c, coords) or (c < 0).any():
        raise ValueError("coordinates outside nonnegative int32 range")
    r = np.asarray(residual, dtype=np.float32)
    audit = validate_residual(r)
    if len(c) != len(r) or any(len(v) != len(c) for v in pbr.values()):
        raise ValueError("field coordinate/attribute count mismatch")
    if set(pbr) != {"base_color", "roughness", "metallic", "alpha"}:
        raise ValueError("expected four ordinary PBR attributes")
    if any(np.asarray(v).dtype != np.uint8 for v in pbr.values()):
        raise ValueError("PBR attributes must retain ordinary byte packing")
    if identity.get("normal_encoding") != ENCODING:
        raise ValueError("residual persistence requires explicit encoding identity")
    path.parent.mkdir(parents=True, exist_ok=True)
    if precision == "float32":
        codec = FLOAT_CODEC
        with path.open("xb") as stream:
            np.savez(stream, coords=c, **{KEY: r}, **pbr)
    elif precision == "byte":
        import torch
        import o_voxel
        codec = BYTE_CODEC
        q, audit = encode_byte(r)
        o_voxel.io.write_vxz(str(path), torch.from_numpy(c),
                            {k: torch.from_numpy(np.ascontiguousarray(v))
                             for k, v in dict(pbr, **{KEY: q}).items()})
    else:
        raise ValueError("unknown field precision")
    record = dict(schema=ENCODING, codec=codec, identity=identity, count=len(c),
                  sha256=_sha(path), range_and_quantization=audit)
    side.write_text(json.dumps(record, indent=2) + "\n")
    return record


def read_field(path):
    path = Path(path)
    meta = json.loads(Path(str(path) + ".json").read_text())
    if (meta["schema"] != ENCODING or meta["identity"]["normal_encoding"] != ENCODING
            or meta["sha256"] != _sha(path)):
        raise ValueError("residual artifact identity/hash mismatch")
    if meta["codec"] == FLOAT_CODEC:
        with np.load(path, allow_pickle=False) as arrays:
            c = arrays["coords"].copy()
            a = {k: arrays[k].copy() for k in arrays.files if k != "coords"}
        r = a.pop(KEY)
        if r.dtype != np.float32:
            raise ValueError("float reference must be float32")
    elif meta["codec"] == BYTE_CODEC:
        import o_voxel
        c, a = o_voxel.io.read_vxz(str(path), num_threads=2)
        c, a = c.numpy(), {k: v.numpy() for k, v in a.items()}
        r = decode_byte(a.pop(KEY))  # Decode BEFORE sparse interpolation.
    else:
        raise ValueError("unknown residual codec")
    coordinate_order(c)
    validate_residual(r)
    if len(c) != meta["count"] or len(r) != len(c):
        raise ValueError("residual artifact count mismatch")
    return c, r, a, meta


def compose_normal(base_normal, residual, support=None, *, epsilon=1e-8):
    """normalize(N_exact+r), with explicit fallback and feature autograd.

    Invalid samples and near-zero sums fall back to N and are counted. Invalid
    base normals are an error, never repaired/smoothed. Support is diagnostic;
    composition performs no additional rescaling of the sampled residual.
    """
    import torch
    if base_normal.shape != residual.shape or residual.shape[-1] != 3:
        raise ValueError("base/residual shape mismatch")
    length = torch.linalg.vector_norm(base_normal, dim=-1, keepdim=True)
    if not bool(torch.isfinite(base_normal).all()) or bool((length < epsilon).any()):
        raise ValueError("invalid exact base normals")
    n = base_normal / length
    finite = torch.isfinite(residual).all(dim=-1)
    unsupported = torch.zeros_like(finite) if support is None else support <= epsilon
    if support is not None and (not bool(torch.isfinite(support).all()) or bool((support < 0).any())):
        raise ValueError("invalid sparse support")
    usable = finite & ~unsupported
    safe = torch.where(usable[..., None], residual, torch.zeros_like(residual))
    composed = n + safe
    magnitude = torch.linalg.vector_norm(composed, dim=-1, keepdim=True)
    near_zero = magnitude[..., 0] <= epsilon
    direction = composed / magnitude.clamp_min(epsilon)
    direction = torch.where((usable & ~near_zero)[..., None], direction, n)
    return direction, dict(unsupported=unsupported, nonfinite=~finite, near_zero=near_zero)


def sample_with_feature_gradients(features, coords, shape, grid):
    """Unchanged flex_gemm forward, explicit zero-initialized feature adjoint.

    The installed Triton backward autotuner repeatedly atomic-adds into its
    output during first-shape tuning without a reset_to_zero declaration. The
    experimental residual path uses the exact native forward indices/weights
    with a PyTorch scatter adjoint instead. Ordinary callers remain unchanged;
    there are still no query-position gradients or global sampler patches.
    """
    import torch
    from flex_gemm.ops.grid_sample.grid_sample import GridSample3dFunction

    class ResidualSample(torch.autograd.Function):
        @staticmethod
        def forward(ctx, values, coordinates, dimensions, queries):
            return GridSample3dFunction._trilinear_fwd(ctx, values, coordinates, dimensions, queries)

        @staticmethod
        def backward(ctx, grad_output):
            indices, weight = ctx.saved_tensors
            index = indices.reshape(-1, 8).long()
            weight = weight.reshape(-1, 8)
            valid = (index >= 0) & (index < ctx.N) & (weight != 0)
            contributions = grad_output.reshape(-1, ctx.C)[:, None, :] * weight[..., None]
            grad = torch.zeros((ctx.N, ctx.C), device=grad_output.device, dtype=grad_output.dtype)
            grad.index_add_(0, index[valid], contributions[valid])
            return grad, None, None, None

    return ResidualSample.apply(features, coords, shape, grid)
