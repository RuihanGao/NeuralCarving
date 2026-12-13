"""Positive-hemisphere Mikkelsen gradients, before filtering; Raw Z-up data.

No denominator floor, slope cap, byte quantizer or implicit hemisphere repair.
Destination projection is explicit and cannot undo mixed-plane filtering loss.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data_toolkit.ws_perturbation import _sha, coordinate_order

ENCODING = 'ws-surface-gradient-v1'
KEY = 'ws_surface_gradient_v1'
FLOAT_CODEC = 'ws-surface-gradient-f32-v1'
PROJECTION = 'destination-tangent-project-normalize-N-minus-g-v1'
SAMPLING = 'strict-corner-original-query-weights-v1'


class InvalidSurfaceGradient(ValueError):
    def __init__(self, message, audit):
        super().__init__(message)
        self.audit = audit


def validate_gradient(gradient):
    g = np.asarray(gradient)
    if g.ndim != 2 or g.shape[1] != 3 or not len(g) or g.dtype.kind != 'f':
        raise ValueError('gradient requires nonempty floating N,3')
    if not np.isfinite(g).all():
        raise ValueError('nonfinite gradient')
    norms = np.linalg.norm(g.astype(np.float64), axis=-1)
    return dict(min=float(g.min()), max=float(g.max()), max_norm=float(norms.max()),
                norm_percentiles=dict(zip(('p0', 'p50', 'p90', 'p95', 'p99', 'p100'),
                                         np.percentile(norms, [0, 50, 90, 95, 99, 100]).tolist())),
                nonfinite=0, denominator_floor=None, slope_cap=None)


def from_normals(base, detailed):
    """Reference conversion on UNIT normals at individual surface queries."""
    n, d = np.asarray(base, dtype=np.float64), np.asarray(detailed, dtype=np.float64)
    if n.shape != d.shape or n.ndim != 2 or n.shape[1] != 3 or not len(n):
        raise ValueError('base/detailed requires matching nonempty N,3')
    finite = np.isfinite(n).all(-1) & np.isfinite(d).all(-1)
    unit = (np.abs(np.linalg.norm(n, axis=-1)-1) < 2e-6) & (np.abs(np.linalg.norm(d, axis=-1)-1) < 2e-6)
    c = np.sum(n*d, axis=-1)
    valid = finite & unit & (c > 0)
    audit = dict(count=len(n), nonfinite=int((~finite).sum()),
                 nonunit=int((finite & ~unit).sum()), nonpositive=int((finite & (c <= 0)).sum()),
                 near_zero_positive=int(((c > 0) & (c < 1e-6)).sum()),
                 invalid_indices=np.flatnonzero(~valid).tolist(),
                 denominator_floor=None, slope_cap=None)
    if not valid.all():
        raise InvalidSurfaceGradient('invalid surface samples; no hemisphere repair', audit)
    g = (c[:, None]*n-d)/c[:, None]
    g[np.all(n == d, axis=-1)] = 0
    audit.update(c_min=float(c.min()), c_max=float(c.max()), range=validate_gradient(g))
    return g, audit


def compose_normal(base_normal, gradient, support=None):
    """Differentiable destination projection/resolve with explicit support.

    Nonfinite inputs fail, including unsupported inputs. Missing support alone
    returns the supplied unit base normal; partial support is not rescaled.
    """
    import torch
    if (base_normal.shape != gradient.shape or gradient.shape[-1] != 3
            or not base_normal.is_floating_point() or not gradient.is_floating_point()):
        raise ValueError('base/gradient shape or dtype mismatch')
    if not bool(torch.isfinite(base_normal).all() & torch.isfinite(gradient).all()):
        raise ValueError('nonfinite base normal or gradient')
    # float64 prevents overflow/catastrophic projection cancellation for finite
    # float32 tails. Cast back only after normalization; autograd is retained.
    n = base_normal.to(torch.float64)
    length = torch.linalg.vector_norm(n, dim=-1, keepdim=True)
    if bool((torch.abs(length-1) > .002).any()):
        raise ValueError('invalid unit destination base normal')
    n = n/length
    if support is None:
        unsupported = torch.zeros(gradient.shape[:-1], device=gradient.device, dtype=torch.bool)
    else:
        if support.shape != gradient.shape[:-1]:
            raise ValueError('support shape mismatch')
        if not bool(torch.isfinite(support).all()) or bool((support < 0).any()):
            raise ValueError('invalid sparse support')
        unsupported = support <= 1e-8
    g = torch.where(unsupported[..., None], 0., gradient.to(torch.float64))
    projected = g-n*(n*g).sum(-1, keepdim=True)
    direction = n-projected
    direction = direction/torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    if not bool(torch.isfinite(direction).all()):
        raise ValueError('nonfinite resolved gradient')
    return direction.to(base_normal.dtype), dict(unsupported=unsupported,
        nonfinite=torch.zeros_like(unsupported))


def _validate_identity(identity):
    if (identity.get('normal_encoding') != ENCODING or identity.get('frame') != 'blender-z-up'
            or identity.get('sampling') != SAMPLING
            or not isinstance(identity.get('resolution'), int) or identity['resolution'] <= 0):
        raise ValueError('explicit gradient/frame/query identity required')
    for key in ('source_sha256', 'corner_sha256', 'kernel_sha256'):
        value = identity.get(key, '')
        if len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
            raise ValueError(f'invalid {key}')


def _validate_arrays(coords, gradient, pbr, weights, identity):
    _validate_identity(identity)
    coordinate_order(coords)
    c, g, w = np.asarray(coords), np.asarray(gradient), np.asarray(weights)
    if c.dtype != np.int32 or (c < 0).any() or (c >= identity['resolution']).any():
        raise ValueError('coordinates require int32 within declared grid')
    if g.dtype != np.float32 or len(c) != len(g):
        raise ValueError('authoritative gradient requires float32 on full support')
    audit = validate_gradient(g)
    if w.dtype.kind != 'f' or w.shape != (len(c),) or not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError('positive finite native weight sums required')
    if set(pbr) != {'base_color', 'metallic', 'roughness', 'alpha'}:
        raise ValueError('expected four ordinary PBR fields')
    for key, values in pbr.items():
        a = np.asarray(values)
        if a.dtype != np.uint8 or a.shape != (len(c), 3 if key == 'base_color' else 1):
            raise ValueError(f'invalid PBR shape/dtype: {key}')
    return audit


def write_field(path, coords, gradient, pbr, *, weights, identity, source_audit):
    path = Path(path)
    side = Path(str(path)+'.json')
    if path.exists() or side.exists():
        raise FileExistsError(path)
    audit = _validate_arrays(coords, gradient, pbr, weights, identity)
    if source_audit.get('nonpositive') != 0 or source_audit.get('nonfinite') != 0:
        raise ValueError('source hemisphere/finite audit must pass before persistence')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('xb') as stream:
        np.savez(stream, coords=coords, **{KEY: gradient}, weight_sums=weights, **pbr)
    record = dict(schema=ENCODING, codec=FLOAT_CODEC, projection=PROJECTION, identity=identity,
                  sha256=_sha(path), count=len(coords), range=audit, source_audit=source_audit,
                  support='all original occupied voxels, including exact zero detail')
    with side.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return record


def read_field(path):
    path = Path(path)
    meta = json.loads(Path(str(path)+'.json').read_text())
    if (meta['schema'] != ENCODING or meta['codec'] != FLOAT_CODEC
            or meta['projection'] != PROJECTION or meta['sha256'] != _sha(path)):
        raise ValueError('gradient identity/hash mismatch')
    with np.load(path, allow_pickle=False) as arrays:
        a = {k: arrays[k].copy() for k in arrays.files}
    c, g, w = a.pop('coords'), a.pop(KEY), a.pop('weight_sums')
    _validate_arrays(c, g, a, w, meta['identity'])
    if len(c) != meta['count'] or any(meta['source_audit'].get(k) != 0 for k in ('nonpositive', 'nonfinite')):
        raise ValueError('gradient count/source audit mismatch')
    return c, g, a, meta
