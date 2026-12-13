"""Seedable light sampling for render_cond.py's shaded pass.

WHY THIS FILE EXISTS. The shaded pass used to draw its lighting from the unseeded
global ``np.random``, so it produced different pixels every run and could never be
diffed against itself -- two runs of identical code on identical cameras differed by
mean|d| 10.9-18.7 of 255 with 28-46 % of foreground pixels moving. That cost a full
investigation to rule out the multi-material bake bug as the cause (see
``_plans/week_20260805_experiment_plan.md`` F9): the naive before/after diff on
shaded looked as bad as the genuinely corrupt normal pass and would have tripled the
re-render scope. With a seed, the shaded pass gets a reproducibility floor of zero
like the emission passes already have, and any future before/after diff on it is
signal.

The arithmetic lives here, apart from ``render_cond.py``, for one reason: that module
imports ``bpy`` at module scope, so nothing in it can be unit-tested outside Blender.
This module is pure numpy and is covered by ``test/test_lighting_seed.py`` in the uv
venv. ``render_cond.py`` keeps only the bpy object creation.

Seeding is per (asset, view), NOT global: a single global seed would give every asset
in the dataset the same 24 light rigs, since the sampled directions are absolute and
only the strengths depend on the camera. That correlation is exactly the augmentation
diversity the random lighting exists to provide, so the caller derives
``asset_seed(base_seed, sha256)`` once and passes ``seed=[asset_seed, view_index]``.
"""
from __future__ import annotations

import hashlib

import numpy as np

# Sampling constants, verbatim from the pre-seed code (render_cond.py:163-188).
NUM_LIGHTS = (1, 4)          # np.random.randint -> 1..3 lights
INV_DISTANCE = (1 / 100, 1 / 10)   # distance = 1 / U(...) -> 10..100
STRENGTH_SQ = (0.01, 1.0)
TOTAL_STRENGTH = 1.5
UP_BIAS = 0.6                # pushes lights above the horizon
ENERGY_SCALE = 31.4          # ~4*pi: point-light watts for a unit-radiance target


def asset_seed(base_seed: int, asset_key: str) -> int:
    """Stable 63-bit seed for one asset.

    Deliberately NOT ``hash()``: str hashing is salted per process by
    PYTHONHASHSEED, so a ``hash()``-derived seed would differ between the render
    workers and between a render and its re-render -- silently losing the
    reproducibility this whole module is for. blake2b is stable everywhere.
    """
    digest = hashlib.blake2b(f"{int(base_seed)}:{asset_key}".encode(),
                             digest_size=8).digest()
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def _rng(seed):
    """None -> legacy unseeded global np.random; anything else -> a Generator.

    ``seed`` may be an int or a sequence of ints (``[asset_seed, view_index]``),
    both of which np.random.default_rng accepts via SeedSequence.
    """
    return None if seed is None else np.random.default_rng(seed)


def _randint(rng, lo, hi):
    return int(np.random.randint(lo, hi)) if rng is None else int(rng.integers(lo, hi))


def _uniform(rng, lo, hi):
    return float(np.random.uniform(lo, hi)) if rng is None else float(rng.uniform(lo, hi))


def _randn3(rng):
    return np.random.randn(3) if rng is None else rng.standard_normal(3)


def sample_lighting(camera_dir: np.ndarray, seed=None) -> dict:
    """Sample one view's light rig. Pure numpy -- creates no Blender datablocks.

    Returns ``{'lights': [{location, energy, shadow_soft_size, color}],
    'bg_strength': float}``. Draw order and distributions are identical to the
    pre-seed code, so seeding changes only whether the result is repeatable, not
    what the renders look like statistically.
    """
    camera_dir = np.asarray(camera_dir, dtype=np.float64)
    rng = _rng(seed)

    lights = []
    total_strength = TOTAL_STRENGTH
    for _ in range(_randint(rng, *NUM_LIGHTS)):
        distance = 1 / _uniform(rng, *INV_DISTANCE)
        direction = _randn3(rng)
        direction[2] += UP_BIAS
        direction = direction / np.linalg.norm(direction)
        location = direction * distance

        align = float(np.sum(camera_dir * direction))
        camera_strength_ratio = max(align * 0.5 + 0.5, 0)
        max_energy = TOTAL_STRENGTH / (align * 0.45 + 0.55)
        strength = np.sqrt(_uniform(rng, *STRENGTH_SQ)) * max_energy
        # The background picks up whatever the lights did not claim, so the total
        # illumination stays roughly constant across the random rigs.
        total_strength -= camera_strength_ratio * strength

        lights.append({
            "location": location,
            # White, and load-bearing: the achromatic-residual cross-check in
            # tools/experiments/synthetic/shaded_diff_decompose.py relies on a
            # lighting-only change scaling all three channels together.
            "color": (1.0, 1.0, 1.0),
            "energy": float(strength * distance ** 2 * ENERGY_SCALE),
            "shadow_soft_size": _uniform(rng, 0.1, 0.1 * distance),
        })

    return {"lights": lights, "bg_strength": float(total_strength)}
