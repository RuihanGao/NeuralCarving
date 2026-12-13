"""
test_render_meta.py — how a consumer learns which colour space a render is in.

Run tier-1 (no bpy, no GPU):

    .venv/bin/python -m pytest eval/metrics/test_render_meta.py -q

The problem this exists for (F24, following F19). The renderers used to write
every modality through ``view_transform='Standard'`` (the sRGB OETF). They now
write data passes — normals, roughness, metallic, alpha, AO — through ``'Raw'``
(identity). So the render tree is **mixed**: 176 campaign assets are sRGB, and
anything re-rendered after the fix is linear. Nothing in a PNG says which.

F19 was exactly this failure with one convention instead of two: the decode was
~34° wrong and no self-comparison could see it. Resolving the colour space by
*assuming* would therefore reproduce the bug on the other side of the fix. Three
tiers instead, most authoritative first:

  1. ``render_meta.json`` written next to the pixels by the renderer;
  2. a unit-norm probe — ``‖2·decode(p)−1‖ ≈ 1`` holds only in the right space,
     needs no reference image, and separates the two by ~13× on real renders;
  3. the legacy default (sRGB), for the trees that predate the sidecar.

And when 1 and 2 disagree, that is reported, not averaged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from eval.metrics import linear_to_srgb                       # noqa: E402
from eval.metrics import render_meta as RM                    # noqa: E402


# ── fixtures ────────────────────────────────────────────────────────────────
def _normal_field(h=64, w=64, seed=0):
    """A smoothly varying unit-normal field, as a real render would hold."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h - 1, 1)
    n = np.stack([np.sin(2 * xx - 1), np.sin(2 * yy - 1), np.ones_like(xx) * 1.2], -1)
    n += 0.02 * rng.standard_normal(n.shape)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def _render(colorspace: str, alpha=1.0, seed=0) -> np.ndarray:
    """Encode a normal field the way each renderer would write it, to 8 bits."""
    enc = 0.5 * _normal_field(seed=seed) + 0.5
    if colorspace == "srgb":                 # view_transform='Standard'
        enc = linear_to_srgb(enc)
    rgb = np.round(np.clip(enc, 0, 1) * 255) / 255.0
    a = np.full(rgb.shape[:2] + (1,), float(alpha))
    return np.concatenate([rgb, a], -1)


def _write_meta(d: Path, **per_modality):
    (d / "render_meta.json").write_text(json.dumps({"view_transform": per_modality}))


# ── tier 1: the sidecar ─────────────────────────────────────────────────────
def test_sidecar_raw_means_linear(tmp_path):
    _write_meta(tmp_path, tex_normal_world="Raw")
    assert RM.colorspace_for(tmp_path, "tex_normal_world") == "linear"


def test_sidecar_standard_means_srgb(tmp_path):
    _write_meta(tmp_path, tex_normal_world="Standard")
    assert RM.colorspace_for(tmp_path, "tex_normal_world") == "srgb"


def test_sidecar_is_per_modality(tmp_path):
    """One dir holds both kinds — a single dir-level answer would be wrong."""
    _write_meta(tmp_path, tex_normal_world="Raw", shaded="Standard")
    assert RM.colorspace_for(tmp_path, "tex_normal_world") == "linear"
    assert RM.colorspace_for(tmp_path, "shaded") == "srgb"


def test_modality_absent_from_sidecar_falls_back_to_legacy(tmp_path):
    """A partial re-render declares only what it rewrote; the rest is legacy."""
    _write_meta(tmp_path, tex_normal_world="Raw")
    assert RM.colorspace_for(tmp_path, "roughness") == RM.LEGACY_COLORSPACE


def test_unknown_transform_name_raises(tmp_path):
    _write_meta(tmp_path, tex_normal_world="AgX")
    with pytest.raises(ValueError, match="AgX"):
        RM.colorspace_for(tmp_path, "tex_normal_world")


def test_corrupt_sidecar_falls_back_rather_than_crashing(tmp_path):
    (tmp_path / "render_meta.json").write_text("{not json")
    assert RM.colorspace_for(tmp_path, "tex_normal_world") == RM.LEGACY_COLORSPACE


# ── tier 3: the legacy default ──────────────────────────────────────────────
def test_no_sidecar_is_srgb_because_that_is_what_the_old_tree_holds(tmp_path):
    assert RM.colorspace_for(tmp_path, "tex_normal_world") == "srgb"
    assert RM.LEGACY_COLORSPACE == "srgb"


# ── tier 2: the unit-norm probe ─────────────────────────────────────────────
def test_probe_identifies_an_srgb_render():
    assert RM.probe_colorspace(_render("srgb")) == "srgb"


def test_probe_identifies_a_linear_render():
    assert RM.probe_colorspace(_render("linear")) == "linear"


def test_probe_separation_is_wide_on_both_conventions():
    """The 13× margin measured on the campaign's GT renders, both directions."""
    for cs in ("srgb", "linear"):
        r = RM.residuals(_render(cs))
        other = "linear" if cs == "srgb" else "srgb"
        assert r[cs] < 0.05, (cs, r)
        assert r[other] > 5 * r[cs], (cs, r)


def test_probe_returns_none_when_it_cannot_tell():
    """Degenerate/near-flat atlases read high under BOTH decodes — 5 of the
    campaign's 176 GT renders do. Guessing there is worse than declining."""
    flat = np.zeros((32, 32, 4))
    flat[..., 3] = 1.0
    assert RM.probe_colorspace(flat) is None


def test_probe_returns_none_on_an_empty_foreground():
    empty = _render("srgb", alpha=0.0)
    assert RM.probe_colorspace(empty) is None


# ── tiers 1 + 2 together ────────────────────────────────────────────────────
def test_probe_does_not_override_the_sidecar(tmp_path):
    """The renderer's own declaration wins; the probe is a check, not a vote."""
    _write_meta(tmp_path, tex_normal_world="Raw")
    got, src, disagreed = RM.resolve(tmp_path, "tex_normal_world",
                                     rgba=_render("srgb"))
    assert got == "linear" and src == "sidecar"
    assert disagreed, "a sidecar contradicted by the pixels must be reported"


def test_agreement_is_not_reported_as_disagreement(tmp_path):
    _write_meta(tmp_path, tex_normal_world="Raw")
    got, src, disagreed = RM.resolve(tmp_path, "tex_normal_world",
                                     rgba=_render("linear"))
    assert (got, src, disagreed) == ("linear", "sidecar", False)


def test_probe_decides_when_there_is_no_sidecar(tmp_path):
    """The migration case: a linear re-render dropped into a legacy tree would
    be read as sRGB (~34° wrong) if the probe did not get a vote."""
    got, src, disagreed = RM.resolve(tmp_path, "tex_normal_world",
                                     rgba=_render("linear"))
    assert got == "linear" and src == "probe" and not disagreed


def test_legacy_default_only_when_nothing_else_can_answer(tmp_path):
    flat = np.zeros((32, 32, 4))
    flat[..., 3] = 1.0
    got, src, disagreed = RM.resolve(tmp_path, "tex_normal_world", rgba=flat)
    assert got == RM.LEGACY_COLORSPACE and src == "legacy-default"


def test_resolve_without_pixels_still_works(tmp_path):
    """Non-normal modalities have no unit-length invariant to probe."""
    _write_meta(tmp_path, roughness="Raw")
    assert RM.resolve(tmp_path, "roughness")[0] == "linear"


# ── the renderer and the reader must agree on the vocabulary ────────────────
def test_every_modality_the_renderer_declares_is_readable_here():
    """modalities.view_transform_for() emits the strings; this module consumes
    them. Two spellings of the same table is how they drift."""
    sys.path.insert(0, str(REPO / "eval" / "blender"))
    import modalities as M
    for name in M.MODALITIES:
        vt = M.view_transform_for(name)
        assert vt in RM.TRANSFORM_TO_COLORSPACE, (name, vt)
