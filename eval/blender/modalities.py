"""
modalities.py — the canonical set of render modalities `render_compare.py`
implements, and the only place that list is spelled out.

Imported by **both** sides of the Blender boundary:

  * ``eval/blender/render_compare.py`` — validates ``--modalities`` before it
    touches the scene, and asserts in the render loop that every name it was
    given actually reached a dispatch branch;
  * ``eval/scripts/render_views.py`` — validates the same names *before*
    spawning Blender, so a typo costs a subprocess launch rather than an
    asset's worth of Cycles time.

Deliberately free of ``bpy`` (and of every other import) so the driver can
import it outside Blender. Same reason ``eval/campaign_methods.py`` cross-checks
its filenames against ``render_views.METHOD_GLB_NAMES`` at import time: two
copies of a name list drift, and the drift is silent.

Why this file exists
--------------------
``render_compare.py``'s dispatch is an ``if/elif`` chain with no ``else``. An
unrecognised modality therefore fell through *without* configuring materials,
lighting or the render engine — and then rendered anyway, into
``view{i}_<that name>.png``, using whatever scene state the previous modality
left behind. The output was a plausible-looking PNG that no consumer reads
(``compute_metrics.py`` looks up on-disk names through
``LOGICAL_MODALITY_MAP``), so the affected metric column came out silently
empty while the run reported success. ``eval/scripts/run_all.sh`` had been
passing the logical name ``normal_world`` — see ``LOGICAL_ALIASES`` — and had
been losing its normal column that way.
"""
from __future__ import annotations

# name → one-line description, in `render_compare.py` dispatch order.
MODALITIES: dict[str, str] = {
    "base_color": "base color texture as unlit emission (albedo; matches the webviewer albedo view)",
    "normal_map": "baked tangent-space normal map as emission",
    "tex_normal_world": "tangent-space normal map transformed to world space "
                        "(falls back to geo_normal_world on meshes with no normalTexture)",
    "roughness": "roughness channel (G of the metallicRoughness texture) as grayscale",
    "metallic": "metallic channel (B of the metallicRoughness texture) as grayscale",
    "alpha": "alpha channel of base_color as grayscale (white where baseColor is RGB-only)",
    "geo_normal": "faceted per-face geometry normal as RGB (0.5 + 0.5*N)",
    "geo_normal_world": "smooth world-space shading normal — the base that tex_normal_world perturbs",
    "ao": "baked ambient occlusion as unlit grayscale (Cycles, few samples)",
    "shaded": "full PBR render (Cycles by default, EEVEE under --force_eevee)",
    "shaded_flat": "shaded twin with every normal map disconnected — the normal-map ablation",
}

# Logical metric names that are NOT on-disk modality names. `compute_metrics.py`
# resolves these per target (`normal_world` → `tex_normal_world`, except method
# A → `geo_normal`), so the renderer must be given the on-disk name.
LOGICAL_ALIASES: dict[str, str] = {
    "normal_world": "tex_normal_world",
}

# What `run_all.sh` renders: every on-disk name that
# `compute_metrics.LOGICAL_MODALITY_MAP` resolves to, across all targets.
# `geo_normal` is here because that is what the `normal_world` logical metric
# resolves to for method A (no normalTexture) — without it, A's normal row is
# missing rather than proxied.
METRIC_MODALITIES: tuple[str, ...] = (
    "shaded", "base_color", "tex_normal_world", "geo_normal",
    "metallic", "roughness", "alpha",
)


# ── view transform: display-referred vs data-referred ───────────────────────
# Blender has two independent colour-space knobs and only one of them is the
# familiar GUI one:
#
#   INPUT   ``image.colorspace_settings.name = 'Non-Color'`` on the Image
#           Texture node — how Blender *reads* a normal/MRA texture. Every
#           script here already sets it, and it is NOT the issue below.
#   OUTPUT  ``scene.view_settings.view_transform`` — how the render result is
#           converted from linear scene-referred to display-referred on the way
#           into the 8-bit PNG. There is no "Non-Color" here; the identity is
#           ``'Raw'``.
#
# F19: ``render_compare.py`` set ``'Standard'`` globally. Standard is not
# pass-through — it is the plain sRGB *display transform*, i.e. the OETF with no
# film curve. Correct for anything a human or CLIP looks at; wrong for anything
# carrying a physical quantity. A world normal stored as ``sRGB(0.5N+0.5)`` and
# decoded as ``2p-1`` reads ~34° off, and ``‖n‖`` lands at 1.20 instead of 1.
#
# The reason it is one table and not a literal in five scripts: the rule drifted
# already. ``data_toolkit/blender_script/render_cond.py`` worked out 'Raw' for
# normals independently and correctly, while its sibling ``render_compare.py``
# used 'Standard' and ``render_normal_variants.py`` set nothing at all (so it
# inherited AgX, a film tone curve, on Blender 4.2).

#: Passes a human or a perceptual metric (CLIP, LPIPS) looks at. sRGB on write.
DISPLAY_REFERRED: frozenset[str] = frozenset({
    "base_color", "shaded", "shaded_flat",
})

#: Passes carrying a physical quantity — a direction, a scalar factor, a mask.
#: Written linearly so ``byte/255`` *is* the value (neutral normal 0.5 → 128).
DATA_REFERRED: frozenset[str] = frozenset({
    "normal_map", "tex_normal_world", "geo_normal", "geo_normal_world",
    "roughness", "metallic", "alpha", "ao",
})

#: Pass names used by scripts outside `render_compare.py`'s vocabulary, mapped
#: onto it. Kept here rather than in each script so all five resolve through one
#: table — `test_modalities.py` asserts each name individually.
PASS_ALIASES: dict[str, str] = {
    # data_toolkit/blender_script/render_cond.py `_render_channel_pass(channel=…)`
    "tangent": "normal_map",
    "world": "tex_normal_world",
    "view": "tex_normal_world",
    "geom_world": "geo_normal_world",
    # data_toolkit/blender_script/render_normal_variants.py MODALITIES
    "tangent_tex": "normal_map",
    "world_tex": "tex_normal_world",
    "view_tex": "tex_normal_world",
    "world_geo": "geo_normal_world",
    # eval/blender/render_color_views.py — appearance only
    "color": "base_color",
}


def view_transform_for(name: str) -> str:
    """Pass name → ``scene.view_settings.view_transform``.

    ``'Standard'`` (sRGB OETF) for appearance passes, ``'Raw'`` (identity) for
    data passes. Raises rather than defaulting: a modality that forgets to
    declare its bucket is exactly how F19 happened, and a default would let the
    next one through just as quietly.
    """
    key = PASS_ALIASES.get(name, name)
    if key in DISPLAY_REFERRED:
        return "Standard"
    if key in DATA_REFERRED:
        return "Raw"
    raise KeyError(
        f"no declared view transform for pass {name!r}. Add it to "
        f"modalities.DISPLAY_REFERRED (sRGB, for anything viewed) or "
        f"modalities.DATA_REFERRED (linear, for normals/roughness/metallic/"
        f"alpha/AO), or map it in PASS_ALIASES."
    )


def known() -> list[str]:
    """Supported on-disk modality names, in dispatch order."""
    return list(MODALITIES)


def help_text() -> str:
    """One-line-per-modality listing, for ``--help``."""
    return "; ".join(f"{k} ({v})" for k, v in MODALITIES.items())


def validate(names) -> list[str]:
    """Return ``names`` unchanged, or raise ``ValueError`` naming the problem.

    Rejects unknown names, logical aliases (with the on-disk name to use
    instead), and duplicates — a duplicate means the caller renders the same
    pass twice and, worse, that a marker counting ``views × modalities`` files
    will never be satisfied.
    """
    names = list(names)
    if not names:
        raise ValueError("no modalities requested")

    bad = [n for n in names if n not in MODALITIES]
    if bad:
        lines = [f"unknown render modality/modalities: {', '.join(repr(b) for b in bad)}"]
        for b in bad:
            if b in LOGICAL_ALIASES:
                lines.append(
                    f"  {b!r} is a *logical* compute_metrics name, not an on-disk "
                    f"modality — pass {LOGICAL_ALIASES[b]!r} here "
                    f"(compute_metrics.py maps it back per target)."
                )
        lines.append(f"  supported: {', '.join(known())}")
        raise ValueError("\n".join(lines))

    seen: set[str] = set()
    dupes = [n for n in names if n in seen or seen.add(n)]
    if dupes:
        raise ValueError(f"duplicate render modality/modalities: {', '.join(sorted(set(dupes)))}")

    return names


if __name__ == "__main__":  # tiny CLI so shell callers need not restate the list
    import sys as _sys

    flag = _sys.argv[1] if len(_sys.argv) > 1 else "--metric-set"
    if flag == "--metric-set":
        print(" ".join(validate(METRIC_MODALITIES)))
    elif flag == "--all":
        print(" ".join(known()))
    elif flag == "--describe":
        width = max(len(k) for k in MODALITIES)
        for k, v in MODALITIES.items():
            print(f"{k:<{width}}  {v}")
    else:
        print(f"usage: modalities.py [--metric-set|--all|--describe]", file=_sys.stderr)
        _sys.exit(2)


# Conditioning PNG contract. Identity adjustments are required even with Raw:
# exposure/gamma/curves act independently of the view-transform choice.
CONDITIONING_POLICY = 'conditioning-color-v1'


def color_state(scene):
    """Capture the color controls touched by conditioning, without importing bpy."""
    keys = ('view_transform', 'look', 'exposure', 'gamma', 'use_curve_mapping',
            'use_white_balance')
    return {'view': {k: getattr(scene.view_settings, k) for k in keys
                     if hasattr(scene.view_settings, k)},
            'display_device': scene.display_settings.display_device,
            'image': {k: getattr(scene.render.image_settings, k)
                      for k in ('file_format', 'color_mode', 'color_depth')},
            'dither_intensity': scene.render.dither_intensity}


def restore_color_state(scene, state):
    scene.display_settings.display_device = state['display_device']
    for k, v in state['view'].items():
        setattr(scene.view_settings, k, v)
    for k, v in state['image'].items():
        setattr(scene.render.image_settings, k, v)
    scene.render.dither_intensity = state['dither_intensity']


def apply_color_policy(scene, name):
    """Pin PNG output; fail closed if the installed OCIO cannot express it.

    Standard + sRGB is the inference RGB OETF. None/0/1 disable artistic
    look/exposure/gamma adjustments. Curves and white balance must be disabled
    for both appearance and data. Keep Blender's default 1-LSB dither explicitly;
    no lighting, sampling, camera or material parameters are changed here.
    """
    scene.display_settings.display_device = 'sRGB'
    vs = scene.view_settings
    vs.view_transform = view_transform_for(name)
    vs.look = 'None'
    vs.exposure = 0
    vs.gamma = 1
    vs.use_curve_mapping = False
    if hasattr(vs, 'use_white_balance'):
        vs.use_white_balance = False
    settings = scene.render.image_settings
    settings.file_format = 'PNG'
    settings.color_mode = 'RGBA'
    settings.color_depth = '8'
    scene.render.dither_intensity = 1
