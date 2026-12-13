"""Score MatSynth materials for texture detail (WS0 Phase 2, 2026-08-27 driver).

WHY THIS EXISTS
---------------
The driver's ask is to restrict the material pool to materials with significant
texture detail -- "not too flat". Nothing on the MATERIAL side measured that
before. `tools/experiments/synthetic/vxz_attr_flatness.py` measures flatness on
the voxelised TARGET, which is downstream of the UV-scale confound this week is
trying to isolate, so it cannot be used to choose materials.

WHAT IS SCORED, AND WHAT DELIBERATELY IS NOT
--------------------------------------------
The NORMAL MAP, and only the normal map. The target modality this week is the
normal channel, so a material with a rich base colour on a flat normal map is
exactly the one that has to rank LOW. Base colour and roughness are not scored.

Two sub-metrics, both high-frequency energy on the decoded normal VECTOR field:

* `lap_std`  -- std of its Laplacian. Per-texel grain.
* `meso_std` -- std of the residual after subtracting a heavy Gaussian blur.
  Mesoscale relief: the band a voxel actually resolves.

Both are high-pass, so they are correlated -- the residual sees fine grain too.
They are not redundant because they weight the bands differently: a field of
large smooth bumps has near-zero Laplacian and a large residual. That is the
property `test_the_two_sub_metrics_are_not_redundant` pins down.

`mean_angle_deg` (mean angular deviation from +Z) is recorded as a DIAGNOSTIC
and does NOT enter the score. It is relief AMPLITUDE, not frequency: a constant
45-degree tilt has enormous deviation and no texture whatsoever. It earns its
column by separating "few large smooth bumps" from "fine dense grain" when a
ranking looks wrong on the review sheet.

THE DECODE, AND THE COLOURSPACE TRAP
------------------------------------
`2 * rgb/255 - 1` on the RAW 8-bit values, with NO sRGB->linear step. A
tangent-space normal map is non-colour data. This is the mirror image of
`normal-renders-are-srgb-encoded`: there a RENDER really was sRGB and the naive
decode was ~34 degrees wrong; here applying that same linearisation would warp a
vector field that never carried it. Checked, not assumed: MatSynth's
`normal.png` files carry no `sRGB`, `gAMA` or `iCCP` chunk at all
(`png_color_chunks` is run over the whole pool by the CLI and the count is
printed, so a later re-run cannot silently differ).

COMBINING THE TWO
-----------------
The sub-metrics are on different scales, so each is converted to a PERCENTILE
RANK over the pool before combining. A rank-based combination cannot be
dominated by whichever raw metric happens to have the larger units. Every raw
value, every percentile and the combined score are written to the CSV, so the
weighting can be re-tuned from the CSV without re-reading 3 431 directories.

USAGE
-----
    .venv/bin/python -m data_toolkit.synthetic.material_detail \
        --matsynth_root $NC/shared_data/matsynth \
        --out logs/20260827_synth_curation/material_richness.csv \
        --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, laplace
from scipy.signal import find_peaks

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
from data_toolkit.synthetic import assemble as A  # noqa: E402


SCORE_VERSION = 'ws0p2-2026-08-27'

#: Recorded into every row so a re-run that changed the decode is visible in the
#: CSV rather than only in the git history.
NORMAL_DECODE_CONVENTION = 'raw8bit: 2*rgb/255-1, no sRGB->linear, then renormalise'

#: Gaussian sigma, in texels, at a 1024^2 map. Scaled linearly with map size by
#: `score_normal_map` -- sigma is a cut in TEXELS, so a 512 map and a 1024 map
#: would otherwise be asked different questions.
RESIDUAL_BLUR_SIGMA_AT_1024 = 16.0

#: MatSynth materials are tileable, so the correct boundary condition for both
#: the Laplacian and the blur is periodic. `reflect` would invent a seam.
FILTER_MODE = 'wrap'

BAND_NAMES = ('minimum texture (flat)', 'moderate texture', 'maximum texture')

#: Fraction of the smaller flanking peak a valley must drop below before the
#: score distribution counts as clustered rather than smooth.
GAP_MIN_PROMINENCE = 0.4


# --------------------------------------------------------------------------- #
# decode
# --------------------------------------------------------------------------- #
def decode_normal_map(img, normalize: bool = True) -> np.ndarray:
    """8-bit normal map -> (H, W, 3) float64 vector field.

    RAW decode: `2*x/255 - 1`. See the module docstring on why no sRGB->linear
    step is applied. `normalize=False` returns the un-normalised decode, which is
    what a colourspace regression test needs to look at.
    """
    a = np.asarray(img)
    if a.dtype == np.uint8:
        a = a.astype(np.float64) / 255.0
    else:
        a = a.astype(np.float64)
        if a.max() > 1.5:                     # 16-bit or 0..255 float
            a = a / float(np.iinfo(np.uint16).max if a.max() > 255 else 255)
    n = 2.0 * a[..., :3] - 1.0
    if not normalize:
        return n
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    return n / np.clip(norm, 1e-12, None)


# --------------------------------------------------------------------------- #
# Physical plausibility of the stored map
#
# The richness score renormalises every decoded vector before measuring relief.
# That is correct for relief, but it discards the one hard invariant a
# tangent-space normal map has: the stored bytes must ALREADY be unit length,
# with z > 0. Maps that violate it renormalise into a large fake tilt and were
# read as the richest in the pool -- the whole top of the review sheet.
#
# Two independent invariants, because neither alone is sufficient:
#   * unit length -- catches the "grey wash" class, whose vectors are scaled
#     toward the origin. Direction survives renormalisation; length does not.
#   * z predominantly positive -- catches object/world-space maps, which are
#     perfectly unit length and so invisible to the norm test.
#
# Deliberately NOT a richness test: a deep height field has huge mean tilt and
# is completely valid. `test_a_STEEP_but_unit_length_map_IS_plausible` guards it.
# --------------------------------------------------------------------------- #
PLAUSIBILITY_VERSION = 'r1-green-up-2026-09-15'   # was 'ws0p2c-2026-08-28'

# Re-cut after the user reviewed the first rejection pool and named ~29 rows as
# perfectly good maps. Those rows are *coherently* a little short -- uniformly
# scaled, narrow spread -- not washed out, so the median cannot be the gate. An
# exhaustive search over axis-aligned cuts on the user's two labelled sets
# (probe_recut_thresholds.py) put the best pair at norm_p01 >= 0.45 AND
# z_med >= 0.44: 51 of 53 labels correct, against 7 errors for the best single
# metric. The two residuals are handled by name below rather than by moving a
# threshold until one row passes.
NORM_P01_MIN = 0.45          # the low tail, not the median, carries the gate
NORM_MED_MIN = 0.72          # confirmed-good maps bottom out at 0.80; a
NORM_MED_MAX = 1.10          # uniformly 0.6-scaled map is still wrong
NORM_OFF_TOL = 0.10          # |‖v‖-1| beyond this counts a pixel as off-shell
FRAC_Z_NEG_MAX = 0.02        # z <= 0 is not representable by a height field
Z_MED_MIN = 0.44             # median tilt > 64 deg over a tiling material

# R1 (2026-09-15, conventions doc §6): the synthetic pool is OpenGL green-up, and a
# material whose curl test reads green-DOWN is rejected, never negated. The test is
# the §2 integrability residual (`logs/20260827_synth_curation/diagnostics/
# probe_curl_and_thresholds.py`, which measured the pool at 96.7% green-up), so the
# gate and the measurement that motivated it are the same statistic.
#   green_curl_ratio = curl(as stored) / curl(green negated); > 1 means green-up.
# Below GREEN_RELIEF_MIN the slope field is quantisation noise and the map carries
# no convention at all, so the test abstains instead of guessing.
GREEN_CURL_RATIO_MIN = 1.0
GREEN_RELIEF_MIN = 0.02

# `frac_norm_off` is still measured and shown on the review sheet, but it is NOT
# a gate: on the labelled sets a good map reached 0.94 and a bad one sat at 0.49,
# so any cut on it cost confirmed-good rows without catching anything the tail
# statistic missed.

# Maps the user inspected and confirmed good even though the invariants reject
# them. An override by name, with the disagreeing statistic recorded, so the
# exception stays visible instead of being buried in a loosened threshold.
MANUAL_INCLUSIONS: dict = {
    'train/Food_0011': 'user-confirmed good (#89); norm_p01 0.149 -- '
                       '~10% of pixels are collapsed but the relief is real',
}

# Curation the numbers cannot express, keyed by the UNIQUE `material_uid`
# (`material_id` collides across splits). Never delete a row -- excluding by
# predicate keeps the score, the rank and the reason auditable.
MANUAL_EXCLUSIONS: dict = {
    # Flagged by the user on the 2026-08-28 review sheet and NOT catchable by the
    # invariants above: these maps are unit-length with z > 0, so they are legal
    # tangent-space data that is nonetheless wrong for this pool. A curl-residual
    # test for a flipped green channel was tried and did not separate them --
    # see logs/20260827_synth_curation/diagnostics/curl_probe.csv. Rank at the
    # time of flagging is kept in the comment so the entry can be re-checked.
    'train/Fabric_143':             'grey wash (#272); the only map the re-cut leaks',
    'train/Roofing_Tiles_005':      'not a normal map (#668)',
    'train/Bamboo_001_A':           'wrong colourspace (#1124)',
    'train/Bamboo_001_B':           'wrong colourspace (#1126)',
    'train/Bamboo_001_C':           'wrong colourspace (#1125)',
    'train/Roofing_Tiles_010':      'wrong colourspace (#1226)',
    'train/Roofing_Tiles_009':      'wrong colourspace (#1268)',
    'train/Rooftop_0005':           'wrong colourspace (#1371)',
    'train/Corrugated_Steel_008_A': 'wrong colourspace (#1385)',
    'train/Corrugated_Steel_008_B': 'wrong colourspace (#1386)',
    'train/Corrugated_Steel_008_C': 'wrong colourspace (#1372)',
    'train/Metal_0034':             'not a texture, a logo/decal (#1297)',
    'train/Metal_0027':             'not a texture, a logo/decal (#1388)',
    'train/Sign_014':               'not a texture, a sign (#2713)',
    'train/Sign_015':               'not a texture, a sign (#2703)',

    # Round 3, from the user's 2026-09-01 walk of the KEPT set
    # (index_ok.html). These pass every invariant -- unit-length, z > 0,
    # coherent low tail -- so no threshold reaches them. The families are
    # the ones already partly excluded above (signage, corrugated steel,
    # roofing tiles) plus a few one-offs. Rank at flagging is kept so the
    # call can be re-checked against the sheet it was made on.
    'train/Concrete_0014':                     'flat artwork, no relief (#333)',
    'train/Food_0002':                         'flat artwork, no relief (#471)',
    'train/Wood_0028':                         'flat artwork, no relief (#578)',
    'train/Roofing_Tiles_004':                 'wrong colourspace (#826)',
    'train/Wood_Siding_007':                   'wrong colourspace (#849)',
    'train/Roofing_Tiles_003':                 'wrong colourspace (#873)',
    'train/Roofing_Tiles_001':                 'wrong colourspace (#892)',
    'train/Roofing_Tiles_007':                 'wrong colourspace (#1325)',
    'train/Corrugated_Steel_006_C':            'wrong colourspace (#1539)',
    'train/Corrugated_Steel_006_A':            'wrong colourspace (#1545)',
    'train/Metal_0023':                        'wrong colourspace (#1546)',
    'train/Metal_0035':                        'wrong colourspace (#1553)',
    'train/Corrugated_Steel_006_B':            'wrong colourspace (#1555)',
    'train/Medieval_Wall_01':                  'wrong colourspace (#1573)',
    'train/Fabric_0014':                       'flat artwork, no relief (#1709)',
    'train/Cobblestone_Floor_001_X_Snow_008_A':'wrong colourspace (#1906)',
    'train/Corrugated_Steel_001':              'wrong colourspace (#2003)',
    'train/Corrugated_Steel_007_C':            'wrong colourspace (#2045)',
    'train/Corrugated_Steel_007_A':            'wrong colourspace (#2065)',
    'train/Square_Floor_Patern_01':            'flat artwork, no relief (#2162)',
    'train/Corrugated_Steel_004':              'wrong colourspace (#2466)',
    'train/Wheelchair_Road_Marking_01':        'not a texture, a road marking (#2573)',
    'train/Sign_011':                          'not a texture, a sign (#2601)',
    'train/Sign_017':                          'not a texture, a sign (#2602)',
    'train/Sign_016':                          'not a texture, a sign (#2616)',
    'train/Sign_005':                          'not a texture, a sign (#2627)',
    'train/Sign_010':                          'not a texture, a sign (#2632)',
    'train/Sign_013':                          'not a texture, a sign (#2633)',
    'train/Sign_019':                          'not a texture, a sign (#2635)',
    'train/Sign_021':                          'not a texture, a sign (#2689)',
    'train/Sign_002':                          'not a texture, a sign (#2731)',
    'train/Sign_025':                          'not a texture, a sign (#2820)',
    'train/Sign_024':                          'not a texture, a sign (#2823)',
    'train/Sign_026':                          'not a texture, a sign (#2831)',
}


def green_convention_metrics(img) -> dict:
    """R1: which way green points, from the integrability of the slope field.

    A height-field map's slope field (p, q) = (nx/nz, ny/nz) is curl-free only in
    the convention it was authored in. Under row-major indexing that residual,
    d(p)/d(row) - d(q)/d(col), vanishes for green-DOWN (DirectX) and for the
    green-negated copy of a green-UP (OpenGL) map. So

        green_curl_ratio = curl_as_stored / curl_green_negated  (> 1: green-up)

    `green_relief` = std(p) + std(q), the scale both residuals are normalised by.
    Below GREEN_RELIEF_MIN the ratio is NaN: a flat map has no convention.
    """
    n = decode_normal_map(img)
    nz = np.clip(np.abs(n[..., 2]), 1e-3, None)
    p = n[..., 0] / nz
    relief = float(np.std(p) + np.std(n[..., 1] / nz))
    if relief < GREEN_RELIEF_MIN:
        return dict(green_curl_ratio=float('nan'), green_relief=relief)
    curl = {}
    for tag, sgn in (('as_is', 1.0), ('negated', -1.0)):
        q = sgn * n[..., 1] / nz
        curl[tag] = float(np.std(np.gradient(p, axis=0) - np.gradient(q, axis=1)))
    return dict(green_curl_ratio=curl['as_is'] / max(curl['negated'], 1e-12),
                green_relief=relief)


def normal_validity_metrics(img) -> dict:
    """Statistics of the RAW (un-renormalised) decode of a normal map."""
    green = green_convention_metrics(img)
    v = decode_normal_map(img, normalize=False)
    n = np.linalg.norm(v, axis=-1)
    z = v[..., 2]
    return dict(
        norm_med=float(np.median(n)),
        norm_p01=float(np.percentile(n, 1)),
        norm_p99=float(np.percentile(n, 99)),
        frac_norm_off=float(np.mean(np.abs(n - 1.0) > NORM_OFF_TOL)),
        z_med=float(np.median(z)),
        frac_z_neg=float(np.mean(z <= 0.0)),
        mean_angle_deg=mean_angular_deviation_deg(decode_normal_map(img)),
        **green,
        plausibility_version=PLAUSIBILITY_VERSION,
    )


def plausibility_reject_reasons(m: dict) -> list:
    """Which invariants a metrics row violates. Empty list == plausible.

    Fails CLOSED: a missing or NaN metric is a rejection, never a silent pass.
    """
    def bad(key, lo=None, hi=None):
        val = m.get(key, float('nan'))
        try:
            val = float(val)
        except (TypeError, ValueError):
            return True
        if not np.isfinite(val):
            return True
        return (lo is not None and val < lo) or (hi is not None and val > hi)

    uid = m.get('material_uid')
    if isinstance(uid, str) and uid in MANUAL_INCLUSIONS:
        return []                  # inspected by hand; overrides the metrics
    out = []
    if bad('norm_p01', lo=NORM_P01_MIN):
        out.append('norm_p01')
    if bad('norm_med', lo=NORM_MED_MIN, hi=NORM_MED_MAX):
        out.append('norm_med')
    if bad('frac_z_neg', hi=FRAC_Z_NEG_MAX):
        out.append('frac_z_neg')
    if bad('z_med', lo=Z_MED_MIN):
        out.append('z_med')
    # R1. `green_relief` is always finite for a scanned map, so its absence means
    # the row predates R1 and must be re-scanned. The ratio is NaN only when the
    # map is too flat to carry a convention, which is a pass.
    if bad('green_relief', lo=0.0):
        out.append('green_unmeasured')
    elif float(m['green_relief']) >= GREEN_RELIEF_MIN:
        if bad('green_curl_ratio', lo=GREEN_CURL_RATIO_MIN):
            out.append('green_down')
    if isinstance(uid, str) and uid in MANUAL_EXCLUSIONS:
        out.append('manual:' + MANUAL_EXCLUSIONS[uid])
    return out


def is_physically_plausible(m: dict) -> bool:
    return not plausibility_reject_reasons(m)


def png_color_chunks(path: str) -> dict:
    """Which colourspace chunks a PNG actually carries.

    Read from the raw chunk stream rather than through Pillow, because Pillow
    normalises some of these away and the question here is what is ON DISK.
    """
    flags = dict(has_srgb=False, has_gama=False, has_iccp=False)
    try:
        with open(path, 'rb') as f:
            if f.read(8) != b'\x89PNG\r\n\x1a\n':
                return flags
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                length, typ = struct.unpack('>I4s', hdr)
                f.seek(length + 4, os.SEEK_CUR)
                if typ == b'sRGB':
                    flags['has_srgb'] = True
                elif typ == b'gAMA':
                    flags['has_gama'] = True
                elif typ == b'iCCP':
                    flags['has_iccp'] = True
                elif typ in (b'IDAT', b'IEND'):
                    break            # every colour chunk legally precedes IDAT
    except Exception:
        pass
    return flags


# --------------------------------------------------------------------------- #
# the two sub-metrics
# --------------------------------------------------------------------------- #
def laplacian_energy(n: np.ndarray) -> float:
    """Std of the Laplacian of the normal field, pooled over the three channels.

    Per-texel grain. Exactly 0 on a constant field, which is the flat-material
    anchor the whole ranking hangs off.

    PER CHANNEL, deliberately: `scipy.ndimage.laplace` on an (H, W, 3) array also
    differentiates along the CHANNEL axis, and a flat map's (0, 0, 1) then reads
    as enormous curvature -- the flat anchor would score higher than most real
    materials. Same reason `mesoscale_energy` passes `sigma=(s, s, 0)`.
    """
    n = np.asarray(n, dtype=np.float64)
    lap = np.stack([laplace(n[..., c], mode=FILTER_MODE)
                    for c in range(n.shape[-1])], axis=-1)
    return float(np.std(lap))


def mesoscale_energy(n: np.ndarray, sigma: float) -> float:
    """Std of the residual after a heavy Gaussian blur, pooled over channels.

    A high-pass with its cut at `sigma` texels: mesoscale relief plus everything
    finer. Exactly 0 on a constant field.
    """
    n = np.asarray(n, dtype=np.float64)
    if sigma <= 0:
        return float(np.std(n - n.mean(axis=(0, 1), keepdims=True)))
    low = gaussian_filter(n, sigma=(sigma, sigma, 0), mode=FILTER_MODE)
    return float(np.std(n - low))


def mean_angular_deviation_deg(n: np.ndarray) -> float:
    """DIAGNOSTIC ONLY -- mean angle from +Z. Amplitude, not frequency."""
    n = np.asarray(n, dtype=np.float64)
    up = np.zeros_like(n)
    up[..., 2] = 1.0
    return float(_angle_between(n, up).mean())


def _angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle between unit vectors, in degrees, via `atan2(|a x b|, a . b)`.

    NOT `arccos(a . b)`. arccos is ill-conditioned exactly where these metrics
    need to be exact: near zero angle its derivative is unbounded, so an epsilon
    of float error in the dot product becomes ~sqrt(2*eps) in the angle. On a
    genuinely constant field that read 8.5e-7 deg instead of 0. The atan2 form is
    well-conditioned at both ends and returns exact 0 for identical vectors.
    """
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    dot = (a * b).sum(-1)
    return np.degrees(np.arctan2(cross, dot))


def angular_grain_deg(n: np.ndarray) -> float:
    """Mean angle, in DEGREES, between each normal and its right/down neighbour.

    The angle-space counterpart of `laplacian_energy`, recorded but NOT scored by
    default. Its appeal is that it is rotation-invariant and carries physical
    units: both a flat map and a CONSTANT 45-degree tilt read exactly 0, because
    neither has any texture -- only a DC orientation.

    Measured on 120 real materials it ranks almost identically to `lap_std`
    (Spearman rho +0.968), but it tracks relief AMPLITUDE more closely
    (rho +0.921 against `mean_angle_deg`, versus +0.895 for `lap_std`), and
    amplitude is exactly what this score keeps out. See the module docstring.
    """
    n = np.asarray(n, dtype=np.float64)
    right = _angle_between(n, np.roll(n, -1, axis=1)).mean()
    down = _angle_between(n, np.roll(n, -1, axis=0)).mean()
    return float(0.5 * (right + down))


def angular_mesoscale_deg(n: np.ndarray, sigma: float) -> float:
    """Mean angle, in DEGREES, between each normal and the blurred, renormalised
    field. The angle-space counterpart of `mesoscale_energy`; recorded, not scored.

    CAVEAT worth knowing before re-weighting onto it: for a stationary fine-grain
    map the blurred field collapses to +Z, so this degenerates into
    `mean_angle_deg`. Measured on Fabric_97: 10.9716 deg against a
    `mean_angle_deg` of 10.9716 deg -- the same number to four decimals.
    """
    n = np.asarray(n, dtype=np.float64)
    if sigma <= 0:
        return mean_angular_deviation_deg(n)
    low = gaussian_filter(n, sigma=(sigma, sigma, 0), mode=FILTER_MODE)
    low = low / np.clip(np.linalg.norm(low, axis=-1, keepdims=True), 1e-12, None)
    return float(_angle_between(n, low).mean())


def score_normal_map(src) -> dict:
    """Every raw number for one material, from a path or an already-loaded array."""
    if isinstance(src, (str, os.PathLike)):
        with Image.open(src) as im:
            im.load()
            arr = np.asarray(im.convert('RGB'))
    else:
        arr = np.asarray(src)

    h, w = arr.shape[0], arr.shape[1]
    sigma = RESIDUAL_BLUR_SIGMA_AT_1024 * (h / 1024.0)
    n = decode_normal_map(arr)
    return dict(
        lap_std=laplacian_energy(n),
        meso_std=mesoscale_energy(n, sigma=sigma),
        mean_angle_deg=mean_angular_deviation_deg(n),
        ang_grain_deg=angular_grain_deg(n),
        ang_meso_deg=angular_mesoscale_deg(n, sigma=sigma),
        width=int(w),
        height=int(h),
        blur_sigma=float(sigma),
        decode_convention=NORMAL_DECODE_CONVENTION,
        score_version=SCORE_VERSION,
    )


# --------------------------------------------------------------------------- #
# combination
# --------------------------------------------------------------------------- #
def add_percentiles_and_score(df: pd.DataFrame,
                              weights=(0.5, 0.5)) -> pd.DataFrame:
    """Add `pct_lap`, `pct_meso` and `texture_richness` to a scored frame.

    Percentile RANKS, not normalised raw values: the two sub-metrics have
    different units and a raw-value combination would simply report whichever has
    the larger numbers.
    """
    out = df.copy()
    w_lap, w_meso = float(weights[0]), float(weights[1])
    total = w_lap + w_meso
    out['pct_lap'] = out['lap_std'].rank(pct=True, method='average')
    out['pct_meso'] = out['meso_std'].rank(pct=True, method='average')
    out['texture_richness'] = (w_lap * out['pct_lap'] + w_meso * out['pct_meso']) / total
    out['weight_lap'] = w_lap / total
    out['weight_meso'] = w_meso / total
    return out


# --------------------------------------------------------------------------- #
# banding
# --------------------------------------------------------------------------- #
def _gap_cuts(scores: np.ndarray, bins: int = 64, smooth: float = 1.5,
              min_prominence: float = GAP_MIN_PROMINENCE):
    """The two deepest density valleys, or [] if the distribution is smooth."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = float(s.min()), float(s.max())
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo or len(s) < 3 * bins:
        return []
    hist, edges = np.histogram(s, bins=bins, range=(lo, hi))
    d = gaussian_filter(hist.astype(np.float64), sigma=smooth, mode='nearest')
    centers = 0.5 * (edges[:-1] + edges[1:])

    peaks, _ = find_peaks(d)
    valleys, _ = find_peaks(-d)
    cands = []
    for v in valleys:
        left = d[peaks[peaks < v]]
        right = d[peaks[peaks > v]]
        if not len(left) or not len(right):
            continue
        base = min(float(left.max()), float(right.max()))
        if base <= 0:
            continue
        cands.append(((base - float(d[v])) / base, float(centers[v])))
    cands = [c for c in cands if c[0] >= min_prominence]
    cands.sort(reverse=True)
    if len(cands) < 2:
        return []
    return sorted(c[1] for c in cands[:2])


def assign_bands(scores, rule: str = 'auto'):
    """(bands, cutpoints, rule_used) for a set of `texture_richness` scores.

    `auto` prefers the data's own gaps when the distribution is clustered and
    falls back to tertiles when it is smooth. Which rule fired is RETURNED, not
    inferred, so it lands in the CSV and a later re-run cannot silently differ.
    """
    s = np.asarray(scores, dtype=np.float64)
    cuts, used = [], rule
    if rule in ('auto', 'gap'):
        cuts = _gap_cuts(s)
        used = 'gap'
    if rule == 'gap' and not cuts:
        cuts = list(np.quantile(s, [1 / 3, 2 / 3]))
    if rule == 'tertile' or (rule == 'auto' and not cuts):
        cuts = list(np.quantile(s, [1 / 3, 2 / 3]))
        used = 'tertile'
    cuts = [float(c) for c in cuts]
    idx = np.digitize(s, cuts, right=False)
    return [BAND_NAMES[int(i)] for i in idx], tuple(cuts), used


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _read_metadata(mat_dir: str) -> dict:
    """MatSynth metadata.json. Note it embeds bare `NaN`, which is not strict
    JSON -- Python's decoder accepts it, a stricter one would not."""
    p = os.path.join(mat_dir, 'metadata.json')
    try:
        with open(p) as f:
            md = json.load(f)
    except Exception:
        return {}
    return dict(category=md.get('category'), method=md.get('method'),
                stationary=md.get('stationary'),
                physical_size=md.get('physical_size'), source=md.get('source'),
                height_factor=md.get('height_factor'))


def material_uid_from_dir(mat_dir: str) -> str:
    """`<split>/<name>` -- the unique key for a MatSynth material.

    `material_id` IS NOT UNIQUE. MatSynth ships `train/Leather_008` and
    `test/Leather_008`: two different materials, scoring 0.910 and 0.885, sharing
    one id. Keying on the id conflated them and one thumbnail overwrote the
    other on the review sheet, which would have had a reviewer confirming a score
    against the wrong normal map -- and both sit in the `maximum texture` band the
    pilot draws from. Use this for every filename, join and pilot reference;
    `material_id` is for display only.
    """
    parts = str(mat_dir).rstrip(os.sep).split(os.sep)
    return '/'.join(parts[-2:]) if len(parts) >= 2 else parts[-1]


def _worker(mat: dict) -> dict:
    normal_path = os.path.join(mat['dir'], 'normal.png')
    row = dict(material_uid=material_uid_from_dir(mat['dir']),
               material_id=mat['id'], dir=mat['dir'], normal_path=normal_path)
    try:
        row.update(score_normal_map(normal_path))
        row.update(png_color_chunks(normal_path))
        row.update(_read_metadata(mat['dir']))
        row['ok'] = True
    except Exception as e:
        row.update(dict(ok=False, error=f'{type(e).__name__}: {e}'[:200],
                        lap_std=float('nan'), meso_std=float('nan'),
                        mean_angle_deg=float('nan'),
                        ang_grain_deg=float('nan'), ang_meso_deg=float('nan')))
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--matsynth_root', required=True)
    ap.add_argument('--out', required=True, help='output CSV')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--weight_lap', type=float, default=0.5)
    ap.add_argument('--weight_meso', type=float, default=0.5)
    ap.add_argument('--band_rule', choices=('auto', 'tertile', 'gap'), default='auto')
    args = ap.parse_args()

    materials = A._list_matsynth_materials(args.matsynth_root)
    if args.limit:
        materials = materials[:args.limit]
    print(f'MatSynth materials: {len(materials)}')

    rows = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for i, r in enumerate(ex.map(_worker, materials, chunksize=4), 1):
                rows.append(r)
                if i % 250 == 0:
                    print(f'  {i}/{len(materials)}', flush=True)
    else:
        for i, m in enumerate(materials, 1):
            rows.append(_worker(m))
            if i % 250 == 0:
                print(f'  {i}/{len(materials)}', flush=True)

    df = pd.DataFrame.from_records(rows)

    # The colourspace claim, re-checked on every run rather than trusted.
    n_flagged = int(df[['has_srgb', 'has_gama', 'has_iccp']].fillna(False)
                    .astype(bool).any(axis=1).sum())
    print(f'\ncolourspace: {n_flagged}/{len(df)} normal.png carry an '
          f'sRGB/gAMA/iCCP chunk')
    if n_flagged:
        print('  WARNING: at least one normal map declares a colourspace. The raw '
              f'decode ({NORMAL_DECODE_CONVENTION}) may be wrong for those files.')

    ok = df['ok'].fillna(False).astype(bool)
    scored = add_percentiles_and_score(df[ok].copy(),
                                       weights=(args.weight_lap, args.weight_meso))
    bands, cuts, rule = assign_bands(scored['texture_richness'].to_numpy(),
                                     rule=args.band_rule)
    scored['band'] = bands
    scored['band_rule'] = rule
    scored['band_cut_lo'] = cuts[0]
    scored['band_cut_hi'] = cuts[1]

    out = pd.concat([scored, df[~ok]], ignore_index=True)
    out = out.sort_values('texture_richness', ascending=False,
                          na_position='last').reset_index(drop=True)
    out['rank'] = np.arange(1, len(out) + 1)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or '.', exist_ok=True)
    out.to_csv(args.out, index=False)

    print(f'\nwrote {args.out}: {len(out)} rows ({int(ok.sum())} scored, '
          f'{int((~ok).sum())} failed)')
    print(f'band rule: {rule}  cuts: {cuts[0]:.4f} / {cuts[1]:.4f}')
    for b in BAND_NAMES:
        sel = scored[scored['band'] == b]
        print(f'  {b:24s} n={len(sel):5d}  '
              f'richness {sel["texture_richness"].min():.3f}..'
              f'{sel["texture_richness"].max():.3f}')
    if 'stationary' in scored.columns:
        print('\nrichness by `stationary` (fairness check -- a non-stationary map '
              'carries large-scale drift neither sub-metric is meant to reward):')
        print(scored.groupby(scored['stationary'].astype(str))['texture_richness']
              .describe()[['count', 'mean', '50%']])
    if 'category' in scored.columns:
        print('\ntop categories in the `maximum texture` band:')
        print(scored[scored['band'] == BAND_NAMES[2]]['category']
              .value_counts().head(12))


if __name__ == '__main__':
    main()
