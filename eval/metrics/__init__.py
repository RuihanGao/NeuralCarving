"""
eval.metrics — prompt-conditioned + distribution metrics for textured-3D eval.

This package backs the *prompt-conditioned* metric suite added in the
``_plans/eval/text2tex_metrics.md`` plan (Phase 2 = Tier-1: CLIP, CLIP-FID,
CMMD, LPIPS). It is deliberately decoupled from the reference-cond
``eval/scripts/compute_metrics.py`` pipeline; the only thing lifted from there
is the small RGBA→RGB image I/O (so this package has no script dependency).

Two metric *kinds*:

  - ``"per_image"`` — one scalar per (asset, method, view). The driver calls
    ``metric.score(pred_rgb, gt_rgb=None, prompt=None)`` once per rendered image
    and emits a row into the long-format CSV (schema shared with
    ``compute_metrics.py``: dataset,uid,method,view,modality,metric,value).
    Examples: ``clip`` (text↔image cosine), ``lpips`` (pred vs GT render).

  - ``"set_level"`` — one scalar per *method* over its whole render set vs the
    GT render set. The driver calls ``metric.score_set(pred_imgs, gt_imgs,
    workdir)`` once per method. These are distribution distances and do NOT have
    a meaningful per-asset value, so they live in a separate set-level CSV.
    Examples: ``clip_fid`` (clean-fid in CLIP mode), ``cmmd`` (CLIP-MMD).

Metrics self-register their metadata in ``REGISTRY``; the heavy model code lives
in submodules that are imported lazily by :func:`build_metric` so that
``--help`` / ``--list_metrics`` work without torch / open_clip installed.

Image convention everywhere in this package: RGB float32 in ``[0, 1]``, shape
``(H, W, 3)``, foreground composited over a solid background (white by default)
so transparent render margins don't leak into the metric.
"""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Shared image I/O (lifted from eval/scripts/compute_metrics.py so this package
# does not import a script). cv2 sidesteps PIL/WebP plugin issues seen on FUSE.
# ─────────────────────────────────────────────────────────────────────────────
def load_rgba(path: Path) -> Optional[np.ndarray]:
    """Load a PNG as (H, W, 4) float32 in [0, 1].

    Returns ``None`` for a missing or zero-byte file (Blender FUSE-write
    partials present as 0-byte PNGs — see _docs/fuse_filesystem_notes.md).
    """
    import cv2

    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return None
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    img = img[..., [2, 1, 0, 3]]  # BGRA → RGBA
    return img.astype(np.float32) / 255.0


def composite_over(rgba: np.ndarray, bg: float = 1.0) -> np.ndarray:
    """Composite an RGBA image over a solid grayscale background → RGB float.

    ``bg=1.0`` (white) is the default and matches compute_metrics.py. Use
    ``bg=0.0`` for black. Returns (H, W, 3) float32 in [0, 1].
    """
    rgb = rgba[..., :3]
    a = rgba[..., 3:4]
    return rgb * a + bg * (1.0 - a)


def fg_mask(rgba: np.ndarray, thresh: float = 0.05) -> np.ndarray:
    """Boolean foreground mask from the alpha channel."""
    return rgba[..., 3] > thresh


# ── sRGB transfer function ───────────────────────────────────────────────────
# Needed by the normal-map metrics, not by the appearance ones. `render_compare`
# renders with `view_transform='Standard'`, which applies the sRGB OETF on write,
# so a `tex_normal_world` PNG holds sRGB(0.5·n + 0.5). Decoding it as if it were
# linear rotates every normal by ~34° on average (measured on the campaign's own
# GT renders) — and GT-vs-GT still reads 0.000°, so nothing else catches it.
# See eval/metrics/normal_angular.py.
def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    """sRGB-encoded [0,1] → linear [0,1] (IEC 61966-2-1 EOTF)."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    """Linear [0,1] → sRGB-encoded [0,1] (the OETF Blender's 'Standard' applies)."""
    c = np.asarray(c, dtype=np.float64)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)


def to_uint8(rgb: np.ndarray) -> np.ndarray:
    """RGB float [0,1] → uint8 (H, W, 3), clamped."""
    return (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ─────────────────────────────────────────────────────────────────────────────
# Shared open_clip model cache. clip_score and cmmd both use the same CLIP
# backbone, so we load it once per (model, pretrained, device).
# ─────────────────────────────────────────────────────────────────────────────
_OPEN_CLIP_CACHE: dict = {}


def get_open_clip(model_name: str = "ViT-L-14-quickgelu",
                  pretrained: str = "openai",
                  device: Optional[str] = None):
    """Return ``(model, preprocess, tokenizer, device)`` for an open_clip model.

    Cached so repeated calls (CLIPScore + CLIPScoreI + CMMD) reuse one loaded
    backbone. Raises a clear ImportError if open_clip / torch are unavailable.

    **QuickGELU is not optional for OpenAI weights.** OpenAI's CLIP was trained
    with QuickGELU; open_clip ≤2.23 silently applied it whenever
    ``pretrained="openai"``, but ≥2.24 requires the explicit
    ``<arch>-quickgelu`` model name and only *warns* on the mismatch. Measured
    here on ViT-L/14 (2026-08-03, open_clip 3.3.0): the mismatched build's
    embeddings sit at cosine 0.91–0.94 from the correct ones, and it **inflates**
    pairwise similarity — 0.856 where the correct build reads 0.772 on the same
    image pair. For a comparison table that is the worst possible direction of
    error: every method's clip_i is pushed toward 1.0 and the differences the
    table exists to show get compressed. A warning on stderr inside a 40-task
    array is not a defense, so this is a hard error.
    """
    try:
        import torch
        import open_clip
    except ImportError as e:  # pragma: no cover - environment guard
        raise ImportError(
            "open_clip + torch are required for CLIP-based metrics. Install into "
            "the container's writable overlay (the trellis2 env is inside the "
            "read-only .sif):\n"
            "  nc_run python -m pip install --no-deps --target \"$NC_PY_OVERLAY\" "
            "wcwidth ftfy open_clip_torch"
        ) from e

    if pretrained == "openai" and not model_name.endswith("-quickgelu"):
        quickgelu = f"{model_name}-quickgelu"
        if quickgelu in set(open_clip.list_models()):
            raise ValueError(
                f"{model_name!r} + pretrained='openai' builds the model WITHOUT "
                f"QuickGELU, which is not the activation those weights were "
                f"trained with — open_clip only warns, and the resulting "
                f"embeddings are measurably wrong (cosine ~0.93 from correct, "
                f"and biased toward higher similarity). Use {quickgelu!r}.")

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (model_name, pretrained, device)
    if key not in _OPEN_CLIP_CACHE:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        model = model.eval().to(device)
        tokenizer = open_clip.get_tokenizer(model_name)
        _OPEN_CLIP_CACHE[key] = (model, preprocess, tokenizer, device)
    return _OPEN_CLIP_CACHE[key]


def clear_model_cache() -> None:
    """Drop cached CLIP models (free VRAM between large runs)."""
    _OPEN_CLIP_CACHE.clear()


# ─────────────────────────────────────────────────────────────────────────────
# The one CLIP image-embedding function.
#
# The eval campaign caches these embeddings per (asset, method, modality) as
# `.npy` (see the ledger design in _plans/eval/eval_campaign_psc.md §3.2), which
# turns the set-level metrics from "re-encode every render" into a seconds-long
# CPU recompute over whatever has landed so far.
#
# That only holds if the cache and the metric agree bit-for-bit — so both go
# through THIS function. A second, subtly different encode path (different
# preprocess, missing L2-normalize, different backbone) is how a cached number
# silently stops being the metric it stands in for. As of 2026-08-03 (decision
# D6) all THREE CLIP metrics — `clip_i`, `clip_fid`, `cmmd` — share this one
# ViT-L/14 pass: clip_fid now feeds clean-fid's `frechet_distance` with these
# embeddings instead of running clean-fid's own ViT-B/32 over image directories.
# Its ViT-B/32 path survives as an explicit opt-in for the pod cross-check only
# (clip_fid.LEGACY_BACKBONE), and refuses to be served from this cache.
# ─────────────────────────────────────────────────────────────────────────────
#: ``-quickgelu`` is mandatory with the ``openai`` weights — see get_open_clip.
CLIP_EMBED_MODEL = "ViT-L-14-quickgelu"
CLIP_EMBED_PRETRAINED = "openai"
CLIP_EMBED_DIM = 768


def embed_images(imgs: list[np.ndarray],
                 model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 device: Optional[str] = None,
                 batch_size: int = 32) -> np.ndarray:
    """Encode RGB float [0,1] renders → ``(N, D)`` float32, **L2-normalized**.

    Returns numpy (not torch) so the result is directly ``np.save``-able into the
    ledger's embedding cache and reloadable without a GPU.
    """
    import torch
    from PIL import Image

    if not imgs:
        return np.zeros((0, CLIP_EMBED_DIM), dtype=np.float32)

    model, preprocess, _tok, dev = get_open_clip(model_name, pretrained, device)
    out = []
    for i in range(0, len(imgs), batch_size):
        batch = imgs[i:i + batch_size]
        t = torch.stack([preprocess(Image.fromarray(to_uint8(a))) for a in batch]).to(dev)
        with torch.no_grad():
            f = model.encode_image(t)
            f = f / f.norm(dim=-1, keepdim=True)
        out.append(f.float().cpu().numpy())
    return np.concatenate(out, axis=0).astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# Metric registry
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MetricInfo:
    """Static metadata describing a registered metric.

    name              CSV ``metric`` value + CLI selector.
    kind              "per_image" | "set_level".
    higher_is_better  arrow direction for tables (↑ / ↓).
    needs_prompt      per_image metric requires the text prompt.
    needs_gt          requires GT renders (per_image: paired GT image;
                      set_level: GT render set as the distribution reference).
    module            submodule (under eval.metrics) whose ``builder`` returns
                      an instance. Imported lazily.
    builder           factory name inside ``module`` (default ``build``). Lets one
                      submodule host two metrics — clip_score.py serves both the
                      prompt-conditioned ``clip`` and the GT-referenced ``clip_i``,
                      which share the tokenizer/backbone plumbing.
    tier              cost tier (1 = cheap/local). Used by the batch driver.
    modalities        render modalities this metric is DEFINED on, or ``None``
                      for "every modality". Not decoration: S3's resume check
                      (`unsatisfied_pairs`) requires one row per scoreable view
                      per metric, so a metric that only exists on
                      `tex_normal_world` would mark every `shaded` pair
                      permanently unsatisfied and re-score the whole set forever
                      (F4). Spelled as literals rather than imported from
                      `eval.campaign_methods` because that module execs
                      `render_views.py` at import; `test_normal_angular.py` pins
                      the two spellings together.
    """
    name: str
    kind: str
    higher_is_better: bool
    module: str
    needs_prompt: bool = False
    needs_gt: bool = False
    tier: int = 1
    builder: str = "build"
    modalities: Optional[tuple[str, ...]] = None


# Canonical metric order for tables. Submodules are imported lazily by build_metric.
# The prompt-conditioned reward metrics (VQAScore / ImageReward / VisionReward) were
# removed 2026-09-13: never in D1, installed nowhere (CLAIMS C-0063).
REGISTRY: dict[str, MetricInfo] = {
    "clip":          MetricInfo("clip",          "per_image", True,  "clip_score",   needs_prompt=True),
    # clip_i (D1) — image↔image cosine against the GT render at the same view.
    # Prompt-free, so it works on eval set v2 (which has no captions anywhere),
    # and its embeddings are the same ones cmmd needs: one encode pass, two
    # metrics. Registered after `clip` so the prompt-conditioned entry stays
    # available and unused rather than being replaced.
    "clip_i":        MetricInfo("clip_i",        "per_image", True,  "clip_score",
                                needs_gt=True, builder="build_i"),
    "clip_fid":      MetricInfo("clip_fid",      "set_level", False, "clip_fid",     needs_gt=True),
    "clip_kid":      MetricInfo("clip_kid",      "set_level", False, "clip_kid",     needs_gt=True),
    "cmmd":          MetricInfo("cmmd",          "set_level", False, "cmmd",         needs_gt=True),
    "lpips":         MetricInfo("lpips",         "per_image", False, "lpips_metric", needs_gt=True),
    # World-space normal angular error (StableNormal §5). FIVE registry names,
    # ONE kernel call per (asset, method, view) — the long-format ledger CSV is
    # (metric, value) per row, so five names is the shape that needs no schema
    # change. `modalities` is load-bearing: these are meaningless on `shaded`.
    "nang_mean":     MetricInfo("nang_mean",     "per_image", False, "normal_angular",
                                needs_gt=True, modalities=("tex_normal_world",)),
    "nang_median":   MetricInfo("nang_median",   "per_image", False, "normal_angular",
                                needs_gt=True, modalities=("tex_normal_world",)),
    "nang_pct_11_25": MetricInfo("nang_pct_11_25", "per_image", True, "normal_angular",
                                 needs_gt=True, modalities=("tex_normal_world",)),
    "nang_pct_22_5": MetricInfo("nang_pct_22_5", "per_image", True,  "normal_angular",
                                needs_gt=True, modalities=("tex_normal_world",)),
    "nang_pct_30":   MetricInfo("nang_pct_30",   "per_image", True,  "normal_angular",
                                needs_gt=True, modalities=("tex_normal_world",)),
}

# Display order for table columns (subset of REGISTRY that is present in a run).
# The campaign's original four were clip_i / clip_fid / cmmd / lpips (D1); WS2
# adds clip_kid and the five world-space normal angular-error columns.
CANONICAL_ORDER = ["clip",
                   "clip_i", "clip_fid", "clip_kid", "cmmd", "lpips",
                   "nang_mean", "nang_median",
                   "nang_pct_11_25", "nang_pct_22_5", "nang_pct_30"]

#: Computed and reported for ONE more aggregation, then dropped from the table
#: (WS2 2.3). `clip_kid` supersedes it: at 175 assets × 4 views the pooled set is
#: n ≤ 768 = D, so CLIP-FID's sample covariance is singular and only survives
#: clean-fid's eps-ridge. Keeping FID for one round makes the swap a documented
#: comparison (logs/20260805/fid_vs_kid.md) rather than a silent substitution.
#: Retiring it is then two edits: this tuple, and CANONICAL_ORDER above.
PENDING_RETIREMENT = ("clip_fid",)


def available() -> list[str]:
    """Registered metric names in canonical display order."""
    return [m for m in CANONICAL_ORDER if m in REGISTRY] + \
           [m for m in REGISTRY if m not in CANONICAL_ORDER]


def applies_to(metric: str, modality: str) -> bool:
    """Is ``metric`` defined on ``modality``? Unknown metric ⇒ True.

    The permissive default keeps a metric that predates :attr:`MetricInfo.
    modalities` behaving exactly as before, so adding the field could not change
    any existing column.
    """
    info = REGISTRY.get(metric)
    if info is None or info.modalities is None:
        return True
    return modality in info.modalities


def metrics_for_modality(metrics, modality: str) -> list[str]:
    """Filter a requested metric list down to those defined on ``modality``.

    This is what stops S3's resume check from demanding a normal-only metric on
    every `shaded` pair and re-scoring the whole set forever (F4).
    """
    return [m for m in metrics if applies_to(m, modality)]


def build_metric(name: str, **kwargs):
    """Instantiate a metric by name (lazy-imports its submodule)."""
    if name not in REGISTRY:
        raise KeyError(f"unknown metric {name!r}; available: {', '.join(available())}")
    info = REGISTRY[name]
    mod = importlib.import_module(f"{__name__}.{info.module}")
    return getattr(mod, info.builder)(**kwargs)


__all__ = [
    "load_rgba", "composite_over", "fg_mask", "to_uint8",
    "srgb_to_linear", "linear_to_srgb",
    "get_open_clip", "clear_model_cache",
    "CLIP_EMBED_MODEL", "CLIP_EMBED_PRETRAINED", "CLIP_EMBED_DIM", "embed_images",
    "MetricInfo", "REGISTRY", "CANONICAL_ORDER", "PENDING_RETIREMENT",
    "available", "build_metric", "applies_to", "metrics_for_modality",
]
