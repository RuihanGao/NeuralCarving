"""Unit tests for the ``clip_i`` metric (Phase 0.3 of
_plans/eval/eval_campaign_psc.md).

Pure numpy, pure CPU — runnable from the tier-1 uv venv with no torch, no
open_clip, and no GPU:

    uv run pytest eval/metrics/test_clip_score_i.py -v

How that is possible, and why it is the right test
--------------------------------------------------
``CLIPScoreI`` takes an injectable ``encoder``. These tests pass a **deterministic
stub** backbone, so what is under test is the metric's own contract — the
arithmetic, the range, and the equality of the image path and the cached-embedding
path — rather than CLIP's weights. That separation is deliberate:

  * The real ViT-L/14 has no bugs we can fix, and a test that downloads 1.7 GB of
    weights to confirm ``cos(x, x) == 1`` tests numpy, slowly.
  * The failure this metric can actually have is **path divergence**: the campaign
    caches embeddings and later scores from the cache, so if ``score`` and
    ``score_from_embeddings`` ever disagree, every cached number is wrong and
    nothing in the output looks wrong. That is testable with a stub, and it is the
    test the plan asks for by name.

``test_real_backbone_self_similarity`` covers the real encode path and **skips**
when torch/open_clip are absent, so it is skipped — visibly — in the venv.

Running the real-backbone check in the container
-----------------------------------------------
The container's ``trellis2`` env has **no pytest**, and it lives inside the
read-only ``.sif`` so it cannot get one; the only lever is ``$NC_PY_OVERLAY``,
which is on ``PYTHONPATH`` for *every* container process — too much blast radius
for a test runner. The real ViT-L/14 path is therefore checked by a plain script:

    nc_run python tools/eval/check_clip_i_backbone.py

which asserts the same contract (unit-norm 768-d embeddings, self-similarity 1.0,
image path == embedding path) against the actual weights, and pre-warms the CLIP
weight cache that Phase 3 needs anyway.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.metrics import REGISTRY, CANONICAL_ORDER, build_metric  # noqa: E402
from eval.metrics.clip_score import CLIPScoreI                    # noqa: E402

DIM = 768


# ─── a deterministic stub backbone ───────────────────────────────────────────
def _stub_encoder(imgs: list[np.ndarray]) -> np.ndarray:
    """Map each image to a unit vector determined by its pixel content.

    Deterministic (seeded by a hash of the rounded pixels), L2-normalized, and
    *content-sensitive*: two different images get near-orthogonal vectors, the
    same image always gets the same one. That is the only behavior of a real CLIP
    encoder the metric's contract depends on.
    """
    out = np.empty((len(imgs), DIM), dtype=np.float32)
    for i, img in enumerate(imgs):
        key = int(np.abs(np.asarray(img, dtype=np.float64) * 255.0).round().sum()) % (2**31)
        v = np.random.default_rng(key).standard_normal(DIM)
        out[i] = (v / np.linalg.norm(v)).astype(np.float32)
    return out


def _img(seed: int, h: int = 24, w: int = 24) -> np.ndarray:
    """A fixed pseudo-random RGB float [0,1] render."""
    return np.random.default_rng(seed).random((h, w, 3)).astype(np.float32)


@pytest.fixture
def metric() -> CLIPScoreI:
    return CLIPScoreI(encoder=_stub_encoder)


# ─── 1. self-similarity is exactly 1.0 ───────────────────────────────────────
def test_self_similarity_is_one(metric):
    """GT vs itself = 1.0 to 1e-5 — the Phase-3.4c self-consistency gate.

    If this is not 1.0 in a real run, the `gt` target is not being compared
    against itself and every other number in the campaign is uninterpretable.
    """
    for seed in (0, 1, 42):
        img = _img(seed)
        assert metric.score(img, gt_rgb=img) == pytest.approx(1.0, abs=1e-5)


# ─── 2. shuffled-pair control scores materially lower ────────────────────────
def test_shuffled_pairs_score_materially_lower(metric):
    """Mismatched (pred, gt) pairs must score far below the matched case.

    A metric that returns ~1.0 for everything would pass test 1 and be useless.
    """
    imgs = [_img(s) for s in range(8)]
    matched = [metric.score(im, gt_rgb=im) for im in imgs]
    shuffled = [metric.score(imgs[i], gt_rgb=imgs[(i + 1) % len(imgs)])
                for i in range(len(imgs))]

    assert min(matched) == pytest.approx(1.0, abs=1e-5)
    # Independent unit vectors in 768-d concentrate near cos≈0 (sd ≈ 1/√768 ≈ 0.036).
    assert max(shuffled) < 0.5, f"shuffled control too high: {max(shuffled)}"
    assert np.mean(matched) - np.mean(shuffled) > 0.9


# ─── 3. agreement with a hand-computed cosine ────────────────────────────────
def test_matches_hand_computed_cosine(metric):
    """The reported value equals a cosine computed independently, by hand.

    Two fixed images → their stub embeddings → numpy dot/norms, spelled out
    without touching the metric's own arithmetic.
    """
    a, b = _img(7), _img(99)
    ea, eb = _stub_encoder([a]), _stub_encoder([b])
    expected = float(np.dot(ea[0], eb[0])
                     / (np.linalg.norm(ea[0]) * np.linalg.norm(eb[0])))
    assert metric.score(a, gt_rgb=b) == pytest.approx(expected, abs=1e-6)


def test_orthogonal_and_antiparallel_embeddings():
    """Hand-built embeddings: orthogonal → 0, antiparallel → -1, and the result
    is clipped into [-1, 1] rather than drifting outside it by float error."""
    e1 = np.zeros(DIM, dtype=np.float32); e1[0] = 1.0
    e2 = np.zeros(DIM, dtype=np.float32); e2[1] = 1.0
    assert CLIPScoreI.score_from_embeddings(e1, e2) == pytest.approx(0.0, abs=1e-7)
    assert CLIPScoreI.score_from_embeddings(e1, -e1) == pytest.approx(-1.0, abs=1e-7)
    assert -1.0 <= CLIPScoreI.score_from_embeddings(e1, e1) <= 1.0


# ─── 4. embedding path == image path (the cache-integrity test) ──────────────
def test_embedding_path_matches_image_path(metric):
    """``score`` and ``score_from_embeddings`` must return the identical value.

    THE load-bearing test. Phase 3 caches embeddings per (asset, method,
    modality) and computes clip_i from the cache. If the two paths can differ,
    the cached column is silently not the metric it claims to be — and there is
    no output that looks wrong.
    """
    for pred_seed, gt_seed in ((1, 1), (1, 2), (5, 77), (13, 13)):
        pred, gt = _img(pred_seed), _img(gt_seed)
        via_images = metric.score(pred, gt_rgb=gt)
        emb = metric.embed([pred, gt])
        via_cache = CLIPScoreI.score_from_embeddings(emb[0], emb[1])
        assert via_images == pytest.approx(via_cache, abs=0.0, rel=0.0), (
            f"path divergence for ({pred_seed}, {gt_seed}): "
            f"images={via_images!r} cache={via_cache!r}")


def test_cache_roundtrip_through_npy(tmp_path, metric):
    """A ``.npy`` save/load cycle — how the ledger actually stores embeddings —
    does not change the score."""
    pred, gt = _img(3), _img(4)
    direct = metric.score(pred, gt_rgb=gt)
    emb = metric.embed([pred, gt])
    p = tmp_path / "emb.npy"
    np.save(p, emb)
    loaded = np.load(p)
    assert loaded.shape == (2, DIM)
    assert loaded.dtype == np.float32
    assert CLIPScoreI.score_from_embeddings(loaded[0], loaded[1]) == pytest.approx(
        direct, abs=1e-7)


def test_non_unit_cached_embeddings_are_renormalized():
    """A cache written by a path that forgot to L2-normalize still yields a cosine
    in range, not a dot product masquerading as one."""
    v = np.random.default_rng(0).standard_normal(DIM).astype(np.float32)
    scaled = (v * 17.0).astype(np.float32)
    assert CLIPScoreI.score_from_embeddings(scaled, scaled) == pytest.approx(1.0, abs=1e-6)
    assert CLIPScoreI.score_from_embeddings(v * 3.0, v * 5.0) == pytest.approx(1.0, abs=1e-6)


# ─── contract / registry wiring ──────────────────────────────────────────────
def test_registry_entry():
    info = REGISTRY["clip_i"]
    assert info.kind == "per_image"
    assert info.needs_gt is True
    assert info.needs_prompt is False, \
        "clip_i must be prompt-free — eval set v2 has no captions (D1)"
    assert info.higher_is_better is True
    assert info.tier == 1


def test_canonical_order_places_clip_i_before_clip_fid():
    assert CANONICAL_ORDER.index("clip_i") < CANONICAL_ORDER.index("clip_fid")


def test_build_metric_dispatches_to_clip_i():
    """`clip_i` and `clip` share clip_score.py; build_metric must not hand back
    the prompt-conditioned class for the prompt-free metric."""
    from eval.metrics.clip_score import CLIPScore
    m = build_metric("clip_i")
    assert isinstance(m, CLIPScoreI)
    assert not isinstance(m, CLIPScore)


def test_missing_gt_is_an_error(metric):
    """clip_i without a GT render must raise, not return a plausible number."""
    with pytest.raises(ValueError, match="GT"):
        metric.score(_img(0), gt_rgb=None)


def test_prompt_is_ignored(metric):
    """The driver passes `prompt=` to every per-image metric; clip_i must accept
    and ignore it (needs_prompt=False), never let it change the value."""
    img, other = _img(0), _img(1)
    assert metric.score(img, gt_rgb=other, prompt="a red chair") == \
        metric.score(img, gt_rgb=other, prompt=None)


def test_embedding_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        CLIPScoreI.score_from_embeddings(np.ones(768), np.ones(512))


# ─── real backbone (container only) ──────────────────────────────────────────
def test_real_backbone_self_similarity():
    """The real ViT-L/14 path: cos(x, x) == 1 and embeddings are unit-norm 768-d.

    Skipped in the tier-1 venv (no torch); runs under
    ``nc_run python -m pytest eval/metrics/test_clip_score_i.py``.
    """
    pytest.importorskip("torch", reason="tier-1 uv venv has no torch (by design)")
    pytest.importorskip("open_clip", reason="open_clip lives in the container env")
    from eval.metrics import CLIP_EMBED_DIM

    m = CLIPScoreI(device="cpu")
    img = _img(0, 64, 64)
    emb = m.embed([img])
    assert emb.shape == (1, CLIP_EMBED_DIM)
    assert np.linalg.norm(emb[0]) == pytest.approx(1.0, abs=1e-4)
    assert m.score(img, gt_rgb=img) == pytest.approx(1.0, abs=1e-5)
