"""
clip_score.py — two CLIP cosine metrics over rendered views.

  ``clip``   — :class:`CLIPScore`  — text↔image, prompt-conditioned (original).
  ``clip_i`` — :class:`CLIPScoreI` — image↔image against the GT render at the
               same view. **This is the campaign's metric (D1).**

Why clip_i and not clip, for this campaign
------------------------------------------
Eval set v2 has **no captions** — no prompt column in
``eval_set_texnormal_v2.csv``, no ``caption.txt`` anywhere, no metadata sidecar
next to ``TexVerse-1K/``. The prompt-conditioned ``clip`` entry is
``needs_prompt=True``, so running the suite as-is emits an empty CLIP column for
every asset while printing one easily-missed "N asset(s) have NO prompt" line and
carrying on. ``clip_i`` replaces the *text* reference with the **GT render**,
which the campaign already produces for LPIPS. Three consequences, all wanted:

  * no captions needed, so it runs today on the frozen set;
  * all four campaign metrics become GT-referenced and mutually consistent;
  * its embeddings are exactly the ones ``cmmd`` needs — one encode pass, two
    metrics, and a cache that makes the set-level metrics incremental.

What it does **not** measure: text alignment. ``clip_i`` is fidelity to the GT
texture. The paper caption must say so. (If text-CLIP is wanted later, captions
have to be generated first — a separate task; the ``clip`` entry stays registered
and unused for that day.)

Range and direction: raw cosine in [-1, 1], higher is better, **1.0 exactly for
GT vs itself** — which is one of the campaign's self-consistency gates (Phase
3.4c), alongside LPIPS = 0 and CMMD ≈ 0.

For each rendered view we encode the image and the asset's text prompt with the
same open_clip backbone (default ViT-L/14, OpenAI weights) and report their
cosine similarity. The driver averages over views then assets.

Convention
----------
We report the **raw cosine similarity** in [-1, 1] (typically ~0.20–0.35 for a
well-matched render). This is the quantity most papers plot as "CLIP score" for
text-3D; the Hessel et al. 2021 CLIPScore rescaling ``2.5 * max(cos, 0)`` is
available via ``rescale=True`` if a 0–2.5 range is preferred for a specific
table. Higher is better.

Prompt length
-------------
``caption.txt`` is long PBR prose; CLIP's text encoder is capped at 77 tokens.
We truncate at the *token* level (open_clip tokenizer with ``truncate``) so the
call never raises, matching CLIP's own behavior of only attending to the first
77 tokens. The driver logs when a prompt is truncated. (Open question #1 in the
plan: whether to author a short caption variant — until then the long caption,
truncated, is the only available prompt.)
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import (CLIP_EMBED_MODEL, CLIP_EMBED_PRETRAINED, embed_images,
               get_open_clip, to_uint8)


class CLIPScore:
    def __init__(self, model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 device: Optional[str] = None, rescale: bool = False):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.rescale = rescale
        self._loaded = None
        # cache encoded text per prompt string (same prompt repeats across views)
        self._text_cache: dict[str, "object"] = {}

    # ── lazy model ───────────────────────────────────────────────────────────
    def _model(self):
        if self._loaded is None:
            self._loaded = get_open_clip(self.model_name, self.pretrained, self.device)
        return self._loaded

    # ── text encoding (truncating, cached) ─────────────────────────────────────
    def _encode_text(self, prompt: str):
        import torch

        model, _preprocess, tokenizer, device = self._model()
        if prompt in self._text_cache:
            return self._text_cache[prompt]
        toks = self._tokenize(tokenizer, prompt)
        with torch.no_grad():
            f = model.encode_text(toks.to(device))
            f = f / f.norm(dim=-1, keepdim=True)
        self._text_cache[prompt] = f
        return f

    @staticmethod
    def _tokenize(tokenizer, prompt: str):
        """Tokenize one prompt, truncating to the 77-token context.

        open_clip's SimpleTokenizer raises if a sequence overflows unless
        ``truncate=True``; HFTokenizer truncates by default. We try the keyword,
        then fall back to a word-trim retry so any tokenizer flavor is handled.
        """
        try:
            return tokenizer([prompt], truncate=True)
        except TypeError:
            pass  # tokenizer doesn't accept truncate kw → try plain, then trim
        try:
            return tokenizer([prompt])
        except RuntimeError:
            words = prompt.split()
            while words:
                words = words[: max(1, len(words) - 5)]
                try:
                    return tokenizer([" ".join(words)])
                except RuntimeError:
                    if len(words) == 1:
                        break
            return tokenizer([""])

    # ── per-image scoring ──────────────────────────────────────────────────────
    def score(self, pred_rgb: np.ndarray, gt_rgb: Optional[np.ndarray] = None,
              prompt: Optional[str] = None) -> float:
        """Cosine similarity between ``prompt`` and the rendered image.

        ``pred_rgb`` is RGB float32 [0,1] (H,W,3), already composited over the
        background. ``gt_rgb`` is ignored (CLIPScore is reference-free).
        """
        if prompt is None:
            raise ValueError("CLIPScore requires a text prompt")
        import torch
        from PIL import Image

        model, preprocess, _tok, device = self._model()
        pil = Image.fromarray(to_uint8(pred_rgb))
        img_t = preprocess(pil).unsqueeze(0).to(device)
        txt_f = self._encode_text(prompt)
        with torch.no_grad():
            img_f = model.encode_image(img_t)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            cos = float((img_f * txt_f).sum(dim=-1).item())
        if self.rescale:
            return 2.5 * max(cos, 0.0)
        return cos


def build(**kwargs) -> CLIPScore:
    return CLIPScore(**kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# clip_i — image↔image cosine vs the GT render (D1)
# ─────────────────────────────────────────────────────────────────────────────
class CLIPScoreI:
    """CLIP-I: cosine similarity between a method render and the GT render.

    Two entry points that **must** agree, because the campaign uses one to stand
    in for the other:

      * :meth:`score` — the driver interface (``pred_rgb``, ``gt_rgb``), used when
        images are in hand.
      * :meth:`score_from_embeddings` — the *cache* interface, fed the ``.npy``
        embeddings the ledger stores per (asset, method, modality).

    They agree by construction rather than by convention: :meth:`score` encodes
    through :meth:`embed` and then calls :meth:`score_from_embeddings`, so there
    is exactly one code path from pixels to a number. A unit test pins this
    (``test_embedding_path_matches_image_path``) — without it, the cache could
    drift from the metric it stands in for and every cached number would be
    wrong in a way no output looks wrong.

    ``embed`` is also the function the ledger's cache-fill step calls, so the
    stored vectors are the same vectors this metric would have computed. Pass
    ``encoder=`` to inject a stub (the unit tests do; it is what makes them
    runnable with no torch and no GPU).
    """

    def __init__(self, model_name: str = CLIP_EMBED_MODEL,
                 pretrained: str = CLIP_EMBED_PRETRAINED,
                 device: Optional[str] = None, batch_size: int = 32,
                 encoder: Optional[Callable[[list], np.ndarray]] = None):
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device
        self.batch_size = batch_size
        self._encoder = encoder

    # ── embedding (the single encode path; also what the ledger caches) ──────
    def embed(self, imgs: list[np.ndarray]) -> np.ndarray:
        """RGB float [0,1] renders → ``(N, D)`` float32, L2-normalized."""
        if self._encoder is not None:
            e = np.asarray(self._encoder(imgs), dtype=np.float32)
            return e.reshape(1, -1) if e.ndim == 1 else e
        return embed_images(imgs, model_name=self.model_name,
                            pretrained=self.pretrained, device=self.device,
                            batch_size=self.batch_size)

    # ── the metric ───────────────────────────────────────────────────────────
    @staticmethod
    def score_from_embeddings(pred_emb: np.ndarray, gt_emb: np.ndarray) -> float:
        """Cosine between two embeddings (accepts ``(D,)`` or ``(1, D)``).

        Re-normalizes defensively: a cached ``.npy`` that was written by an older
        or third-party path may not be unit-norm, and silently returning a dot
        product of non-unit vectors would look like a plausible cosine while being
        out of range. Cheap insurance on a 768-vector.
        """
        a = np.asarray(pred_emb, dtype=np.float64).reshape(-1)
        b = np.asarray(gt_emb, dtype=np.float64).reshape(-1)
        if a.shape != b.shape:
            raise ValueError(f"embedding shape mismatch: {a.shape} vs {b.shape}")
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0.0 or nb == 0.0:
            return float("nan")
        return float(np.clip(np.dot(a / na, b / nb), -1.0, 1.0))

    def score(self, pred_rgb: np.ndarray, gt_rgb: Optional[np.ndarray] = None,
              prompt: Optional[str] = None) -> float:
        """Cosine between ``pred_rgb`` and ``gt_rgb`` (``prompt`` is ignored).

        Both images are encoded in one batch so they traverse identical
        preprocessing.
        """
        if gt_rgb is None:
            raise ValueError("clip_i requires the paired GT render (gt_rgb)")
        emb = self.embed([pred_rgb, gt_rgb])
        return self.score_from_embeddings(emb[0], emb[1])


def build_i(**kwargs) -> CLIPScoreI:
    return CLIPScoreI(**kwargs)
