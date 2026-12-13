"""
RePaint-style mixin for flow-matching Euler samplers.

Implements the noise-mixing + time-travel resampling rule from
Lugmayr et al., "RePaint: Inpainting using Denoising Diffusion Probabilistic
Models" (CVPR 2022), adapted to the flow-matching schedule of
`trellis2/pipelines/samplers/flow_euler.py`. The mixin overrides only the
outer `sample()` loop so that CFG and guidance-interval mixins (which
override `_inference_model()`) compose via MRO without duplication.

Forward-noising kernel for the flow:
    x_t = (1 - t) * x_0 + (σ_min + (1 - σ_min) * t) * ε,   ε ~ N(0, I)

Per-step splice (1 = edit, 0 = keep):
    x_t_prev = M ⊙ pred_x_prev + (1 - M) ⊙ noised(z_src, t_prev)

Time-travel jump from a small t_from to a larger t_to forward-noises both
regions: keep uses z_src; edit uses the most recent pred_x_0 from the model
(treated as the best clean-x_0 estimate at the bottom of the just-completed
block).
"""
from typing import *
import inspect
import torch
import numpy as np
from tqdm import tqdm
from easydict import EasyDict as edict

from .flow_euler import (
    FlowEulerSampler,
    FlowEulerCfgSampler,
    FlowEulerGuidanceIntervalSampler,
)


class RepaintSamplerMixin:
    """
    Adds RePaint-style noise mixing and time-travel resampling to any
    `FlowEulerSampler` subclass. CFG / guidance-interval behavior is
    inherited unchanged — those mixins live at `_inference_model()`, which
    this mixin does not touch.

    Behavior is a no-op when `known=None` or `mask=None`, so the same
    sampler instance works for both editing and full-sample paths.
    """

    @torch.no_grad()
    def sample(
        self,
        model,
        noise,
        *args,
        known: Optional[Any] = None,
        mask: Optional[torch.Tensor] = None,
        jump_length: int = 10,
        jump_n_sample: int = 5,
        steps: int = 50,
        rescale_t: float = 1.0,
        verbose: bool = True,
        tqdm_desc: str = "Sampling",
        repaint_generator: Optional[torch.Generator] = None,
        **kwargs,
    ):
        """
        Args:
            model: Flow model.
            noise: SparseTensor of initial noise (same layout as `known`).
            known: SparseTensor — clean source latent in NORMALIZED space.
                The forward-noising formula above is applied at each step
                to produce the keep-region target. If None, the mixin is a
                no-op and falls through to the parent sampler.
            mask: torch.Tensor of shape (V,) or (V, 1), broadcastable
                against `noise.feats`. 1.0 means edit, 0.0 means keep.
            jump_length: Block size between time-travel jumps.
            jump_n_sample: Number of passes per block (jump_n_sample=1
                disables resampling).
            steps: Number of base Euler steps.
            rescale_t: t-schedule rescale (matches FlowEulerSampler).
            verbose, tqdm_desc: progress bar control.

        Returns:
            edict with keys 'samples', 'pred_x_t', 'pred_x_0' matching
            `FlowEulerSampler.sample`.
        """
        # Vanilla path — preserves existing behavior exactly when no edit.
        if known is None or mask is None:
            return super().sample(
                model, noise, *args,
                steps=steps, rescale_t=rescale_t,
                verbose=verbose, tqdm_desc=tqdm_desc, **kwargs,
            )

        if steps < 1 or jump_length < 1 or jump_n_sample < 1 or rescale_t <= 0:
            raise ValueError("steps, jump settings and rescale_t must be positive")
        if known.feats.shape != noise.feats.shape:
            raise ValueError("known/noise feature shapes differ")
        if hasattr(noise, 'coords') and (not hasattr(known, 'coords') or
                not torch.equal(noise.coords, known.coords)):
            raise ValueError("known/noise sparse coordinates differ")
        if mask.shape not in ((len(noise.feats),), (len(noise.feats), 1)):
            raise ValueError("mask must have shape (V,) or (V,1)")
        if not torch.isfinite(mask).all() or ((mask < 0) | (mask > 1)).any():
            raise ValueError("mask must be finite and in [0,1]")
        if not torch.isfinite(known.feats).all():
            raise ValueError("known latent must be finite")

        # Bind to the actual parent API: CFG and interval samplers have different
        # positional conditioning arguments and defaults. Do not bypass them.
        bound = inspect.signature(super().sample).bind(
            model, noise, *args, steps=steps, rescale_t=rescale_t,
            verbose=verbose, tqdm_desc=tqdm_desc, **kwargs)
        bound.apply_defaults()
        call = dict(bound.arguments)
        extra = call.pop('kwargs', {})
        for key in ('model', 'noise', 'steps', 'rescale_t', 'verbose', 'tqdm_desc'):
            call.pop(key, None)
        extra.pop('tqdm_desc', None)
        call.update(extra)
        if jump_n_sample == 1 and bool((mask == 1).all()):
            # Exact base path, including random-number consumption in the model.
            return super().sample(model, noise, *args, steps=steps,
                rescale_t=rescale_t, verbose=verbose, tqdm_desc=tqdm_desc, **kwargs)

        # Same t-schedule as FlowEulerSampler.sample (lines 122-125).
        t_seq = np.linspace(1, 0, steps + 1)
        t_seq = rescale_t * t_seq / (1 + (rescale_t - 1) * t_seq)
        t_seq = t_seq.tolist()

        # Mask broadcast shape — feats are (V, C); mask should be (V, 1).
        m = mask.to(noise.feats.device, noise.feats.dtype).reshape(-1, 1)
        one_minus_m = 1.0 - m

        # Pre-compute total work for the progress bar.
        num_blocks = (steps + jump_length - 1) // jump_length
        total_ops = jump_n_sample * steps + (jump_n_sample - 1) * num_blocks

        x = noise
        last_pred_x_0 = None
        ret = edict({"samples": None, "pred_x_t": [], "pred_x_0": []})
        pbar = tqdm(total=total_ops, desc=tqdm_desc, disable=not verbose)

        block_start = 0
        while block_start < steps:
            block_end = min(block_start + jump_length, steps)

            for sample_idx in range(jump_n_sample):
                # Denoise one pass through this block.
                for i in range(block_start, block_end):
                    t, t_prev = t_seq[i], t_seq[i + 1]
                    out = self.sample_once(model, x, t, t_prev, **call)
                    last_pred_x_0 = out.pred_x_0
                    x = self._repaint_splice(out.pred_x_prev, known, m, t_prev,
                                             generator=repaint_generator)
                    ret.pred_x_t.append(x)
                    ret.pred_x_0.append(out.pred_x_0)
                    pbar.update(1)

                # Time-travel back to block_start unless this is the last pass.
                if sample_idx < jump_n_sample - 1:
                    x = self._repaint_time_travel(
                        x, last_pred_x_0, known, m, one_minus_m,
                        t_to=t_seq[block_start],
                        generator=repaint_generator,
                    )
                    pbar.update(1)

            block_start = block_end

        pbar.close()
        ret.samples = x
        return ret

    def _repaint_splice(self, x_pred, known, m, t_prev, generator=None):
        """
        Replace keep region with forward-noised z_src at time t_prev:
            x = M ⊙ x_pred + (1 - M) ⊙ [(1 - t_prev)·z_src + σ(t_prev)·ε]
        """
        sm = self.sigma_min
        source = known.feats.to(x_pred.feats)
        m = m.to(x_pred.feats)
        eps = torch.randn(source.shape, device=source.device, dtype=source.dtype,
                          generator=generator)
        x_known_t = (1.0 - t_prev) * source + (sm + (1.0 - sm) * t_prev) * eps
        new_feats = m * x_pred.feats + (1.0 - m) * x_known_t
        return x_pred.replace(new_feats)

    def _repaint_time_travel(self, x_curr, last_pred_x_0, known, m, one_minus_m, t_to,
                             generator=None):
        """
        Forward-noise both regions to a larger t_to (going backward in time):
          - keep region:  (1 - t_to)·z_src + σ(t_to)·ε_keep
          - edit region:  (1 - t_to)·last_pred_x_0 + σ(t_to)·ε_edit
        Independent ε per region (RePaint paper convention).
        """
        sm = self.sigma_min
        coef_x0 = 1.0 - t_to
        coef_eps = sm + (1.0 - sm) * t_to
        source = known.feats.to(x_curr.feats)
        m, one_minus_m = m.to(x_curr.feats), one_minus_m.to(x_curr.feats)
        eps_edit = torch.randn(source.shape, device=source.device, dtype=source.dtype,
                               generator=generator)
        eps_keep = torch.randn(source.shape, device=source.device, dtype=source.dtype,
                               generator=generator)
        x_edit = coef_x0 * last_pred_x_0.feats.to(x_curr.feats) + coef_eps * eps_edit
        x_keep = coef_x0 * source + coef_eps * eps_keep
        new_feats = m * x_edit + one_minus_m * x_keep
        return x_curr.replace(new_feats)


# Concrete classes — one per existing base sampler. The MRO places
# RepaintSamplerMixin before the parent samplers so its `sample()` wins for
# editing; the parent supplies `sample_once()` plus the per-step CFG / GI
# mixins which compose via super() at `_inference_model()`.

class RepaintFlowEulerSampler(RepaintSamplerMixin, FlowEulerSampler):
    """
    RePaint over the plain flow-matching Euler sampler.

    Pass `known` (normalized z_src as SparseTensor) and `mask` (V,) to enable
    editing; omit them for vanilla full-sample behavior.
    """
    pass


class RepaintFlowEulerCfgSampler(RepaintSamplerMixin, FlowEulerCfgSampler):
    """
    RePaint over the CFG flow-matching Euler sampler.

    Caller-side, `cond` and `neg_cond` may be passed by name or position; both
    forms route correctly through the mixin's *args/**kwargs forwarding.
    """
    pass


class RepaintFlowEulerGuidanceIntervalSampler(
    RepaintSamplerMixin, FlowEulerGuidanceIntervalSampler
):
    """
    RePaint over the CFG + guidance-interval flow-matching Euler sampler.
    This is the production texture sampler — use this class to add editing
    while preserving `guidance_interval`, `guidance_rescale`, `rescale_t`.
    """
    pass
