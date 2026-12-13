"""Observation-only wrappers around the existing Euler/RePaint methods."""
import hashlib
from contextlib import contextmanager
import torch


def tensor_sha(t):
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


class Trace:
    def __init__(self):
        self.steps = []
        self.jumps = []
        self.draws = []
        self.states = []
        self.forwards = []
        self.tensors = {}
        self.phase = 'none'

    @contextmanager
    def observe(self, sampler, model):
        once = sampler.sample_once
        randn = torch.randn
        def draw(*args, **kwargs):
            generator = kwargs.get('generator')
            before = generator.get_state() if generator is not None else None
            result = randn(*args, **kwargs)
            key = f'draw_{len(self.draws):03d}'
            self.tensors[key] = result.detach().cpu()
            self.draws.append(dict(key=key, phase=self.phase, shape=list(result.shape),
                dtype=str(result.dtype), sha256=tensor_sha(result),
                rng_before=None if before is None else tensor_sha(before),
                rng_after=None if generator is None else tensor_sha(generator.get_state())))
            return result
        def step(model, x, t, t_prev, *args, **kwargs):
            result = once(model, x, t, t_prev, *args, **kwargs)
            self.steps.append(dict(t=t, t_prev=t_prev, input_dtype=str(x.feats.dtype),
                output_dtype=str(result.pred_x_prev.feats.dtype), input_sha=tensor_sha(x.feats)))
            return result
        def hook(mod, args):
            self.forwards.append(dict(dtype=str(args[0].feats.dtype), time=float(args[1][0])))
        handle = model.register_forward_pre_hook(hook)
        sampler.sample_once = step
        custom = hasattr(sampler, '_repaint_splice')
        if custom:
            splice, jump = sampler._repaint_splice, sampler._repaint_time_travel
            def sp(*args, **kwargs):
                self.phase = f'splice_{len(self.steps)-1}'
                torch.randn = draw
                try:
                    return splice(*args, **kwargs)
                finally:
                    torch.randn = randn
            def jp(x, x0, known, m, om, t_to, generator=None):
                self.phase = f'jump_{len(self.jumps)}'
                start = len(self.draws)
                torch.randn = draw
                try:
                    result = jump(x, x0, known, m, om, t_to, generator=generator)
                finally:
                    torch.randn = randn
                row = dict(t_to=t_to, after_euler=len(self.steps), clean_coefficient=1-t_to,
                    noise_coefficient=sampler.sigma_min+(1-sampler.sigma_min)*t_to,
                    input_sha=tensor_sha(x.feats), output_sha=tensor_sha(result.feats),
                    draws=[d['key'] for d in self.draws[start:]])
                if t_to == 1:
                    edit, keep = [self.tensors[d['key']].to(result.feats) for d in self.draws[start:]]
                    expected = m.to(result.feats)*edit + om.to(result.feats)*keep
                    row['reset_max_abs'] = float((result.feats-expected).abs().max())
                    assert row['reset_max_abs'] == 0
                self.jumps.append(row)
                self.tensors[f'jump_state_{len(self.jumps)-1}'] = result.feats.detach().cpu()
                return result
            sampler._repaint_splice, sampler._repaint_time_travel = sp, jp
        try:
            yield self
        finally:
            torch.randn = randn
            sampler.sample_once = once
            if custom:
                sampler._repaint_splice, sampler._repaint_time_travel = splice, jump
            handle.remove()

    def record(self):
        return dict(euler_count=len(self.steps), jump_count=len(self.jumps),
            forward_count=len(self.forwards), draw_count=len(self.draws),
            steps=self.steps, jumps=self.jumps, draws=self.draws, forwards=self.forwards)
