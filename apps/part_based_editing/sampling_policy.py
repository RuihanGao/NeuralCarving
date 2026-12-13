"""Application policy: the validated A3/B3 schedule, using the existing sampler."""
import inspect


STEPS = 12
REPEATS = 1
SIGMA_MIN = 1e-5


def sample_single(sampler, model, noise, *, counts, **kwargs):
    """Count actual Euler/model calls and fail closed if a forward jump occurs."""
    if kwargs.get('steps', STEPS) != STEPS or kwargs.get('jump_n_sample', REPEATS) != REPEATS:
        raise ValueError('The editing baseline requires 12 steps and one traversal')
    kwargs.update(steps=STEPS, jump_n_sample=REPEATS)
    counts.update(euler_count=0, jump_count=0, forward_count=0)
    once, jump = sampler.sample_once, sampler._repaint_time_travel

    def step(*args, **kw):
        result = once(*args, **kw)
        counts['euler_count'] += 1
        return result

    def forbid_jump(*args, **kw):
        counts['jump_count'] += 1
        raise RuntimeError('Forward-noise jumps are disabled in the editing application')

    def forward_hook(module, args):
        counts['forward_count'] += 1

    handle = model.register_forward_pre_hook(forward_hook)
    sampler.sample_once, sampler._repaint_time_travel = step, forbid_jump
    try:
        result = sampler.sample(model, noise, **kwargs)
    finally:
        sampler.sample_once, sampler._repaint_time_travel = once, jump
        handle.remove()
    if counts['euler_count'] != STEPS:
        raise RuntimeError('Incomplete single-traversal schedule: ' + str(counts))
    return result


def opaque_bake_kwargs(bake_mesh):
    """Preserve validated OPAQUE exports across the baker's optional alpha API.

    The committed legacy baker always exports OPAQUE. The concurrent alpha-policy
    implementation accepts alpha_mode and otherwise defaults to BLEND.
    """
    return {'alpha_mode': 'OPAQUE'} if 'alpha_mode' in inspect.signature(bake_mesh).parameters else {}
