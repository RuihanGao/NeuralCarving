"""Record the native execution plan, never encoded features or reference outputs.

FlexGEMM benchmarks split-K reductions per process. Different valid reduction
orders can exceed our FP16 reference tolerance. Replay the recorded instrument
while independently loading inputs/weights and recomputing the entire encoder.
The legacy preparation path is unchanged; combined preparation requires plans.
"""
from functools import lru_cache
import json
from pathlib import Path

from tools.train.prepare_method_d_synthetic import read, sha, write_new

SCHEMA = 'normal-encoder-native-plan-v1'


def required(root):
    return read(root/'manifest.json').get('schema') == 'normal-dit-combined-input-v1'


@lru_cache(maxsize=1)
def runtime_identity():
    import torch
    import flex_gemm
    from trellis2.modules.sparse import config
    from trellis2.modules.sparse.conv import config as conv
    native = Path(flex_gemm.__file__).parent
    return dict(device=torch.cuda.get_device_name(), torch=torch.__version__,
        conv_backend=config.CONV, algorithm=conv.FLEX_GEMM_ALGO,
        matmul_precision=torch.get_float32_matmul_precision(),
        tf32=torch.backends.cuda.matmul.allow_tf32,
        reduced_fp16=torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        native_python={str(p.relative_to(native)): sha(p) for p in sorted(native.rglob('*.py'))})


def current_cache():
    from flex_gemm.utils.autotuner import get_autotune_cache
    # Native API returns mutable dictionaries; a plan owns its independent copy.
    return json.loads(json.dumps(get_autotune_cache()))


def capture(root, asset):
    relative = 'normal_encoder_plans/'+asset['uid']+'.json'
    plan = dict(schema=SCHEMA, uid=asset['uid'], synthetic_sha=asset['synthetic_sha'],
        selection_sha256=sha(root/'selected_normal_vae.json'),
        runtime=runtime_identity(), cache=current_cache())
    write_new(root/relative, plan)
    return relative


def verify(root, asset, receipt, runtime=None):
    relative = 'normal_encoder_plans/'+asset['uid']+'.json'
    if sha(root/relative) != receipt['outputs'].get(relative):
        raise ValueError('encoder plan missing from receipt or changed')
    plan = read(root/relative)
    if (plan['schema'] != SCHEMA or plan['uid'] != asset['uid'] or
            plan['synthetic_sha'] != asset['synthetic_sha'] or
            plan['selection_sha256'] != sha(root/'selected_normal_vae.json')):
        raise ValueError('foreign encoder plan')
    if runtime is not None and plan['runtime'] != runtime:
        raise ValueError('encoder plan runtime differs')
    if not plan['cache'].get(plan['runtime']['device']):
        raise ValueError('empty or foreign-device native plan')
    return plan


def replay(root, asset, receipt):
    from flex_gemm.utils.autotuner import load_autotune_cache
    plan = verify(root, asset, receipt, runtime_identity())
    # Native Python autotuners retain dictionary references. Keep expected
    # evidence separate, so a new tuning key cannot mutate the reference too.
    load_autotune_cache(json.loads(json.dumps(plan['cache'])))
    assert_unchanged(plan)
    return plan


def assert_unchanged(plan):
    if current_cache() != plan['cache']:
        raise ValueError('independent encoder retuned or changed recorded native plan')
