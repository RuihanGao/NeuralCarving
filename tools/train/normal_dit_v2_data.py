"""Explicit frozen V2 roles and fail-closed MatSynth5042 latent contracts."""
from pathlib import Path

import numpy as np

from data_toolkit.method_d_perturbation import ADAPTER
from data_toolkit.ws_perturbation import coordinate_order
from tools.train.prepare_method_d_synthetic import read, sha, write_new


def selected_pair(path):
    selection = read(path)
    if (selection['checkpoint']['step'] != 3000 or
            selection['checkpoint']['weights'] != 'ordinary' or
            selection['representation']['adapter'] != ADAPTER or
            selection['representation']['voxel_resolution'] != 1024 or
            selection['representation']['latent_coordinate_resolution'] != 64):
        raise ValueError('selected ordinary V2/WS-residual contract required')
    for role in ('encoder', 'decoder'):
        item = selection['weights'][role]
        if sha(item['path']) != item['sha256']:
            raise ValueError('selected V2 weight hash mismatch: ' + role)
    return selection


def encode_role(encoders, role, *inputs):
    """Never alias the normal role to RGB; posterior mean for all three roles."""
    if set(encoders) != {'normal', 'shape', 'tex'} or encoders['normal'] is encoders['tex']:
        raise ValueError('three distinct encoder roles required')
    return encoders[role](*inputs, sample_posterior=False)


def pack_latent(coords, feats):
    coords, feats = np.asarray(coords), np.asarray(feats)
    if (coords.ndim != 2 or coords.shape[1] != 3 or not len(coords) or
            not np.issubdtype(coords.dtype, np.integer) or
            np.any(coords < 0) or np.any(coords >= 64) or
            feats.shape != (len(coords), 32) or not np.isfinite(feats).all()):
        raise ValueError('invalid finite 32-channel latent on sparse64 domain')
    order = coordinate_order(coords)
    coords, feats = coords[order].astype(np.int32), feats[order].astype(np.float32)
    if np.any(np.all(coords[1:] == coords[:-1], axis=1)):
        raise ValueError('duplicate latent coordinates')
    return dict(coords=coords, feats=feats)


def split_mapping(assets, split):
    mapping = {a['uid']: a['synthetic_sha'] for a in assets}
    train, val = split['train'], split['test']
    if (len(mapping) != len(assets) or len(set(mapping.values())) != len(assets) or
            len(train) != len(set(train)) or len(val) != len(set(val)) or
            set(train) & set(val) or set(train) | set(val) != set(mapping)):
        raise ValueError('incomplete/duplicate/overlapping geometry split')
    return {name: sorted(mapping[u] for u in ids) for name, ids in [('train', train), ('val', val)]}


def population_moments(paths):
    """Float64 parallel-Welford population moments, weighted by sparse tokens."""
    count = 0
    mean, m2 = np.zeros(32, np.float64), np.zeros(32, np.float64)
    low, high = np.full(32, np.inf), np.full(32, -np.inf)
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            f = data['feats'].astype(np.float64)
        if f.ndim != 2 or f.shape[1] != 32 or not len(f) or not np.isfinite(f).all():
            raise ValueError('invalid statistics input: ' + str(path))
        n, local_mean = len(f), f.mean(0)
        local_m2 = ((f-local_mean)**2).sum(0)
        delta = local_mean-mean
        m2 += local_m2 + delta**2 * (count*n/(count+n))
        mean += delta * (n/(count+n))
        count += n
        low, high = np.minimum(low, f.min(0)), np.maximum(high, f.max(0))
    if not count:
        raise ValueError('empty training population')
    std = np.sqrt(m2/count)
    if not np.isfinite(std).all() or np.any(std < 1e-8):
        raise ValueError('nonfinite/near-zero training variance')
    return dict(normalization=dict(mean=mean.tolist(), std=std.tolist()), tokens=count,
                min=low.tolist(), max=high.tolist(), reduction='float64 parallel-Welford',
                weighting='all training sparse tokens', ddof=0, nonfinite=0,
                near_zero_variance_threshold=1e-8)


def statistics(root):
    root = Path(root)
    manifest = read(root/'manifest.json')
    assets = manifest['assets']
    split = read(root/'split.json')
    ids = split_mapping(assets, split)
    from tools.train.normal_dit_population import counts
    total,train_count,val_count=counts(root)
    if len(assets) != total or [len(ids[k]) for k in ('train', 'val')] != [train_count, val_count]:
        raise ValueError('frozen5042 population and VAE split required')
    encoders = read(root/'encoder_identity.json')
    selection = selected_pair(root/'selected_normal_vae.json')
    if (encoders['normal']['weights'] != selection['weights']['encoder'] or
            encoders['normal']['paired_decoder'] != selection['weights']['decoder'] or
            any(encoders[r]['posterior'] != 'mean; sample_posterior=False' for r in ('normal', 'shape', 'tex'))):
        raise ValueError('wrong encoder roles or posterior policy')
    receipts = {}
    from tools.train import normal_encoder_plan
    check_plans = normal_encoder_plan.required(root)
    for asset in assets:
        receipt_path = root/'encoding_receipts'/(asset['uid']+'.json')
        receipt = read(receipt_path)
        if check_plans:
            normal_encoder_plan.verify(root, asset, receipt)
        inputs = read(root/'input_receipts'/(asset['uid']+'.json'))
        if (receipt['encoders'] != encoders or receipt['adapter'] != ADAPTER or
                receipt['uid'] != asset['uid'] or receipt['synthetic_sha'] != asset['synthetic_sha'] or
                inputs['artifacts'] != asset['artifacts']):
            raise ValueError('foreign encoder receipt')
        previous = None
        for role in ('normal', 'shape', 'tex'):
            relative = f'{role}_latents/{asset["synthetic_sha"]}.npz'
            if sha(root/relative) != receipt['outputs'][relative]:
                raise ValueError('latent changed: '+relative)
            with np.load(root/relative, allow_pickle=False) as data:
                packed = pack_latent(data['coords'], data['feats'])
                if not np.array_equal(data['coords'], packed['coords']):
                    raise ValueError('unsorted stored latent')
            if previous is not None and not np.array_equal(previous, packed['coords']):
                raise ValueError('role support mismatch')
            previous = packed['coords']
        receipts[asset['uid']] = sha(receipt_path)
    provenance = dict(manifest_sha256=sha(root/'manifest.json'), split_sha256=sha(root/'split.json'),
                      encoder_identity_sha256=sha(root/'encoder_identity.json'),
                      encoding_receipts=receipts, included_ids=ids['train'], validation_tokens_used=0)
    stats = {role: population_moments(root/f'{role}_latents'/(sid+'.npz') for sid in ids['train'])
             for role in ('normal', 'shape', 'tex')}
    write_new(root/'normalization.json', dict(roles=stats, provenance=provenance))
    return stats
