"""Versioned VAE-only resource eligibility on the frozen geometry split."""
from pathlib import Path

def eligibility(prepared, split, cap):
    if type(cap) is not int or cap <= 0:
        raise ValueError('positive integer active-voxel cutoff required')
    records = prepared['assets']
    by_uid = {r['uid']: r for r in records}
    train, test = set(split['train']), set(split['test'])
    if (len(by_uid) != len(records) or train & test or train | test != set(by_uid)
            or len(train) != len(split['train']) or len(test) != len(split['test'])):
        raise ValueError('invalid original split/membership')
    if any(type(r['active_voxels']) is not int or r['active_voxels'] <= 0 for r in records):
        raise ValueError('invalid active-voxel count')
    excluded = sorted((dict(uid=u, active_voxels=r['active_voxels'],
        original_split='train' if u in train else 'test', reason='VAE resource cutoff; not a curation quality failure')
        for u, r in by_uid.items() if r['active_voxels'] > cap), key=lambda r:r['uid'])
    excluded_ids = {r['uid'] for r in excluded}
    train, test = sorted(train-excluded_ids), sorted(test-excluded_ids)
    if len(train) < 32 or len(test) < 16:
        raise ValueError('insufficient eligible assets for frozen validation cohorts')
    ordered = lambda ids: sorted(ids, key=lambda u:(by_uid[u]['active_voxels'], u))
    dense = ordered(train)[-32:]
    evaluation = ordered(test)
    evaluation = [evaluation[round(i*(len(evaluation)-1)/15)] for i in range(16)]
    return dict(schema='normal-vae-resource-eligibility-v1', max_active_voxels=cap,
        comparison='active_voxels <= max_active_voxels', train=train, test=test,
        excluded=excluded, pilot_uids=dense, dense_train_uids=dense, evaluation_uids=evaluation,
        cohort_policy='32 largest eligible train assets; 16 size-quantile held-out assets',
        split_policy='retain original asset train/eval membership; no reassignment',
        source_dataset_unchanged=True)


def freeze_eligibility(dataset, cap):
    from tools.train.normal_vae_v1_data import read,save,sha
    dataset = Path(dataset)
    result = eligibility(read(dataset/'prepared.json'), read(dataset/'split.json'), cap)
    result.update(prepared_sha256=sha(dataset/'prepared.json'), split_sha256=sha(dataset/'split.json'))
    save(dataset/'eligibility.json', result)
    return result


def load_eligibility(dataset):
    from tools.train.normal_vae_v1_data import read,sha
    dataset = Path(dataset)
    result = read(dataset/'eligibility.json')
    expected = eligibility(read(dataset/'prepared.json'), read(dataset/'split.json'), result['max_active_voxels'])
    expected.update(prepared_sha256=sha(dataset/'prepared.json'), split_sha256=sha(dataset/'split.json'))
    if result != expected:
        raise ValueError('eligibility membership/count/identity changed')
    return result
