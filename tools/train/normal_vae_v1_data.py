"""Read-only curation gate, deterministic 90/10 split and isolated VAE input cache."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

SEED = 20261017


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    """Immutable JSON with atomic publication; conflicting resumes fail closed."""
    from tools.train.prepare_method_d_synthetic import write_new
    write_new(path, value)


def split_assets(assets):
    uids = [a['uid'] for a in assets]
    if len(uids) != len(set(uids)) or len(uids) < 2:
        raise ValueError('duplicate or insufficient geometry membership')
    order = sorted(uids, key=lambda u: (hashlib.sha256(
        f'normal-vae-v1:{SEED}:split:{u}'.encode()).hexdigest(), u))
    ntest = max(1, (len(order)+5)//10)
    test = set(order[:ntest])
    train = set(order[ntest:])
    materials = {a['uid']: {p['material_uid'] for p in a['parts']} for a in assets}
    tm = set().union(*(materials[u] for u in train))
    vm = set().union(*(materials[u] for u in test))
    # Descriptive overlap only. Neither coverage nor material disjointness
    # changes membership or blocks this user-authorized asset split.
    parent = {u: u for u in uids}
    def find(u):
        while parent[u] != u:
            parent[u] = parent[parent[u]]
            u = parent[u]
        return u
    first = {}
    for u in sorted(uids):
        for m in sorted(materials[u]):
            if m in first:
                parent[find(u)] = find(first[m])
            else:
                first[m] = u
    from collections import Counter
    return dict(schema='normal-vae-v1-split-v1', seed=SEED,
                hash_string='normal-vae-v1:20261017:split:<uid>; UTF8, no newline',
                train=sorted(train), test=sorted(test),
                train_materials=sorted(tm), test_materials=sorted(vm),
                shared_materials=sorted(tm & vm), test_only_materials=sorted(vm-tm),
                material_component_sizes=sorted(Counter(find(u) for u in uids).values(), reverse=True),
                geometry_disjoint=True, material_disjoint=not bool(tm & vm),
                policy='asset UID only; no material coverage constraint',
                test_usage='held-out checkpoint validation; not untouched final test')


def validate_membership(population, adopted, outcomes, report):
    """Pure membership gate; no silent intersection or resource-failure filtering."""
    ids = [a['uid'] for a in adopted]
    uids = [r['uid'] for r in outcomes]
    if len(ids) != len(set(ids)) or len(uids) != len(set(uids)):
        raise ValueError('duplicate membership')
    if not set(ids) <= population or not set(uids) <= population:
        raise ValueError('foreign geometry')
    if any(r['status'] not in ('admitted', 'quality_fail') for r in outcomes):
        raise ValueError('resource/unresolved outcome blocks training')
    fail = {r['uid'] for r in outcomes if r['status'] == 'quality_fail'}
    passed = {r['uid'] for r in outcomes if r['status'] == 'admitted'}
    if fail & set(ids) or not passed <= set(ids) or population-set(ids) != fail:
        raise ValueError('incomplete, failed or unpublished membership')
    if (not report.get('partition_verified') or report['population'] != len(population)
            or report['adopted'] != len(ids) or report['remaining'] != len(fail)):
        raise ValueError('final adoption partition differs')
    return sorted(fail)




def role_path(run, record, suffix):
    from tools.validation.curation_adoption import checked_file
    matches = [(p, h) for p, h in record['artifact_hashes'].items() if p.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError('ambiguous/missing adopted artifact: '+suffix)
    return checked_file(run, *matches[0])


def validate_grid_identity(metadata, dump):
    identity = metadata['identity']
    if (identity.get('resolution') != 1024 or identity.get('mip_level_offset') != 0
            or identity.get('aabb') != [[-.5, -.5, -.5], [.5, .5, .5]]
            or identity.get('source_sha256') != dump.get('source_sha256')
            or identity.get('corner_sha256') != dump.get('corner_sha256')):
        raise ValueError('grid/source/corner contract mismatch')


def cache_asset(arguments):
    """Decode persisted VXZ/verified source dump once; never revoxelize."""
    run, destination, record = arguments
    import io
    import os
    import pickle
    import numpy as np
    import torch
    import o_voxel
    from PIL import Image
    from data_toolkit.method_d_perturbation import encoder_features
    from data_toolkit.ws_perturbation import coordinate_order
    from data_toolkit.inherited_uv_dump import validate_dump
    torch.set_num_threads(1)
    destination = Path(destination)
    uid = record['uid']
    receipt_path = destination/'cache'/f'{uid}.json'
    target = destination/'cache'/f'{uid}.npz'
    if receipt_path.exists():
        receipt = read(receipt_path)
        if (receipt['assignment_sha256'] != record['assignment_sha256']
                or receipt['execution_id'] != record['execution_id'] or sha(target) != receipt['cache_sha256']):
            raise ValueError('incompatible/corrupted prepared sample')
        return receipt
    voxel = role_path(run, record, '/residual_u8_r2_rne_v1.vxz')
    side = role_path(run, record, '/residual_u8_r2_rne_v1.vxz.json')
    dump_path = role_path(run, record, '/dump.pickle')
    texture = role_path(run, record, '/maps/normal.png')
    coords, attributes = o_voxel.io.read_vxz(str(voxel), num_threads=1)
    coords = coords.numpy()
    attributes = {k:v.numpy() for k,v in attributes.items()}
    metadata = read(side)
    if metadata['sha256'] != sha(voxel) or metadata['count'] != len(coords):
        raise ValueError('voxel sidecar mismatch')
    if (coords < 0).any() or (coords >= 1024).any():
        raise ValueError('not a 1024-grid field')
    order = coordinate_order(coords)
    features = encoder_features(attributes, metadata)[order]
    with dump_path.open('rb') as stream:
        dump = pickle.load(stream)  # Only after exact trusted adoption SHA verification.
    validate_dump(dump)
    validate_grid_identity(metadata, dump)
    # Curation has a common baked atlas. Prove every referenced normal image
    # equals its retained map, rather than guessing material/UV identity.
    image = np.asarray(Image.open(texture).convert('RGB'))
    for material in dump['materials']:
        normal = material['normalTexture']
        if normal is None or not np.array_equal(np.asarray(Image.open(io.BytesIO(normal['image'])).convert('RGB')), image):
            raise ValueError('source normal atlas differs from retained texture')
    positions=[]; normals=[]; tangents=[]; uvs=[]
    for obj in dump['objects']:
        faces=np.asarray(obj['faces'])
        positions.append(np.asarray(obj['vertices'])[faces].reshape(-1,3))
        normals.append(np.asarray(obj['normals']).reshape(-1,3))
        tangents.append(np.asarray(obj['tangents']).reshape(-1,4))
        uv=np.asarray(obj['uvs']).reshape(-1,2).copy();uv[:,1]=1-uv[:,1]
        uvs.append(uv)
    vertices=np.concatenate(positions).astype(np.float32)
    if np.abs(vertices).max() > .501:
        raise ValueError('source surface not in voxel normalization')
    target.parent.mkdir(parents=True,exist_ok=True)
    temp=target.with_suffix('.npz.tmp')
    with temp.open('wb') as stream:
        np.savez_compressed(stream,coords=coords[order].astype(np.int32),features=features,
            vertices=vertices,normals=np.concatenate(normals).astype(np.float32),
            tangents=np.concatenate(tangents).astype(np.float32),uvs=np.concatenate(uvs).astype(np.float32),
            faces=np.arange(len(vertices),dtype=np.int32).reshape(-1,3))
        stream.flush();os.fsync(stream.fileno())
    os.replace(temp,target)
    receipt=dict(uid=uid,assignment_sha256=record['assignment_sha256'],execution_id=record['execution_id'],
        cache=str(target),cache_sha256=sha(target),texture=str(texture),texture_sha256=sha(texture),
        active_voxels=len(coords),faces=len(vertices)//3,source_voxel=str(voxel),source_dump=str(dump_path),
        resolution=1024,adapter='method-d-ws-perturbation-as-color-v1')
    save(receipt_path,receipt)
    return receipt
