"""Immutable round-one membership, verified inputs and codec-aware Method D encoding.

A failed asset is recorded, never replaced or silently intersected.
The CPU manifest step does not read large payloads; each encoder worker verifies
its consumed artifacts once and stores reusable receipts under the new root.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from data_toolkit.method_d_perturbation import ADAPTER, PBR_ATTRIBUTES, describe

ENCODERS = dict(shape='shape_enc_next_dc_f16c32_fp16', tex='tex_enc_next_dc_f16c32_fp16')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=2, sort_keys=True) + '\n'
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temp.open('x') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temp, path)  # atomic, no overwrite, safe across encoder workers
        except FileExistsError:
            if path.read_text() != text:
                raise FileExistsError(f'different history at {path}') from None
    finally:
        temp.unlink(missing_ok=True)






def verify_asset(root, asset):
    path = root / 'input_receipts' / (asset['uid'] + '.json')
    if path.exists():
        receipt = read(path)
        assert receipt['artifacts'] == asset['artifacts'] and receipt['adapter'] == ADAPTER
        for info in receipt['artifacts'].values():
            stat = Path(info['path']).stat()
            assert [stat.st_size, stat.st_mtime_ns] == receipt['stats'][info['path']]
        assert sha(asset['artifacts']['pbr_perturbation_voxels']['path'] + '.json') == receipt['residual_sidecar_sha256']
        link_inputs(root, asset)
        return receipt
    stats = {}
    for info in asset['artifacts'].values():
        source = Path(info['path'])
        stat = source.stat()
        assert stat.st_size == info['bytes'] and sha(source) == info['sha256'], source
        stats[str(source)] = [stat.st_size, stat.st_mtime_ns]
    side = Path(asset['artifacts']['pbr_perturbation_voxels']['path'] + '.json')
    meta = read(side)
    assert meta['sha256'] == asset['artifacts']['pbr_perturbation_voxels']['sha256']
    receipt = dict(uid=asset['uid'], synthetic_sha=asset['synthetic_sha'], adapter=ADAPTER,
                   artifacts=asset['artifacts'], stats=stats, residual_sidecar=meta,
                   residual_sidecar_sha256=sha(side))
    write_new(path, receipt)
    link_inputs(root, asset)
    return receipt


def link_inputs(root, asset):
    for role, info in asset['artifacts'].items():
        link = root / 'inputs' / role / (asset['synthetic_sha'] + Path(info['path']).suffix)
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink():
            assert link.resolve() == Path(info['path'])
        else:
            link.symlink_to(info['path'])


def selected(args):
    assets = read(args.root / 'manifest.json')['assets']
    if args.uid:
        assets = [a for a in assets if a['uid'] == args.uid]
        assert len(assets) == 1
    return assets[args.rank::args.world_size]


def encode(args):
    if not getattr(args, 'normal_vae_selection', None):
        raise ValueError('encode requires an explicit --normal-vae-selection; RGB is not the normal encoder')
    import numpy as np
    import torch
    import o_voxel
    import trellis2.models as models
    import trellis2.modules.sparse as sp
    from safetensors import safe_open
    from safetensors.torch import load_file
    from tools.train.normal_dit_v2_data import selected_pair, encode_role, pack_latent
    from data_toolkit.method_d_perturbation import encoder_features
    from data_toolkit.ws_perturbation import coordinate_order
    from tools.train import normal_encoder_plan
    torch.set_grad_enabled(False)
    record_plan = normal_encoder_plan.required(args.root)
    selection = selected_pair(args.normal_vae_selection)
    model_info = {role: {suffix: dict(path=str(args.models / (name + suffix)),
                                    sha256=sha(args.models / (name + suffix)))
                         for suffix in ('.json', '.safetensors')} for role, name in ENCODERS.items()}
    for info in model_info.values():
        info['posterior'] = 'mean; sample_posterior=False'
    model_info['normal'] = dict(weights=selection['weights']['encoder'],
        architecture=selection['architecture']['encoder'],
        paired_decoder=selection['weights']['decoder'],
        selection_sha256=sha(args.normal_vae_selection), posterior='mean; sample_posterior=False')
    write_new(args.root / 'encoder_identity.json', model_info)
    shape_enc = models.from_pretrained(str(args.models / ENCODERS['shape'])).eval().cuda()
    tex_enc = models.from_pretrained(str(args.models / ENCODERS['tex'])).eval().cuda()
    architecture = selection['architecture']['encoder']
    normal_enc = getattr(models, architecture['name'])(**architecture['args']).eval()
    normal_enc.load_state_dict(load_file(selection['weights']['encoder']['path']), strict=True)
    normal_enc = normal_enc.cuda()
    encoders = dict(shape=shape_enc, tex=tex_enc, normal=normal_enc)
    for encoder in encoders.values():
        encoder.requires_grad_(False)
    assert tex_enc.in_channels == 6
    for role, encoder in [('shape', shape_enc), ('tex', tex_enc)]:
        state = encoder.state_dict()
        with safe_open(str(args.models / (ENCODERS[role] + '.safetensors')), framework='pt') as weights:
            assert set(weights.keys()) == set(state), f'{role}: missing or unexpected encoder weights'
            assert all(tuple(weights.get_slice(k).get_shape()) == tuple(v.shape) for k, v in state.items())
    failures = []
    for asset in selected(args):
        uid, sid = asset['uid'], asset['synthetic_sha']
        result_path = args.root / 'encoding_receipts' / (uid + '.json')
        try:
            receipt = verify_asset(args.root, asset)
            if result_path.exists():
                old = read(result_path)
                assert old['encoders'] == model_info and old['adapter'] == ADAPTER
                assert all(sha(args.root / p) == h for p, h in old['outputs'].items())
                if record_plan:
                    normal_encoder_plan.verify(args.root, asset, old)
                continue
            reused = {}
            if asset.get('reuse_preparation'):
                prior = Path(asset['reuse_preparation'])
                old = read(prior/'encoding_receipts'/(asset['geometry_uid']+'.json'))
                old_input = read(prior/'input_receipts'/(asset['geometry_uid']+'.json'))
                if old_input['artifacts'] != asset['artifacts'] or old['synthetic_sha'] != sid:
                    raise ValueError('reused latent source differs')
                for role in ('shape', 'tex'):
                    relative = f'{role}_latents/{sid}.npz'
                    if old['encoders'][role] != model_info[role] or sha(prior/relative) != old['outputs'][relative]:
                        raise ValueError('reused encoder identity or bytes differ')
                    with np.load(prior/relative, allow_pickle=False) as pack:
                        co = torch.from_numpy(pack['coords'].copy()).int()
                        fe = torch.from_numpy(pack['feats'].copy()).float()
                    reused[role] = sp.SparseTensor(fe, torch.cat([torch.zeros_like(co[:, :1]), co], -1)).cuda()
            tick = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            if reused:
                z_shape = reused['shape']
                shape_voxels = old['shape_voxels']
            else:
                c, a = o_voxel.io.read_vxz(asset['artifacts']['shape_voxels']['path'], num_threads=4)
                order = torch.from_numpy(coordinate_order(c.numpy()))
                c, a = c[order], {k: v[order] for k, v in a.items()}
                vertices = sp.SparseTensor(a['vertices'].float()/255, torch.cat([torch.zeros_like(c[:, :1]), c], -1))
                intersected = vertices.replace(torch.cat([a['intersected'] % 2, a['intersected']//2 % 2,
                                                           a['intersected']//4 % 2], -1).bool())
                z_shape = encode_role(encoders, 'shape', vertices.cuda(), intersected.cuda())
                shape_voxels = len(c)
                del vertices, intersected, c, a
            c, a = o_voxel.io.read_vxz(asset['artifacts']['pbr_perturbation_voxels']['path'], num_threads=4)
            order = torch.from_numpy(coordinate_order(c.numpy()))
            c, a = c[order], {k: v[order] for k, v in a.items()}
            normal = encoder_features({k: v.numpy() for k, v in a.items()}, receipt['residual_sidecar'])
            coords = torch.cat([torch.zeros_like(c[:, :1]), c], -1)
            if reused:
                z_tex = reused['tex']
            else:
                tex = sp.SparseTensor(torch.cat([a[k].float() for k in PBR_ATTRIBUTES], -1)/255*2-1, coords)
                z_tex = encode_role(encoders, 'tex', tex.cuda())
                del tex
            z_normal = encode_role(encoders, 'normal', sp.SparseTensor(torch.from_numpy(normal), coords).cuda())
            plan_path = normal_encoder_plan.capture(args.root, asset) if record_plan else None
            packed = {}
            for role, latent in [('shape', z_shape), ('tex', z_tex), ('normal', z_normal)]:
                co = latent.coords[:, 1:].cpu().numpy().astype(np.int32)
                fe = latent.feats.float().cpu().numpy()
                packed[role] = pack_latent(co, fe)
            counts = {k: len(v['coords']) for k, v in packed.items()}
            assert np.array_equal(packed['shape']['coords'], packed['normal']['coords']), f'shape/normal support mismatch: {counts}'
            assert np.array_equal(packed['tex']['coords'], packed['normal']['coords']), f'tex/normal support mismatch: {counts}'
            outputs = {}
            if plan_path is not None:
                outputs[plan_path] = sha(args.root/plan_path)
            for role, pack in packed.items():
                path = args.root / f'{role}_latents' / (sid + '.npz')
                if reused and role in ('shape', 'tex'):
                    path.symlink_to(prior / f'{role}_latents' / (sid + '.npz'))
                else:
                    with path.open('xb') as stream:
                        np.savez_compressed(stream, **pack)
                outputs[str(path.relative_to(args.root))] = sha(path)
            result = dict(uid=uid, synthetic_sha=sid, adapter=ADAPTER, encoders=model_info, outputs=outputs,
                          counts=counts, shape_voxels=shape_voxels, pbr_voxels=len(c),
                          elapsed_seconds=time.monotonic()-tick, peak_cuda_bytes=torch.cuda.max_memory_allocated())
            if reused:
                result['reuse'] = dict(root=str(prior), roles=['shape', 'tex'], original_receipt_sha256=sha(prior/'encoding_receipts'/(asset['geometry_uid']+'.json')))
            write_new(result_path, result)
            print(json.dumps(result), flush=True)
            del z_shape, z_tex, z_normal, c, a, coords, normal, packed
            torch.cuda.empty_cache()
        except Exception:
            error = dict(uid=uid, error=traceback.format_exc(), stage='encode')
            failures.append(error)
            dest = args.root / 'failures' / f'encode_{uid}_{time.time_ns()}.json'
            write_new(dest, error)
            print(json.dumps(error), flush=True)
            # GPU/runtime failures are not geometry exclusions. Stop this shard.
            raise
    return failures


def verify(args):
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda a: verify_asset(args.root, a), selected(args)))


def render(args):
    import numpy as np
    from PIL import Image
    # The existing render driver imports data_toolkit/utils.py as a sibling.
    sys.path.insert(0, str(ROOT / 'data_toolkit'))
    from data_toolkit import render_cond as renderer
    if args.gpu_denoising:
        import subprocess
        def call(command):
            command = list(command)
            command[command.index('-P') + 1] = str(ROOT / 'tools/train/blender_method_d_conditioning.py')
            return subprocess.check_call(command)
        renderer.check_call = call
    for asset in selected(args):
        uid, sid = asset['uid'], asset['synthetic_sha']
        receipt_path = args.root / 'render_receipts' / (uid + '.json')
        try:
            verify_asset(args.root, asset)
            if receipt_path.exists():
                old = read(receipt_path)
                assert old['views'] == 16 and old['frame'] == 'blender-z-up'
                if args.gpu_denoising:
                    assert old.get('gpu_denoising') is True, 'preserve CPU renders before changing instrument'
                assert all(sha(args.root / p) == h for p, h in old['outputs'].items())
                continue
            tick = time.monotonic()
            # Fresh outputs only; never use regenerate against curation or another run.
            renderer._render_cond(asset['artifacts']['assembled_mesh']['path'], {'sha256': sid},
                         str(args.root), 16, normal_cond_root=str(args.root),
                         render_normal_world=True, seed=0)
            meta = read(args.root / 'renders_cond' / sid / 'transforms.json')
            assert len(meta['frames']) == 16
            outputs = {}
            for folder in ('renders_cond', 'renders_normal_world_cond'):
                directory = args.root / folder / sid
                for frame in meta['frames']:
                    path = directory / frame['file_path']
                    with Image.open(path) as image:
                        rgba = np.asarray(image)
                        assert image.mode == 'RGBA' and image.size == (1024, 1024)
                    foreground = rgba[..., 3] > 128
                    assert foreground.any() and np.any(rgba[..., :3][foreground] > 0), path
                    assert np.asarray(frame['transform_matrix']).shape == (4, 4)
                    assert np.isfinite(frame['transform_matrix']).all() and 0 < frame['camera_angle_x'] < np.pi
                for path in directory.iterdir():
                    if path.is_file():
                        outputs[str(path.relative_to(args.root))] = sha(path)
            receipt = dict(uid=uid, synthetic_sha=sid, outputs=outputs, views=16, seed=0,
                           frame='blender-z-up', normal_interpretation='absolute-world-Raw-linear',
                           gpu_denoising=args.gpu_denoising,
                           elapsed_seconds=time.monotonic()-tick)
            write_new(receipt_path, receipt)
            print(json.dumps(receipt), flush=True)
        except Exception:
            error = dict(uid=uid, error=traceback.format_exc(), stage='render')
            write_new(args.root / 'failures' / f'render_{uid}_{time.time_ns()}.json', error)
            raise


def initialization(args):
    import subprocess
    import torch
    from safetensors.torch import load_file
    dest = args.root / 'initialization'
    dest.mkdir(exist_ok=True)
    source = args.models / 'slat_flow_imgshape2tex_dit_1_3B_512_bf16.safetensors'
    output = dest / 'denoiser.safetensors'
    if (dest / 'identity.json').exists():
        record = read(dest / 'identity.json')
        assert record['source_sha256'] == sha(source) and record['output_sha256'] == sha(output)
        return
    if output.exists():
        raise FileExistsError('unverified initialization exists; preserve and inspect it')
    command = [sys.executable, str(ROOT / 'tools/init/init_normal_diffusion.py'), '--src', str(source), '--out', str(output)]
    with (dest / 'creation.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    original, adapted = load_file(str(source)), load_file(str(output))
    assert adapted['input_layer.weight'].shape == (1536, 96)
    assert torch.equal(original['input_layer.weight'], adapted['input_layer.weight'][:, :64])
    assert torch.count_nonzero(adapted['input_layer.weight'][:, 64:]) == 0
    for key in adapted:
        if key != 'input_layer.weight':
            assert torch.equal(original[key], adapted[key]), key
    assert set(original) - set(adapted) <= {'image_type_embeddings'}
    write_new(dest / 'identity.json', dict(source=str(source), source_sha256=sha(source),
        source_config_sha256=sha(source.with_suffix('.json')), output=str(output), output_sha256=sha(output),
        command=command, initializer_sha256=sha(ROOT / 'tools/init/init_normal_diffusion.py'),
        exact_preserved_parameter_tensors=len(adapted)-1, added_columns_zero=True,
        input_channels=96, output_channels=32))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=['verify', 'encode', 'render', 'initialization'])
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--models', type=Path, required=True)
    p.add_argument('--normal-vae-selection', type=Path,
                   help='Hash-pinned matched normal encoder/decoder registry, required for encoding')
    p.add_argument('--uid')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--world-size', type=int, default=1)
    p.add_argument('--gpu-denoising', action='store_true', help='Opt-in measured GPU OIDN conditioning instrument')
    args = p.parse_args()
    globals()[args.stage](args)


if __name__ == '__main__':
    main()
