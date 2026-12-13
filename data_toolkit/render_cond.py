import os
import json
import copy
import sys
import importlib
import argparse
import pandas as pd
from easydict import EasyDict as edict
from functools import partial
from subprocess import check_call
import numpy as np
from utils import sphere_hammersley_sequence

# append, not insert(0): blender_script/ holds a render_cond.py too, and putting it
# first would shadow this module (and drag in bpy) for any later `import render_cond`.
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'blender_script'))
from lighting_seed import asset_seed


# /usr/local/bin/blender happens to be a symlink to /opt/blender/blender inside
# $SIF, so the old hardcoded default still resolves there -- but env.sh sets
# BLENDER_PATH for every script in the repo and this one must honour it too, or
# the three Blender drivers can silently disagree about which binary they use.
BLENDER_PATH = os.environ.get('BLENDER_PATH', '/usr/local/bin/blender')

def _install_blender():
    if not os.path.exists(BLENDER_PATH):
        raise RuntimeError(f'Blender not found at {BLENDER_PATH}. Please install Blender first.')


def _render_cond(file_path, metadatum, root, num_cond_views, render_normal=False, normal_cond_root=None,
                 render_normal_world=False, render_normal_view=False, seed=0, regenerate=False):
    sha256 = metadatum['sha256']

    # Reproducibility. Both the cameras (here) and the shaded pass's lighting (in
    # blender_script/render_cond.py) used to be drawn from the unseeded global
    # np.random, so a re-render of the same asset produced neither the same views
    # nor the same lighting -- which is why comparing a re-render against the
    # existing pool required recovering cameras from transforms.json, and why the
    # shaded pass had no reproducibility floor at all (see week_20260805 F9).
    # A per-asset Generator also removes the thread-pool hazard: _render_cond runs
    # under a ThreadPoolExecutor, and draws from the shared global np.random depend
    # on how the workers interleave, so a single global seed would NOT be enough.
    # seed < 0 keeps the legacy unseeded behaviour.
    asset_rng = np.random if seed < 0 else np.random.default_rng(asset_seed(seed, sha256))
    lighting_seed = -1 if seed < 0 else asset_seed(seed, f'lighting:{sha256}')

    # Build conditional view camera
    yaws = []
    pitchs = []
    # .random() exists on both the np.random module and a Generator (unlike .rand()).
    offset = (asset_rng.random(), asset_rng.random())
    for i in range(num_cond_views):
        y, p = sphere_hammersley_sequence(i, num_cond_views, offset)
        yaws.append(y)
        pitchs.append(p)
    fov_min, fov_max = 30, 70
    radius_min = np.sqrt(3) / 2 / np.sin(fov_max / 360 * np.pi)
    radius_max = np.sqrt(3) / 2 / np.sin(fov_min / 360 * np.pi)
    k_min = 1 / radius_max**2
    k_max = 1 / radius_min**2
    # Was uniform(..., (1000000,)) with 1M scalar sqrt/arcsin in Python, of which the
    # zip() below kept only num_cond_views. Drawing exactly num_cond_views gives the
    # identical values (a fresh Generator fills sequentially) for seconds less CPU per
    # asset -- which matters at 6k assets.
    ks = asset_rng.uniform(k_min, k_max, (num_cond_views,))
    radius = [1 / np.sqrt(k) for k in ks]
    fov = [2 * np.arcsin(np.sqrt(3) / 2 / r) for r in radius]
    cond_views = [{'yaw': y, 'pitch': p, 'radius': r, 'fov': f} for y, p, r, f in zip(yaws, pitchs, radius, fov)]

    normal_cond_folder = ''
    if render_normal and normal_cond_root is not None:
        normal_cond_folder = os.path.join(normal_cond_root, 'renders_normal_cond', sha256)
        os.makedirs(normal_cond_folder, exist_ok=True)

    normal_world_cond_folder = ''
    if render_normal_world and normal_cond_root is not None:
        normal_world_cond_folder = os.path.join(normal_cond_root, 'renders_normal_world_cond', sha256)
        os.makedirs(normal_world_cond_folder, exist_ok=True)

    normal_view_cond_folder = ''
    if render_normal_view and normal_cond_root is not None:
        normal_view_cond_folder = os.path.join(normal_cond_root, 'renders_normal_view_cond', sha256)
        os.makedirs(normal_view_cond_folder, exist_ok=True)

    args = [
        BLENDER_PATH, '-b', '--python-exit-code', '1', '-P', os.path.join(os.path.dirname(__file__), 'blender_script', 'render_cond.py'),
        '--',
        '--object', os.path.expanduser(file_path),
        '--cond_views', json.dumps(cond_views),
        '--cond_resolution', '1024',
        '--cond_output_folder', os.path.join(root, 'renders_cond', sha256),
        '--normal_cond_output_folder', normal_cond_folder,
        '--normal_world_cond_output_folder', normal_world_cond_folder,
        '--normal_view_cond_output_folder', normal_view_cond_folder,
        '--engine', 'CYCLES',
        '--lighting_seed', str(lighting_seed),
    ]
    if file_path.endswith('.blend'):
        args.insert(1, file_path)

    if regenerate:
        args.append('--regenerate')
    check_call(args)

    if os.path.exists(os.path.join(root, 'renders_cond', sha256, 'transforms.json')):
        return {'sha256': sha256, 'cond_rendered': True}


if __name__ == '__main__':
    dataset_utils = importlib.import_module(f'datasets.{sys.argv[1]}')

    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=str, required=True,
                        help='Directory to save the metadata')
    parser.add_argument('--download_root', type=str, default=None,
                        help='Directory to save the downloaded files')
    parser.add_argument('--render_cond_root', type=str, default=None,
                        help='Directory to save the mesh dumps')
    parser.add_argument('--filter_low_aesthetic_score', type=float, default=None,
                        help='Filter objects with aesthetic score lower than this value')
    parser.add_argument('--instances', type=str, default=None,
                        help='Instances to process')
    parser.add_argument('--num_cond_views', type=int, default=16,
                        help='Number of conditional views to render')
    parser.add_argument('--render_normal', action='store_true',
                        help='Also render tangent-space normal map as emission to renders_normal_cond/')
    parser.add_argument('--render_normal_world', action='store_true',
                        help='Also render world-space normal as emission to renders_normal_world_cond/')
    parser.add_argument('--render_normal_view', action='store_true',
                        help='Also render view-space normal as emission to renders_normal_view_cond/')
    dataset_utils.add_args(parser)
    parser.add_argument('--regenerate', action='store_true',
                        help='Explicitly replace stale renders; otherwise require matching provenance')
    parser.add_argument('--seed', type=int, default=0,
                        help='Base seed. Cameras and shaded-pass lighting are derived per asset from '
                             '(seed, sha256), so a re-render reproduces both exactly. Pass -1 for the '
                             'legacy unseeded behaviour. Emission passes are deterministic regardless.')
    parser.add_argument('--rank', type=int, default=0)
    parser.add_argument('--world_size', type=int, default=1)
    parser.add_argument('--max_workers', type=int, default=8)
    opt = parser.parse_args(sys.argv[2:])
    opt = edict(vars(opt))
    opt.download_root = opt.download_root or opt.root
    opt.render_cond_root = opt.render_cond_root or opt.root

    os.makedirs(os.path.join(opt.render_cond_root, 'renders_cond', 'new_records'), exist_ok=True)
    if opt.render_normal:
        os.makedirs(os.path.join(opt.render_cond_root, 'renders_normal_cond'), exist_ok=True)
    if opt.render_normal_world:
        os.makedirs(os.path.join(opt.render_cond_root, 'renders_normal_world_cond'), exist_ok=True)
    if opt.render_normal_view:
        os.makedirs(os.path.join(opt.render_cond_root, 'renders_normal_view_cond'), exist_ok=True)
    
    # install blender
    print('Checking blender...', flush=True)
    _install_blender()

    # get file list
    if not os.path.exists(os.path.join(opt.root, 'metadata.csv')):
        raise ValueError('metadata.csv not found')
    metadata = pd.read_csv(os.path.join(opt.root, 'metadata.csv'), dtype={'sha256': str}).set_index('sha256')
    if os.path.exists(os.path.join(opt.root, 'aesthetic_scores', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.root, 'aesthetic_scores','metadata.csv'), dtype={'sha256': str}).set_index('sha256'))
    if os.path.exists(os.path.join(opt.download_root, 'raw', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.download_root, 'raw', 'metadata.csv'), dtype={'sha256': str}).set_index('sha256'))
    if os.path.exists(os.path.join(opt.render_cond_root, 'renders_cond', 'metadata.csv')):
        metadata = metadata.combine_first(pd.read_csv(os.path.join(opt.render_cond_root, 'renders_cond', 'metadata.csv'), dtype={'sha256': str}).set_index('sha256'))
    metadata = metadata.reset_index()
    if opt.instances is None:
        metadata = metadata[metadata['local_path'].notna()]
        if opt.filter_low_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= opt.filter_low_aesthetic_score]
    else:
        if os.path.exists(opt.instances):
            with open(opt.instances, 'r') as f:
                instances = f.read().splitlines()
        else:
            instances = opt.instances.split(',')
        metadata = metadata[metadata['sha256'].isin(instances)]

    start = len(metadata) * opt.rank // opt.world_size
    end = len(metadata) * (opt.rank + 1) // opt.world_size
    metadata = metadata[start:end]
    records = []

    # The Blender entry point validates complete per-pass provenance against
    # its actual version/OCIO before reuse. CSV booleans are not cache evidence.

    print(f'Processing {len(metadata)} objects...')

    # process objects
    func = partial(_render_cond, root=opt.render_cond_root, num_cond_views=opt.num_cond_views,
                   render_normal=opt.render_normal, normal_cond_root=opt.render_cond_root,
                   render_normal_world=opt.render_normal_world, render_normal_view=opt.render_normal_view,
                   seed=opt.seed, regenerate=opt.regenerate)
    cond_rendered = dataset_utils.foreach_instance(metadata, opt.render_cond_root, func, max_workers=opt.max_workers, desc='Rendering objects')
    cond_rendered = pd.concat([cond_rendered, pd.DataFrame.from_records(records)])
    cond_rendered.to_csv(os.path.join(opt.render_cond_root, 'renders_cond', 'new_records', f'part_{opt.rank}.csv'), index=False)
