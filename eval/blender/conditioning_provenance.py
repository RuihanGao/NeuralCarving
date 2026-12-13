"""Strict, per-pass conditioning provenance. Importable without Blender.

Cache validation runs inside Blender so version/OCIO are compared to the actual
instrument. Unknown dependencies or OCIO disable reuse, never imply a match.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess

try:
    from . import modalities
except ImportError:
    import modalities

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def instrument(bpy):
    override = os.environ.get('OCIO')
    config = (Path(override) if override else
              Path(bpy.utils.resource_path('LOCAL')) / 'datafiles/colormanagement/config.ocio')
    ocio = {'path': str(config), 'environment': override,
            'config_sha256': 'unavailable', 'tree_sha256': 'unavailable'}
    if config.is_file():
        ocio['config_sha256'] = digest(config)
        # Include LUT dependencies, not only the config referring to them.
        ocio['tree_sha256'] = json_hash({str(p.relative_to(config.parent)): digest(p)
                                       for p in sorted(config.parent.rglob('*')) if p.is_file()})
    return {'version': bpy.app.version_string,
            'build_hash': bpy.app.build_hash.decode(errors='replace'), 'ocio': ocio}


def request(bpy, args, renderer):
    renderer = Path(renderer).resolve()
    files = [renderer, Path(__file__), Path(modalities.__file__),
             ROOT / 'data_toolkit/blender_script/lighting_seed.py',
             ROOT / 'data_toolkit/blender_script/glb_static.py']
    code = {str(p.relative_to(ROOT)): digest(p) for p in files}
    try:
        commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                         stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = 'unavailable'
    config = {k: v for k, v in vars(args).items()
              if not k.endswith('output_folder') and k not in ('object', 'regenerate')}
    config['cond_views'] = json.loads(args.cond_views)
    config['passes'] = sorted(pass_folders(args))
    config['effective_render'] = render_state(bpy.context.scene)
    source = Path(args.object).resolve()
    # Final assembly uses embedded GLBs. Other formats may refer to external
    # textures; do not assert a complete input hash for those dependencies.
    embedded = False
    if source.suffix.lower() == '.glb':
        import struct
        with source.open('rb') as f:
            f.seek(12)
            length, _ = struct.unpack('<II', f.read(8))
            gltf = json.loads(f.read(length))
        embedded = all(not x.get('uri') or x['uri'].startswith('data:')
                       for x in gltf.get('images', []) + gltf.get('buffers', []))
    return {'schema': 1, 'policy': modalities.CONDITIONING_POLICY,
            'instrument': instrument(bpy), 'code_commit': commit, 'code_sha256': code,
            'config': config, 'config_sha256': json_hash(config),
            'input': {'path': str(source), 'sha256': digest(source),
                      'dependencies': 'embedded' if embedded else 'unavailable'},
            'reusable_input': (embedded and getattr(args, 'lighting_seed', -1) >= 0
                               and not bpy.context.scene.use_nodes
                               and sequence_count(bpy.context.scene) == 0)}


def pass_folders(args):
    names = {'shaded': 'cond_output_folder', 'tangent': 'normal_cond_output_folder',
             'world': 'normal_world_cond_output_folder', 'view': 'normal_view_cond_output_folder',
             'geom_world': 'geom_world_cond_output_folder', 'base_color': 'albedo_cond_output_folder'}
    return {name: Path(getattr(args, key)) for name, key in names.items() if getattr(args, key, '')}


def cache_matches(folder, expected, name):
    try:
        meta = json.loads((Path(folder) / 'render_meta.json').read_text())
        if (not expected['reusable_input'] or
                expected['instrument']['ocio']['tree_sha256'] == 'unavailable' or
                meta['request'] != expected or meta['pass'] != name):
            return False
        frames = meta['frames']
        if len(frames) != len(expected['config']['cond_views']) or not frames:
            return False
        if name == 'shaded' and digest(Path(folder) / 'transforms.json') != meta['transforms_sha256']:
            return False
        return all(digest(Path(folder) / f['file_path']) == f['sha256'] for f in frames)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def prepare(args, expected):
    """Reuse only a complete matching group; otherwise require explicit regeneration."""
    folders = pass_folders(args)
    if len(set(p.resolve() for p in folders.values())) != len(folders):
        raise ValueError('Each conditioning pass requires a distinct output directory')
    if not getattr(args, 'regenerate', False):
        if all(cache_matches(p, expected, n) for n, p in folders.items()):
            return True
        if any(p.exists() and any(p.iterdir()) for p in folders.values()):
            raise RuntimeError('Unknown, incomplete or stale conditioning provenance; use a fresh '
                               'output root or --regenerate explicitly')
    for p in folders.values():
        p.mkdir(parents=True, exist_ok=True)
        (p / 'render_meta.json').unlink(missing_ok=True)
    return False


def sequence_count(scene):
    editor = scene.sequence_editor
    if editor is None:
        return 0
    for key in ('sequences_all', 'strips_all'):
        if hasattr(editor, key):
            return len(getattr(editor, key))
    return -1  # unsupported API: unavailable, never reusable


def render_state(scene):
    return {'engine': scene.render.engine, 'samples': scene.cycles.samples,
            'seed': scene.cycles.seed, 'use_animated_seed': scene.cycles.use_animated_seed,
            'device': scene.cycles.device, 'frame': scene.frame_current,
            'resolution': [scene.render.resolution_x, scene.render.resolution_y],
            'resolution_percentage': scene.render.resolution_percentage,
            'pixel_aspect': [scene.render.pixel_aspect_x, scene.render.pixel_aspect_y],
            'film_transparent': scene.render.film_transparent,
            'use_compositing': scene.render.use_compositing,
            'use_sequencer': scene.render.use_sequencer,
            'use_nodes': scene.use_nodes, 'sequence_count': sequence_count(scene),
            'filter_size': scene.render.filter_size,
            'cycles': {k: getattr(scene.cycles, k, 'unavailable') for k in (
                'use_denoising', 'denoiser', 'use_adaptive_sampling', 'adaptive_threshold',
                'pixel_filter_type', 'diffuse_bounces', 'glossy_bounces',
                'transparent_max_bounces', 'transmission_bounces')}}


def frame(bpy, cam, index):
    scene = bpy.context.scene
    return {'file_path': f'{index:03d}.png', 'frame': scene.frame_current,
            'camera': cam.name, 'camera_matrix_world': [list(row) for row in cam.matrix_world],
            'lens_mm': cam.data.lens, 'sensor_width_mm': cam.data.sensor_width,
            'color': modalities.color_state(scene), 'render': render_state(scene),
            'sha256': digest(scene.render.filepath)}


def write(folder, name, expected, frames):
    folder = Path(folder)
    key = modalities.PASS_ALIASES.get(name, name)
    vt = modalities.view_transform_for(name)
    for f in frames:
        if f['color']['view']['view_transform'] != vt:
            raise RuntimeError('Rendered transform disagrees with declared conditioning policy')
    meta = {'request': expected, 'pass': name, 'view_transform': {key: vt},
            'encoding': 'srgb' if vt == 'Standard' else 'linear',
            'normal_frame': {'world': 'Z-up', 'geom_world': 'Z-up',
                             'view': 'camera', 'tangent': 'tangent'}.get(name),
            'frames': frames}
    if name == 'shaded':
        meta['transforms_sha256'] = digest(folder / 'transforms.json')
    temp = folder / 'render_meta.json.tmp'
    temp.write_text(json.dumps(meta, indent=2))
    temp.replace(folder / 'render_meta.json')
