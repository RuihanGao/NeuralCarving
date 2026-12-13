"""Inspect an installed runtime or copy its public configuration templates."""
import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--copy-configs', type=Path)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.copy_configs:
        shutil.copytree(ROOT/'configs', args.copy_configs)
    if args.check:
        result = {'python': sys.version, 'package_root': str(ROOT), 'modules': {}, 'resources': {}}
        errors = []
        for name in ('torch', 'torchvision', 'PIL', 'transformers', 'flash_attn',
                     'flex_gemm', 'cumesh', 'o_voxel', 'nvdiffrast.torch', 'utils3d'):
            try:
                module = importlib.import_module(name)
                result['modules'][name] = {'path': module.__file__, 'version': vars(module).get('__version__')}
            except Exception as error:
                errors.append(f'{name}: {error!r}')
        for name in ('configs/normal_vae.json', 'configs/normal_dit.json',
                     'o-voxel/src/convert/api.h', 'o-voxel/cpu/setup.py',
                     'data_toolkit/synthetic/material_nus_richness_v1.json',
                     'configs/training_config.json', 'configs/selected_normal_vae.json',
                     'scripts/prepare_geometry.py', 'scripts/render.py',
                     'viewer/vendor/three/build/three.module.js', 'viewer/vendor/three/LICENSE',
                     'third_party/mikktspace/mikktspace.c', 'eval/lib/libmikktspace_wrapper.so'):
            path = ROOT/name
            if path.is_file():
                result['resources'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
            else:
                errors.append('Missing resource: '+name)
        try:
            import torch
            result['cuda'] = {'torch_cuda': torch.version.cuda, 'available': torch.cuda.is_available(),
                              'cxx11_abi': torch._C._GLIBCXX_USE_CXX11_ABI}
            if not torch.cuda.is_available(): errors.append('CUDA device unavailable')
            else: result['cuda']['device'] = torch.cuda.get_device_name()
        except Exception as error:
            errors.append(repr(error))
        result['errors'] = errors
        print(json.dumps(result, indent=2))
        return bool(errors)
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
