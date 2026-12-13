"""Package the existing resource layout and unchanged ctypes Mikk implementation."""
import hashlib
from pathlib import Path
from shutil import copytree
from setuptools import Extension, setup
from setuptools.command.build_py import build_py
from setuptools.command.build_ext import build_ext

ROOT = Path(__file__).parent
MIKK = ROOT / 'third_party' / 'mikktspace'
fingerprint = hashlib.sha256(b''.join((MIKK / n).read_bytes() for n in
    ('mikktspace.c', 'mikktspace.h', 'mikk_wrapper.c'))).hexdigest()

class BuildPy(build_py):
    def run(self):
        super().run()
        # Keep the validated relative layout used by Blender and offline viewers.
        for directory in ('configs', 'scripts', 'viewer', 'third_party', 'o-voxel'):
            copytree(ROOT / directory, Path(self.build_lib) / directory,
                     dirs_exist_ok=True, ignore=lambda p, names: [n for n in names
                     if n == '__pycache__' or n.endswith(('.so', '.pyc'))])
        copytree(ROOT / 'tests', Path(self.build_lib) / 'neuralcarving' / '_tests',
                 dirs_exist_ok=True, ignore=lambda p, names: [n for n in names
                 if n == '__pycache__' or not (n.endswith('.py') or (Path(p)/n).is_dir())])

class BuildExt(build_ext):
    def get_ext_filename(self, fullname):
        # ctypes loads this filename; it is not a CPython extension module.
        return str(Path(*fullname.split('.')).with_suffix('.so'))

setup(cmdclass={'build_py': BuildPy, 'build_ext': BuildExt}, ext_modules=[Extension(
    'eval.lib.libmikktspace_wrapper',
    sources=['third_party/mikktspace/mikktspace.c', 'third_party/mikktspace/mikk_wrapper.c'],
    define_macros=[('INHERITED_UV_MIKK_SHA256', '"'+fingerprint+'"')],
    extra_compile_args=['-O3'], libraries=['m'])])
