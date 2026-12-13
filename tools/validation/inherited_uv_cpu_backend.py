"""Load repository CPU conversion wrappers without importing GPU-only postprocess."""

import importlib
import os
from pathlib import Path
import sys
import types

ROOT = Path(__file__).resolve().parents[2]


def load_backend(old=False):
    import torch  # required before importing the extension's libtorch symbols

    directory = ROOT / (
        "logs/inherited_uv/downstream-smoke/old-build"
        if old
        else "o-voxel/cpu"
    )
    if not old and os.environ.get("INHERITED_UV_CPU_BUILD"):
        directory = Path(os.environ["INHERITED_UV_CPU_BUILD"])
    sys.path.insert(0, str(directory))
    kernel = importlib.import_module("ovoxel_attr_old" if old else "ovoxel_attr_cpu")
    name = "_inherited_cpu_old" if old else "_inherited_cpu_new"
    package = types.ModuleType(name)
    package.__path__ = [str(ROOT / "o-voxel/o_voxel")]
    package._C = kernel
    sys.modules[name] = package
    convert = types.ModuleType(name + ".convert")
    convert.__path__ = [str(ROOT / "o-voxel/o_voxel/convert")]
    sys.modules[name + ".convert"] = convert
    source = ROOT / (
        "logs/inherited_uv/downstream-smoke/old_volumetic_attr.py"
        if old
        else "o-voxel/o_voxel/convert/volumetic_attr.py"
    )
    spec = importlib.util.spec_from_file_location(
        name + ".convert.volumetic_attr", source
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, kernel
