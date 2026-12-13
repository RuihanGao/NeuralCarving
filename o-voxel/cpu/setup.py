"""Build the CPU voxelizer standalone: `python setup.py build_ext --inplace`."""
import os
import hashlib

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

HERE = os.path.dirname(os.path.abspath(__file__))
OVOXEL = os.path.abspath(os.path.join(HERE, ".."))

KERNEL_SHA = hashlib.sha256(b"".join(open(os.path.join(OVOXEL, "src/convert", n), "rb").read() for n in ("api.h", "volumetic_attr.cpp", "tangent_frame.h", "surface_projection.h"))).hexdigest()

setup(
    name="ovoxel_attr_cpu",
    ext_modules=[
        CppExtension(
            name="ovoxel_attr_cpu",
            sources=[
                os.path.join(OVOXEL, "src", "convert", "volumetic_attr.cpp"),
                os.path.join(OVOXEL, "src", "convert", "flexible_dual_grid.cpp"),
                os.path.join(HERE, "ext_cpu.cpp"),
            ],
            define_macros=[("INHERITED_UV_KERNEL_SHA256", '"' + KERNEL_SHA + '"')],
            include_dirs=[
                os.environ.get("EIGEN_INCLUDE_DIR", os.path.join(OVOXEL, "third_party", "eigen")),
                os.path.join(OVOXEL, "src", "convert"),
            ],
            extra_compile_args=["-O3", "-std=c++17"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
