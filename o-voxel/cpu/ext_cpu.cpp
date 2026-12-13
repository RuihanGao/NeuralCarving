// CPU-only rebuild of the one o-voxel entry point this investigation touches.
//
// The container's `o_voxel._C` lives inside the read-only .sif, so a change to
// `src/convert/volumetic_attr.cpp` cannot be tested by reinstalling o_voxel.
// This module compiles that same source (no CUDA sources, no other kernels)
// into a standalone extension, which the driver then swaps in for `_C` so the
// unchanged Python wrapper runs against the patched kernel.
#include <torch/extension.h>
#include "api.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("mesh_to_flexible_dual_grid_cpu", &mesh_to_flexible_dual_grid_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("textured_mesh_to_volumetric_attr_cpu", &textured_mesh_to_volumetric_attr_cpu,
        py::arg("voxel_size"), py::arg("grid_range"), py::arg("vertices"), py::arg("normals"), py::arg("uvs"), py::arg("materialIds"), py::arg("baseColorFactor"), py::arg("baseColorTexture"), py::arg("baseColorTextureFilter"), py::arg("baseColorTextureWrap"), py::arg("metallicFactor"), py::arg("metallicTexture"), py::arg("metallicTextureFilter"), py::arg("metallicTextureWrap"), py::arg("roughnessFactor"), py::arg("roughnessTexture"), py::arg("roughnessTextureFilter"), py::arg("roughnessTextureWrap"), py::arg("emissiveFactor"), py::arg("emissiveTexture"), py::arg("emissiveTextureFilter"), py::arg("emissiveTextureWrap"), py::arg("alphaMode"), py::arg("alphaCutoff"), py::arg("alphaFactor"), py::arg("alphaTexture"), py::arg("alphaTextureFilter"), py::arg("alphaTextureWrap"), py::arg("normalTexture"), py::arg("normalTextureFilter"), py::arg("normalTextureWrap"), py::arg("mipLevelOffset"), py::arg("timing"),
        py::arg("tangents") = torch::empty({0}), py::arg("ws_perturbation_v1") = false,
        py::arg("ws_surface_gradient_v1") = false,
        py::arg("gradient_stats_out") = torch::empty({0}, torch::kFloat64),
        py::arg("gradient_weights_out") = torch::empty({0}),
        py::arg("invalid_samples_out") = torch::empty({0}, torch::kFloat64), py::call_guard<py::gil_scoped_release>());
    m.def("inherited_uv_kernel_fingerprint", &inherited_uv_kernel_fingerprint);
    m.def("inherited_uv_surface_normals", &inherited_uv_surface_normals,
        py::arg("normals"), py::arg("tangents"), py::arg("barycentric"), py::arg("decoded"),
        py::arg("ws_perturbation_v1") = false, py::arg("ws_surface_gradient_v1") = false);
}
