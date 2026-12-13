#include <torch/extension.h>
#include "hash/api.h"
#include "convert/api.h"
#include "io/api.h"
#include "serialize/api.h"
#include "rasterize/api.h"


PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    // Hash functions
    m.def("hashmap_insert_cuda", &hashmap_insert_cuda);
    m.def("hashmap_lookup_cuda", &hashmap_lookup_cuda);
    m.def("hashmap_insert_3d_cuda", &hashmap_insert_3d_cuda);
    m.def("hashmap_lookup_3d_cuda", &hashmap_lookup_3d_cuda);
    m.def("hashmap_insert_3d_idx_as_val_cuda", &hashmap_insert_3d_idx_as_val_cuda);
    // Convert functions
    m.def("mesh_to_flexible_dual_grid_cpu", &mesh_to_flexible_dual_grid_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("textured_mesh_to_volumetric_attr_cpu", &textured_mesh_to_volumetric_attr_cpu,
        py::arg("voxel_size"), py::arg("grid_range"), py::arg("vertices"), py::arg("normals"), py::arg("uvs"), py::arg("materialIds"), py::arg("baseColorFactor"), py::arg("baseColorTexture"), py::arg("baseColorTextureFilter"), py::arg("baseColorTextureWrap"), py::arg("metallicFactor"), py::arg("metallicTexture"), py::arg("metallicTextureFilter"), py::arg("metallicTextureWrap"), py::arg("roughnessFactor"), py::arg("roughnessTexture"), py::arg("roughnessTextureFilter"), py::arg("roughnessTextureWrap"), py::arg("emissiveFactor"), py::arg("emissiveTexture"), py::arg("emissiveTextureFilter"), py::arg("emissiveTextureWrap"), py::arg("alphaMode"), py::arg("alphaCutoff"), py::arg("alphaFactor"), py::arg("alphaTexture"), py::arg("alphaTextureFilter"), py::arg("alphaTextureWrap"), py::arg("normalTexture"), py::arg("normalTextureFilter"), py::arg("normalTextureWrap"), py::arg("mipLevelOffset"), py::arg("timing"),
        py::arg("tangents") = torch::empty({0}), py::arg("ws_perturbation_v1") = false,
        py::arg("ws_surface_gradient_v1") = false,
        py::arg("gradient_stats_out") = torch::empty({0}, torch::kFloat64),
        py::arg("gradient_weights_out") = torch::empty({0}),
        py::arg("invalid_samples_out") = torch::empty({0}, torch::kFloat64),
        py::call_guard<py::gil_scoped_release>());
    m.def("inherited_uv_kernel_fingerprint", &inherited_uv_kernel_fingerprint);
    m.def("inherited_uv_surface_normals", &inherited_uv_surface_normals,
        py::arg("normals"), py::arg("tangents"), py::arg("barycentric"), py::arg("decoded"),
        py::arg("ws_perturbation_v1") = false, py::arg("ws_surface_gradient_v1") = false);
    // Serialization functions
    m.def("z_order_encode_cpu", &z_order_encode_cpu, py::call_guard<py::gil_scoped_release>());
	m.def("z_order_decode_cpu", &z_order_decode_cpu, py::call_guard<py::gil_scoped_release>());
	m.def("hilbert_encode_cpu", &hilbert_encode_cpu, py::call_guard<py::gil_scoped_release>());
	m.def("hilbert_decode_cpu", &hilbert_decode_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("z_order_encode_cuda", &z_order_encode_cuda, py::call_guard<py::gil_scoped_release>());
	m.def("z_order_decode_cuda", &z_order_decode_cuda, py::call_guard<py::gil_scoped_release>());
	m.def("hilbert_encode_cuda", &hilbert_encode_cuda, py::call_guard<py::gil_scoped_release>());
	m.def("hilbert_decode_cuda", &hilbert_decode_cuda, py::call_guard<py::gil_scoped_release>());
    // IO functions
    m.def("encode_sparse_voxel_octree_cpu", &encode_sparse_voxel_octree_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("decode_sparse_voxel_octree_cpu", &decode_sparse_voxel_octree_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("encode_sparse_voxel_octree_attr_parent_cpu", &encode_sparse_voxel_octree_attr_parent_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("decode_sparse_voxel_octree_attr_parent_cpu", &decode_sparse_voxel_octree_attr_parent_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("encode_sparse_voxel_octree_attr_neighbor_cpu", &encode_sparse_voxel_octree_attr_neighbor_cpu, py::call_guard<py::gil_scoped_release>());
    m.def("decode_sparse_voxel_octree_attr_neighbor_cpu", &decode_sparse_voxel_octree_attr_neighbor_cpu, py::call_guard<py::gil_scoped_release>());
    // Rasterization functions
    m.def("rasterize_voxels_cuda", &rasterize_voxels_cuda);
}
