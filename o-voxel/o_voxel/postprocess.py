from typing import *
from tqdm import tqdm
import json
import struct
import numpy as np
import torch
import cv2
from PIL import Image
import trimesh
import trimesh.visual
from flex_gemm.ops.grid_sample import grid_sample_3d
import nvdiffrast.torch as dr
import cumesh
from scipy.ndimage import distance_transform_edt


def _nearest_voxel_fallback(
    attrs_onmesh: torch.Tensor,
    valid_pos: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    aabb: torch.Tensor,
    voxel_size: torch.Tensor,
) -> torch.Tensor:
    """Fill all-zero trilinear samples with the globally nearest occupied voxel's attributes.

    Uses chunked torch.cdist nearest-neighbor search — finds the closest voxel
    regardless of distance, which is critical for thin/flat geometry where the
    nearest voxel may be many voxels away.

    attrs_onmesh : (K, C) float — trilinear results for occupied texels
    valid_pos    : (K, 3) float — world-space positions of those texels
    attr_volume  : (L, C) float — per-voxel attribute values (in [0,1])
    coords       : (L, 3) long  — integer voxel coordinates
    aabb         : (2, 3) float — bounding box [min, max]
    voxel_size   : (3,)   float — per-axis voxel size
    """
    zero_mask = (attrs_onmesh.abs().sum(-1) < 1e-6)   # (K,) bool
    if not zero_mask.any():
        return attrs_onmesh

    # Float voxel-space coordinates of missed texels and occupied voxels
    zero_vox = (valid_pos[zero_mask] - aabb[0]) / voxel_size   # (Kz, 3)
    occ_vox  = coords.float()                                    # (L,  3)

    Kz = zero_vox.shape[0]
    L  = occ_vox.shape[0]

    # Chunked cdist: find globally nearest occupied voxel for each missed texel.
    # Chunk size chosen so chunk × L × 3 × 4 bytes ≈ 512 MB GPU.
    chunk = max(1, min(Kz, int(512 * 1024 * 1024 / (L * 3 * 4))))
    result_idx = torch.empty(Kz, dtype=torch.long, device=coords.device)
    for start in range(0, Kz, chunk):
        end  = min(start + chunk, Kz)
        d    = torch.cdist(zero_vox[start:end], occ_vox)   # (chunk, L)
        result_idx[start:end] = d.argmin(dim=-1)

    attrs_onmesh = attrs_onmesh.clone()
    attrs_onmesh[zero_mask] = attr_volume[result_idx]
    return attrs_onmesh


def _dilate_texture(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Fill every unoccupied (mask=False) pixel with the nearest occupied pixel's
    value.  This gives each UV chart a 'padding' border so GPU bilinear filtering
    at chart edges never samples from an adjacent (incompatible) chart.

    img : (H, W) or (H, W, C) uint8
    mask: (H, W) bool — True where the pixel is covered by a UV face
    """
    if mask.all():
        return img
    # distance_transform_edt returns (ndim, H, W) indices array when return_indices=True
    # and return_distances=False (returns the array directly, not a tuple).
    idx = distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[idx[0], idx[1]]


def _inject_tangents_glb(glb_bytes: bytes, tangents_np: np.ndarray) -> bytes:
    """
    Inject a TANGENT (vec4 float32) vertex attribute into an existing GLB binary.
    tangents_np: (N, 4) float32 — (Tx, Ty, Tz, w) per vertex, matching the
                  vertex order already in the GLB mesh primitive.
    """
    # ── Parse GLB header ──────────────────────────────────────────────────────
    magic, version, total_len = struct.unpack_from('<III', glb_bytes, 0)
    assert magic == 0x46546C67 and version == 2, "Not a valid GLB2 file"

    # JSON chunk
    json_len, json_type = struct.unpack_from('<II', glb_bytes, 12)
    assert json_type == 0x4E4F534A, "Expected JSON chunk"
    json_str = glb_bytes[20: 20 + json_len].decode('utf-8').rstrip()
    gltf = json.loads(json_str)

    # BIN chunk
    bin_offset = 12 + 8 + json_len
    bin_len, bin_type = struct.unpack_from('<II', glb_bytes, bin_offset)
    assert bin_type == 0x004E4942, "Expected BIN chunk"
    bin_data = bytearray(glb_bytes[bin_offset + 8: bin_offset + 8 + bin_len])

    # ── Append tangent data to binary buffer ──────────────────────────────────
    tangents_f32 = tangents_np.astype(np.float32)
    tangent_bytes = tangents_f32.tobytes()
    # Align to 4 bytes
    pad = (4 - len(tangent_bytes) % 4) % 4
    tangent_bytes += b'\x00' * pad

    tangent_byte_offset = len(bin_data)
    bin_data += tangent_bytes

    # ── Add bufferView and accessor ───────────────────────────────────────────
    bv_idx = len(gltf.get('bufferViews', []))
    gltf.setdefault('bufferViews', []).append({
        'buffer': 0,
        'byteOffset': tangent_byte_offset,
        'byteLength': len(tangent_bytes) - pad,
        'target': 34962,  # ARRAY_BUFFER
    })

    acc_idx = len(gltf.get('accessors', []))
    gltf.setdefault('accessors', []).append({
        'bufferView': bv_idx,
        'byteOffset': 0,
        'componentType': 5126,  # FLOAT
        'count': len(tangents_np),
        'type': 'VEC4',
    })

    # Update buffer byte length
    gltf['buffers'][0]['byteLength'] = len(bin_data)

    # ── Attach TANGENT to the first mesh primitive ────────────────────────────
    gltf['meshes'][0]['primitives'][0]['attributes']['TANGENT'] = acc_idx

    # ── Set CLAMP_TO_EDGE on all textures ─────────────────────────────────────
    # Prevents GPU bilinear wrap-around at u=0/1 texture boundary seams.
    # 33071 = gl.CLAMP_TO_EDGE
    if gltf.get('textures'):
        clamp_idx = len(gltf.setdefault('samplers', []))
        gltf['samplers'].append({'wrapS': 33071, 'wrapT': 33071})
        for tex in gltf['textures']:
            tex['sampler'] = clamp_idx

    # ── Repack GLB ────────────────────────────────────────────────────────────
    new_json_str = json.dumps(gltf, separators=(',', ':'))
    json_pad = (4 - len(new_json_str) % 4) % 4
    new_json_bytes = new_json_str.encode('utf-8') + b' ' * json_pad

    new_bin_len = len(bin_data)
    new_total = 12 + 8 + len(new_json_bytes) + 8 + new_bin_len

    out = bytearray()
    out += struct.pack('<III', 0x46546C67, 2, new_total)
    out += struct.pack('<II', len(new_json_bytes), 0x4E4F534A)
    out += new_json_bytes
    out += struct.pack('<II', new_bin_len, 0x004E4942)
    out += bin_data
    return bytes(out)


class GlbWithTangents:
    """Wraps a trimesh.Trimesh with pre-computed vertex tangents.
    On export(), serializes the mesh to GLB and injects the TANGENT vertex
    attribute so that renderers (Three.js, Babylon, etc.) use the same TBN
    frame that was used during baking — eliminating seam artifacts.
    """
    def __init__(self, mesh: trimesh.Trimesh, tangents_np: np.ndarray):
        self._mesh = mesh
        self._tangents = tangents_np  # (N_verts, 4) float32 (Tx, Ty, Tz, w)

    def export(self, file_obj=None, **kwargs):
        import io as _io
        buf = _io.BytesIO()
        self._mesh.export(buf, file_type='glb', **kwargs)
        glb_bytes = _inject_tangents_glb(buf.getvalue(), self._tangents)
        if file_obj is None:
            return glb_bytes
        elif isinstance(file_obj, str):
            with open(file_obj, 'wb') as f:
                f.write(glb_bytes)
        else:
            file_obj.write(glb_bytes)

    def __getattr__(self, name):
        return getattr(self._mesh, name)


def to_glb(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    decimation_target: int = 1000000,
    texture_size: int = 2048,
    generate_normal_map: bool = True,
    skip_cleaning: bool = False,
    precomputed_uvs: torch.Tensor = None,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    mesh_cluster_threshold_cone_half_angle_rad=np.radians(90.0),
    mesh_cluster_refine_iterations=1,
    mesh_cluster_global_iterations=2,
    mesh_cluster_smooth_strength=1,
    xatlas_pack_charts_kwargs: dict | None = None,
    verbose: bool = False,
    use_tqdm: bool = False,
    uv_cell_grid: tuple | None = None,
    tangent_mode: str = "legacy",
    timing=None,
    reconstruction_policy: str = "legacy",
    reconstruction_audit: dict | None = None,
    reconstruction_max_removed_area_ratio: float = 1e-4,
    reconstruction_diagnostics: str | None = None,
):
    """
    Convert an extracted mesh to a GLB file.
    Performs cleaning, optional remeshing, UV unwrapping, and texture baking from a volume.
    
    Args:
        vertices: (N, 3) tensor of vertex positions
        faces: (M, 3) tensor of vertex indices
        attr_volume: (L, C) features of a sprase tensor for attribute interpolation
        coords: (L, 3) tensor of coordinates for each voxel
        attr_layout: dictionary of slice objects for each attribute
        aabb: (2, 3) tensor of minimum and maximum coordinates of the volume
        voxel_size: (3,) tensor of size of each voxel
        grid_size: (3,) tensor of number of voxels in each dimension
        decimation_target: target number of vertices for mesh simplification
        texture_size: size of the texture for baking
        remesh: whether to perform remeshing
        remesh_band: size of the remeshing band
        remesh_project: projection factor for remeshing
        mesh_cluster_threshold_cone_half_angle_rad: threshold for cone-based clustering in uv unwrapping
        mesh_cluster_refine_iterations: number of iterations for refining clusters in uv unwrapping
        mesh_cluster_global_iterations: number of global iterations for clustering in uv unwrapping
        mesh_cluster_smooth_strength: strength of smoothing for clustering in uv unwrapping
        xatlas_pack_charts_kwargs: kwargs passed to xatlas pack_charts; defaults to {'padding': 2}
        generate_normal_map: whether to bake a geometry-derived tangent-space normal map into the GLB
        verbose: whether to print verbose messages
        use_tqdm: whether to use tqdm to display progress bar
    """
    # --- Input Normalization (AABB, Voxel Size, Grid Size) ---
    if isinstance(aabb, (list, tuple)):
        aabb = np.array(aabb)
    if isinstance(aabb, np.ndarray):
        aabb = torch.tensor(aabb, dtype=torch.float32, device=coords.device)
    assert isinstance(aabb, torch.Tensor), f"aabb must be a list, tuple, np.ndarray, or torch.Tensor, but got {type(aabb)}"
    assert aabb.dim() == 2, f"aabb must be a 2D tensor, but got {aabb.shape}"
    assert aabb.size(0) == 2, f"aabb must have 2 rows, but got {aabb.size(0)}"
    assert aabb.size(1) == 3, f"aabb must have 3 columns, but got {aabb.size(1)}"

    # Calculate grid dimensions based on AABB and voxel size
    if voxel_size is not None:
        if isinstance(voxel_size, float):
            voxel_size = [voxel_size, voxel_size, voxel_size]
        if isinstance(voxel_size, (list, tuple)):
            voxel_size = np.array(voxel_size)
        if isinstance(voxel_size, np.ndarray):
            voxel_size = torch.tensor(voxel_size, dtype=torch.float32, device=coords.device)
        grid_size = ((aabb[1] - aabb[0]) / voxel_size).round().int()
    else:
        assert grid_size is not None, "Either voxel_size or grid_size must be provided"
        if isinstance(grid_size, int):
            grid_size = [grid_size, grid_size, grid_size]
        if isinstance(grid_size, (list, tuple)):
            grid_size = np.array(grid_size)
        if isinstance(grid_size, np.ndarray):
            grid_size = torch.tensor(grid_size, dtype=torch.int32, device=coords.device)
        voxel_size = (aabb[1] - aabb[0]) / grid_size
    
    # Assertions for dimensions
    assert isinstance(voxel_size, torch.Tensor)
    assert voxel_size.dim() == 1 and voxel_size.size(0) == 3
    assert isinstance(grid_size, torch.Tensor)
    assert grid_size.dim() == 1 and grid_size.size(0) == 3
    
    if use_tqdm:
        pbar = tqdm(total=6, desc="Extracting GLB")
    if verbose:
        print(f"Original mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces")

    if tangent_mode not in ("legacy", "mikk"):
        raise ValueError("unknown reconstruction tangent mode")
    if reconstruction_policy not in ("legacy", "validated-shell-v2"):
        raise ValueError("unknown reconstruction quality policy")
    strict_shell = reconstruction_policy == "validated-shell-v2"
    if strict_shell and (not remesh or skip_cleaning or precomputed_uvs is not None or tangent_mode != "mikk"):
        raise ValueError("validated shell policy requires remeshing and Mikk UV baking")
    audit = reconstruction_audit if reconstruction_audit is not None else {}
    audit["policy"] = reconstruction_policy

    mark = timing or (lambda stage: None)
    mark("recon_initial_clean")
    # Move data to GPU
    vertices = vertices.cuda()
    faces = faces.cuda()
    
    # Initialize CUDA mesh handler
    mesh = cumesh.CuMesh()
    mesh.init(vertices, faces)
    
    if skip_cleaning:
        # Skip all hole-filling, simplification, and topology cleanup.
        # Used when the input is already a clean mesh (e.g. original GLB geometry).
        if verbose:
            print("Skipping mesh cleaning (skip_cleaning=True)")
        vertices, faces = mesh.read()
        if use_tqdm:
            pbar.update(2)  # account for fill_holes + BVH + cleaning steps
    else:
        # --- Initial Mesh Cleaning ---
        # Fills holes as much as we can before processing
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After filling holes: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        vertices, faces = mesh.read()
        if use_tqdm:
            pbar.update(1)

    mark("recon_bvh")
    if not skip_cleaning:
        # Build BVH for the current mesh to guide remeshing
        if use_tqdm:
            pbar.set_description("Building BVH")
        if verbose:
            print(f"Building BVH for current mesh...", end='', flush=True)
        bvh = cumesh.cuBVH(vertices, faces)
        if use_tqdm:
            pbar.update(1)
        if verbose:
            print("Done")
    else:
        bvh = cumesh.cuBVH(vertices, faces)

    if not skip_cleaning:
        if use_tqdm:
            pbar.set_description("Cleaning mesh")
        if verbose:
            print("Cleaning mesh...")

    # --- Branch 1: Standard Pipeline (Simplification & Cleaning) ---
    if not skip_cleaning and not remesh:
        # Step 1: Aggressive simplification (3x target)
        mesh.simplify(decimation_target * 3, verbose=verbose)
        if verbose:
            print(f"After inital simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

        # Step 2: Clean up topology (duplicates, non-manifolds, isolated parts)
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After initial cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

        # Step 3: Final simplification to target count
        mesh.simplify(decimation_target, verbose=verbose)
        if verbose:
            print(f"After final simplification: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

        # Step 4: Final Cleanup loop
        mesh.remove_duplicate_faces()
        mesh.repair_non_manifold_edges()
        mesh.remove_small_connected_components(1e-5)
        mesh.fill_holes(max_hole_perimeter=3e-2)
        if verbose:
            print(f"After final cleanup: {mesh.num_vertices} vertices, {mesh.num_faces} faces")

        # Step 5: Unify face orientations
        mesh.unify_face_orientations()

    # --- Branch 2: Remeshing Pipeline ---
    elif not skip_cleaning and remesh:
        mark("recon_remesh")
        center = aabb.mean(dim=0)
        scale = (aabb[1] - aabb[0]).max().item()
        resolution = grid_size.max().item()
        
        # Perform Dual Contouring remeshing (rebuilds topology)
        mesh.init(*cumesh.remeshing.remesh_narrow_band_dc(
            vertices, faces,
            center = center,
            scale = (resolution + 3 * remesh_band) / resolution * scale,
            resolution = resolution,
            band = remesh_band,
            project_back = remesh_project, # Snaps vertices back to original surface
            verbose = verbose,
            bvh = bvh,
        ))
        if verbose:
            print(f"After remeshing: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
        
        # Simplify and clean the remeshed result (similar logic to above)
        mark("recon_decimation")
        mesh.simplify(decimation_target, verbose=verbose)
        if verbose:
            print(f"After simplifying: {mesh.num_vertices} vertices, {mesh.num_faces} faces")
    
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
        
    
    # Strict smoke reconstructions retain every positive-area triangle while
    # protecting xatlas from its absolute cutoff. Scale only charting units;
    # undo the exact power-of-two scale on returned positions before baking.
    chart_units = 1.0
    if strict_shell:
        from data_toolkit.synthetic.reconstruction_frames import positive_faces, uv_before_trimesh_export
        from data_toolkit.synthetic.xatlas_conditioning import chart_scale
        v, f = mesh.read()
        p_np, f_np = v.cpu().numpy(), f.cpu().numpy()
        keep = positive_faces(p_np, f_np)
        if not keep.any():
            raise ValueError("reconstruction has no positive-area geometry")
        audit["removed_zero_area_face_ids"] = np.flatnonzero(~keep).tolist()
        audit["input_faces_before_uv"] = len(f_np)
        f = f[torch.from_numpy(keep).to(f.device)].contiguous()
        conditioning = chart_scale([p_np[f_np[keep]]])
        audit["coordinate_conditioning"] = conditioning
        chart_units = conditioning["scale"]
        mesh.init(v * chart_units, f)

    # --- UV Parameterization ---
    mark("recon_uv_unwrap")
    if use_tqdm:
        pbar.set_description("Parameterizing new mesh")
    if verbose:
        print("Parameterizing new mesh...")

    if precomputed_uvs is not None:
        # Use caller-supplied UV coordinates (e.g. original GLB UVs).
        # Vertices are already UV-split by the caller (trimesh splits at seams),
        # so we can skip xatlas entirely. The bake-time TBN will match the
        # original mesh TBN, eliminating the need for TANGENT injection.
        out_vertices, out_faces = mesh.read()
        out_vertices = out_vertices.cuda()
        out_faces = out_faces.cuda()
        out_uvs = precomputed_uvs.cuda()
        mesh.compute_vertex_normals()
        out_normals = mesh.read_vertex_normals()
        if verbose:
            print(f"Using precomputed UVs ({out_uvs.shape[0]} UV verts, skipping xatlas)")
    else:
        if xatlas_pack_charts_kwargs is None:
            xatlas_pack_charts_kwargs = {'padding': 2}

        out_vertices, out_faces, out_uvs, out_vmaps = mesh.uv_unwrap(
            compute_charts_kwargs={
                "threshold_cone_half_angle_rad": mesh_cluster_threshold_cone_half_angle_rad,
                "refine_iterations": mesh_cluster_refine_iterations,
                "global_iterations": mesh_cluster_global_iterations,
                "smooth_strength": mesh_cluster_smooth_strength,
            },
            xatlas_pack_charts_kwargs=xatlas_pack_charts_kwargs,
            return_vmaps=True,
            verbose=verbose,
        )
        out_vertices = out_vertices.cuda()
        out_faces = out_faces.cuda()
        out_uvs = out_uvs.cuda()
        out_vmaps = out_vmaps.cuda()
        mesh.compute_vertex_normals()
        out_normals = mesh.read_vertex_normals()[out_vmaps]
        if strict_shell:
            out_vertices = out_vertices / chart_units
            if len(out_faces) != int(keep.sum()):
                raise ValueError("charting changed positive reconstruction face count")
    
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
    
    mark("recon_mikk_frames")
    if tangent_mode == "mikk" and generate_normal_map:
        from data_toolkit.synthetic.inherited_uv_glb import mikk_identity
        from eval.lib.normal_frames import uv_tangent_frame
        mikk_identity()
        p = out_vertices.cpu().numpy(); f = out_faces.cpu().numpy()
        n = out_normals.cpu().numpy(); uv = out_uvs.cpu().numpy()
        # Output below flips internal V before trimesh flips it again for glTF.
        # Thus serialized UV == uv here; w(1-v) requires flip_v=True.
        if strict_shell:
            from data_toolkit.synthetic.reconstruction_frames import mikk_with_face_fallback
            if reconstruction_diagnostics is not None:
                from pathlib import Path
                np.savez_compressed(Path(reconstruction_diagnostics) / "unwrapped_frames.npz",
                                    vertices=p, faces=f, uvs=uv, normals=n)
            p, f, uv, n, t, w, frame_audit = mikk_with_face_fallback(
                p, f, uv, n, max_removed_area_ratio=reconstruction_max_removed_area_ratio)
            audit["frame_fallback"] = frame_audit
            uv_tri = uv[f]
            duv1, duv2 = uv_tri[:, 1] - uv_tri[:, 0], uv_tri[:, 2] - uv_tri[:, 0]
            uv_det = duv1[:, 0] * duv2[:, 1] - duv1[:, 1] * duv2[:, 0]
            if not np.isfinite(uv_det).all() or np.any(uv_det == 0):
                raise ValueError("conditioned reconstruction has degenerate UV faces")
        else:
            t, w = uv_tangent_frame(p, f, uv, n, flip_v=True)
        corner = np.concatenate([p[f], n[f], uv[f], t, w[..., None]], axis=-1).reshape(-1, 12).astype(np.float32)
        _, keep, inverse = np.unique(corner, axis=0, return_index=True, return_inverse=True)
        records = torch.from_numpy(corner[keep]).to(out_vertices.device)
        out_vertices = records[:, :3].contiguous()
        out_normals = records[:, 3:6].contiguous()
        out_uvs = records[:, 6:8].contiguous()
        strict_tangents = records[:, 8:12].contiguous()
        out_faces = torch.from_numpy(inverse.reshape(-1, 3).astype(np.int32)).to(out_vertices.device)

    # --- Texture Baking (Attribute Sampling) ---
    mark("recon_texture_sample")
    if use_tqdm:
        pbar.set_description("Sampling attributes")
    if verbose:
        print("Sampling attributes...", end='', flush=True)
        
    # Setup differentiable rasterizer context
    ctx = dr.RasterizeCudaContext()
    # Prepare UV coordinates for rasterization (rendering in UV space)
    uvs_rast = torch.cat([out_uvs * 2 - 1, torch.zeros_like(out_uvs[:, :1]), torch.ones_like(out_uvs[:, :1])], dim=-1).unsqueeze(0)
    rast = torch.zeros((1, texture_size, texture_size, 4), device='cuda', dtype=torch.float32)
    
    # Rasterize in chunks to save memory
    for i in range(0, out_faces.shape[0], 100000):
        rast_chunk, _ = dr.rasterize(
            ctx, uvs_rast, out_faces[i:i+100000],
            resolution=[texture_size, texture_size],
        )
        mask_chunk = rast_chunk[..., 3:4] > 0
        rast_chunk[..., 3:4] += i # Store face ID in alpha channel
        rast = torch.where(mask_chunk, rast_chunk, rast)
    
    # Mask of valid pixels in texture
    mask = rast[0, ..., 3] > 0
    
    # Interpolate 3D positions in UV space (finding 3D coord for every texel)
    pos = dr.interpolate(out_vertices.unsqueeze(0), rast, out_faces)[0][0]
    valid_pos = pos[mask]
    
    # Map these positions back to the *original* high-res mesh to get accurate attributes
    # This corrects geometric errors introduced by simplification/remeshing
    _, face_id, uvw = bvh.unsigned_distance(valid_pos, return_uvw=True)
    orig_tri_verts = vertices[faces[face_id.long()]] # (N_new, 3, 3)
    valid_pos = (orig_tri_verts * uvw.unsqueeze(-1)).sum(dim=1)
    
    # Trilinear sampling from the attribute volume (Color, Material props)
    attrs = torch.zeros(texture_size, texture_size, attr_volume.shape[1], device='cuda')
    attrs[mask] = grid_sample_3d(
        attr_volume,
        torch.cat([torch.zeros_like(coords[:, :1]), coords], dim=-1),
        shape=torch.Size([1, attr_volume.shape[1], *grid_size.tolist()]),
        grid=((valid_pos - aabb[0]) / voxel_size).reshape(1, -1, 3),
        mode='trilinear',
    )
    # Track which texels received a valid trilinear sample (non-zero across all channels).
    # Trilinear misses (all-zero) are filled later via 2D UV-space nearest-pixel dilation.
    # This replaces the old 3D nearest-voxel fallback which caused "leakage": voxels from
    # a different surface part that is close in 3D but far in UV space (e.g. armor near
    # face, blade near decorative handle) would contaminate the missed texels with wrong
    # colors.  2D UV-space dilation always fills from the same UV chart, avoiding this.
    valid_hit_2d = (attrs.abs().sum(-1) > 1e-6).cpu().numpy()  # (H, W) bool
    if use_tqdm:
        pbar.update(1)
    if verbose:
        print("Done")
    
    # --- Texture Post-Processing & Material Construction ---
    mark("recon_texture_finalize")
    if use_tqdm:
        pbar.set_description("Finalizing mesh")
    if verbose:
        print("Finalizing mesh...", end='', flush=True)

    mask = mask.cpu().numpy()

    # Extract channels based on layout (BaseColor, Metallic, Roughness, Alpha, optional Normal)
    base_color = np.clip(attrs[..., attr_layout['base_color']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    metallic = np.clip(attrs[..., attr_layout['metallic']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    roughness = np.clip(attrs[..., attr_layout['roughness']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha = np.clip(attrs[..., attr_layout['alpha']].cpu().numpy() * 255, 0, 255).astype(np.uint8)
    alpha_mode = 'OPAQUE'
    has_normal = generate_normal_map

    # 2D UV-space dilation: fill missed texels from nearest trilinear-hit pixel.
    # When uv_cell_grid=(cols, rows) is provided (multi-material atlas), dilate
    # independently within each material cell to prevent cross-cell color leakage
    # (e.g. blue armor bleeding into face skin of an adjacent cell).
    # After per-cell dilation a final pass uses `mask` to pad UV chart edges.
    if uv_cell_grid is not None:
        uv_cols, uv_rows = uv_cell_grid
        H, W = valid_hit_2d.shape
        x_bounds = [round(c * W / uv_cols) for c in range(uv_cols + 1)]
        y_bounds = [round(r * H / uv_rows) for r in range(uv_rows + 1)]
        for ri in range(uv_rows):
            y0, y1 = y_bounds[ri], y_bounds[ri + 1]
            for ci in range(uv_cols):
                x0, x1 = x_bounds[ci], x_bounds[ci + 1]
                cell_valid = valid_hit_2d[y0:y1, x0:x1]
                if cell_valid.any():
                    base_color[y0:y1, x0:x1] = _dilate_texture(base_color[y0:y1, x0:x1], cell_valid)
                    metallic[y0:y1, x0:x1]   = _dilate_texture(metallic[y0:y1, x0:x1, 0],  cell_valid)[..., None]
                    roughness[y0:y1, x0:x1]  = _dilate_texture(roughness[y0:y1, x0:x1, 0], cell_valid)[..., None]
                    alpha[y0:y1, x0:x1]      = _dilate_texture(alpha[y0:y1, x0:x1, 0],     cell_valid)[..., None]
        # Final pass: pad UV chart edges using the rasterized mask (background → nearest
        # UV-covered pixel). After per-cell dilation, mask pixels already have correct
        # colors, so this only fills chart-border background pixels.
        base_color = _dilate_texture(base_color, mask)
        metallic   = _dilate_texture(metallic[..., 0], mask)[..., None]
        roughness  = _dilate_texture(roughness[..., 0], mask)[..., None]
        alpha      = _dilate_texture(alpha[..., 0],     mask)[..., None]
    else:
        base_color = _dilate_texture(base_color, valid_hit_2d)
        metallic   = _dilate_texture(metallic.squeeze(-1), valid_hit_2d)[..., None]
        roughness  = _dilate_texture(roughness.squeeze(-1), valid_hit_2d)[..., None]
        alpha      = _dilate_texture(alpha.squeeze(-1),     valid_hit_2d)[..., None]

    # Compute tangent-space normal map.
    # The vxz stores world-space normals (converted from the original tangent-space
    # normals via per-triangle TBN during volumetric baking). We use these directly
    # where occupied, and fall back to geometry-derived normals elsewhere.
    if has_normal:
        # Geometry-derived world-space normals (fallback for unoccupied texels)
        normals_world_geom = dr.interpolate(
            out_normals.float().unsqueeze(0), rast, out_faces
        )[0][0]  # (H, W, 3)

        if 'normal' in attr_layout:
            # Decode vxz world-space normals: [0,1] → [-1,1], then re-normalize
            normals_world_vol = attrs[..., attr_layout['normal']].float() * 2.0 - 1.0
            normals_world_vol = torch.nn.functional.normalize(normals_world_vol, dim=-1)
            # Use volumetric normals where occupied AND trilinear returned non-zero data;
            # fall back to geometry normals for any remaining zero texels after Fix 1.
            trilinear_hit = (attrs[..., attr_layout['normal']].abs() > 1e-6).any(dim=-1, keepdim=True)
            vol_mask = torch.tensor(mask, device='cuda').unsqueeze(-1) & trilinear_hit  # (H, W, 1)
            normals_world = torch.where(vol_mask, normals_world_vol, normals_world_geom)
        else:
            normals_world = normals_world_geom
        normals_world = torch.nn.functional.normalize(normals_world, dim=-1)
        if strict_shell:
            # A remeshed narrow-band shell has two sides, while each voxel stores
            # only one source normal. Orient the sampled vector to this shell
            # surface before TS projection; retain all tangent-frame conventions.
            opposed = (normals_world * normals_world_geom).sum(-1, keepdim=True) < 0
            occupied = torch.from_numpy(mask).to(opposed.device).unsqueeze(-1)
            audit["normal_hemisphere"] = dict(
                rule="sampled world normal oriented to reconstructed geometric shading normal",
                occupied_texels=int(occupied.sum().item()),
                flipped_occupied_texels=int((opposed & occupied).sum().item()))
            normals_world = torch.where(opposed, -normals_world, normals_world)

        if tangent_mode == "mikk":
            tangents_4d = strict_tangents
            T_map = dr.interpolate(strict_tangents[:, :3].contiguous().unsqueeze(0), rast, out_faces)[0][0]
            N = torch.nn.functional.normalize(normals_world_geom, dim=-1)
            T = torch.nn.functional.normalize(T_map - (T_map*N).sum(-1,keepdim=True)*N,dim=-1)
            # Use the discrete triangle sign; never interpolate opposite signs.
            triangle = (rast[0,...,3].long()-1).clamp(min=0)
            w_map = strict_tangents[out_faces[triangle,0].long(),3:4]
            B = w_map * torch.cross(N,T,dim=-1)
        else:
            # Compute per-face tangent (T) and bitangent (B) from positions and UVs.
            # For face i: T = dp/du, B = dp/dv (Lengyel 2001)
            v0 = out_vertices[out_faces[:, 0]]  # (F, 3)
            v1 = out_vertices[out_faces[:, 1]]
            v2 = out_vertices[out_faces[:, 2]]
            uv0 = out_uvs[out_faces[:, 0]]     # (F, 2)
            uv1 = out_uvs[out_faces[:, 1]]
            uv2 = out_uvs[out_faces[:, 2]]
            dpos1 = v1 - v0;  dpos2 = v2 - v0
            duv1  = uv1 - uv0; duv2 = uv2 - uv0
            denom = duv1[:, 0:1] * duv2[:, 1:2] - duv1[:, 1:2] * duv2[:, 0:1]
            denom = torch.where(denom.abs() < 1e-8, torch.ones_like(denom), denom)
            face_T = (duv2[:, 1:2] * dpos1 - duv1[:, 1:2] * dpos2) / denom  # (F, 3)
            face_B = (duv1[:, 0:1] * dpos2 - duv2[:, 0:1] * dpos1) / denom  # (F, 3)
            # MikkTSpace compatibility: for mirrored UV charts (denom < 0) the Lengyel
            # formula gives T with OPPOSITE sign vs MikkTSpace (used by the C++ preprocessing
            # kernel).  Multiplying by sign(denom) aligns T/B with MikkTSpace convention,
            # eliminating colour inversions on the mirrored half of UV charts (e.g. disks).
            T_sign = torch.sign(denom)            # (F, 1)  +1 normal,  -1 mirrored
            face_T = face_T * T_sign
            face_B = face_B * T_sign

            # ── Per-vertex tangents ────────────────────────────────────────────────
            # IMPORTANT: dr.interpolate(attr, rast, faces) indexes attr by VERTEX index.
            # face_T has shape (F, 3); using it directly as attr would look up face_T[v]
            # for vertex v — i.e. the tangent of FACE v, not of the face adjacent to v.
            # Instead, accumulate face tangents per UV-split vertex first, then rasterize
            # the smooth per-vertex tangent.  This also ensures baking and rendering
            # (which interpolates the TANGENT vertex attribute) use identical TBN.
            N_uv_verts = out_vertices.shape[0]
            vert_T_acc = torch.zeros(N_uv_verts, 3, device='cuda')
            vert_B_acc = torch.zeros(N_uv_verts, 3, device='cuda')
            for _k in range(3):
                _vidx = out_faces[:, _k].long()
                vert_T_acc.scatter_add_(0, _vidx.unsqueeze(-1).expand(-1, 3), face_T)
                vert_B_acc.scatter_add_(0, _vidx.unsqueeze(-1).expand(-1, 3), face_B)
            # Gram-Schmidt: re-orthogonalize T (and B) against smooth vertex normals.
            # Safe normalization: when mirrored and non-mirrored faces cancel during
            # scatter_add_, vert_T_acc ≈ 0 and naive normalize gives NaN.  Fall back
            # to the canonical axis least-aligned with N.
            _vert_N = torch.nn.functional.normalize(out_normals.float(), dim=-1)
            vert_T_gs_raw = vert_T_acc - (vert_T_acc * _vert_N).sum(-1, keepdim=True) * _vert_N
            t_len = vert_T_gs_raw.norm(dim=-1)
            degenerate_t = t_len < 1e-6
            if degenerate_t.any():
                abs_n = _vert_N.abs()
                min_axis = abs_n.argmin(dim=-1)                   # (N,) in {0,1,2}
                fallback_seed = torch.zeros_like(_vert_N)
                fallback_seed.scatter_(1, min_axis.unsqueeze(1), 1.0)
                fallback_T_raw = fallback_seed - (fallback_seed * _vert_N).sum(-1, keepdim=True) * _vert_N
                fallback_T = torch.nn.functional.normalize(fallback_T_raw, dim=-1)
                vert_T_gs = torch.where(
                    degenerate_t.unsqueeze(-1),
                    fallback_T,
                    torch.nn.functional.normalize(vert_T_gs_raw, dim=-1),
                )
            else:
                vert_T_gs = torch.nn.functional.normalize(vert_T_gs_raw, dim=-1)
            vert_B_gs_raw = vert_B_acc - (vert_B_acc * _vert_N).sum(-1, keepdim=True) * _vert_N \
                                        - (vert_B_acc * vert_T_gs).sum(-1, keepdim=True) * vert_T_gs
            b_len = vert_B_gs_raw.norm(dim=-1)
            degenerate_b = b_len < 1e-6
            if degenerate_b.any():
                fallback_B = torch.nn.functional.normalize(
                    torch.cross(_vert_N, vert_T_gs, dim=-1), dim=-1)
                vert_B_gs = torch.where(
                    degenerate_b.unsqueeze(-1),
                    fallback_B,
                    torch.nn.functional.normalize(vert_B_gs_raw, dim=-1),
                )
            else:
                vert_B_gs = torch.nn.functional.normalize(vert_B_gs_raw, dim=-1)
            # Handedness: w = +1 if (N×T)·B ≥ 0, else -1
            _cross = torch.cross(_vert_N, vert_T_gs, dim=-1)
            vert_w = torch.where(
                (_cross * vert_B_acc).sum(-1) >= 0,
                torch.ones(N_uv_verts, device='cuda'),
                torch.full((N_uv_verts,), -1.0, device='cuda'),
            )
            tangents_4d = torch.cat([vert_T_gs, vert_w.unsqueeze(-1)], dim=-1)  # (N, 4)

            # Rasterize smooth per-vertex T and B (matches rendering interpolation exactly)
            T_map = dr.interpolate(vert_T_gs.unsqueeze(0), rast, out_faces)[0][0]  # (H, W, 3)
            B_map = dr.interpolate(vert_B_gs.unsqueeze(0), rast, out_faces)[0][0]

            # Build TBN frame from GEOMETRY normals. Using normals_world here would
            # make projecting normals_world onto the frame always yield (0,0,1).
            N = torch.nn.functional.normalize(normals_world_geom, dim=-1)
            T = torch.nn.functional.normalize(T_map - (T_map * N).sum(-1, keepdim=True) * N, dim=-1)
            B = torch.nn.functional.normalize(B_map - (B_map * N).sum(-1, keepdim=True) * N
                                               - (B_map * T).sum(-1, keepdim=True) * T, dim=-1)

        # Transform world-space normals to tangent space: (dot(N,T), dot(N,B), dot(N,N))
        # For geometry-derived normals this gives (0,0,1) at smooth regions and small
        # deviations at creases. Re-encode to [0,255].
        nx = (normals_world * T).sum(-1, keepdim=True)
        ny = (normals_world * B).sum(-1, keepdim=True)
        nz = (normals_world * N).sum(-1, keepdim=True)
        normal_ts = torch.cat([nx, ny, nz], dim=-1)  # (H, W, 3) in [-1, 1]
        normal = np.clip(
            (normal_ts.cpu().numpy() * 0.5 + 0.5) * 255, 0, 255
        ).astype(np.uint8)
        normal = _dilate_texture(normal, mask)
        # With explicit TANGENT attribute injected into the GLB, Three.js computes
        # B = cross(N,T)*w (independent of UV V convention), so no green flip needed.

    # Create PBR material
    # Standard PBR packs Metallic and Roughness into Blue and Green channels
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(base_color),  # RGB only; alpha is in separate OPAQUE mesh
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=Image.fromarray(np.concatenate([np.zeros_like(metallic), roughness, metallic], axis=-1)),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        normalTexture=Image.fromarray(normal) if has_normal else None,
        alphaMode=alpha_mode,
        doubleSided=True if not remesh else False,
    )
    
    # --- Coordinate System Conversion & Final Object ---
    mark("recon_mesh_construct")
    vertices_np = out_vertices.cpu().numpy()
    faces_np = out_faces.cpu().numpy()
    # TextureVisuals/glTF flip V again on export. Use float64 for this temporary
    # flip so the serialized float32 UVs exactly match the canonical Mikk input.
    uvs_np = uv_before_trimesh_export(out_uvs.cpu().numpy()) if strict_shell else out_uvs.cpu().numpy()
    normals_np = out_normals.cpu().numpy()
    
    # Swap Y and Z axes, invert Y (common conversion for GLB compatibility)
    vertices_np[:, 1], vertices_np[:, 2] = vertices_np[:, 2], -vertices_np[:, 1]
    normals_np[:, 1], normals_np[:, 2] = normals_np[:, 2], -normals_np[:, 1]
    if not strict_shell:
        uvs_np[:, 1] = 1 - uvs_np[:, 1] # Flip UV V-coordinate

    # Apply same Y/Z swap to tangent XYZ (w is handedness, unaffected by rotation)
    if has_normal:
        tangents_4d_np = tangents_4d.cpu().numpy().copy()
        tangents_4d_np[:, 1], tangents_4d_np[:, 2] = (
            tangents_4d_np[:, 2].copy(), -tangents_4d_np[:, 1].copy()
        )

    textured_mesh = trimesh.Trimesh(
        vertices=vertices_np,
        faces=faces_np,
        vertex_normals=normals_np,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs_np, material=material)
    )

    if use_tqdm:
        pbar.update(1)
        pbar.close()
    if verbose:
        print("Done")

    textured_mesh.metadata["reconstruction_tangent_mode"] = tangent_mode
    if tangent_mode == "mikk":
        textured_mesh.metadata["tangent_convention"] = "gltf-w(1-v)-v1"
    mark(None)
    if has_normal:
        return GlbWithTangents(textured_mesh, tangents_4d_np)
    return textured_mesh
