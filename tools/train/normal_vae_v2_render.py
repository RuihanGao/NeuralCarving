"""Visibility-conditioned patch camera; unchanged differentiable V1 renderer.

This initial implementation is gated: no training launch is authorized by a
successful import or by the CPU projection fixtures alone.
"""
import numpy as np
import torch

from trellis2.renderers.mesh_renderer import intrinsics_to_projection
from data_toolkit.mesh_voxel_bake import sample_perturbation_field
from tools.train.normal_vae_v2_camera import window_intrinsics


@torch.no_grad()
def raster_geometry(renderer, mesh, extrinsics, intrinsics, near):
    import nvdiffrast.torch as dr
    p = mesh['vertices'].float()
    faces = mesh['faces'].int()
    projection = intrinsics_to_projection(intrinsics, near, near+2)
    clip = torch.cat([p, torch.ones_like(p[:, :1])], dim=-1) @ (projection @ extrinsics).T
    size = renderer.rendering_options['resolution']
    rast, _ = dr.rasterize(renderer.glctx, clip[None], faces, (size, size))
    return rast, clip


@torch.no_grad()
def select_camera(renderer, mesh, coords, features, extrinsics, intrinsics, near, stream,
                  force_patch=False):
    """Keep origin, orientation, depth planes and complete multipart geometry.

    Sample only geometry, never normals/material detail. Sparse support checks
    use detached features and cannot introduce a second training-loss graph.
    """
    import nvdiffrast.torch as dr
    settings = stream.settings
    requested = force_patch or stream.request_patch()
    metadata = dict(requested_patch=bool(requested), realized_patch=False,
                    rejections=[], magnification=1., near=float(near), far=float(near+2),
                    parent_intrinsics=intrinsics.cpu().tolist(),
                    extrinsics=extrinsics.cpu().tolist())
    if not requested:
        metadata['intrinsics'] = intrinsics.cpu().tolist()
        return intrinsics, metadata
    rast, clip = raster_geometry(renderer, mesh, extrinsics, intrinsics, near)
    face_image = rast[0, ..., 3].long()-1
    visible = torch.unique(face_image[face_image >= 0])
    p, faces = mesh['vertices'].float(), mesh['faces'].long()
    triangles = p[faces[visible]]
    areas = torch.linalg.vector_norm(torch.cross(triangles[:, 1]-triangles[:, 0],
                                               triangles[:, 2]-triangles[:, 0], dim=-1), dim=-1)/2
    positive = areas > 0
    visible, areas = visible[positive], areas[positive]
    if not len(visible):
        metadata['rejections'].append('empty_parent')
    visible_cpu, areas_cpu = visible.cpu().numpy(), areas.cpu().double().numpy()
    size = settings['resolution']
    for _ in range(settings['candidates'] if len(visible) else 0):
        face, bary = stream.sample_surface(visible_cpu, areas_cpu)
        bary = torch.as_tensor(bary, device=p.device, dtype=p.dtype)
        point_clip = (clip[faces[face]] * bary[:, None]).sum(dim=0)
        if point_clip[3] <= 0:
            metadata['rejections'].append('behind_camera')
            continue
        ndc = point_clip[:3]/point_clip[3]
        uv = torch.stack([(ndc[0]+1)/2, (1-ndc[1])/2]).cpu().numpy()
        if np.any(uv < 0) or np.any(uv >= 1) or not -1 <= float(ndc[2]) <= 1:
            metadata['rejections'].append('clipped_point')
            continue
        row = min(size-1, int((1-float(uv[1]))*size))
        column = min(size-1, int(float(uv[0])*size))
        if int(face_image[row, column]) != face:
            metadata['rejections'].append('occluded_point')
            continue
        origin = stream.window(uv)
        if origin is None:
            metadata['rejections'].append('target_not_central')
            continue
        patch = window_intrinsics(intrinsics, origin, settings['window_size'])
        patch_rast, _ = raster_geometry(renderer, mesh, extrinsics, patch, near)
        mask = patch_rast[0, ..., 3] > 0
        foreground = float(mask.float().mean())
        if foreground < settings['min_foreground']:
            metadata['rejections'].append('insufficient_foreground')
            continue
        pos = dr.interpolate(p[None], patch_rast, faces.int())[0][0][mask]
        _, support = sample_perturbation_field(features.detach()[:, :3].float(), coords, pos,
            origin=[-.5, -.5, -.5], voxel_size=1/1024, resolution=1024, sampling_offset=0)
        coverage = float((support > 0.5).float().mean())
        if coverage < settings['min_support']:
            metadata['rejections'].append('insufficient_sparse_support')
            continue
        if not torch.isfinite(pos).all():
            raise ValueError('nonfinite patch surface positions')
        # Project the same triangle in both cameras; measure its linear scale.
        triangle_clip = clip[faces[face]]
        parent_xy = triangle_clip[:, :2]/triangle_clip[:, 3:4]
        projection = intrinsics_to_projection(patch, near, near+2)
        q = torch.cat([p[faces[face]], torch.ones_like(p[faces[face], :1])], dim=-1)
        q = q @ (projection @ extrinsics).T
        patch_xy = q[:, :2]/q[:, 3:4]
        denominator = torch.linalg.vector_norm(parent_xy[1:]-parent_xy[:1])
        measured = float(torch.linalg.vector_norm(patch_xy[1:]-patch_xy[:1])/denominator)
        if not np.isfinite(measured) or not np.isclose(measured, 2., rtol=1e-4, atol=1e-4):
            raise ValueError('patch projection magnification differs from 2x')
        metadata.update(realized_patch=True, magnification=measured,
                        foreground_fraction=foreground, support_fraction=coverage,
                        window_origin=origin, target_face=face, target_uv=uv.tolist(),
                        barycentric=bary.cpu().tolist(), intrinsics=patch.cpu().tolist())
        return patch, metadata
    metadata.update(fallback='candidate_budget_exhausted', intrinsics=intrinsics.cpu().tolist())
    return intrinsics, metadata
