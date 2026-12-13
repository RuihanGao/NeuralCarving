"""Detached surface/texture-footprint instrumentation; renderer numerics unchanged."""
import numpy as np
import torch
from tools.train.normal_vae_v2_metrics import seam_edges, silhouette_interior
from trellis2.renderers.mesh_renderer import intrinsics_to_projection


@torch.no_grad()
def observe(renderer,mesh,e,k,near):
    import nvdiffrast.torch as dr
    p=mesh['vertices'].float();f=mesh['faces'].int()
    clip=torch.cat([p,torch.ones_like(p[:,:1])],-1)@(intrinsics_to_projection(k,near,near+2)@e).T
    size=renderer.rendering_options['resolution']
    rast,db=dr.rasterize(renderer.glctx,clip[None],f,(size,size))
    uv,duv=dr.interpolate(mesh['uvs'].float().contiguous()[None],rast,f,rast_db=db,diff_attrs='all')
    valid=rast[0,...,3]>0
    if '_v2_seams' not in mesh:
        a=lambda key:mesh[key].detach().cpu().numpy()
        mesh['_v2_seams']=torch.from_numpy(seam_edges(a('vertices'),a('faces'),a('uvs'),a('normals'),a('tangents')[:,3])).to(p.device)
    # Raster derivatives give barycentric screen gradients in pixel units.
    bary=torch.cat([rast[0,:,:,:2],1-rast[0,:,:,:2].sum(-1,keepdim=True)],-1)
    d=db[0].reshape(size,size,2,2)
    d=torch.cat([d,-d.sum(2,keepdim=True)],2)
    distance=bary.abs()/d.norm(dim=-1).clamp_min(1e-20)
    fi=(rast[0,...,3].long()-1).clamp_min(0)
    seam=((distance<2)&mesh['_v2_seams'][fi]).any(-1)
    mask=silhouette_interior(valid.cpu().numpy()) & ~seam.cpu().numpy()
    th,tw=mesh['texture'].shape[:2]
    derivative=duv[0].reshape(size,size,2,2)*torch.tensor([tw,th],device=p.device)[None,None,:,None]
    footprint=derivative.norm(dim=-2).amax(-1)[valid]
    lod=torch.log2(footprint.clamp_min(1e-12)).clamp_min(0)
    q=torch.tensor([0.,.5,.95,1.],device=p.device)
    report=dict(uv_derivative_texel_footprint_quantiles=torch.quantile(footprint,q).cpu().tolist(),
                estimated_mip_lod_quantiles=torch.quantile(lod,q).cpu().tolist(),
                mip_scope='isotropic footprint estimate; not internal sampler-selected level',
                foreground_pixels=int(valid.sum()),interior_pixels=int(mask.sum()),
                seam_policy='UV/frame discontinuities or nonmanifold/boundary edges within2px; silhouette erosion2px')
    return mask,report
