"""Evaluation-only interior metrics: equal assets, linear normals, no loss changes."""
import numpy as np
from scipy.ndimage import binary_erosion


def seam_edges(vertices, faces, uvs, normals, signs):
    """Exact shared-position topology; mark UV/frame discontinuities and boundaries."""
    _, ids=np.unique(vertices,axis=0,return_inverse=True)
    corners=np.asarray(faces)[:,[[1,2],[2,0],[0,1]]].reshape(-1,2)
    endpoints=ids[corners]
    flip=endpoints[:,0]>endpoints[:,1]
    corners[flip]=corners[flip,::-1]
    endpoints=np.sort(endpoints,axis=1)
    _, group, count=np.unique(endpoints,axis=0,return_inverse=True,return_counts=True)
    order=np.argsort(group,kind='stable')
    begin=np.r_[0,np.cumsum(count)[:-1]]
    reference=corners[order[begin[group]]]
    mismatch=(np.max(np.abs(uvs[corners]-uvs[reference]),axis=(1,2))>1e-6)
    mismatch|=np.max(np.abs(normals[corners]-normals[reference]),axis=(1,2))>1e-4
    mismatch|=np.any(signs[corners]!=signs[reference],axis=1)
    flags=np.zeros(len(count),dtype=bool);np.logical_or.at(flags,group,mismatch)
    return (flags[group] | (count[group]!=2)).reshape(-1,3)


def interior_metrics(source, predicted, mask):
    """HWC canonical unit normals; mask already excludes seams/silhouette bands."""
    source=np.asarray(source,dtype=np.float64);predicted=np.asarray(predicted,dtype=np.float64)
    mask=np.asarray(mask,dtype=bool)
    n=int(mask.sum())
    if n<16:return dict(interior_pixels=n,available=False)
    a=source[mask];b=predicted[mask]
    a/=np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-20)
    b/=np.maximum(np.linalg.norm(b,axis=1,keepdims=True),1e-20)
    angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(a,b),axis=1),np.sum(a*b,axis=1)))
    mse=np.mean(((source[mask]-predicted[mask])*.5)**2)
    result=dict(available=True,interior_pixels=n,angle_mean=float(angle.mean()),
                angle_median=float(np.median(angle)),angle_p95=float(np.percentile(angle,95)),psnr=float(-10*np.log10(max(mse,1e-20))),
                below11_25=float(np.mean(angle<11.25)),below22_5=float(np.mean(angle<22.5)),below30=float(np.mean(angle<30)))
    for scale in (1,2,4):
        valid=mask[:-scale,:]&mask[scale:,:]
        hvalid=mask[:,:-scale]&mask[:,scale:]
        ga=np.concatenate([(source[scale:]-source[:-scale])[valid],(source[:,scale:]-source[:,:-scale])[hvalid]])/scale
        gb=np.concatenate([(predicted[scale:]-predicted[:-scale])[valid],(predicted[:,scale:]-predicted[:,:-scale])[hvalid]])/scale
        result[f'gradient_l1_s{scale}']=float(np.abs(gb-ga).mean()) if len(ga) else None
        result[f'detail_ratio_s{scale}']=float(np.sqrt(np.mean(gb**2))/max(np.sqrt(np.mean(ga**2)),1e-12)) if len(ga) else None
    # FFT uses only fully valid 8x8 surface tiles, so no mask/silhouette edge enters.
    tile=8;h,w=mask.shape;h-=h%tile;w-=w%tile
    blocks=lambda x:x[:h,:w].reshape(h//tile,tile,w//tile,tile,*x.shape[2:]).swapaxes(1,2).reshape(-1,tile,tile,*x.shape[2:])
    valid=blocks(mask).all(axis=(1,2));result['spectral_tiles']=int(valid.sum())
    if valid.any():
        win=np.outer(np.hanning(tile),np.hanning(tile))[None,:,:,None]
        spectra=[]
        freq=np.fft.fftfreq(tile);band=(freq[:,None]**2+freq[None,:]**2)>=.25**2
        for x in (source,predicted):
            a=blocks(x)[valid];a=(a-a.mean(axis=(1,2),keepdims=True))*win
            spectra.append(float(np.mean(np.abs(np.fft.fft2(a,axes=(1,2)))[:,band]**2)))
        result['spectral_high_ratio']=spectra[1]/max(spectra[0],1e-20)
    return result


def silhouette_interior(mask):
    return binary_erosion(mask,iterations=2)
