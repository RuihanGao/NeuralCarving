"""Normal-only compression metrics; explicit units and equal-asset aggregation."""
import numpy as np


def paired_voxels(target_coords,target,recon_coords,recon,encoding):
    a=np.asarray(target_coords);b=np.asarray(recon_coords)
    x=np.asarray(target);y=np.asarray(recon)
    if a.ndim!=2 or a.shape[1] not in (3,4) or b.shape!=a.shape or x.shape!=(len(a),6) or y.shape!=x.shape or not len(a):
        raise ValueError('Sparse shape/support mismatch')
    if not np.isfinite(a).all() or not np.isfinite(b).all() or not np.equal(a,np.floor(a)).all() or not np.equal(b,np.floor(b)).all():raise ValueError('Invalid coordinate')
    oa=np.lexsort(a.T[::-1]);ob=np.lexsort(b.T[::-1]);a=a[oa];b=b[ob]
    if not np.array_equal(a,b) or np.any(np.all(a[1:]==a[:-1],axis=1)):raise ValueError('Sparse support mismatch or duplicate')
    if not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('Nonfinite sparse output')
    if encoding not in ('absolute-ws-v1','ws-perturbation-v1'):raise ValueError('Unknown encoding')
    scale=1 if encoding=='absolute-ws-v1' else 2
    delta=y[ob,:3].astype(np.float64)-x[oa,:3].astype(np.float64)
    return dict(voxels=len(a),normal_feature_l1=float(np.abs(delta).mean()),normal_feature_mse=float(np.square(delta).mean()),normal_feature_rmse=float(np.sqrt(np.square(delta).mean())),normal_field_l1=float(np.abs(delta*scale).mean()),normal_field_rmse=float(np.sqrt(np.square(delta*scale).mean())),channel_l1=np.abs(delta).mean(0).tolist(),normal_encoding=encoding,loss_channels=[0,1,2],alpha_and_padding_scored=False)


def angular(reference,predicted):
    a=np.asarray(reference,dtype=np.float64);b=np.asarray(predicted,dtype=np.float64)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or not len(a) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Invalid direction comparison')
    na=np.linalg.norm(a,axis=1);nb=np.linalg.norm(b,axis=1);valid=(na>1e-8)&(nb>1e-8)
    angle=np.full(len(a),90.)
    cosine=np.sum(a[valid]*b[valid],axis=1)/(na[valid]*nb[valid]);angle[valid]=np.degrees(np.arccos(np.clip(cosine,-1,1)))
    return dict(angle_mean_deg=float(angle.mean()),angle_median_deg=float(np.median(angle)),angle_p95_deg=float(np.percentile(angle,95)),invalid_reference=int((na<=1e-8).sum()),invalid_prediction=int((nb<=1e-8).sum()),valid_angle_mean_deg=float(angle[valid].mean()) if valid.any() else None,angular_invalid_policy='zero/unsupported sentinel counts as90degrees in all-sample mean; valid-only mean separate')


def image_metrics(reference,predicted,mask):
    import torch
    from trellis2.utils.loss_utils import ssim,lpips
    if reference.shape!=predicted.shape or reference.shape[0:2]!=(1,3) or mask.shape!=reference.shape[-2:]:raise ValueError('Image/mask shape mismatch')
    if not torch.isfinite(reference).all() or not torch.isfinite(predicted).all() or not mask.any():raise ValueError('Invalid image/foreground')
    d=predicted.float()-reference.float();foreground=d[0,:,mask]
    mse=float(foreground.square().mean());full_mse=float(d.square().mean())
    return dict(foreground_l1=float(foreground.abs().mean()),foreground_mse=mse,foreground_psnr_db=float(-10*np.log10(max(mse,1e-20))),full_image_l1=float(d.abs().mean()),full_image_psnr_db=float(-10*np.log10(max(full_mse,1e-20))),ssim=float(ssim(predicted,reference)),lpips_vgg=float(lpips(predicted,reference)),foreground_pixels=int(mask.sum()),reference_range=[float(reference.min()),float(reference.max())],prediction_range=[float(predicted.min()),float(predicted.max())],psnr_peak=1,perfect_psnr_cap_db=200,perceptual_scope='full512x512linear-normal image, source alpha and black background shared; nativeAA floats preserved, no display transform or clamp')


def main():
    import argparse
    import json
    from pathlib import Path
    parser = argparse.ArgumentParser(description='Score corresponding sparse VAE outputs; channels 0:3 only')
    parser.add_argument('--target', type=Path, required=True)
    parser.add_argument('--reconstruction', type=Path, required=True)
    parser.add_argument('--encoding', choices=['ws-perturbation-v1', 'absolute-ws-v1'], required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.target, allow_pickle=False) as target, np.load(args.reconstruction, allow_pickle=False) as pred:
        result = paired_voxels(target['coords'], target['features'], pred['coords'], pred['features'], args.encoding)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2)


if __name__ == '__main__':
    main()
