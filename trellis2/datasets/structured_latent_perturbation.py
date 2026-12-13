"""Opt-in Method D residual target. Legacy absolute-normal runs are unchanged."""
import numpy as np
import torch
import json
from pathlib import Path

from .structured_latent_svpbr import NormalDiffusionDataset
from data_toolkit.method_d_perturbation import ADAPTER, decoder_residual


class PerturbationDiffusionDataset(NormalDiffusionDataset):
    """Snapshots are explicitly residual pseudocolor (r/4+1/2), not normals.

    Mesh evaluation must use ``bake_prediction`` and a supplied destination mesh;
    a decoded residual cannot define an absolute normal without its base frame.
    Loading fails closed instead of replacing a broken train/val example.
    """

    def __init__(self, *args, target_adapter, selected_normal_vae=None, **kwargs):
        if target_adapter != ADAPTER or kwargs.get('normal_space') != 'world':
            raise ValueError('explicit world-space Method D residual adapter required')
        super().__init__(*args, **kwargs)
        self.selected_normal_vae = selected_normal_vae
        self.layout = {'ws_perturbation_pseudocolor': slice(0, 3)}

    def _loading_slat_dec(self):
        if self.selected_normal_vae is None:
            return super()._loading_slat_dec()
        if self.pbr_slat_dec is not None and self.shape_slat_dec is not None:
            return
        from safetensors.torch import load_file
        from trellis2 import models
        from tools.train.normal_dit_v2_data import selected_pair
        from tools.train.prepare_method_d_synthetic import read
        selection = selected_pair(self.selected_normal_vae)
        cfg = selection['architecture']['decoder']
        decoder = getattr(models, cfg['name'])(**cfg['args'])
        decoder.load_state_dict(load_file(selection['weights']['decoder']['path']), strict=True)
        self.pbr_slat_dec = decoder.eval().requires_grad_(False).cuda()
        cfg = read(self.pretrained_shape_slat_dec + '.json')
        decoder = getattr(models, cfg['name'])(**cfg['args'])
        decoder.load_state_dict(load_file(self.pretrained_shape_slat_dec + '.safetensors'), strict=True)
        decoder.set_resolution(self.resolution)
        self.shape_slat_dec = decoder.eval().requires_grad_(False).cuda()

    def filter_metadata(self, metadata):
        required = ['pbr_latent_encoded', 'shape_latent_encoded', 'normal_latent_encoded',
                    'pbr_latent_tokens', 'cond_rendered', 'target_adapter']
        missing = set(required) - set(metadata.columns)
        if missing:
            raise ValueError(f'incomplete residual metadata: {sorted(missing)}')
        if not metadata['target_adapter'].eq(ADAPTER).all():
            raise ValueError('mixed target representations')
        if not metadata[['pbr_latent_encoded', 'shape_latent_encoded', 'normal_latent_encoded',
                         'cond_rendered']].eq(True).all().all():
            raise ValueError('preprocessing shortfall: refuse silent filtering')
        selected, stats = super().filter_metadata(metadata)
        if len(selected) != len(metadata):
            raise ValueError('loader filtering differs from frozen membership')
        return selected, stats

    def __getitem__(self, index):
        return self.get_instance(*self.instances[index])

    def get_fixed_instance(self, root, instance, view_index):
        """Explicit conditioning view for repeatable validation and mesh evaluation."""
        from ..modules.sparse import sparse_cat
        latents = []
        for role, key in [('normal', 'pbr'), ('shape', 'shape'), ('tex', 'tex')]:
            normalized = getattr(self, key+'_slat_normalization') is not None
            latents.append(self._load_latent(Path(root[role+'_latent'])/(instance+'.npz'),
                getattr(self, key+'_slat_mean') if normalized else None,
                getattr(self, key+'_slat_std') if normalized else None))
        target, shape, texture = latents
        if not torch.equal(target.coords, shape.coords) or not torch.equal(target.coords, texture.coords):
            raise ValueError('fixed-evaluation latent support mismatch: '+instance)
        metadata = json.loads((Path(root['render_cond'])/instance/'transforms.json').read_text())
        frame = metadata['frames'][view_index]
        image = self._load_image(str(Path(root[self.normal_root_key])/instance), frame)
        return dict(x_0=target, concat_cond=sparse_cat([shape, texture], dim=-1), cond=image)

    def _load_latent(self, path, mean, std):
        with np.load(path, allow_pickle=False) as data:
            if data['feats'].shape != (len(data['coords']), 32) or not np.isfinite(data['feats']).all():
                raise ValueError(f'invalid latent {path}')
        latent = super()._load_latent(path, mean, std)
        if not torch.isfinite(latent.feats).all():
            raise ValueError(f'nonfinite normalized latent {path}')
        return latent

    @torch.no_grad()
    def bake_prediction(self, z, shape_z, destination_mesh, pbr_features, pbr_coords, **kwargs):
        """Decode BEFORE sampling and compose with exact destination base normals.

        Inputs z/shape_z are normalized latents; PBR is six-channel [0,1] on its
        own support. Mesh must use the curation Z-up normalization and authored
        normals. Export uses the same verified supplied-mesh codec as curation.
        """
        from data_toolkit.mesh_voxel_bake import bake_mesh, LAYOUT
        from data_toolkit.ws_perturbation import ENCODING
        self._loading_slat_dec()
        try:
            if self.shape_slat_normalization is not None:
                shape_z = shape_z * self.shape_slat_std.to(z.device) + self.shape_slat_mean.to(z.device)
            if self.pbr_slat_normalization is not None:
                z = z * self.pbr_slat_std.to(z.device) + self.pbr_slat_mean.to(z.device)
            self.shape_slat_dec.set_resolution(self.resolution)
            _, subs = self.shape_slat_dec(shape_z, return_subs=True)
            decoded = self.pbr_slat_dec(z, guide_subs=subs)
            residual = decoder_residual(decoded.feats)
            if not torch.isfinite(residual).all():
                raise ValueError('nonfinite decoded residual')
            return bake_mesh(destination_mesh, pbr_features, pbr_coords,
                normal_field=(residual, decoded.coords), normal_encoding=ENCODING,
                attr_layout={k: LAYOUT[k] for k in ('base_color', 'metallic', 'roughness', 'alpha')},
                resolution=self.resolution, **kwargs)
        finally:
            self._delete_slat_dec()
