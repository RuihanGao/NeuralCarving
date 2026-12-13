import os
import json
from typing import *
import numpy as np
import torch
from PIL import Image
from .. import models
from .components import StandardDatasetBase, ImageConditionedMixin, MultiImageConditionedMixin
from ..modules.sparse import SparseTensor, sparse_cat
from ..representations import MeshWithVoxel
from ..renderers import VoxelRenderer
from ..representations import Voxel
from ..utils.data_utils import load_balanced_group_indices


class SLatPbrVisMixin:
    def __init__(
        self,
        *args,
        pretrained_pbr_slat_dec: str = 'JeffreyXiang/TRELLIS.2-4B/ckpts/tex_dec_next_dc_f16c32_fp16',
        pbr_slat_dec_path: Optional[str] = None,
        pbr_slat_dec_ckpt: Optional[str] = None,
        pretrained_shape_slat_dec: str = 'JeffreyXiang/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        shape_slat_dec_path: Optional[str] = None,
        shape_slat_dec_ckpt: Optional[str] = None,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.pbr_slat_dec = None
        self.pretrained_pbr_slat_dec = pretrained_pbr_slat_dec
        self.pbr_slat_dec_path = pbr_slat_dec_path
        self.pbr_slat_dec_ckpt = pbr_slat_dec_ckpt
        self.shape_slat_dec = None
        self.pretrained_shape_slat_dec = pretrained_shape_slat_dec
        self.shape_slat_dec_path = shape_slat_dec_path
        self.shape_slat_dec_ckpt = shape_slat_dec_ckpt
        
    def _loading_slat_dec(self):
        if self.pbr_slat_dec is not None and self.shape_slat_dec is not None:
            return
        if self.pbr_slat_dec_path is not None:
            cfg = json.load(open(os.path.join(self.pbr_slat_dec_path, 'config.json'), 'r'))
            decoder = getattr(models, cfg['models']['decoder']['name'])(**cfg['models']['decoder']['args'])
            ckpt_path = os.path.join(self.pbr_slat_dec_path, 'ckpts', f'decoder_{self.pbr_slat_dec_ckpt}.pt')
            decoder.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_pbr_slat_dec)
        self.pbr_slat_dec = decoder.cuda().eval()

        if self.shape_slat_dec_path is not None:
            cfg = json.load(open(os.path.join(self.shape_slat_dec_path, 'config.json'), 'r'))
            decoder = getattr(models, cfg['models']['decoder']['name'])(**cfg['models']['decoder']['args'])
            ckpt_path = os.path.join(self.shape_slat_dec_path, 'ckpts', f'decoder_{self.shape_slat_dec_ckpt}.pt')
            decoder.load_state_dict(torch.load(ckpt_path, map_location='cpu', weights_only=True))
        else:
            decoder = models.from_pretrained(self.pretrained_shape_slat_dec)
        decoder.set_resolution(self.resolution)
        self.shape_slat_dec = decoder.cuda().eval()

    def _delete_slat_dec(self):
        del self.pbr_slat_dec
        self.pbr_slat_dec = None
        del self.shape_slat_dec
        self.shape_slat_dec = None
        
    @torch.no_grad()
    def decode_latent(self, z, shape_z, batch_size=4):
        self._loading_slat_dec()
        self.shape_slat_dec.set_resolution(self.resolution)
        reps = []
        if self.shape_slat_normalization is not None:
            shape_z = shape_z * self.shape_slat_std.to(z.device) + self.shape_slat_mean.to(z.device)
        if self.pbr_slat_normalization is not None:
            z = z * self.pbr_slat_std.to(z.device) + self.pbr_slat_mean.to(z.device)
        for i in range(0, z.shape[0], batch_size):
            mesh, subs = self.shape_slat_dec(shape_z[i:i+batch_size], return_subs=True)
            vox = self.pbr_slat_dec(z[i:i+batch_size], guide_subs=subs) * 0.5 + 0.5
            reps.extend([
                MeshWithVoxel(
                    m.vertices, m.faces,
                    origin = [-0.5, -0.5, -0.5],
                    voxel_size = 1 / self.resolution,
                    coords = v.coords[:, 1:],
                    attrs = v.feats,
                    voxel_shape = torch.Size([*v.shape, *v.spatial_shape]),
                    layout = self.layout,
                )
                for m, v in zip(mesh, vox)
            ])
        self._delete_slat_dec()
        return reps

    @staticmethod
    def sample_cameras(n_views: int = 4):
        """Sample n_views random cameras at yaw=k*90deg + jitter, pitch=uniform jitter.

        Returns (exts, ints) tensors — can be passed back to visualize_sample(cameras=...)
        so that GT and Pred visualizations share identical poses.
        """
        import utils3d
        yaws = [i * 2 * np.pi / n_views for i in range(n_views)]
        yaws_offset = np.random.uniform(-np.pi / 4, np.pi / 4)
        yaws = [y + yaws_offset for y in yaws]
        pitches = [np.random.uniform(-np.pi / 4, np.pi / 4) for _ in range(n_views)]

        exts, ints = [], []
        for yaw, pitch in zip(yaws, pitches):
            orig = torch.tensor([
                np.sin(yaw) * np.cos(pitch),
                np.cos(yaw) * np.cos(pitch),
                np.sin(pitch),
            ]).float().cuda() * 2
            fov = torch.deg2rad(torch.tensor(30)).cuda()
            extrinsics = utils3d.torch.extrinsics_look_at(
                orig, torch.tensor([0, 0, 0]).float().cuda(),
                torch.tensor([0, 0, 1]).float().cuda(),
            )
            intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
            exts.append(extrinsics)
            ints.append(intrinsics)
        return exts, ints

    @torch.no_grad()
    def visualize_sample(self, sample: dict, cameras=None):
        """Decode latents and render per-modality 2x2 grids.

        If cameras is provided as (exts, ints), reuse them — required for fair GT-vs-pred
        comparisons in eval scripts. Otherwise sample fresh (training-snapshot behavior).
        """
        shape_z = sample['concat_cond'].cuda()
        z = sample['x_0'].cuda()
        reps = self.decode_latent(z, shape_z)

        if cameras is not None:
            exts, ints = cameras
        else:
            exts, ints = self.sample_cameras(n_views=4)

        # render voxels directly (same approach as VAE training visualization)
        renderer = VoxelRenderer()
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.ssaa = 4

        bg_color = 0.5
        images = {k: [] for k in self.layout}
        for representation in reps:
            rep = Voxel(
                origin=representation.origin.tolist(),
                voxel_size=representation.voxel_size,
                coords=representation.coords.contiguous(),
                attrs=None,
                layout={'color': slice(0, 3)},
            )
            for k in self.layout:
                image = torch.full((3, 1024, 1024), bg_color, device='cuda')
                tile = [2, 2]
                for j, (ext, intr) in enumerate(zip(exts, ints)):
                    attr = representation.attrs[:, self.layout[k]].expand(-1, 3)
                    res = renderer.render(rep, ext, intr, colors_overwrite=attr)
                    alpha = res['alpha'].unsqueeze(0)  # (1, H, W)
                    fg = res['color']  # (3, H, W)
                    composited = fg * alpha + bg_color * (1 - alpha)
                    r, c = j // tile[1], j % tile[1]
                    image[:, 512 * r:512 * (r + 1), 512 * c:512 * (c + 1)] = composited
                images[k].append(image)
        for k in self.layout:
            images[k] = torch.stack(images[k])
        return images
    
    
class SLatPbr(SLatPbrVisMixin, StandardDatasetBase):
    """
    structured latent for sparse voxel pbr dataset
    
    Args:
        roots (str): path to the dataset
        latent_key (str): key of the latent to be used
        min_aesthetic_score (float): minimum aesthetic score
        normalization (dict): normalization stats
        resolution (int): resolution of decoded sparse voxel
        attrs (list): attributes to be decoded
        pretained_slat_dec (str): name of the pretrained slat decoder
        slat_dec_path (str): path to the slat decoder, if given, will override the pretrained_slat_dec
        slat_dec_ckpt (str): name of the slat decoder checkpoint
    """
    def __init__(self,
        roots: str,
        *,
        resolution: int,
        min_aesthetic_score: float = 5.0,
        max_tokens: int = 32768,
        full_pbr: bool = False,
        pbr_slat_normalization: Optional[dict] = None,
        shape_slat_normalization: Optional[dict] = None,
        attrs: list[str] = ['base_color', 'metallic', 'roughness', 'emissive', 'alpha'],
        pretrained_pbr_slat_dec: str = 'JeffreyXiang/TRELLIS.2-4B/ckpts/tex_dec_next_dc_f16c32_fp16',
        pbr_slat_dec_path: Optional[str] = None,
        pbr_slat_dec_ckpt: Optional[str] = None,
        pretrained_shape_slat_dec: str = 'JeffreyXiang/TRELLIS.2-4B/ckpts/shape_dec_next_dc_f16c32_fp16',
        shape_slat_dec_path: Optional[str] = None,
        shape_slat_dec_ckpt: Optional[str] = None,
        **kwargs
    ):  
        self.resolution = resolution
        self.pbr_slat_normalization = pbr_slat_normalization
        self.shape_slat_normalization = shape_slat_normalization
        self.min_aesthetic_score = min_aesthetic_score
        self.max_tokens = max_tokens
        self.full_pbr = full_pbr
        self.value_range = (0, 1)
        
        super().__init__(
            roots,
            pretrained_pbr_slat_dec=pretrained_pbr_slat_dec,
            pbr_slat_dec_path=pbr_slat_dec_path,
            pbr_slat_dec_ckpt=pbr_slat_dec_ckpt,
            pretrained_shape_slat_dec=pretrained_shape_slat_dec,
            shape_slat_dec_path=shape_slat_dec_path,
            shape_slat_dec_ckpt=shape_slat_dec_ckpt,
            **kwargs
        )
        
        self.loads = [self.metadata.loc[sha256, 'pbr_latent_tokens'] for _, sha256 in self.instances]
        
        if self.pbr_slat_normalization is not None:
            self.pbr_slat_mean = torch.tensor(self.pbr_slat_normalization['mean']).reshape(1, -1)
            self.pbr_slat_std = torch.tensor(self.pbr_slat_normalization['std']).reshape(1, -1)
        
        if self.shape_slat_normalization is not None:
            self.shape_slat_mean = torch.tensor(self.shape_slat_normalization['mean']).reshape(1, -1)
            self.shape_slat_std = torch.tensor(self.shape_slat_normalization['std']).reshape(1, -1)
        
        self.attrs = attrs
        self.channels = {
            'base_color': 3,
            'metallic': 1,
            'roughness': 1,
            'emissive': 3,
            'alpha': 1,
            'normal': 3,
        }
        self.layout = {}
        start = 0
        for attr in attrs:
            self.layout[attr] = slice(start, start + self.channels[attr])
            start += self.channels[attr]
            
    def filter_metadata(self, metadata):
        stats = {}
        metadata = metadata[metadata['pbr_latent_encoded'] == True]
        stats['With PBR latent'] = len(metadata)
        metadata = metadata[metadata['shape_latent_encoded'] == True]
        stats['With shape latent'] = len(metadata)
        if 'aesthetic_score' in metadata.columns:
            metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
            stats[f'Aesthetic score >= {self.min_aesthetic_score}'] = len(metadata)
        metadata = metadata[metadata['pbr_latent_tokens'] <= self.max_tokens]
        stats[f'Num tokens <= {self.max_tokens}'] = len(metadata)
        if self.full_pbr:
            metadata = metadata[metadata['num_basecolor_tex'] > 0]
            metadata = metadata[metadata['num_metallic_tex'] > 0]
            metadata = metadata[metadata['num_roughness_tex'] > 0]
            stats['Full PBR'] = len(metadata)
        return metadata, stats
    
    def get_instance(self, root, instance):
        # PBR latent
        data = np.load(os.path.join(root['pbr_latent'], f'{instance}.npz'))
        coords = torch.tensor(data['coords']).int()
        coords = torch.cat([torch.zeros_like(coords)[:, :1], coords], dim=1)
        feats = torch.tensor(data['feats']).float()
        if self.pbr_slat_normalization is not None:
            feats = (feats - self.pbr_slat_mean) / self.pbr_slat_std
        pbr_z = SparseTensor(feats, coords)
        
        # Shape latent
        data = np.load(os.path.join(root['shape_latent'], f'{instance}.npz'))
        coords = torch.tensor(data['coords']).int()
        coords = torch.cat([torch.zeros_like(coords)[:, :1], coords], dim=1)
        feats = torch.tensor(data['feats']).float()
        if self.shape_slat_normalization is not None:
            feats = (feats - self.shape_slat_mean) / self.shape_slat_std
        shape_z = SparseTensor(feats, coords)
        
        assert torch.equal(shape_z.coords, pbr_z.coords), \
            f"Shape latent and PBR latent have different coordinates: {shape_z.coords.shape} vs {pbr_z.coords.shape}"
            
        return {
            'x_0': pbr_z,
            'concat_cond': shape_z,
        }
        
    @staticmethod
    def collate_fn(batch, split_size=None):
        if split_size is None:
            group_idx = [list(range(len(batch)))]
        else:
            group_idx = load_balanced_group_indices([b['x_0'].feats.shape[0] for b in batch], split_size)
        packs = []
        for group in group_idx:
            sub_batch = [batch[i] for i in group]
            pack = {}

            keys = [k for k in sub_batch[0].keys()]
            for k in keys:
                if isinstance(sub_batch[0][k], torch.Tensor):
                    pack[k] = torch.stack([b[k] for b in sub_batch])
                elif isinstance(sub_batch[0][k], SparseTensor):
                    pack[k] = sparse_cat([b[k] for b in sub_batch], dim=0)
                elif isinstance(sub_batch[0][k], list):
                    pack[k] = sum([b[k] for b in sub_batch], [])
                else:
                    pack[k] = [b[k] for b in sub_batch]
            
            packs.append(pack)
        
        if split_size is None:
            return packs[0]
        return packs


class ImageConditionedSLatPbr(ImageConditionedMixin, SLatPbr):
    """
    Image conditioned structured latent dataset
    """
    pass


class RGBNormalConditionedSLatPbr(SLatPbr):
    """
    Structured latent dataset conditioned on both RGB render and texture normal render
    from the same viewpoint. Returns cond as a list of two images [rgb, normal].

    Compared to ImageConditionedSLatPbr:
    - Loads RGB render from root['render_cond'] (same as before)
    - Also loads a texture normal render from the same viewpoint, controlled by normal_space:
        'tangent' -> root['render_normal_cond']        (tangent-space normal map)
        'world'   -> root['render_normal_world_cond']  (world-space normal render)
        'view'    -> root['render_normal_view_cond']   (view-space normal render)
    - Returns cond = [[rgb_image, normal_image]] (list of 2-image groups per sample)
      compatible with MultiImageConditionedMixin in the trainer
    """

    NORMAL_SPACE_TO_ROOT_KEY = {
        'tangent': 'render_normal_cond',
        'world':   'render_normal_world_cond',
        'view':    'render_normal_view_cond',
    }

    def __init__(self, roots, *, image_size=518, normal_space='tangent', **kwargs):
        assert normal_space in self.NORMAL_SPACE_TO_ROOT_KEY, \
            f"normal_space must be one of {list(self.NORMAL_SPACE_TO_ROOT_KEY)}, got '{normal_space}'"
        self.image_size = image_size
        self.normal_root_key = self.NORMAL_SPACE_TO_ROOT_KEY[normal_space]
        super().__init__(roots, **kwargs)

    def filter_metadata(self, metadata):
        metadata, stats = super().filter_metadata(metadata)
        metadata = metadata[metadata['cond_rendered'].notna()]
        stats['Cond rendered'] = len(metadata)
        return metadata, stats

    def _load_image(self, image_root, frame_info):
        """Load, crop, resize, and alpha-composite a single RGBA image."""
        image_path = os.path.join(image_root, frame_info['file_path'])
        if os.path.getsize(image_path) == 0:
            raise RuntimeError(f"Empty image file: {image_path}")
        image = Image.open(image_path)
        alpha = np.array(image.getchannel(3))
        bbox = np.array(alpha).nonzero()
        if bbox[0].size == 0:
            raise RuntimeError(f"Fully transparent image: {image_path}")
        bbox = [bbox[1].min(), bbox[0].min(), bbox[1].max(), bbox[0].max()]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
        aug_bbox = [
            int(center[0] - hsize), int(center[1] - hsize),
            int(center[0] + hsize), int(center[1] + hsize),
        ]
        image = image.crop(aug_bbox)
        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        alpha = image.getchannel(3)
        image = image.convert('RGB')
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        return image * alpha.unsqueeze(0)

    def get_instance(self, root, instance):
        pack = super().get_instance(root, instance)

        # Pick a random shared viewpoint that has both RGB and normal renders
        image_root = os.path.join(root['render_cond'], instance)
        with open(os.path.join(image_root, 'transforms.json')) as f:
            metadata = json.load(f)
        normal_root = os.path.join(root[self.normal_root_key], instance)
        available_views = [
            i for i, frame in enumerate(metadata['frames'])
            if os.path.exists(os.path.join(normal_root, frame['file_path']))
        ]
        if not available_views:
            raise RuntimeError(f"No views with normal renders found for {instance}")

        # Shuffle and try views until finding one where both images have
        # visible content (non-zero alpha). Some views are fully transparent
        # when the object is not visible from that camera angle.
        np.random.shuffle(available_views)
        for view in available_views:
            frame_info = metadata['frames'][view]
            try:
                rgb_image = self._load_image(image_root, frame_info)
                normal_image = self._load_image(normal_root, frame_info)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"All views fully transparent for {instance}")

        # cond is a list of groups; each group is a (V, 3, H, W) tensor.
        # Here we have 1 group of 2 views: [rgb, normal].
        pack['cond'] = [torch.stack([rgb_image, normal_image], dim=0)]
        return pack


class NormalDiffusionDataset(SLatPbr):
    """
    Dataset for the separate *normal* diffusion stage.

    x_0         : normal latent (32ch) encoded via the pretrained 6ch VAE by padding
                  the per-voxel texture-normal into the base_color slot
                  (root['normal_latent']).
    concat_cond : channel-concat of [shape_latent (32ch), tex_latent (32ch)]
                  → 64ch SparseTensor at the same coords (root['shape_latent'],
                  root['tex_latent']). Denoiser will further concat x_t onto this
                  → in_channels=96 at the input layer.
    cond        : one world/view/tangent-space texture-normal render from a random
                  available viewpoint (root[normal_space_key]).

    Visualization decodes x_0 through the pretrained 6ch VAE (decoder args come
    from the parent `SLatPbrVisMixin.__init__`). The decoded sparse tensor has
    6 channels; we only render slice(0,3) as the predicted normal.
    """

    NORMAL_SPACE_TO_ROOT_KEY = {
        'tangent': 'render_normal_cond',
        'world':   'render_normal_world_cond',
        'view':    'render_normal_view_cond',
    }

    def __init__(
        self,
        roots,
        *,
        image_size=518,
        normal_space='world',
        tex_slat_normalization: Optional[dict] = None,
        **kwargs,
    ):
        assert normal_space in self.NORMAL_SPACE_TO_ROOT_KEY, \
            f"normal_space must be one of {list(self.NORMAL_SPACE_TO_ROOT_KEY)}, got '{normal_space}'"
        self.image_size = image_size
        self.normal_root_key = self.NORMAL_SPACE_TO_ROOT_KEY[normal_space]
        self.tex_slat_normalization = tex_slat_normalization

        # Force attrs to the single predicted modality — the 6ch decoder writes the
        # normal into the base_color slot, so visualize it as 'tex_normal' = slice(0,3).
        kwargs.setdefault('attrs', ['base_color'])

        super().__init__(roots, **kwargs)

        if self.tex_slat_normalization is not None:
            self.tex_slat_mean = torch.tensor(self.tex_slat_normalization['mean']).reshape(1, -1)
            self.tex_slat_std = torch.tensor(self.tex_slat_normalization['std']).reshape(1, -1)

        # For clarity in vis code: rename the single 'base_color' slot to 'tex_normal'.
        self.layout = {'tex_normal': slice(0, 3)}

    def filter_metadata(self, metadata):
        """Intersect pbr_latent/shape_latent with normal_latent availability.

        Note: kinkiness filtering is NOT applied here — it lives in the
        pre-built mixed split files produced by
        `data_toolkit/build_kinkiness_filtered_splits.py`. See
        `_docs/synth_data_filter_and_subdivide.md`.
        """
        # Re-use parent filter (requires pbr_latent_encoded + shape_latent_encoded) but
        # the pbr_latent here is the ORIG 6ch tex latent; the 9ch fine-tune's filter
        # flags are still present in the merged metadata. We additionally require the
        # normal latent.
        stats = {}
        metadata = metadata[metadata['pbr_latent_encoded'] == True]
        stats['With tex latent'] = len(metadata)
        metadata = metadata[metadata['shape_latent_encoded'] == True]
        stats['With shape latent'] = len(metadata)
        if 'normal_latent_encoded' in metadata.columns:
            metadata = metadata[metadata['normal_latent_encoded'] == True]
            stats['With normal latent'] = len(metadata)
        if 'aesthetic_score' in metadata.columns and self.min_aesthetic_score is not None:
            metadata = metadata[metadata['aesthetic_score'] >= self.min_aesthetic_score]
            stats[f'Aesthetic >= {self.min_aesthetic_score}'] = len(metadata)
        if 'pbr_latent_tokens' in metadata.columns:
            metadata = metadata[metadata['pbr_latent_tokens'] <= self.max_tokens]
            stats[f'Num tokens <= {self.max_tokens}'] = len(metadata)
        if 'cond_rendered' in metadata.columns:
            metadata = metadata[metadata['cond_rendered'].notna()]
            stats['Cond rendered'] = len(metadata)
        return metadata, stats

    def _load_image(self, image_root, frame_info):
        """Identical to RGBNormalConditionedSLatPbr._load_image — RGBA crop + square resize."""
        image_path = os.path.join(image_root, frame_info['file_path'])
        if os.path.getsize(image_path) == 0:
            raise RuntimeError(f"Empty image file: {image_path}")
        image = Image.open(image_path)
        alpha = np.array(image.getchannel(3))
        bbox = np.array(alpha).nonzero()
        if bbox[0].size == 0:
            raise RuntimeError(f"Fully transparent image: {image_path}")
        bbox = [bbox[1].min(), bbox[0].min(), bbox[1].max(), bbox[0].max()]
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        hsize = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 2
        aug_bbox = [
            int(center[0] - hsize), int(center[1] - hsize),
            int(center[0] + hsize), int(center[1] + hsize),
        ]
        image = image.crop(aug_bbox)
        image = image.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        alpha = image.getchannel(3)
        image = image.convert('RGB')
        image = torch.tensor(np.array(image)).permute(2, 0, 1).float() / 255.0
        alpha = torch.tensor(np.array(alpha)).float() / 255.0
        return image * alpha.unsqueeze(0)

    def _load_latent(self, path: str, mean: Optional[torch.Tensor], std: Optional[torch.Tensor]):
        """Load .npz latent as SparseTensor; optionally normalize."""
        data = np.load(path)
        coords = torch.tensor(data['coords']).int()
        coords = torch.cat([torch.zeros_like(coords)[:, :1], coords], dim=1)
        feats = torch.tensor(data['feats']).float()
        if mean is not None and std is not None:
            feats = (feats - mean) / std
        return SparseTensor(feats, coords)

    def get_instance(self, root, instance):
        # normal latent (the diffusion target)
        normal_z = self._load_latent(
            os.path.join(root['normal_latent'], f'{instance}.npz'),
            self.pbr_slat_mean if self.pbr_slat_normalization is not None else None,
            self.pbr_slat_std if self.pbr_slat_normalization is not None else None,
        )
        # shape latent
        shape_z = self._load_latent(
            os.path.join(root['shape_latent'], f'{instance}.npz'),
            self.shape_slat_mean if self.shape_slat_normalization is not None else None,
            self.shape_slat_std if self.shape_slat_normalization is not None else None,
        )
        # orig-6ch tex latent
        tex_z = self._load_latent(
            os.path.join(root['tex_latent'], f'{instance}.npz'),
            self.tex_slat_mean if self.tex_slat_normalization is not None else None,
            self.tex_slat_std if self.tex_slat_normalization is not None else None,
        )

        assert torch.equal(shape_z.coords, normal_z.coords), \
            f"shape vs normal coord mismatch for {instance}"
        assert torch.equal(shape_z.coords, tex_z.coords), \
            f"shape vs tex coord mismatch for {instance}"

        # concat_cond = channel-concat(shape, tex) → 64ch at same coords
        concat_cond = sparse_cat([shape_z, tex_z], dim=-1)

        # Pick a random viewpoint for the normal conditioning image
        image_root = os.path.join(root['render_cond'], instance)
        with open(os.path.join(image_root, 'transforms.json')) as f:
            meta = json.load(f)
        normal_root = os.path.join(root[self.normal_root_key], instance)
        available = [
            i for i, frame in enumerate(meta['frames'])
            if os.path.exists(os.path.join(normal_root, frame['file_path']))
        ]
        if not available:
            raise RuntimeError(f"No views with normal renders for {instance}")
        np.random.shuffle(available)
        for view in available:
            frame_info = meta['frames'][view]
            try:
                normal_image = self._load_image(normal_root, frame_info)
                break
            except RuntimeError:
                continue
        else:
            raise RuntimeError(f"All views fully transparent for {instance}")

        return {
            'x_0': normal_z,
            'concat_cond': concat_cond,
            'cond': normal_image,           # single image → trainer's ImageConditionedMixin path
        }

    @torch.no_grad()
    def visualize_sample(self, sample: dict, cameras=None):
        """Split the 64ch concat_cond back into shape (32) + tex (32) and reuse
        SLatPbrVisMixin.decode_latent with just the shape portion. The tex half is
        unused at visualization time — we only render the predicted normal."""
        concat_cond = sample['concat_cond'].cuda()
        # Split channel-wise: first 32ch = shape, next 32ch = tex
        shape_feats = concat_cond.feats[:, :32]
        shape_z = concat_cond.replace(shape_feats)
        z = sample['x_0'].cuda()
        reps = self.decode_latent(z, shape_z)

        if cameras is not None:
            exts, ints = cameras
        else:
            exts, ints = self.sample_cameras(n_views=4)

        renderer = VoxelRenderer()
        renderer.rendering_options.resolution = 512
        renderer.rendering_options.ssaa = 4

        bg_color = 0.5
        images = {k: [] for k in self.layout}
        for representation in reps:
            rep = Voxel(
                origin=representation.origin.tolist(),
                voxel_size=representation.voxel_size,
                coords=representation.coords.contiguous(),
                attrs=None,
                layout={'color': slice(0, 3)},
            )
            for k in self.layout:
                image = torch.full((3, 1024, 1024), bg_color, device='cuda')
                tile = [2, 2]
                for j, (ext, intr) in enumerate(zip(exts, ints)):
                    attr = representation.attrs[:, self.layout[k]].expand(-1, 3)
                    res = renderer.render(rep, ext, intr, colors_overwrite=attr)
                    alpha = res['alpha'].unsqueeze(0)
                    fg = res['color']
                    composited = fg * alpha + bg_color * (1 - alpha)
                    r, c = j // tile[1], j % tile[1]
                    image[:, 512 * r:512 * (r + 1), 512 * c:512 * (c + 1)] = composited
                images[k].append(image)
        for k in self.layout:
            images[k] = torch.stack(images[k])
        return images
