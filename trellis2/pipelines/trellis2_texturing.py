from typing import *
import pickle
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import trimesh
from .base import Pipeline
from . import samplers, rembg
from ..modules.sparse import SparseTensor, sparse_cat
from ..modules import image_feature_extractor
import o_voxel
import cumesh


class Trellis2TexturingPipeline(Pipeline):
    """
    Pipeline for inferring Trellis2 image-to-3D models.

    Args:
        models (dict[str, nn.Module]): The models to use in the pipeline.
        tex_slat_sampler (samplers.Sampler): The sampler for the texture latent.
        tex_slat_sampler_params (dict): The parameters for the texture latent sampler.
        shape_slat_normalization (dict): The normalization parameters for the structured latent.
        tex_slat_normalization (dict): The normalization parameters for the texture latent.
        image_cond_model (Callable): The image conditioning model.
        rembg_model (Callable): The model for removing background.
        low_vram (bool): Whether to use low-VRAM mode.
    """
    model_names_to_load = [
        'shape_slat_encoder',
        'tex_slat_encoder',
        'tex_slat_decoder',
        'tex_slat_flow_model_512',
        'tex_slat_flow_model_1024'
    ]

    def __init__(
        self,
        models: dict[str, nn.Module] | None = None,
        tex_slat_sampler: samplers.Sampler = None,
        tex_slat_sampler_params: dict | None = None,
        shape_slat_normalization: dict | None = None,
        tex_slat_normalization: dict | None = None,
        image_cond_model: Callable = None,
        rembg_model: Callable = None,
        low_vram: bool = True,
    ):
        if models is None:
            return
        super().__init__(models)
        self.tex_slat_sampler = tex_slat_sampler
        self.tex_slat_sampler_params = tex_slat_sampler_params
        self.shape_slat_normalization = shape_slat_normalization
        self.tex_slat_normalization = tex_slat_normalization
        self.image_cond_model = image_cond_model
        self.rembg_model = rembg_model
        self.low_vram = low_vram
        self.pbr_attr_layout = {
            'base_color': slice(0, 3),
            'metallic': slice(3, 4),
            'roughness': slice(4, 5),
            'alpha': slice(5, 6),
            'normal': slice(6, 9),
        }
        self._device = 'cpu'

    @classmethod
    def from_pretrained(cls, path: str, config_file: str = "pipeline.json") -> "Trellis2TexturingPipeline":
        """
        Load a pretrained model.

        Args:
            path (str): The path to the model. Can be either local path or a Hugging Face repository.
        """
        pipeline = super().from_pretrained(path, config_file)
        args = pipeline._pretrained_args

        pipeline.tex_slat_sampler = getattr(samplers, args['tex_slat_sampler']['name'])(**args['tex_slat_sampler']['args'])
        pipeline.tex_slat_sampler_params = args['tex_slat_sampler']['params']

        pipeline.shape_slat_normalization = args['shape_slat_normalization']
        pipeline.tex_slat_normalization = args['tex_slat_normalization']

        pipeline.image_cond_model = getattr(image_feature_extractor, args['image_cond_model']['name'])(**args['image_cond_model']['args'])
        pipeline.rembg_model = getattr(rembg, args['rembg_model']['name'])(**args['rembg_model']['args'])

        pipeline.low_vram = args.get('low_vram', True)
        pipeline.pbr_attr_layout = {
            'base_color': slice(0, 3),
            'metallic': slice(3, 4),
            'roughness': slice(4, 5),
            'alpha': slice(5, 6),
            'normal': slice(6, 9),
        }
        pipeline._device = 'cpu'
        return pipeline

    def to(self, device: torch.device) -> None:
        self._device = device
        if not self.low_vram:
            super().to(device)
            self.image_cond_model.to(device)
            if self.rembg_model is not None:
                self.rembg_model.to(device)

    def preprocess_mesh(self, mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """
        Preprocess the input mesh.
        """
        vertices = mesh.vertices
        vertices_min = vertices.min(axis=0)
        vertices_max = vertices.max(axis=0)
        center = (vertices_min + vertices_max) / 2
        scale = 0.99999 / (vertices_max - vertices_min).max()
        vertices = (vertices - center) * scale
        tmp = vertices[:, 1].copy()
        vertices[:, 1] = -vertices[:, 2]
        vertices[:, 2] = tmp
        assert np.all(vertices >= -0.5) and np.all(vertices <= 0.5), 'vertices out of range'
        normals = np.asarray(mesh.vertex_normals).copy()
        normals[:, 1], normals[:, 2] = -normals[:, 2].copy(), normals[:, 1].copy()
        uv = getattr(mesh.visual, 'uv', None)
        return trimesh.Trimesh(vertices=vertices, faces=mesh.faces.copy(),
            vertex_normals=normals, process=False,
            visual=trimesh.visual.TextureVisuals(uv=uv.copy()) if uv is not None else None)

    def preprocess_image(self, input: Image.Image) -> Image.Image:
        """
        Preprocess the input image.
        """
        # if has alpha channel, use it directly; otherwise, remove background
        has_alpha = False
        if input.mode == 'RGBA':
            alpha = np.array(input)[:, :, 3]
            if not np.all(alpha == 255):
                has_alpha = True
        max_size = max(input.size)
        scale = min(1, 1024 / max_size)
        if scale < 1:
            input = input.resize((int(input.width * scale), int(input.height * scale)), Image.Resampling.LANCZOS)
        if has_alpha:
            output = input
        else:
            input = input.convert('RGB')
            if self.low_vram:
                self.rembg_model.to(self.device)
            output = self.rembg_model(input)
            if self.low_vram:
                self.rembg_model.cpu()
        output_np = np.array(output)
        alpha = output_np[:, :, 3]
        bbox = np.argwhere(alpha > 0.8 * 255)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        center = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
        size = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
        size = int(size * 1)
        bbox = center[0] - size // 2, center[1] - size // 2, center[0] + size // 2, center[1] + size // 2
        output = output.crop(bbox)  # type: ignore
        output = np.array(output).astype(np.float32) / 255
        output = output[:, :, :3] * output[:, :, 3:4]
        output = Image.fromarray((output * 255).astype(np.uint8))
        return output
        
    def get_cond(
        self,
        image: Union[torch.Tensor, list[Image.Image]],
        resolution: int,
        include_neg_cond: bool = True,
        normal_image: Optional[Union[torch.Tensor, list[Image.Image]]] = None,
    ) -> dict:
        """
        Get the conditioning information for the model.

        Args:
            image: The RGB image prompts.
            resolution: Image resolution for the feature extractor.
            include_neg_cond: Whether to include negative (zero) conditioning.
            normal_image: Optional texture normal renders from the same viewpoints.
                If provided, both RGB and normal tokens are concatenated as conditioning
                (compatible with MultiImageConditionedSparseFlowMatchingCFGTrainer).

        Returns:
            dict: The conditioning information.
        """
        self.image_cond_model.image_size = resolution
        if self.low_vram:
            self.image_cond_model.to(self.device)

        if normal_image is not None:
            # Encode RGB and normal separately, then concatenate along token dim
            cond_rgb = self.image_cond_model(image)          # (B, T, C)
            cond_normal = self.image_cond_model(normal_image) # (B, T, C)
            cond = torch.cat([cond_rgb, cond_normal], dim=1)  # (B, 2T, C)
        else:
            cond = self.image_cond_model(image)

        if self.low_vram:
            self.image_cond_model.cpu()
        if not include_neg_cond:
            return {'cond': cond}
        neg_cond = torch.zeros_like(cond)
        return {
            'cond': cond,
            'neg_cond': neg_cond,
        }
    
    def encode_shape_slat(
        self,
        mesh: trimesh.Trimesh,
        resolution: int = 1024,
    ) -> SparseTensor:
        """
        Encode the meshes to structured latent.

        Args:
            mesh (trimesh.Trimesh): The mesh to encode.
            resolution (int): The resolution of mesh
        
        Returns:
            SparseTensor: The encoded structured latent.
        """
        vertices = torch.from_numpy(mesh.vertices).float()
        faces = torch.from_numpy(mesh.faces).long()
        
        voxel_indices, dual_vertices, intersected = o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices.cpu(), faces.cpu(),
            grid_size=resolution,
            aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
            face_weight=1.0,
            boundary_weight=0.2,
            regularization_weight=1e-2,
            timing=True,
        )
            
        vertices = SparseTensor(
            feats=dual_vertices * resolution - voxel_indices,
            coords=torch.cat([torch.zeros_like(voxel_indices[:, 0:1]), voxel_indices], dim=-1)
        ).to(self.device)
        intersected = vertices.replace(intersected).to(self.device)
            
        if self.low_vram:
            self.models['shape_slat_encoder'].to(self.device)
        shape_slat = self.models['shape_slat_encoder'](vertices, intersected)
        if self.low_vram:
            self.models['shape_slat_encoder'].cpu()
        return shape_slat

    @staticmethod
    def _normalize_pbr_dump(dump: dict) -> dict:
        # Mirrors the in-place normalization at data_toolkit/voxelize_pbr.py:60-70
        # so that an at-inference call produces voxels identical to the cached
        # dataset encoding. Mutates and returns the dump.
        for mat in dump['materials']:
            if mat['alphaTexture'] is not None and mat['alphaMode'] == 'OPAQUE':
                mat['alphaMode'] = 'BLEND'
        dump['materials'].append({
            "baseColorFactor": [0.8, 0.8, 0.8],
            "alphaFactor": 1.0,
            "metallicFactor": 0.0,
            "roughnessFactor": 0.5,
            "alphaMode": "OPAQUE",
            "alphaCutoff": 0.5,
            "baseColorTexture": None,
            "alphaTexture": None,
            "metallicTexture": None,
            "roughnessTexture": None,
        })
        dump['objects'] = [
            obj for obj in dump['objects']
            if obj['vertices'].size != 0 and obj['faces'].size != 0
        ]
        vertices = torch.from_numpy(np.concatenate([obj['vertices'] for obj in dump['objects']], axis=0)).float()
        vertices_min = vertices.min(dim=0)[0]
        vertices_max = vertices.max(dim=0)[0]
        center = (vertices_min + vertices_max) / 2
        scale = 0.99999 / (vertices_max - vertices_min).max()
        for obj in dump['objects']:
            obj['vertices'] = (torch.from_numpy(obj['vertices']).float() - center) * scale
            obj['vertices'] = obj['vertices'].numpy()
            obj['mat_ids'][obj['mat_ids'] == -1] = len(dump['materials']) - 1
            assert np.all(obj['mat_ids'] >= 0), 'invalid mat_ids'
            assert np.all(obj['vertices'] >= -0.5) and np.all(obj['vertices'] <= 0.5), 'vertices out of range'
        return dump

    def pbr_voxelize(
        self,
        mesh: Optional[trimesh.Trimesh] = None,
        pbr_dump: Optional[dict] = None,
        pbr_dump_path: Optional[str] = None,
        resolution: int = 1024,
        # The pretrained tex_slat_encoder in TRELLIS.2-4B is the 6-channel VAE
        # (base_color + metallic + roughness + alpha = 3+1+1+1 = 6). The
        # 9-channel variant (with `normal`) is a separately-trained ckpt
        # (tex_vae_9ch_normal_*) and requires that attrs include 'normal'.
        attrs: Tuple[str, ...] = ('base_color', 'metallic', 'roughness', 'alpha'),
    ) -> SparseTensor:
        """
        Build a PBR voxel SparseTensor (V, sum(channels)) for the texture encoder.

        Exactly one of `mesh`, `pbr_dump`, `pbr_dump_path` must be provided.

        - `pbr_dump` / `pbr_dump_path`: the Blender-extracted dump from
          `data_toolkit/dump_pbr.py`. This path matches the cached dataset
          encoding bit-for-bit and is preferred whenever the dump is available.
        - `mesh`: a trimesh.Trimesh / Scene already preprocessed to lie in
          [-0.5, 0.5] (call `preprocess_mesh` first). Uses
          `o_voxel.convert.textured_mesh_to_volumetric_attr`. Output may differ
          slightly from the Blender path on assets with complex per-part
          materials.

        Args:
            mesh: Trimesh in [-0.5, 0.5].
            pbr_dump: Pre-loaded dump dict.
            pbr_dump_path: Path to a `pbr_dumps/<sha>.pickle` file.
            resolution: Voxel grid resolution.
            attrs: Channel order matching the encoder's training-time input.

        Returns:
            SparseTensor of shape (V, sum(per-attr channels)), feats in [-1, 1].
        """
        provided = sum(x is not None for x in (mesh, pbr_dump, pbr_dump_path))
        if provided != 1:
            raise ValueError("Provide exactly one of mesh, pbr_dump, or pbr_dump_path")

        if pbr_dump is None and pbr_dump_path is not None:
            with open(pbr_dump_path, 'rb') as f:
                pbr_dump = pickle.load(f)

        from neuralcarving.data import native_adapter

        if pbr_dump is not None:
            pbr_dump = self._normalize_pbr_dump(pbr_dump)
            coord, attr = o_voxel.convert.blender_dump_to_volumetric_attr(
                pbr_dump,
                grid_size=resolution,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                mip_level_offset=0,
                verbose=False,
                timing=False,
                adapter=native_adapter,
            )
        else:
            coord, attr = o_voxel.convert.textured_mesh_to_volumetric_attr(
                mesh,
                grid_size=resolution,
                aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                mip_level_offset=0,
                adapter=native_adapter,
            )

        feats = torch.cat([attr[k] for k in attrs], dim=-1) / 255.0 * 2 - 1
        coord_b = torch.cat([torch.zeros_like(coord[:, :1]), coord], dim=-1)
        return SparseTensor(feats.float(), coord_b).to(self.device)

    def encode_tex_slat(
        self,
        mesh: Optional[trimesh.Trimesh] = None,
        pbr_dump: Optional[dict] = None,
        pbr_dump_path: Optional[str] = None,
        resolution: int = 1024,
        # See `pbr_voxelize` for the 6 vs 9 channel discussion.
        attrs: Tuple[str, ...] = ('base_color', 'metallic', 'roughness', 'alpha'),
    ) -> SparseTensor:
        """
        Encode a textured mesh into the texture-SLAT latent (V, 32). Output is
        un-normalized (caller normalizes via `tex_slat_normalization` before
        passing to the sampler as `known`).
        """
        pbr_voxel = self.pbr_voxelize(
            mesh=mesh, pbr_dump=pbr_dump, pbr_dump_path=pbr_dump_path,
            resolution=resolution, attrs=attrs,
        )
        if self.low_vram:
            self.models['tex_slat_encoder'].to(self.device)
        z = self.models['tex_slat_encoder'](pbr_voxel)
        if self.low_vram:
            self.models['tex_slat_encoder'].cpu()
        return z

    def sample_tex_slat(
        self,
        cond: dict,
        flow_model,
        shape_slat: SparseTensor,
        sampler_params: dict = {},
    ) -> SparseTensor:
        """
        Sample structured latent with the given conditioning.
        
        Args:
            cond (dict): The conditioning information.
            shape_slat (SparseTensor): The structured latent for shape
            sampler_params (dict): Additional parameters for the sampler.
        """
        # Sample structured latent
        std = torch.tensor(self.shape_slat_normalization['std'])[None].to(shape_slat.device)
        mean = torch.tensor(self.shape_slat_normalization['mean'])[None].to(shape_slat.device)
        shape_slat = (shape_slat - mean) / std

        in_channels = flow_model.in_channels if isinstance(flow_model, nn.Module) else flow_model[0].in_channels
        # Noise must match the flow model's dtype, otherwise the linear layers
        # in the model raise "mat1 and mat2 must have the same dtype" because
        # torch.randn defaults to fp32 while the model is bf16.
        model_dtype = next(flow_model.parameters()).dtype
        noise = shape_slat.replace(feats=torch.randn(
            shape_slat.coords.shape[0],
            in_channels - shape_slat.feats.shape[1],
            dtype=model_dtype, device=self.device,
        ))
        sampler_params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            flow_model.to(self.device)
        slat = self.tex_slat_sampler.sample(
            flow_model,
            noise,
            concat_cond=shape_slat,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling texture SLat",
        ).samples
        if self.low_vram:
            flow_model.cpu()

        std = torch.tensor(self.tex_slat_normalization['std'])[None].to(slat.device)
        mean = torch.tensor(self.tex_slat_normalization['mean'])[None].to(slat.device)
        slat = slat * std + mean
        
        return slat

    def decode_tex_slat(
        self,
        slat: SparseTensor,
    ) -> SparseTensor:
        """
        Decode the structured latent.

        Args:
            slat (SparseTensor): The structured latent.

        Returns:
            SparseTensor: The decoded texture voxels
        """
        if self.low_vram:
            self.models['tex_slat_decoder'].to(self.device)
        ret = self.models['tex_slat_decoder'](slat) * 0.5 + 0.5
        if self.low_vram:
            self.models['tex_slat_decoder'].cpu()
        return ret

    # ──────────────────────────────────────────────────────────────────────
    # Separate normal-diffusion stage (region-edit demo v3).
    #
    # The "v4" normal-diffusion checkpoint
    # (outputs/slat_flow_normal_worldspace_v4_mixed_kink0p25) predicts a 32-ch
    # *normal* latent from (shape_slat ∥ tex_slat) as concat_cond and a single
    # cond image (a rendered or synthesized world-space normal map). The latent
    # was trained against the original 6-ch tex VAE encoder with the per-voxel
    # texture-normal padded into the *base_color* slot; at inference we decode
    # through the same 6-ch tex VAE and read slice(0, 3) as the predicted
    # world-space normal map.
    #
    # The caller is responsible for:
    #   - loading the v4 ckpt and stashing it on `self.models['normal_slat_flow_model']`
    #   - providing the three normalizations from the v4 config:
    #       self.normal_shape_slat_normalization
    #       self.normal_tex_slat_normalization
    #       self.normal_normal_slat_normalization
    # These are kept separate from the production texturing pipeline's
    # `shape_slat_normalization` / `tex_slat_normalization` because the v4 ckpt
    # was trained against slightly different normalization statistics.
    # ──────────────────────────────────────────────────────────────────────

    def sample_normal_slat(
        self,
        cond: dict,
        normal_flow_model,
        shape_slat: SparseTensor,   # raw, un-normalized
        tex_slat: SparseTensor,     # raw, un-normalized
        sampler_params: dict = {},
    ) -> SparseTensor:
        """Sample the normal latent (separate-normal-diffusion stage).

        Args:
            cond: dict with 'cond' (and optional 'neg_cond') — image tokens of
                the world-space normal cond image.
            normal_flow_model: the v4 normal diffusion denoiser
                (ElasticSLatFlowModel, in_channels=96).
            shape_slat: 32-ch SparseTensor, un-normalized.
            tex_slat: 32-ch SparseTensor at the SAME coords as shape_slat,
                un-normalized.
            sampler_params: forwarded to self.tex_slat_sampler.sample. Pass
                `known=` (z_norm_src in v4-normalized space) and `mask=` for
                RePaint-style region edits.

        Returns:
            SparseTensor of shape (V, 32) in un-normalized normal-latent space.
        """
        # Apply v4-config normalizations to the two concat inputs.
        s_std = torch.tensor(self.normal_shape_slat_normalization['std'])[None].to(shape_slat.device)
        s_mean = torch.tensor(self.normal_shape_slat_normalization['mean'])[None].to(shape_slat.device)
        shape_n = shape_slat.replace((shape_slat.feats - s_mean) / s_std)

        t_std = torch.tensor(self.normal_tex_slat_normalization['std'])[None].to(tex_slat.device)
        t_mean = torch.tensor(self.normal_tex_slat_normalization['mean'])[None].to(tex_slat.device)
        tex_n = tex_slat.replace((tex_slat.feats - t_mean) / t_std)

        # concat_cond = sparse_cat([shape, tex], dim=-1) → 64ch (matches training).
        concat = sparse_cat([shape_n, tex_n], dim=-1)

        in_channels = normal_flow_model.in_channels if isinstance(normal_flow_model, nn.Module) else normal_flow_model[0].in_channels
        model_dtype = next(normal_flow_model.parameters()).dtype
        noise = concat.replace(feats=torch.randn(
            concat.coords.shape[0],
            in_channels - concat.feats.shape[1],
            dtype=model_dtype, device=self.device,
        ))

        sampler_params = {**self.tex_slat_sampler_params, **sampler_params}
        if self.low_vram:
            normal_flow_model.to(self.device)
        slat = self.tex_slat_sampler.sample(
            normal_flow_model,
            noise,
            concat_cond=concat,
            **cond,
            **sampler_params,
            verbose=True,
            tqdm_desc="Sampling normal SLat",
        ).samples
        if self.low_vram:
            normal_flow_model.cpu()

        # Un-normalize using v4's normal-latent normalization.
        n_std = torch.tensor(self.normal_normal_slat_normalization['std'])[None].to(slat.device)
        n_mean = torch.tensor(self.normal_normal_slat_normalization['mean'])[None].to(slat.device)
        slat = slat.replace(slat.feats * n_std + n_mean)
        return slat

    def decode_normal_slat(self, slat: SparseTensor) -> SparseTensor:
        """Decode the normal latent.

        Uses the SAME 6-ch tex VAE decoder; the predicted world-space normal
        lives in the first 3 channels (slice(0, 3)). Returns the 6-ch voxel;
        the caller pulls out the normal slice.
        """
        if self.low_vram:
            self.models['tex_slat_decoder'].to(self.device)
        ret = self.models['tex_slat_decoder'](slat) * 0.5 + 0.5
        if self.low_vram:
            self.models['tex_slat_decoder'].cpu()
        return ret


    def postprocess_mesh(
        self,
        mesh: trimesh.Trimesh,
        pbr_voxel: SparseTensor,
        resolution: int = 1024,
        texture_size: int = 1024,
        swap_yz_for_glb: bool = True,
        normal_voxel: Optional[SparseTensor] = None,
    ) -> trimesh.Trimesh:
        from data_toolkit.mesh_voxel_bake import bake_mesh
        layout = {k: v for k, v in self.pbr_attr_layout.items()
                  if v.stop <= pbr_voxel.feats.shape[1]}
        # Region editing uses an explicitly unswapped frame; normals and mesh
        # then both already occupy glTF Y-up. No heuristic frame conversion.
        return bake_mesh(
            mesh, pbr_voxel.feats, pbr_voxel.coords,
            resolution=resolution, texture_size=texture_size, attr_layout=layout,
            input_frame="blender-z-up" if swap_yz_for_glb else "gltf-y-up",
            normal_field=(normal_voxel.feats, normal_voxel.coords)
                         if normal_voxel is not None else None,
        )

    @torch.no_grad()
    def run(
        self,
        mesh: trimesh.Trimesh,
        image: Image.Image,
        seed: int = 42,
        tex_slat_sampler_params: dict = {},
        preprocess_image: bool = True,
        resolution: int = 1024,
        texture_size: int = 2048,
        normal_image: Optional[Image.Image] = None,
    ) -> trimesh.Trimesh:
        """
        Run the pipeline.

        Args:
            mesh (trimesh.Trimesh): The mesh to texture.
            image (Image.Image): The image prompt.
            seed (int): The random seed.
            tex_slat_sampler_params (dict): Additional parameters for the texture latent sampler.
            preprocess_image (bool): Whether to preprocess the image.
            normal_image (Image.Image): Optional texture normal render for dual conditioning.
        """
        if preprocess_image:
            image = self.preprocess_image(image)
        mesh = self.preprocess_mesh(mesh)
        torch.manual_seed(seed)
        _normal_images = [normal_image] if normal_image is not None else None
        cond = (self.get_cond([image], 512, normal_image=_normal_images)
                if resolution == 512
                else self.get_cond([image], 1024, normal_image=_normal_images))
        shape_slat = self.encode_shape_slat(mesh, resolution)
        tex_model = self.models['tex_slat_flow_model_512'] if resolution == 512 else self.models['tex_slat_flow_model_1024']
        tex_slat = self.sample_tex_slat(
            cond, tex_model,
            shape_slat, tex_slat_sampler_params
        )
        pbr_voxel = self.decode_tex_slat(tex_slat)
        out_mesh = self.postprocess_mesh(mesh, pbr_voxel, resolution, texture_size)
        return out_mesh
