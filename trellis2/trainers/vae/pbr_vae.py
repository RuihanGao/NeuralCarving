from typing import *
import os
import copy
import functools
import numpy as np
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
import utils3d
from easydict import EasyDict as edict

from ..basic import BasicTrainer
from ...modules import sparse as sp
from ...renderers import MeshRenderer
from ...representations import Mesh, MeshWithPbrMaterial, MeshWithVoxel
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from ...utils.loss_utils import l1_loss, l2_loss, ssim, lpips


class _DatasetSubset:
    """Thin subset wrapper that preserves all attributes needed by PbrVaeTrainer."""
    def __init__(self, dataset, indices):
        self._dataset = dataset
        self._indices = list(indices)
        self.loads = [dataset.loads[i] for i in self._indices]
        self.value_range = dataset.value_range
        self.resolution = dataset.resolution
        self.layout = dataset.layout

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._dataset[self._indices[idx]]

    @property
    def with_mesh(self):
        return self._dataset.with_mesh

    @with_mesh.setter
    def with_mesh(self, value):
        self._dataset.with_mesh = value

    def collate_fn(self, batch, split_size=None):
        return self._dataset.__class__.collate_fn(batch, split_size=split_size)

    def visualize_sample(self, x, cameras=None):
        return self._dataset.visualize_sample(x, cameras=cameras)

    def sample_cameras(self):
        return self._dataset.sample_cameras()


class PbrVaeTrainer(BasicTrainer):
    """
    Trainer for PBR attributes VAE
    
    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
        fp16_mode (str): FP16 mode.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.
        
        loss_type (str): Loss type.
        lambda_kl (float): KL loss weight.
        lambda_ssim (float): SSIM loss weight.
        lambda_lpips (float): LPIPS loss weight.
    """
    
    def __init__(
        self,
        *args,
        loss_type: str = 'l1',
        lambda_kl: float = 1e-6,
        lambda_ssim: float = 0.2,
        lambda_lpips: float = 0.2,
        lambda_render: float = 1.0,
        render_resolution: float = 1024,
        camera_randomization_config: dict = {
            'radius_range': [2, 100],
        },
        val_fraction: float = 0.05,
        **kwargs
    ):
        self._val_fraction = val_fraction
        super().__init__(*args, **kwargs)
        self.loss_type = loss_type
        self.lambda_kl = lambda_kl
        self.lambda_ssim = lambda_ssim
        self.lambda_lpips = lambda_lpips
        self.lambda_render = lambda_render
        self.camera_randomization_config = camera_randomization_config

        self.renderer = MeshRenderer({'near': 1, 'far': 3, 'resolution': render_resolution}, device=self.device)
        
    def prepare_dataloader(self, train_split_file=None, val_split_file=None, **kwargs):
        """
        Prepare dataloader. Splits dataset into train/val subsets.

        If train_split_file and val_split_file are provided (one sha256 per line),
        they are used for the split. Otherwise falls back to a random val_fraction split.
        """
        if train_split_file is not None and val_split_file is not None:
            sha256_to_idx = {sha256: i for i, (_, sha256) in enumerate(self.dataset.instances)}
            with open(train_split_file) as f:
                train_sha = [l.strip() for l in f if l.strip()]
            with open(val_split_file) as f:
                val_sha = [l.strip() for l in f if l.strip()]
            train_indices = [sha256_to_idx[s] for s in train_sha if s in sha256_to_idx]
            val_indices = [sha256_to_idx[s] for s in val_sha if s in sha256_to_idx]
            if self.is_master:
                print(f'\nLoaded split files: {len(train_indices)} train, {len(val_indices)} val')
        else:
            n = len(self.dataset)
            n_val = max(1, int(n * self._val_fraction))
            rng = np.random.default_rng(seed=42)
            indices = rng.permutation(n).tolist()
            train_indices = indices[n_val:]
            val_indices = indices[:n_val]

        self.train_dataset = _DatasetSubset(self.dataset, train_indices)
        self.val_dataset = _DatasetSubset(self.dataset, val_indices)

        self.data_sampler = BalancedResumableSampler(
            self.train_dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=min(4, int(np.ceil(os.cpu_count() / torch.cuda.device_count()))),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(self.train_dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)
        
    def _randomize_camera(self, num_samples: int):
        # sample radius and fov
        r_min, r_max = self.camera_randomization_config['radius_range']
        k_min = 1 / r_max**2
        k_max = 1 / r_min**2
        ks = torch.rand(num_samples, device=self.device) * (k_max - k_min) + k_min
        radius = 1 / torch.sqrt(ks)
        fov = 2 * torch.arcsin(0.5 / radius)
        origin = radius.unsqueeze(-1) * F.normalize(torch.randn(num_samples, 3, device=self.device), dim=-1)
        
        # build camera
        extrinsics = utils3d.torch.extrinsics_look_at(origin, torch.zeros_like(origin), torch.tensor([0, 0, 1], dtype=torch.float32, device=self.device))
        intrinsics = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        near = [np.random.uniform(r - 1, r) for r in radius.tolist()]
        
        return {
            'extrinsics': extrinsics,
            'intrinsics': intrinsics,
            'near': near,
        }
        
    def _render_batch(self, reps: List[Mesh], extrinsics: torch.Tensor, intrinsics: torch.Tensor, near: List,
        ) -> Dict[str, torch.Tensor]:
        """
        Render a batch of representations.

        Args:
            reps: The dictionary of lists of representations.
            extrinsics: The [N x 4 x 4] tensor of extrinsics.
            intrinsics: The [N x 3 x 3] tensor of intrinsics.
            
        Returns: 
            a dict with
                base_color : [N x 3 x H x W] tensor of base color.
                metallic : [N x 1 x H x W] tensor of metallic.
                roughness : [N x 1 x H x W] tensor of roughness.
                alpha : [N x 1 x H x W] tensor of alpha.
        """
        ret = {k : [] for k in ['base_color', 'metallic', 'roughness', 'alpha']}
        for i, rep in enumerate(reps):
            self.renderer.rendering_options['near'] = near[i]
            self.renderer.rendering_options['far'] = near[i] + 2
            out_dict = self.renderer.render(rep, extrinsics[i], intrinsics[i], return_types=['attr'])
            for k in out_dict:
                ret[k].append(out_dict[k])
        for k in ret:
            ret[k] = torch.stack(ret[k])
        return ret
    
    def training_losses(
        self,
        x: sp.SparseTensor,
        mesh: List[MeshWithPbrMaterial] = None,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses.

        Args:
            x (SparseTensor): Input sparse tensor for pbr materials.
            mesh (List[MeshWithPbrMaterial]): The list of meshes with PBR materials.

        Returns:
            a dict with the key "loss" containing a scalar tensor.
            may also contain other keys for different terms.

        """
        z, mean, logvar = self.training_models['encoder'](x, sample_posterior=True, return_raw=True)
        y = self.training_models['decoder'](z)
        
        terms = edict(loss = 0.0)
        
        # direct regression
        layout = self.dataset.layout
        if self.loss_type == 'l1':
            terms["l1"] = l1_loss(x.feats, y.feats)
            terms["loss"] = terms["loss"] + terms["l1"]
            # per-channel breakdown
            if 'base_color' in layout:
                terms["l1/base_color"] = l1_loss(x.feats[:, layout['base_color']], y.feats[:, layout['base_color']])
            if all(k in layout for k in ('metallic', 'roughness', 'alpha')):
                xmra = torch.cat([x.feats[:, layout['metallic']], x.feats[:, layout['roughness']], x.feats[:, layout['alpha']]], dim=1)
                ymra = torch.cat([y.feats[:, layout['metallic']], y.feats[:, layout['roughness']], y.feats[:, layout['alpha']]], dim=1)
                terms["l1/mra"] = l1_loss(xmra, ymra)
            if 'normal' in layout:
                terms["l1/normal"] = l1_loss(x.feats[:, layout['normal']], y.feats[:, layout['normal']])
        elif self.loss_type == 'l2':
            terms["l2"] = l2_loss(x.feats, y.feats)
            terms["loss"] = terms["loss"] + terms["l2"]
        else:
            raise ValueError(f'Invalid loss type {self.loss_type}')
        
        # rendering loss
        if self.lambda_render != 0.0:
            recon = [MeshWithVoxel(
                m.vertices,
                m.faces,
                [-0.5, -0.5, -0.5],
                1 / self.dataset.resolution,
                v.coords[:, 1:],
                v.feats * 0.5 + 0.5,
                torch.Size([*v.shape, *v.spatial_shape]),
                layout={
                    'base_color': slice(0, 3),
                    'metallic': slice(3, 4),
                    'roughness': slice(4, 5),
                    'alpha': slice(5, 6),
                    'normal': slice(6, 9),
                }
            ) for m, v in zip(mesh, y)]
            cameras = self._randomize_camera(len(mesh))
            gt_renders = self._render_batch(mesh, **cameras)
            pred_renders = self._render_batch(recon, **cameras)
            gt_base_color = gt_renders['base_color']
            pred_base_color = pred_renders['base_color']
            gt_mra = torch.cat([gt_renders['metallic'], gt_renders['roughness'], gt_renders['alpha']], dim=1)
            pred_mra = torch.cat([pred_renders['metallic'], pred_renders['roughness'], pred_renders['alpha']], dim=1)
            terms['render/base_color/ssim'] = 1 - ssim(pred_base_color, gt_base_color)
            terms['render/base_color/lpips'] = lpips(pred_base_color, gt_base_color)
            terms['render/mra/ssim'] = 1 - ssim(pred_mra, gt_mra)
            terms['render/mra/lpips'] = lpips(pred_mra, gt_mra)
            terms['loss'] = terms['loss'] + \
                            self.lambda_render * (self.lambda_ssim * terms['render/base_color/ssim'] + self.lambda_lpips * terms['render/base_color/lpips'] + \
                                                self.lambda_ssim * terms['render/mra/ssim'] + self.lambda_lpips * terms['render/mra/lpips'])
            
        # KL regularization
        terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
        terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]
            
        return terms, {}
    
    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        dataset_copy = copy.deepcopy(self.dataset)
        dataset_copy.with_mesh = False
        dataloader = DataLoader(
            dataset_copy,
            batch_size=batch_size,
            shuffle=True,
            num_workers=0,
            collate_fn=dataset_copy.collate_fn if hasattr(dataset_copy, 'collate_fn') else None,
        )

        # inference — collect gt and pred SparseTensors
        gt_xs = []
        pred_ys = []
        self.models['encoder'].eval()
        self.models['decoder'].eval()
        data_iter = iter(dataloader)
        for i in range(0, num_samples, batch_size):
            batch = min(batch_size, num_samples - i)
            data = next(data_iter)
            args = {k: v[:batch] for k, v in data.items()}
            args = recursive_to_device(args, self.device)
            z = self.models['encoder'](args['x'])
            y = self.models['decoder'](z)
            gt_xs.append(args['x'])
            pred_ys.append(y)
        self.models['encoder'].train()
        self.models['decoder'].train()

        # Voxel-based visualization for all layout channels
        gt_x_all = sp.sparse_cat(gt_xs, dim=0)
        pred_y_all = sp.sparse_cat(pred_ys, dim=0)
        cameras = dataset_copy.sample_cameras()
        gt_imgs = dataset_copy.visualize_sample(gt_x_all, cameras=cameras)
        pred_imgs = dataset_copy.visualize_sample(pred_y_all, cameras=cameras)

        # feats are in [-1, 1]; visualize_sample passes them directly as colors
        sample_dict = {}
        if 'base_color' in gt_imgs:
            sample_dict['gt_base_color'] = {'value': gt_imgs['base_color'], 'type': 'image'}
            sample_dict['pred_base_color'] = {'value': pred_imgs['base_color'], 'type': 'image'}
        if all(k in gt_imgs for k in ('metallic', 'roughness', 'alpha')):
            # each is [N,3,H,W] (grayscale expanded); pack into R=M, G=R, B=A
            sample_dict['gt_mra'] = {'value': torch.stack([gt_imgs['metallic'][:, 0], gt_imgs['roughness'][:, 0], gt_imgs['alpha'][:, 0]], dim=1), 'type': 'image'}
            sample_dict['pred_mra'] = {'value': torch.stack([pred_imgs['metallic'][:, 0], pred_imgs['roughness'][:, 0], pred_imgs['alpha'][:, 0]], dim=1), 'type': 'image'}
        if 'normal' in gt_imgs:
            sample_dict['gt_normal'] = {'value': gt_imgs['normal'], 'type': 'image'}
            sample_dict['pred_normal'] = {'value': pred_imgs['normal'], 'type': 'image'}

        return sample_dict

    @torch.no_grad()
    def run_eval(self, max_val_batches: int = 50):
        """
        Compute validation losses (distributed across all ranks) and visualize
        samples on the master. Each rank evaluates its own shard of the val set;
        loss tensors are all-reduced before logging.

        Args:
            max_val_batches: max batches *per rank* to cap wall time.
        """
        if self.is_master:
            print(f'\nValidation at step {self.step}...', end='', flush=True)

        # All ranks build their shard of the val dataloader
        val_copy = copy.deepcopy(self.val_dataset)
        val_copy.with_mesh = False
        if self.world_size > 1:
            from torch.utils.data import DistributedSampler
            sampler = DistributedSampler(val_copy, num_replicas=self.world_size,
                                         rank=self.rank, shuffle=True, drop_last=False)
        else:
            sampler = None
        val_loader = DataLoader(
            val_copy,
            batch_size=self.snapshot_batch_size,
            sampler=sampler,
            shuffle=(sampler is None),
            num_workers=0,
            collate_fn=val_copy.collate_fn if hasattr(val_copy, 'collate_fn') else None,
        )

        # Use unwrapped models to avoid DDP sync during eval forward passes
        self.models['encoder'].eval()
        self.models['decoder'].eval()

        loss_sums = {}
        n = 0
        vis_gt_x = None
        vis_pred_y = None
        for batch_idx, data in enumerate(val_loader):
            if batch_idx >= max_val_batches:
                break
            data = recursive_to_device(data, self.device)
            # forward through unwrapped models
            z, mean, logvar = self.models['encoder'](data['x'], sample_posterior=True, return_raw=True)
            y = self.models['decoder'](z)
            bs = data['x'].shape[0]
            # compute per-channel L1 and KL locally
            layout = self.dataset.layout
            terms = {}
            terms['l1'] = l1_loss(data['x'].feats, y.feats).item()
            if 'base_color' in layout:
                terms['l1/base_color'] = l1_loss(data['x'].feats[:, layout['base_color']], y.feats[:, layout['base_color']]).item()
            if all(k in layout for k in ('metallic', 'roughness', 'alpha')):
                xmra = torch.cat([data['x'].feats[:, layout['metallic']], data['x'].feats[:, layout['roughness']], data['x'].feats[:, layout['alpha']]], dim=1)
                ymra = torch.cat([y.feats[:, layout['metallic']], y.feats[:, layout['roughness']], y.feats[:, layout['alpha']]], dim=1)
                terms['l1/mra'] = l1_loss(xmra, ymra).item()
            if 'normal' in layout:
                terms['l1/normal'] = l1_loss(data['x'].feats[:, layout['normal']], y.feats[:, layout['normal']]).item()
            terms['kl'] = (0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)).item()
            for k, v in terms.items():
                loss_sums[k] = loss_sums.get(k, 0.0) + v * bs
            n += bs
            if batch_idx == 0 and self.is_master:
                vis_gt_x = data['x']
                vis_pred_y = y

        self.models['encoder'].train()
        self.models['decoder'].train()

        # All-reduce loss sums and sample counts across ranks
        all_keys = sorted(loss_sums.keys())
        vals = torch.tensor([loss_sums.get(k, 0.0) for k in all_keys] + [float(n)],
                             dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(vals, op=dist.ReduceOp.SUM)
        total_n = vals[-1].item()
        aggregated = {k: vals[i].item() / total_n for i, k in enumerate(all_keys)}

        # Master logs scalars and saves visualizations
        if self.is_master:
            self.log_scalars({f'val/loss/{k}': v for k, v in aggregated.items()})

            if vis_gt_x is not None:
                cameras = val_copy.sample_cameras()
                gt_imgs = val_copy.visualize_sample(vis_gt_x, cameras=cameras)
                pred_imgs = val_copy.visualize_sample(vis_pred_y, cameras=cameras)

                from torchvision import utils as tv_utils
                import wandb as _wandb_local
                suffix = f'val_step{self.step:07d}'
                os.makedirs(os.path.join(self.output_dir, 'samples', suffix), exist_ok=True)
                nrow = max(1, int(np.sqrt(vis_gt_x.shape[0])))
                wandb_log = {}
                for tag, imgs in [('val_gt', gt_imgs), ('val_pred', pred_imgs)]:
                    for ch_name, img_tensor in imgs.items():
                        key = f'{tag}_{ch_name}'
                        tv_utils.save_image(
                            img_tensor,
                            os.path.join(self.output_dir, 'samples', suffix, f'{key}_{suffix}.jpg'),
                            nrow=nrow, normalize=True, value_range=self.dataset.value_range,
                        )
                        if self.use_wandb:
                            grid = tv_utils.make_grid(img_tensor, nrow=nrow, normalize=True,
                                                      value_range=self.dataset.value_range)
                            wandb_log[key] = _wandb_local.Image(grid.permute(1, 2, 0).clamp(0, 1).cpu().numpy())
                if self.use_wandb and wandb_log:
                    _wandb_local.log(wandb_log, step=self.step)

            print(' Done.')

        if self.world_size > 1:
            dist.barrier()
