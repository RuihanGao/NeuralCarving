from typing import *
import os
import copy
import functools
import torch
import torch.nn.functional as F
import torch.distributed as dist
from torch.utils.data import DataLoader
import numpy as np
from easydict import EasyDict as edict

from ...modules import sparse as sp
from ...utils.general_utils import dict_reduce
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from .flow_matching import FlowMatchingTrainer
from .mixins.classifier_free_guidance import ClassifierFreeGuidanceMixin
from .mixins.text_conditioned import TextConditionedMixin
from .mixins.image_conditioned import ImageConditionedMixin, MultiImageConditionedMixin


class SparseDatasetSubset:
    """Thin index-based subset of a sparse dataset. Delegates all calls to the parent."""
    def __init__(self, dataset, indices):
        self._dataset = dataset
        self._indices = list(indices)

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, idx):
        return self._dataset[self._indices[idx]]

    def collate_fn(self, batch, **kwargs):
        return self._dataset.collate_fn(batch, **kwargs)

    @property
    def loads(self):
        base = self._dataset.loads
        return [base[i] for i in self._indices]


class SparseFlowMatchingTrainer(FlowMatchingTrainer):
    """
    Trainer for sparse diffusion model with flow matching objective.
    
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

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
    """
    
    def prepare_dataloader(self, train_split_file=None, val_split_file=None, **kwargs):
        """
        Prepare dataloader. Optionally splits dataset into train/val subsets.

        If train_split_file and val_split_file are provided (one sha256 per line),
        a val_dataloader is built for evaluation. Otherwise the full dataset is used
        for training with no held-out eval set.
        """
        if train_split_file is not None and val_split_file is not None:
            sha256_to_idx = {sha256: i for i, (_, sha256) in enumerate(self.dataset.instances)}
            with open(train_split_file) as f:
                train_sha = [l.strip() for l in f if l.strip()]
            with open(val_split_file) as f:
                val_sha = [l.strip() for l in f if l.strip()]
            train_indices = [sha256_to_idx[s] for s in train_sha if s in sha256_to_idx]
            val_indices   = [sha256_to_idx[s] for s in val_sha   if s in sha256_to_idx]
            if self.is_master:
                print(f'\nLoaded split files: {len(train_indices)} train, {len(val_indices)} val')
            self.train_dataset = SparseDatasetSubset(self.dataset, train_indices)
            self.val_dataset   = SparseDatasetSubset(self.dataset, val_indices)
        else:
            self.train_dataset = self.dataset
            self.val_dataset   = None

        self.data_sampler = BalancedResumableSampler(
            self.train_dataset,
            shuffle=True,
            batch_size=self.batch_size_per_gpu,
        )
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.batch_size_per_gpu,
            num_workers=int(np.ceil(os.cpu_count() / torch.cuda.device_count())),
            pin_memory=True,
            drop_last=True,
            persistent_workers=True,
            collate_fn=functools.partial(self.train_dataset.collate_fn, split_size=self.batch_split),
            sampler=self.data_sampler,
        )
        self.data_iterator = cycle(self.dataloader)

        if self.val_dataset is not None:
            self.val_dataloader = DataLoader(
                self.val_dataset,
                batch_size=self.batch_size_per_gpu,
                num_workers=int(np.ceil(os.cpu_count() / torch.cuda.device_count())),
                pin_memory=True,
                drop_last=False,
                persistent_workers=True,
                # split_size=None: collate_fn returns a single dict, not a list
                collate_fn=functools.partial(self.val_dataset.collate_fn, split_size=None),
            )
        else:
            self.val_dataloader = None
        self._val_batches_cache = None

    @torch.no_grad()
    def run_eval(self):
        """Compute flow-matching velocity MSE on the held-out val set with a
        fixed timestep grid and fixed noise / cond-view selection.

        Logs:
            val/mse           — mean velocity MSE across all 10 fixed timesteps
            val/bin_{0..9}/mse — per-bin MSE (bin midpoints t=0.05..0.95)

        Per-bin tags align 1:1 with the training-time loss/bin_X/mse, so a
        side-by-side plot directly shows which timesteps drive overfitting.

        The original eval drew a single random (t, noise) per call; that
        per-call randomness dominated step-to-step changes and made the
        curve unreadable. CFG dropout is disabled here (p_uncond=0) so the
        metric reflects conditional prediction quality only.

        Val batches are materialized once on first call and cached on CPU.
        After that, every eval is zero-IO and the dataset's random per-call
        cond-view selection is naturally locked.
        """
        if self.val_dataloader is None:
            return

        for model in self.models.values():
            model.eval()

        # Materialize val data once. Parallel I/O via the existing workers
        # populates the cache fast; subsequent eval calls reuse it directly,
        # avoiding both repeated I/O and per-call view-selection randomness.
        if self._val_batches_cache is None:
            if self.is_master:
                print('  [eval] caching val batches (one-time)…', flush=True)
            self._val_batches_cache = list(self.val_dataloader)

        # Fixed eval setup — reproducible across training steps
        eval_seed = 42
        val_t_grid = torch.tensor(
            np.linspace(0.05, 0.95, 10),    # midpoints of the 10 training-time bins
            device=self.device, dtype=torch.float32,
        )
        n_bins = len(val_t_grid)
        noise_gen = torch.Generator(device=self.device).manual_seed(eval_seed)

        # Suppress CFG conditioning dropout for eval (only present on CFG mixin)
        saved_p_uncond = getattr(self, 'p_uncond', None)
        if saved_p_uncond is not None:
            self.p_uncond = 0.0

        bin_sum   = torch.zeros(n_bins, device=self.device, dtype=torch.float64)
        bin_count = torch.zeros(n_bins, device=self.device, dtype=torch.float64)

        for data in self._val_batches_cache:
            data = recursive_to_device(data, self.device)
            x_0 = data['x_0']
            cond_kwargs = {k: v for k, v in data.items() if k != 'x_0'}
            cond_in = cond_kwargs.pop('cond', None)
            with self.amp_context():
                cond = self.get_cond(cond_in, **cond_kwargs)
            B = x_0.shape[0]
            for j in range(n_bins):
                t = val_t_grid[j].expand(B)
                noise_feats = torch.randn(
                    x_0.feats.shape, generator=noise_gen,
                    device=x_0.feats.device, dtype=x_0.feats.dtype,
                )
                noise = x_0.replace(noise_feats)
                x_t = self.diffuse(x_0, t, noise=noise)
                with self.amp_context():
                    pred = self.training_models['denoiser'](x_t, t * 1000, cond, **cond_kwargs)
                target = self.get_v(x_0, noise, t)
                mse = F.mse_loss(pred.feats, target.feats)
                bin_sum[j]   += mse.double() * B
                bin_count[j] += float(B)

        if saved_p_uncond is not None:
            self.p_uncond = saved_p_uncond
        for model in self.models.values():
            model.train()

        if self.world_size > 1:
            dist.all_reduce(bin_sum,   op=dist.ReduceOp.SUM)
            dist.all_reduce(bin_count, op=dist.ReduceOp.SUM)

        per_bin = (bin_sum / bin_count.clamp(min=1)).cpu().numpy()
        val_mse = float(per_bin.mean())

        log_dict = {'val/mse': val_mse}
        for j in range(n_bins):
            log_dict[f'val/bin_{j}/mse'] = float(per_bin[j])
        self.log_scalars(log_dict)
        if self.is_master:
            bin_str = ' '.join(f'b{j}={per_bin[j]:.3f}' for j in range(n_bins))
            print(f'  [eval] val/mse = {val_mse:.6f}  |  {bin_str}')

        # Save eval visualization samples.
        # num_samples must be passed explicitly: snapshot() splits it across ranks
        # and run_snapshot accumulates the per-rank share on GPU, so leaving the
        # 64 default makes per-rank snapshot memory scale as 1/world_size and OOMs
        # the 9-ch model at 4 GPUs (job 43068999) -- after the init snapshot had
        # already succeeded at the configured count, which made it look unrelated.
        self.snapshot(suffix=f'eval_step{self.step:07d}',
                      num_samples=self.snapshot_num_samples,
                      batch_size=self.snapshot_batch_size)

    def training_losses(
        self,
        x_0: sp.SparseTensor,
        cond=None,
        **kwargs
    ) -> Tuple[Dict, Dict]:
        """
        Compute training losses for a single timestep.

        Args:
            x_0: The [N x ... x C] sparse tensor of the inputs.
            cond: The [N x ...] tensor of additional conditions.
            kwargs: Additional arguments to pass to the backbone.

        Returns:
            a dict with the key "loss" containing a tensor of shape [N].
            may also contain other keys for different terms.
        """
        noise = x_0.replace(torch.randn_like(x_0.feats))
        t = self.sample_t(x_0.shape[0]).to(x_0.device).float()
        x_t = self.diffuse(x_0, t, noise=noise)
        cond = self.get_cond(cond, **kwargs)
        
        pred = self.training_models['denoiser'](x_t, t * 1000, cond, **kwargs)
        assert pred.shape == noise.shape == x_0.shape
        target = self.get_v(x_0, noise, t)
        terms = edict()
        terms["mse"] = F.mse_loss(pred.feats, target.feats)
        terms["loss"] = terms["mse"]

        # log loss with time bins
        mse_per_instance = np.array([
            F.mse_loss(pred.feats[x_0.layout[i]], target.feats[x_0.layout[i]]).item()
            for i in range(x_0.shape[0])
        ])
        time_bin = np.digitize(t.cpu().numpy(), np.linspace(0, 1, 11)) - 1
        for i in range(10):
            if (time_bin == i).sum() != 0:
                terms[f"bin_{i}"] = {"mse": mse_per_instance[time_bin == i].mean()}

        return terms, {}
    
    @torch.no_grad()
    def run_snapshot(
        self,
        num_samples: int,
        batch_size: int,
        verbose: bool = False,
    ) -> Dict:
        # Prefer val set for snapshots so we visualise held-out samples
        snapshot_dataset = getattr(self, 'val_dataset', None) or self.dataset
        dataloader = DataLoader(
            snapshot_dataset,
            batch_size=num_samples,
            shuffle=True,
            num_workers=0,
            collate_fn=snapshot_dataset.collate_fn if hasattr(snapshot_dataset, 'collate_fn') else None,
        )
        data = next(iter(dataloader))

        # inference
        sampler = self.get_sampler()
        sample = []
        cond_vis = []
        for i in range(0, num_samples, batch_size):
            batch_data = {k: v[i:i+batch_size] for k, v in data.items()}
            batch_data = recursive_to_device(batch_data, 'cuda')
            noise = batch_data['x_0'].replace(torch.randn_like(batch_data['x_0'].feats))
            cond_vis.append(self.vis_cond(**batch_data))
            del batch_data['x_0']
            args = self.get_inference_cond(**batch_data)
            res = sampler.sample(
                self.models['denoiser'],
                noise=noise,
                **args,
                steps=12, guidance_strength=3.0, verbose=verbose,
            )
            sample.append(res.samples)
        sample = sp.sparse_cat(sample)
        
        sample_gt = {k: v for k, v in data.items()}
        sample = {k: v if k != 'x_0' else sample for k, v in data.items()}
        sample_dict = {
            'sample_gt': {'value': sample_gt, 'type': 'sample'},
            'sample': {'value': sample, 'type': 'sample'},
        }
        sample_dict.update(dict_reduce(cond_vis, None, {
            'value': lambda x: torch.cat(x, dim=0),
            'type': lambda x: x[0],
        }))
        
        return sample_dict


class SparseFlowMatchingCFGTrainer(ClassifierFreeGuidanceMixin, SparseFlowMatchingTrainer):
    """
    Trainer for sparse diffusion model with flow matching objective and classifier-free guidance.
    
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

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
    """
    pass


class TextConditionedSparseFlowMatchingCFGTrainer(TextConditionedMixin, SparseFlowMatchingCFGTrainer):
    """
    Trainer for sparse text-conditioned diffusion model with flow matching objective and classifier-free guidance.
    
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

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
        text_cond_model(str): Text conditioning model.
    """
    pass


class ImageConditionedSparseFlowMatchingCFGTrainer(ImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """
    Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance.
    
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

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
        image_cond_model (str): Image conditioning model.
    """
    pass


class MultiImageConditionedSparseFlowMatchingCFGTrainer(MultiImageConditionedMixin, SparseFlowMatchingCFGTrainer):
    """
    Trainer for sparse image-conditioned diffusion model with flow matching objective and classifier-free guidance.
    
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

        t_schedule (dict): Time schedule for flow matching.
        sigma_min (float): Minimum noise level.
        p_uncond (float): Probability of dropping conditions.
        image_cond_model (str): Image conditioning model.
    """
    pass
