"""Fresh-weight camera-only V2, sharing the V1 objective and renderer.

Not registered as a general trainer: the scoped V2 worker must explicitly load
this class after the full immutable launch contract and G0 gates pass.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch
import torch.distributed as dist

from .normal_vae import NormalVaeTrainer, objective
from tools.train.normal_vae_v1_data import read, save, sha
from tools.train.normal_vae_v2_camera import CameraStream
from tools.train.normal_vae_v2_render import select_camera


class NormalVaeV2Trainer(NormalVaeTrainer):
    def __init__(self, *args, closeup_camera, **kwargs):
        super().__init__(*args, **kwargs)
        self.camera_stream = CameraStream(self.rank, closeup_camera)
        self.camera_counts = dict(requested=0, realized=0, exposures=0)
        self.observed_terms = []
        self.phase_events = []

    def record_memory(self, phase, **kwargs):
        if hasattr(self, 'phase_events') and self.step % 250 == 0:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            self.phase_events.append((phase, event, time.perf_counter()))
        return super().record_memory(phase, **kwargs)

    def training_losses(self, x, mesh, uid=None, **kwargs):
        self.memory_microbatch += 1
        self.record_memory('encoder_begin', uids=uid, active_voxels=len(x.coords))
        z, mean, logvar = self.training_models['encoder'](x, sample_posterior=True, return_raw=True)
        self.record_memory('encoder_end', latent_tokens=len(z.coords))
        if z.feats.shape[1] != 32 or torch.any(z.coords[:, 1:] < 0) or torch.any(z.coords[:, 1:] >= 64):
            raise ValueError('incorrect 64-grid/32-channel latent')
        self.record_memory('decoder_begin')
        y = self.training_models['decoder'](z)
        self.record_memory('decoder_end')
        if not torch.equal(x.coords, y.coords) or y.feats.shape != x.feats.shape:
            raise ValueError('decoder changed fixed sparse support/order')
        # This call and its global RNG draws are exactly the original branch.
        cameras = self._randomize_camera(len(mesh))
        source, predicted = [], []
        for i, (m, v) in enumerate(zip(mesh, y)):
            start = time.perf_counter()
            k, metadata = select_camera(self.renderer, m, v.coords, v.feats,
                cameras['extrinsics'][i], cameras['intrinsics'][i], cameras['near'][i], self.camera_stream)
            metadata['camera_selection_wall_seconds'] = time.perf_counter()-start
            r = self.renderer.render_pair(m, v.coords, v.feats, cameras['extrinsics'][i], k, cameras['near'][i])
            if not torch.isfinite(r['source']).all() or not torch.isfinite(r['predicted']).all():
                raise FloatingPointError('nonfinite training normal image')
            metadata.update(uid=uid[i], rank=self.rank, step_before_update=self.step,
                            attempt=self.memory_attempt, microbatch=self.memory_microbatch,
                            foreground_fraction=float(r['mask'].float().mean()),
                            support_fraction=float((r['support'] > .5).float().mean()),
                            posterior='stochastic-training')
            self.camera_counts['exposures'] += 1
            self.camera_counts['requested'] += int(metadata['requested_patch'])
            self.camera_counts['realized'] += int(metadata['realized_patch'])
            with (Path(self.output_dir)/f'camera_rank{self.rank}.jsonl').open('a') as stream:
                stream.write(json.dumps(metadata)+'\n')
            # Bounded actual training images, including their exact cameras.
            if self.memory_microbatch == 1 and (self.step < 2 or self.step % 250 == 0):
                folder = Path(self.output_dir)/'training_samples'
                folder.mkdir(exist_ok=True)
                stem = f'rank{self.rank}_step{self.step:07d}_attempt{self.memory_attempt:07d}'
                np.savez_compressed(folder/(stem+'.npz'),
                    source=r['source'].detach().cpu().numpy(),
                    predicted=r['predicted'].detach().cpu().numpy(), mask=r['mask'].cpu().numpy())
                from tools.train.normal_vae_v2_observe import observe
                _, footprint = observe(self.renderer, m, cameras['extrinsics'][i], k, cameras['near'][i])
                metadata['surface_observation'] = footprint
                save(folder/(stem+'.json'), metadata)
            source.append(r['source'])
            predicted.append(r['predicted'])
        terms = objective(x.feats.float(), y.feats.float(), mean, logvar,
                          torch.cat(source), torch.cat(predicted))
        channels = (x.feats.detach().float()-y.feats.detach().float()).abs().mean(dim=0)
        self.observed_terms.append(torch.stack([v.detach().float() for v in terms.values()]+list(channels)))
        self.term_names = list(terms)+[f'voxel_channel_{i}' for i in range(6)]
        self.record_memory('loss_ready')
        if self.memory_profile:
            terms['loss'].register_hook(lambda grad: self.record_memory('backward_begin'))
        self.last_latent = dict(active_voxel_count=len(x.coords), latent_token_count=len(z.coords),
                                forward_peak_memory=torch.cuda.max_memory_allocated())
        return terms, self.last_latent

    def optimize(self, data):
        self.observed_terms = []
        self.phase_events = []
        result = super().optimize(data)
        if len(self.phase_events) > 1:
            torch.cuda.synchronize()
            spans = [dict(start=a[0], end=b[0], cuda_ms=a[1].elapsed_time(b[1]), wall_seconds=b[2]-a[2])
                     for a,b in zip(self.phase_events,self.phase_events[1:])]
            with (Path(self.output_dir)/f'timing_rank{self.rank}.jsonl').open('a') as stream:
                stream.write(json.dumps(dict(step=self.step, spans=spans, scope='ordered phase intervals; forward gaps include observation overhead'))+'\n')
        # Observation only: reduction happens after backward/optimizer; it cannot
        # replace or rescale any gradient or objective in the optimization graph.
        values = torch.stack(self.observed_terms).mean(dim=0)
        counts = torch.tensor(list(self.camera_counts.values()), dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(values)
            values /= self.world_size
            dist.all_reduce(counts)
        if self.is_master:
            raw = dict(zip(self.term_names, values.cpu().tolist()))
            weighted = {name: raw[name]*weight for name, weight in
                        [('voxel_l1', 1.), ('kl', 1e-6), ('render_l1', 1.),
                         ('render_ssim', .2), ('render_lpips', .2)]}
            counters = dict(zip(self.camera_counts, counts.cpu().tolist()))
            row = dict(step=self.step, updated=result['updated'], raw=raw, weighted=weighted,
                       camera_cumulative=counters, scope='all-rank microbatch means; stochastic posterior')
            with (Path(self.output_dir)/'all_rank_metrics.jsonl').open('a') as stream:
                stream.write(json.dumps(row)+'\n')
            if self.use_wandb and result['updated'] and self.step % self.log_every == 0:
                import wandb
                wandb.log({**{'all_rank/'+k: v for k, v in raw.items()},
                           'camera/requested_fraction': counters['requested']/counters['exposures'],
                           'camera/realized_fraction': counters['realized']/counters['exposures']}, step=self.step)
        self.observed_terms = []
        return result

    def save_checkpoint(self):
        super().save_checkpoint()
        state = dict(camera_rng=self.camera_stream.state_dict(), camera_counts=self.camera_counts,
                     memory_attempt=self.memory_attempt)
        ranks = [None]*self.world_size
        if self.world_size > 1:
            dist.all_gather_object(ranks, state)
        else:
            ranks = [state]
        if self.is_master:
            path = Path(self.output_dir)/'checkpoints'/f'step{self.step:07d}.pt'
            save(path.parent/'camera_rng'/(path.stem+'.json'), dict(identity=self.experiment_identity,
                 checkpoint_sha256=read(path.with_suffix('.json'))['sha256'], ranks=ranks))
        if self.world_size > 1:
            dist.barrier()

    def restore_checkpoint(self, path):
        path = Path(path)
        sidecar = read(path.parent/'camera_rng'/(path.stem+'.json'))
        if (sidecar['identity'] != self.experiment_identity or
                sidecar['checkpoint_sha256'] != sha(path) or len(sidecar['ranks']) != self.world_size):
            raise ValueError('V2 camera state/checkpoint identity mismatch')
        super().restore_checkpoint(path)
        state = sidecar['ranks'][self.rank]
        self.camera_stream.load_state_dict(state['camera_rng'])
        self.camera_counts = state['camera_counts']
        self.memory_attempt = state['memory_attempt']
