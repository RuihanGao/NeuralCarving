"""V2 normal DiT: fixed504 validation, measured updates and hashed save/restore."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .synthetic_perturbation import SyntheticPerturbationTrainer
from ...utils.data_utils import recursive_to_device


@contextmanager
def private_evaluation_rng():
    python_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else []):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


class NormalDitV2Trainer(SyntheticPerturbationTrainer):
    expected_validation_count = 504
    _allow_uneven_validation = False

    def __init__(self, *args, fixed_evaluation_manifest, expected_validation_count=504, **kwargs):
        if type(expected_validation_count) is not int or expected_validation_count <= 0:
            raise ValueError("positive validation population required")
        self.expected_validation_count = expected_validation_count
        self._allow_uneven_validation = expected_validation_count != 504
        self.fixed_evaluation_path = Path(fixed_evaluation_manifest)
        self.fixed_evaluation = json.loads(self.fixed_evaluation_path.read_text())
        assert self.fixed_evaluation['schema'] == 'method-d-paired-eval-v1'
        super().__init__(*args, **kwargs)
        if len(self.fixed_evaluation['validation']) != self.expected_validation_count:
            raise ValueError('complete declared development-validation population required')
        if not self.dataset.selected_normal_vae:
            raise ValueError('selected V2 normal decoder required')
        self._fixed_batches = None
        self._measured_seconds = 0.
        self._tokens_seen = 0
        if self.step:
            progress = Path(self.output_dir)/f'progress_step{self.step:07d}.json'
            if progress.exists():
                state = json.loads(progress.read_text())
                self._tokens_seen = state['tokens_seen']
                self._measured_seconds = state['update_seconds']

    def run_step(self, data_list):
        local_tokens = sum(len(data['x_0'].feats) for data in data_list)
        counts = torch.tensor(local_tokens, device=self.device, dtype=torch.int64)
        if self.world_size > 1:
            dist.all_reduce(counts)
        start = time.monotonic()
        result = super().run_step(data_list)
        torch.cuda.synchronize()
        seconds = torch.tensor(time.monotonic()-start, device=self.device, dtype=torch.float64)
        if self.world_size > 1:
            dist.all_reduce(seconds, op=dist.ReduceOp.MAX)
        self._tokens_seen += int(counts)
        self._measured_seconds += float(seconds)
        result['status'].update(examples_seen=(self.step+1)*64, tokens_seen=self._tokens_seen,
            update_seconds=float(seconds), update_gpu_hours=self._measured_seconds*self.world_size/3600,
            examples_per_second=64/float(seconds), tokens_per_second=int(counts)/float(seconds),
            learning_rate=self.optimizer.param_groups[0]['lr'])
        return result

    def save(self, non_blocking=True):
        super().save(non_blocking=False)
        from tools.train.prepare_method_d_synthetic import sha
        receipt_path = Path(self.output_dir)/f'save_verified_step{self.step:07d}.json'
        receipt = json.loads(receipt_path.read_text())
        receipt['sha256'] = {name: sha(Path(self.output_dir)/'ckpts'/name) for name in receipt['files']}
        # The parent publishes a size receipt before this potentially long hash.
        # Evaluators consume a separate atomic marker only after hashing finishes.
        hashed_path = Path(self.output_dir)/f'save_hashed_step{self.step:07d}.json'
        temporary = hashed_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt, indent=2)+'\n')
        temporary.replace(hashed_path)
        temporary = receipt_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(receipt, indent=2)+'\n')
        temporary.replace(receipt_path)
        Path(self.output_dir, f'progress_step{self.step:07d}.json').write_text(json.dumps(dict(
            step=self.step, examples_seen=self.step*64, tokens_seen=getattr(self, '_tokens_seen', 0),
            update_seconds=getattr(self, '_measured_seconds', 0),
            evaluation_manifest_sha256=hashlib.sha256(self.fixed_evaluation_path.read_bytes()).hexdigest()), indent=2)+'\n')

    @torch.no_grad()
    def run_eval(self):
        with private_evaluation_rng():
            self._run_fixed_eval()

    @torch.no_grad()
    def _run_fixed_eval(self):
        records = self.fixed_evaluation['validation'][self.rank::self.world_size]
        assert len(records) == len(range(self.rank, self.expected_validation_count, self.world_size))
        assert [r['synthetic_sha'] for r in records] == self._validation_ids
        if self._fixed_batches is None:
            roots = {sid: root for root, sid in self.dataset.instances}
            self._fixed_batches = []
            for row in records:
                sample = self.dataset.get_fixed_instance(roots[row['synthetic_sha']], row['synthetic_sha'],
                                                         row['conditioning_view_index'])
                self._fixed_batches.append(self.dataset.collate_fn([sample]))
        states = {key: model.training for key, model in self.models.items()}
        old_dropout = self.p_uncond
        for model in self.models.values():
            model.eval()
        self.p_uncond = 0.
        totals = torch.zeros((3, 10), dtype=torch.float64, device=self.device)
        try:
            for row, batch in zip(records, self._fixed_batches):
                data = recursive_to_device(batch, self.device)
                clean = data['x_0']
                kwargs = {k: v for k, v in data.items() if k not in ('x_0', 'cond')}
                with self.amp_context():
                    cond = self.get_cond(data['cond'], **kwargs)
                for j, value in enumerate(self.fixed_evaluation['t_grid']):
                    generator = torch.Generator(device=self.device).manual_seed(row['noise_seed']+j)
                    noise = clean.replace(torch.randn(clean.feats.shape, generator=generator,
                        device=self.device, dtype=clean.feats.dtype))
                    timestep = torch.tensor([value], device=self.device, dtype=torch.float32)
                    noisy = self.diffuse(clean, timestep, noise=noise)
                    with self.amp_context():
                        # Uneven shards must avoid DDP forward collectives; the unwrapped
                        # synchronized model has identical parameters and eval behavior.
                        model = self.models['denoiser'] if self._allow_uneven_validation else self.training_models['denoiser']
                        predicted = model(noisy, timestep*1000, cond, **kwargs)
                    target = self.get_v(clean, noise, timestep)
                    totals[0, j] += F.mse_loss(predicted.feats.float(), target.feats.float()).double()
                    totals[1, j] += target.feats.float().square().mean().double()
                    totals[2, j] += 1
            if self.world_size > 1:
                dist.all_reduce(totals)
            assert torch.isfinite(totals).all() and (totals[2] == self.expected_validation_count).all()
            mse = (totals[0]/totals[2]).cpu().numpy()
            zero = (totals[1]/totals[2]).cpu().numpy()
            assert (zero > 0).all()
            initial_path = Path(self.output_dir)/'fixed_eval_initial.json'
            current = dict(step=self.step, mse=float(mse.mean()), zero_mse=float(zero.mean()),
                mse_over_zero=float(mse.mean()/zero.mean()), per_bin_mse=mse.tolist(),
                per_bin_zero_mse=zero.tolist(), examples=self.expected_validation_count, cfg_dropout=0,
                training_cfg_dropout=old_dropout, weights='raw',
                manifest_sha256=hashlib.sha256(self.fixed_evaluation_path.read_bytes()).hexdigest())
            if self.is_master and not initial_path.exists():
                assert self.step == 0
                initial_path.write_text(json.dumps(current, indent=2)+'\n')
            if self.world_size > 1:
                dist.barrier()
            initial = json.loads(initial_path.read_text())
            current['relative_to_initial_mse'] = current['mse']/initial['mse']
            if self.is_master:
                folder = Path(self.output_dir)/'fixed_evaluation'
                folder.mkdir(exist_ok=True)
                path = folder/f'step{self.step:07d}.json'
                if path.exists():
                    # Restart evaluation must use the same view/noise manifest.
                    previous = json.loads(path.read_text())
                    assert previous['manifest_sha256'] == current['manifest_sha256']
                    current['previous_mse_at_same_step'] = previous['mse']
                    path = folder/f'step{self.step:07d}_resume.json'
                path.write_text(json.dumps(current, indent=2)+'\n')
            logs = {'val/mse': current['mse'], 'val/zero_mse': current['zero_mse'],
                    'val/mse_over_zero': current['mse_over_zero'],
                    'val/relative_to_initial_mse': current['relative_to_initial_mse']}
            for j in range(10):
                logs.update({f'val/bin_{j}/mse': float(mse[j]), f'val/bin_{j}/mse_over_zero': float(mse[j]/zero[j])})
            self.log_scalars(logs)
            if self.is_master:
                print('  [eval] val/mse = {:.6f} | L/L_zero = {:.6f}'.format(current['mse'], current['mse_over_zero']), flush=True)
        finally:
            self.p_uncond = old_dropout
            for key, model in self.models.items():
                model.train(states[key])


    def snapshot(self, *args, **kwargs):
        with private_evaluation_rng():
            return super().snapshot(*args, **kwargs)

    def snapshot_dataset(self, *args, **kwargs):
        with private_evaluation_rng():
            return super().snapshot_dataset(*args, **kwargs)
