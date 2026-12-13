"""Scoped round-one trainer guards and measured checkpoint-resume evidence."""
import functools
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .sparse_flow_matching import ImageConditionedSparseFlowMatchingCFGTrainer


def tensor_digest(tensor):
    value = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(value.tobytes()).hexdigest()


class SyntheticPerturbationTrainer(ImageConditionedSparseFlowMatchingCFGTrainer):
    def __init__(self, *args, require_wandb=False, **kwargs):
        super().__init__(*args, **kwargs)
        if self.is_master and require_wandb and not self.use_wandb:
            raise RuntimeError('Synthetic Method D requires live W&B logging')
        if self.is_master and self.use_wandb:
            import wandb
            Path(self.output_dir, 'wandb_run.json').write_text(json.dumps(
                dict(id=wandb.run.id, url=wandb.run.url, name=wandb.run.name), indent=2) + '\n')
        Path(self.output_dir, f'validation_rank{self.rank}.json').write_text(json.dumps(
            dict(rank=self.rank, world_size=self.world_size, ids=self._validation_ids,
                 timesteps=10, batch_size=1), indent=2) + '\n')

    def prepare_dataloader(self, train_split_file=None, val_split_file=None, **kwargs):
        if not train_split_file or not val_split_file:
            raise ValueError('synthetic training requires both frozen split files')
        train = Path(train_split_file).read_text().splitlines()
        val = Path(val_split_file).read_text().splitlines()
        expected = {sid for _, sid in self.dataset.instances}
        if (len(train) != len(set(train)) or len(val) != len(set(val)) or set(train) & set(val)
                or set(train) | set(val) != expected):
            raise ValueError('split coverage, duplicate or geometry overlap failure')
        super().prepare_dataloader(train_split_file=train_split_file, val_split_file=val_split_file, **kwargs)
        # The inherited validation loader ignores training microbatch splitting.
        # One geometry per eval forward avoids accidentally testing eight dense
        # examples at once while training was measured with microbatch one.
        if getattr(self, '_allow_uneven_validation', False):
            # Explicit population extension only: every heldout sample exactly once.
            sampler = list(range(self.rank, len(val), self.world_size))
        else:
            assert len(val) % self.world_size == 0, 'validation shards must not pad or omit geometries'
            sampler = DistributedSampler(self.val_dataset, num_replicas=self.world_size,
                                         rank=self.rank, shuffle=False, drop_last=False)
        self._validation_ids = [val[i] for i in sampler]
        self.val_dataloader = DataLoader(self.val_dataset, batch_size=1, num_workers=2,
            pin_memory=True, drop_last=False, persistent_workers=True,
            sampler=sampler,
            collate_fn=functools.partial(self.val_dataset.collate_fn, split_size=None))

    def snapshot_dataset(self, num_samples=None, batch_size=1):
        return super().snapshot_dataset(num_samples=self.snapshot_num_samples, batch_size=1)

    def run_step(self, data_list):
        result = super().run_step(data_list)
        def finite(value):
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            return math.isfinite(float(value))
        if result is not None and not finite(result):
            raise FloatingPointError(f'nonfinite training step {self.step}')
        if self.grad_clip is not None and 'grad_norm' not in result['status']:
            raise FloatingPointError(f'nonfinite gradient norm at training step {self.step}')
        return result

    def snapshot(self, suffix=None, num_samples=None, batch_size=1, verbose=False):
        return super().snapshot(suffix=suffix, num_samples=num_samples or self.snapshot_num_samples,
                                batch_size=1, verbose=verbose)

    def save(self, non_blocking=True):
        # Synchronous saves make the smoke's process exit a durable-save boundary.
        super().save(non_blocking=False)
        checkpoint = Path(self.output_dir) / 'ckpts'
        names = [f'{name}_step{self.step:07d}.pt' for name in self.models]
        names += [f'{name}_ema{rate}_step{self.step:07d}.pt' for name in self.models for rate in self.ema_rate]
        names.append(f'misc_step{self.step:07d}.pt')
        for name in names:
            if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
                raise RuntimeError(f'missing durable checkpoint: {checkpoint / name}')
        Path(self.output_dir, f'save_verified_step{self.step:07d}.json').write_text(json.dumps(
            dict(step=self.step, files={name: (checkpoint / name).stat().st_size for name in names},
                 synchronous=True), indent=2) + '\n')

    def load(self, load_dir, step=0):
        super().load(load_dir, step)
        # The smoke run must establish actual model AND optimizer restoration,
        # not merely the presence of a 'Loading checkpoint' log message.
        if not self.is_master:
            return
        checkpoint = Path(load_dir) / 'ckpts'
        expected = torch.load(checkpoint / f'misc_step{step:07d}.pt', map_location='cpu', weights_only=False)
        assert self.step == expected['step'] == step
        assert self.data_sampler.state_dict() == expected['data_sampler']
        current = self.optimizer.state_dict()
        assert current['param_groups'] == expected['optimizer']['param_groups']
        assert current['state'].keys() == expected['optimizer']['state'].keys()
        count = 0
        for key, state in current['state'].items():
            for name, value in state.items():
                target = expected['optimizer']['state'][key][name]
                if torch.is_tensor(value):
                    assert torch.equal(value.cpu(), target), (key, name)
                    count += 1
                else:
                    assert value == target
        assert count > 0
        del expected
        model_digests = {}
        for name, model in self.models.items():
            saved = torch.load(checkpoint / f'{name}_step{step:07d}.pt', map_location='cpu', weights_only=True)
            current = model.state_dict()
            assert saved.keys() == current.keys()
            for key, value in current.items():
                assert torch.equal(value.cpu(), saved[key]), key
            model_digests[name] = dict(parameters=len(saved), input_layer_sha256=tensor_digest(current['input_layer.weight']))
            del saved
        record = dict(passed=True, step=step, optimizer_tensors_equal=count, models=model_digests,
                      source=str(checkpoint), sampler_restored=True,
                      bit_exact_rng_resume_claimed=False)
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.output_dir, f'resume_verified_step{step:07d}.json').write_text(json.dumps(record, indent=2) + '\n')
