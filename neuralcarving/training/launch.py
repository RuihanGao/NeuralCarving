"""Single-process or torchrun launch; no cluster controller or implicit downloads."""
import hashlib
import argparse
import copy
import json
import os
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["vae", "dit"])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="JSON containing dataset, initialization and local model paths")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wandb-project", default=None)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    inputs = json.loads(args.inputs.read_text())
    # Authenticate explicitly supplied local artifacts before allocating a model.
    receipts = inputs['authenticated_inputs']
    if not receipts:
        raise ValueError('An authenticated input manifest is required')
    for item in receipts:
        digest = hashlib.sha256()
        with Path(item['path']).open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != item['sha256']:
            raise ValueError('Input hash mismatch: ' + item['path'])
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    batch = config["paper_effective_batch_size"]
    if batch % world:
        raise ValueError("World size must divide the configured effective batch size")
    import numpy as np
    import torch
    import torch.distributed as dist
    from trellis2 import models

    torch.cuda.set_device(local_rank)
    if world > 1:
        from trellis2.utils.dist_utils import setup_dist
        setup_dist()
    seed = config["seed"] + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output.mkdir(parents=True, exist_ok=True)
    settings = copy.deepcopy(config["trainer"]["args"])
    settings.update(batch_size_per_gpu=batch // world, batch_split=batch // world,
                    wandb_project=args.wandb_project, require_wandb=bool(args.wandb_project),
                    finetune_ckpt=inputs["initialization"])
    if args.kind == "vae":
        settings["experiment_identity"] = hashlib.sha256(args.config.read_bytes() + args.inputs.read_bytes()).hexdigest()
    nets = {name: getattr(models, model["name"])(**model["args"]).cuda().train()
            for name, model in config["models"].items()}
    if args.kind == "vae":
        from trellis2.datasets.normal_vae import NormalVaeDataset
        from trellis2.trainers.vae.normal_vae_v2 import NormalVaeV2Trainer
        from tools.train.normal_vae_v1_policy import load_eligibility
        eligibility = load_eligibility(Path(inputs["dataset"]))
        if eligibility["max_active_voxels"] != config["dataset"]["args"]["max_active_voxels"]:
            raise ValueError("Frozen eligibility and configured token cap disagree")
        dataset = NormalVaeDataset(inputs["dataset"])
        trainer = NormalVaeV2Trainer(nets, dataset, output_dir=str(args.output),
                                    load_dir=None, step=None, **settings)
        if inputs.get("resume"):
            trainer.restore_checkpoint(inputs["resume"])
        attempts = 0
        while trainer.step < settings["max_steps"]:
            result = trainer.optimize(trainer.load_data())
            attempts += 1
            if attempts > max(50, settings["max_steps"] * 2):
                raise RuntimeError("Excess skipped FP16 updates")
            if result["updated"] and trainer.step % settings["i_save"] == 0:
                trainer.save_checkpoint()
        if trainer.step % settings["i_save"]:
            trainer.save_checkpoint()
    else:
        from trellis2.datasets.structured_latent_perturbation import PerturbationDiffusionDataset
        from trellis2.trainers.flow_matching.normal_dit_v2 import NormalDitV2Trainer
        dataset_args = copy.deepcopy(config["dataset"]["args"])
        dataset_args.update(selected_normal_vae=inputs["selected_normal_vae"],
                            pretrained_shape_slat_dec=inputs["shape_decoder"],
                            pretrained_pbr_slat_dec=inputs["normal_decoder"])
        dataset = PerturbationDiffusionDataset(json.dumps(inputs["dataset_roots"]), **dataset_args)
        settings["image_cond_model"]["args"]["model_name"] = inputs["dino"]
        settings.update(train_split_file=inputs["train_split"], val_split_file=inputs["val_split"],
                        fixed_evaluation_manifest=inputs["fixed_evaluation_manifest"])
        trainer = NormalDitV2Trainer(nets, dataset, output_dir=str(args.output),
                                    load_dir=inputs.get("resume_dir"), step=inputs.get("resume_step"),
                                    **settings)
        trainer.run()
    if getattr(trainer, "writer", None):
        trainer.writer.close()
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
