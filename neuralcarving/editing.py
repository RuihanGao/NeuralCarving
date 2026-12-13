"""A3+B3 masked editing: 12 Euler updates per stage, no repeated traversals.

Reuse frozen RGB and hash-verified selected WS-normal references. No image API.
One control per process; reconstruction and endpoint checks remain explicit.
"""
import gc
import json
import time
import traceback
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from neuralcarving.artifacts import sha, write_json, finish, verify_receipt
from apps.part_based_editing.masks import align_rows, latent_mask
from apps.part_based_editing.sampling_policy import (
    STEPS,
    REPEATS,
    SIGMA_MIN,
    sample_single,
    opaque_bake_kwargs,
)

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "apps/part_based_editing"
ENC_SHA = "1727e15b04588c8358e003d54fcf103dffc9a086233ec53a1118e303d1067675"


def norm(z, stats, inverse=False):
    """Editing uses explicitly FP32 statistics, independent of the default dtype."""
    import torch
    from neuralcarving.latents import normalize

    return normalize(z, stats, inverse, dtype=torch.float32)


def contract(out, PRETRAINED, REFERENCE, ENCODER):
    weights = json.loads((REFERENCE / "weights.json").read_text())
    encoder = Path(ENCODER)
    weights["encoder.safetensors"] = dict(path=str(encoder), sha256=ENC_SHA)
    for row in weights.values():
        if sha(row["path"]) != row["sha256"]:
            raise ValueError("checkpoint hash mismatch")
    paths = [
        Path(__file__).resolve(),
        HERE / "masks.py",
        HERE / "sampling_policy.py",
        REPO / "neuralcarving/export_current.py",
        REFERENCE / "training_config.json",
        REFERENCE / "selected_normal_vae.json",
        PRETRAINED / "texturing_pipeline.json",
    ]
    released = json.loads((PRETRAINED / "texturing_pipeline.json").read_text())["args"]
    for value in released["models"].values():
        paths += [PRETRAINED / (value + suffix) for suffix in [".json", ".safetensors"]]
    paths += [
        PRETRAINED / "ckpts/shape_dec_next_dc_f16c32_fp16.json",
        PRETRAINED / "ckpts/shape_dec_next_dc_f16c32_fp16.safetensors",
    ]
    if released["tex_slat_sampler"]["params"]["steps"] != STEPS:
        raise ValueError("Released Pass A schedule changed")
    identity = dict(
        prepared_sha256=sha(out / "prepared.json"),
        atlas_sha256=sha(out / "atlas.npz"),
        weights=weights,
        code_and_configs={str(p): sha(p) for p in paths},
        sampling=dict(
            stage_a=dict(**released["tex_slat_sampler"]["params"]),
            stage_b=dict(
                steps=12, guidance_strength=3.0, rescale_t=1.0, guidance_rescale=0.0
            ),
            rgb_condition_resolution=1024,
            normal_condition_resolution=512,
            seed_a=42,
            seed_b=42,
            repaint_seed_a=1042,
            repaint_seed_b=2042,
            jump_length=10,
            jump_n_sample=REPEATS,
            sigma_min=SIGMA_MIN,
        ),
        source_encoding="posterior mean; released PBR + selected V2 residual encoder",
        mask="majority full-voxel membership in coord//16 cells; ties edit",
        bake=dict(
            resolution=1024,
            texture_size=2048,
            uv_policy="preserve",
            normal_encoding="ws-perturbation-v1",
            alpha_mode="OPAQUE",
        ),
    )
    return identity, weights


def mesh(out):
    import trimesh

    z = np.load(out / "atlas.npz")
    uv = z["uvs"].copy()
    uv[:, 1] = 1 - uv[:, 1]
    m = trimesh.Trimesh(
        vertices=z["vertices"],
        faces=z["faces"],
        vertex_normals=z["normals"],
        process=False,
    )
    m.visual = trimesh.visual.TextureVisuals(uv=uv)
    return m


def run(a):
    from neuralcarving.artifacts import select_application_components

    select_application_components()
    PRETRAINED = Path(a.pipeline)
    DINO = a.dino
    REFERENCE = Path(a.config_dir)
    ENCODER = a.encoder
    CASES = {a.case: a.case_definition}
    import torch
    from PIL import Image
    from safetensors.torch import load_file
    from trellis2 import models
    from trellis2.modules.sparse import SparseTensor, sparse_cat
    from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline
    from trellis2.pipelines.samplers.flow_euler_repaint import (
        RepaintFlowEulerCfgSampler,
        RepaintFlowEulerGuidanceIntervalSampler,
    )
    from trellis2.pipelines.samplers import (
        FlowEulerCfgSampler,
        FlowEulerGuidanceIntervalSampler,
    )
    from trellis2.trainers.flow_matching.mixins.image_conditioned import (
        DinoV3FeatureExtractor,
    )
    from trellis2.datasets.structured_latent_svpbr import NormalDiffusionDataset
    from neuralcarving.export_current import bake_mesh, LAYOUT
    from data_toolkit.method_d_perturbation import decoder_residual
    from data_toolkit.ws_perturbation import ENCODING

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    out = a.out
    identity, weights = contract(out, PRETRAINED, REFERENCE, ENCODER)
    receipt = out / (a.control + ".json")
    case = a.case or out.name
    prepared = json.loads((out / "prepared.json").read_text())
    if case not in CASES or prepared["identity"]["case"] != CASES[case]:
        raise ValueError("Prepared object/edit does not match the selected case")
    normal_reference = (
        Path(a.normal_reference) if a.control != "reconstruction" else None
    )
    if sha(out / "rgb_reference.png") != prepared["outputs"]["rgb_reference.png"]:
        raise ValueError("Frozen edited RGB changed")
    specific = dict(
        identity,
        control=a.control,
        case=case,
        rgb_reference=sha(out / "rgb_reference.png"),
        normal_reference=None if normal_reference is None else str(normal_reference),
        normal_reference_sha256=None
        if normal_reference is None
        else sha(normal_reference),
    )
    if verify_receipt(receipt, specific):
        print("Verified complete", a.control)
        return
    write_json(out / "contract.json", identity)
    cfg = json.loads((REFERENCE / "training_config.json").read_text())
    sel = json.loads((REFERENCE / "selected_normal_vae.json").read_text())
    stats = cfg["dataset"]["args"]
    pipe = Trellis2TexturingPipeline.from_pretrained(
        str(PRETRAINED), config_file="texturing_pipeline.json"
    )
    pipe.low_vram = True
    pipe.cuda()
    m = mesh(out)

    def sparse(coords, feats):
        c = torch.as_tensor(coords, device="cuda", dtype=torch.int32)
        if c.shape[1] == 3:
            c = torch.cat([torch.zeros_like(c[:, :1]), c], 1)
        return SparseTensor(
            feats=torch.as_tensor(feats, device="cuda", dtype=torch.float32), coords=c
        )

    def aligned(ref, z):
        values = align_rows(
            ref.coords.cpu().numpy(),
            z.coords.cpu().numpy(),
            z.feats.float().cpu().numpy(),
        )
        return ref.replace(torch.tensor(values, device="cuda"))

    def load_model(role):
        d = sel["architecture"][role]
        model = getattr(models, d["name"])(**d["args"]).eval()
        model.load_state_dict(
            load_file(weights[role + ".safetensors"]["path"]), strict=True
        )
        return model

    cache = out / "source_latents.npz"
    cache_id = {
        k: identity[k]
        for k in ["prepared_sha256", "atlas_sha256", "weights", "source_encoding"]
    }
    cache_id["encoder_code"] = {
        str(p): sha(p)
        for p in [
            REPO / "trellis2/pipelines/trellis2_texturing.py",
            REPO / "trellis2/models/sc_vaes/sparse_unet_vae.py",
            REPO / "trellis2/models/sc_vaes/fdg_vae.py",
            HERE / "masks.py",
        ]
    }
    cache_id["runner_source_block"] = (
        __import__("hashlib")
        .sha256(
            Path(__file__)
            .read_text()
            .split("print('ENCODE source geometry'")[1]
            .split("else:\n        z=np.load(cache)")[0]
            .encode()
        )
        .hexdigest()
    )
    if not verify_receipt(out / "source_latents.json", cache_id):
        print("ENCODE source geometry", flush=True)
        shape = pipe.encode_shape_slat(m, 1024)
        z = np.load(out / "source_voxels.npz")
        x = sparse(z["coords"], z["pbr"].astype(np.float32) / 127.5 - 1)
        print("ENCODE source PBR", flush=True)
        enc = pipe.models["tex_slat_encoder"].cuda()
        texture = aligned(shape, enc(x, sample_posterior=False))
        enc.cpu()
        print("ENCODE source residual", flush=True)
        enc = load_model("encoder").cuda()
        normal = aligned(
            shape,
            enc(
                x.replace(torch.tensor(z["normal_features"], device="cuda")),
                sample_posterior=False,
            ),
        )
        enc.cpu()
        del enc, x
        z.close()
        np.savez_compressed(
            cache,
            coords=shape.coords.cpu().numpy(),
            shape=shape.feats.float().cpu().numpy(),
            texture=texture.feats.cpu().numpy(),
            normal=normal.feats.cpu().numpy(),
        )
        finish(out / "source_latents.json", cache_id, [cache], voxels=len(shape.coords))
    else:
        z = np.load(cache)
        shape = sparse(z["coords"], z["shape"])
        texture = sparse(z["coords"], z["texture"])
        normal = sparse(z["coords"], z["normal"])
    selection = np.load(out / "selection.npz")
    mask, fraction, counts = latent_mask(
        shape.coords[:, 1:].cpu().numpy(), selection["target"], selection["keep"]
    )
    np.savez_compressed(
        out / "latent_mask.npz",
        coords=shape.coords.cpu().numpy(),
        mask=mask,
        fraction=fraction,
        counts=counts,
    )
    write_json(
        out / "mask.json",
        dict(
            total=len(mask),
            edit=int(mask.sum()),
            keep=int((mask == 0).sum()),
            mixed=int(((fraction > 0) & (fraction < 1)).sum()),
            policy=identity["mask"],
        ),
    )
    endpoints = {}
    sampling_counts = {}

    def sample(model, source, concat, cond, stage, mask_value, gate=False):
        settings = dict(identity["sampling"]["stage_" + stage])
        seed = identity["sampling"]["seed_" + stage]
        sampler = (
            RepaintFlowEulerGuidanceIntervalSampler
            if stage == "a"
            else RepaintFlowEulerCfgSampler
        )(sigma_min=1e-5)
        noise = source.replace(
            torch.randn(
                source.feats.shape,
                device="cuda",
                dtype=next(model.parameters()).dtype if stage == "a" else torch.float32,
                generator=torch.Generator(device="cuda").manual_seed(seed),
            )
        )
        common = dict(
            cond=cond["cond"],
            neg_cond=cond["neg_cond"],
            concat_cond=concat,
            verbose=False,
            **settings
        )
        model.cuda()
        dtypes = set()

        def hook(mod, args):
            if args and hasattr(args[0], "feats"):
                dtypes.add(str(args[0].feats.dtype))

        handle = model.register_forward_pre_hook(hook)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if gate:
                base = (
                    FlowEulerGuidanceIntervalSampler
                    if stage == "a"
                    else FlowEulerCfgSampler
                )(sigma_min=1e-5)
                torch.manual_seed(seed)
                parent = base.sample(model, noise, **common).samples
                torch.manual_seed(seed)
                edit = sampler.sample(
                    model,
                    noise,
                    known=source,
                    mask=torch.ones(len(mask), device="cuda"),
                    jump_n_sample=1,
                    **common
                ).samples
                error = float((parent.feats - edit.feats).abs().max())
                assert error == 0, "all-edit endpoint mismatch"
                keep = sampler.sample(
                    model,
                    noise,
                    known=source,
                    mask=torch.zeros(len(mask), device="cuda"),
                    jump_n_sample=1,
                    repaint_generator=torch.Generator(device="cuda").manual_seed(9000),
                    **common
                ).samples
                keep_error = float(
                    (keep.feats - source.feats.to(keep.feats.dtype)).abs().max()
                )
                assert keep_error < 1e-3, "all-keep endpoint mismatch"
                endpoints[stage] = dict(
                    all_edit_max_abs=error,
                    all_keep_max_abs=keep_error,
                    source_cast_max_abs=float(
                        (source.feats - source.feats.to(keep.feats.dtype).float())
                        .abs()
                        .max()
                    ),
                    model_input_dtypes=sorted(dtypes),
                    steps=settings["steps"],
                    jump_n_sample=1,
                )
                pred = edit
            else:
                sampling_counts[stage] = {}
                pred = sample_single(
                    sampler,
                    model,
                    noise,
                    counts=sampling_counts[stage],
                    known=source,
                    mask=torch.tensor(mask_value, device="cuda"),
                    jump_length=10,
                    jump_n_sample=identity["sampling"]["jump_n_sample"],
                    repaint_generator=torch.Generator(device="cuda").manual_seed(
                        identity["sampling"]["repaint_seed_" + stage]
                    ),
                    **common
                ).samples
                expected = 12 if stage == "a" else 24
                if sampling_counts[stage]["forward_count"] != expected:
                    raise ValueError(
                        "Unexpected CFG branch count: " + str(sampling_counts[stage])
                    )
        handle.remove()
        model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        if not torch.isfinite(pred.feats).all():
            raise ValueError("nonfinite sampled " + stage)
        return pred

    if a.control != "reconstruction":
        cond = pipe.get_cond(
            [Image.open(out / "rgb_reference.png").convert("RGB")], resolution=1024
        )
        s = norm(shape, pipe.shape_slat_normalization)
        src = norm(texture, pipe.tex_slat_normalization)
        selected = mask if a.control == "masked" else np.ones_like(mask)
        print("SAMPLE PBR", a.control, flush=True)
        pred = sample(
            pipe.models["tex_slat_flow_model_1024"],
            src,
            s,
            cond,
            "a",
            selected,
            gate=a.control == "endpoints",
        )
        texture = norm(pred, pipe.tex_slat_normalization, inverse=True)
        dino = DinoV3FeatureExtractor(DINO, image_size=512)
        dino.cuda()
        im = (
            NormalDiffusionDataset._load_image(
                SimpleNamespace(image_size=512),
                str(normal_reference.parent),
                dict(file_path=normal_reference.name),
            )
            .unsqueeze(0)
            .cuda()
        )
        with torch.autocast("cuda", dtype=torch.bfloat16):
            c = dino(im)
        dino.cpu()
        del dino, im
        mc = cfg["models"]["denoiser"]
        den = getattr(models, mc["name"])(**mc["args"]).eval()
        den.load_state_dict(
            torch.load(
                weights["denoiser_step0016000.pt"]["path"],
                map_location="cpu",
                weights_only=True,
            ),
            strict=True,
        )
        concat = sparse_cat(
            [
                norm(shape, stats["shape_slat_normalization"]),
                norm(texture, stats["tex_slat_normalization"]),
            ],
            dim=-1,
        )
        print("SAMPLE residual", a.control, flush=True)
        pred = sample(
            den,
            norm(normal, stats["pbr_slat_normalization"]),
            concat,
            dict(cond=c, neg_cond=torch.zeros_like(c)),
            "b",
            selected,
            gate=a.control == "endpoints",
        )
        normal = norm(pred, stats["pbr_slat_normalization"], inverse=True)
        del den, concat, cond, c, src, s, pred
    if a.control == "endpoints":
        finish(receipt, specific, [], endpoints=endpoints)
        return
    latent_path = out / (a.control + "_latents.npz")
    np.savez_compressed(
        latent_path,
        coords=shape.coords.cpu().numpy(),
        texture=texture.feats.float().cpu().numpy(),
        normal=normal.feats.float().cpu().numpy(),
    )
    print("DECODE", a.control, flush=True)
    shape_dec = (
        models.from_pretrained(str(PRETRAINED / "ckpts/shape_dec_next_dc_f16c32_fp16"))
        .eval()
        .cuda()
    )
    shape_dec.set_resolution(1024)
    _, subs = shape_dec(shape, return_subs=True)
    shape_dec.cpu()
    del shape_dec
    dec = pipe.models["tex_slat_decoder"].cuda()
    pbr = dec(texture, guide_subs=subs) * 0.5 + 0.5
    dec.cpu()
    dec = load_model("decoder").cuda()
    decoded = dec(normal, guide_subs=subs)
    dec.cpu()
    residual = decoder_residual(decoded.feats).float()
    if not torch.isfinite(residual).all():
        raise ValueError("nonfinite decoded residual")
    print("BAKE", a.control, flush=True)
    dest = out / (a.control + ".glb")
    baked = bake_mesh(
        m,
        pbr.feats.float(),
        pbr.coords,
        normal_field=(residual, decoded.coords),
        normal_encoding=ENCODING,
        attr_layout={
            k: LAYOUT[k] for k in ("base_color", "metallic", "roughness", "alpha")
        },
        resolution=1024,
        texture_size=2048,
        uv_policy="preserve",
        out_glb_path=dest,
        **opaque_bake_kwargs(bake_mesh)
    )
    finish(
        receipt,
        specific,
        [dest, latent_path],
        sampling_counts=sampling_counts,
        bake=baked.metadata["voxel_bake"],
        mask_sha256=sha(out / "latent_mask.npz"),
        peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
    )
