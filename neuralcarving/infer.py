"""Isolated ordinary16k DiT + its matching ordinary V2 3000 decoder; RGB-generated PBR, no GT target latents."""
import gc, json, time, traceback
from pathlib import Path
from tools.eval.eval_ledger import atomic_write_json

from neuralcarving.artifacts import sha
from neuralcarving.latents import normalize
from neuralcarving.geometry import mesh_for


def run(a, *, generated_reference=False):
    """Generate residual normals from prepared geometry/PBR and a Z-up normal image.

    Generated references use the same model and sampler; only image provenance differs.
    Historical replay uses a rendered reference captured with the input RGB camera.
    """
    ROOT = Path(a.workdir)
    BASE = Path(a.inputs)
    normal_filename = (
        "generated_normal_reference.png"
        if generated_reference
        else "view_conditioning_tex_normal_world.png"
    )
    normal_description = (
        "Generated absolute WS normal from original RGB + geometry-only I_g; Raw linear Blender Z-up"
        if generated_reference
        else "GT absolute WS normal, linear Raw Z-up; same camera as RGB"
    )
    import torch, numpy as np
    from PIL import Image
    from safetensors.torch import load_file
    from trellis2 import models
    from trellis2.modules.sparse import sparse_cat, SparseTensor
    from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline
    from trellis2.pipelines.samplers import FlowEulerCfgSampler
    from trellis2.trainers.flow_matching.mixins.image_conditioned import (
        DinoV3FeatureExtractor,
    )
    from trellis2.datasets.structured_latent_svpbr import NormalDiffusionDataset
    from data_toolkit.mesh_voxel_bake import bake_mesh, LAYOUT
    from data_toolkit.method_d_perturbation import decoder_residual
    from data_toolkit.ws_perturbation import ENCODING
    from types import SimpleNamespace

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    cfg = json.loads((ROOT / "training_config.json").read_text())
    sel = json.loads((ROOT / "selected_normal_vae.json").read_text())
    weights = json.loads((ROOT / "weights.json").read_text())
    stats = cfg["dataset"]["args"]
    for r in weights.values():
        assert sha(r["path"]) == r["sha256"]
    # Existing released pipeline/config remains the RGB generator.
    pipe = Trellis2TexturingPipeline.from_pretrained(
        a.pipeline, config_file="texturing_pipeline.json"
    )
    pipe.low_vram = True
    pipe.cuda()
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
    dc = sel["architecture"]["decoder"]
    decoder = getattr(models, dc["name"])(**dc["args"]).eval()
    decoder.load_state_dict(
        load_file(weights["decoder.safetensors"]["path"]), strict=True
    )
    shape_dec = models.from_pretrained(a.shape_decoder).eval()
    shape_dec.set_resolution(1024)
    dino = DinoV3FeatureExtractor(a.dino, image_size=512)
    sampler = FlowEulerCfgSampler(sigma_min=1e-5)
    rows = json.loads((BASE / "selection.json").read_text())["assets"]
    assert a.uid, "Explicit UID required"
    rows = [r for r in rows if r["uid"] == a.uid]
    assert len(rows) == 1, "UID must occur exactly once in selection.json"
    if a.limit:
        rows = rows[: a.limit]
    for row in rows:
        uid = row["uid"]
        out = ROOT / "assets" / uid
        out.mkdir(parents=True, exist_ok=True)
        receipt = out / "result.json"
        if (
            receipt.exists()
            and json.loads(receipt.read_text()).get("status") == "complete"
        ):
            continue
        start = time.time()
        print("START", uid, flush=True)
        try:
            src = BASE / "inputs" / uid
            assert (
                out / "conditioning.json"
            ).is_file(), "Authenticated preparation required"
            rgb = np.array(Image.open(src / "color.png").convert("RGBA"))
            normal = np.array(Image.open(out / normal_filename).convert("RGBA"))
            a1 = rgb[..., 3] > 12
            a2 = normal[..., 3] > 12
            iou = float((a1 & a2).sum() / max(1, (a1 | a2).sum()))
            if iou < 0.94:
                raise ValueError("Conditioning silhouette mismatch: " + str(iou))
            mesh = mesh_for(out)
            torch.cuda.reset_peak_memory_stats()
            torch.manual_seed(42)
            torch.cuda.manual_seed_all(42)
            # Verified geometry/RGB-only cache is independent of this normal checkpoint.
            cache_path = out / "rgb_latents.npz"
            assert (
                out / "rgb_cache.json"
            ).is_file(), "Authenticated raw shape/PBR cache required"
            cached = json.loads((out / "rgb_cache.json").read_text())
            assert cached["rgb_sha256"] == sha(src / "color.png") and cached[
                "source_sha256"
            ] == sha(src / "gt.glb")
            assert cached["mesh_sha256"] == sha(out / "mesh.npz") and cached[
                "latent_sha256"
            ] == sha(cache_path)
            with np.load(cache_path) as arrays:
                coords = torch.tensor(
                    arrays["coords"], device="cuda", dtype=torch.int32
                )
                coords = torch.cat([torch.zeros_like(coords[:, :1]), coords], 1)
                shape = SparseTensor(
                    feats=torch.tensor(arrays["shape"], device="cuda"), coords=coords
                )
                texture = SparseTensor(
                    feats=torch.tensor(arrays["texture"], device="cuda"), coords=coords
                )
            s = normalize(shape, stats["shape_slat_normalization"])
            t = normalize(texture, stats["tex_slat_normalization"])
            concat = sparse_cat([s, t], dim=-1)
            normal_input = (
                NormalDiffusionDataset._load_image(
                    SimpleNamespace(image_size=512),
                    str(out),
                    dict(file_path=normal_filename),
                )
                .unsqueeze(0)
                .cuda()
            )
            dino.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                normal_cond = dino(normal_input)
            dino.cpu()
            del normal_input
            noise = s.replace(
                torch.randn(
                    (len(s.coords), 32),
                    device="cuda",
                    generator=torch.Generator(device="cuda").manual_seed(42),
                )
            )
            den.cuda()
            print("SAMPLE NORMAL", uid, flush=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = sampler.sample(
                    den,
                    noise=noise,
                    cond=normal_cond,
                    neg_cond=torch.zeros_like(normal_cond),
                    concat_cond=concat,
                    steps=12,
                    guidance_strength=3.0,
                    rescale_t=1.0,
                    verbose=False,
                ).samples
            den.cpu()
            del s, t, concat, noise, normal_cond
            latent = normalize(pred, stats["pbr_slat_normalization"], inverse=True)
            del pred
            if not torch.isfinite(latent.feats).all():
                raise ValueError("nonfinite prediction")
            # CPU cache only compact raw latents for reproducibility, not large decoded fields.
            np.savez_compressed(
                out / "latents.npz",
                coords=shape.coords[:, 1:].cpu().numpy(),
                shape=shape.feats.cpu().numpy(),
                texture=texture.feats.float().cpu().numpy(),
                normal=latent.feats.float().cpu().numpy(),
            )
            shape_dec.cuda()
            _, subs = shape_dec(shape, return_subs=True)
            shape_dec.cpu()
            pipe.models["tex_slat_decoder"].cuda()
            pbr = pipe.models["tex_slat_decoder"](texture, guide_subs=subs) * 0.5 + 0.5
            pipe.models["tex_slat_decoder"].cpu()
            decoder.cuda()
            decoded = decoder(latent, guide_subs=subs)
            decoder.cpu()
            residual = decoder_residual(decoded.feats).float()
            if not torch.isfinite(residual).all():
                raise ValueError("nonfinite decoded residual")
            print("BAKE", uid, flush=True)
            dest = out / "textured_sep_normal_diffusion.glb"
            baked = bake_mesh(
                mesh,
                pbr.feats.float(),
                pbr.coords,
                normal_field=(residual, decoded.coords),
                normal_encoding=ENCODING,
                attr_layout={
                    k: LAYOUT[k]
                    for k in ("base_color", "metallic", "roughness", "alpha")
                },
                resolution=1024,
                texture_size=2048,
                uv_policy="auto",
                out_glb_path=dest,
            )
            rec = dict(
                uid=uid,
                status="complete",
                path=str(dest),
                sha256=sha(dest),
                step=16000,
                method=a.method,
                weights="ordinary",
                normal_vae_step=3000,
                normal_vae="V2 ordinary",
                conditioning_alpha_iou=iou,
                seed=42,
                steps=12,
                cfg=3.0,
                checkpoint_sha256=weights["denoiser_step0016000.pt"]["sha256"],
                decoder_sha256=weights["decoder.safetensors"]["sha256"],
                training_config_sha256=sha(ROOT / "training_config.json"),
                source_sha256=sha(src / "gt.glb"),
                rgb_sha256=sha(src / "color.png"),
                normal_condition_sha256=sha(out / normal_filename),
                target_latents_consumed=False,
                normal_input=normal_description,
                pbr_input="released TRELLIS.2 generated PBR",
                bake=baked.metadata["voxel_bake"],
                wall_seconds=time.time() - start,
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 1024**3,
            )
            if generated_reference:
                rec["frontend_conversion_sha256"] = sha(
                    out / "frontend_conversion.json"
                )
            atomic_write_json(receipt, rec)
            del shape, texture, latent, subs, pbr, decoded, residual, baked, mesh
        except Exception as exc:
            atomic_write_json(
                receipt,
                dict(
                    uid=uid,
                    status="failed",
                    reason=repr(exc),
                    traceback=traceback.format_exc(),
                    wall_seconds=time.time() - start,
                ),
            )
            print(traceback.format_exc(), flush=True)
            # Fail the pilot immediately. Batch processes isolate retries after evidence review.
            if a.uid:
                raise
            den.cpu()
            decoder.cpu()
            shape_dec.cpu()
            dino.cpu()
            for model in pipe.models.values():
                model.cpu()
        gc.collect()
        torch.cuda.empty_cache()
        print("END", uid, flush=True)
