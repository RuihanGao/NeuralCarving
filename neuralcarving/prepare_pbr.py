"""Encode supplied geometry and generate base PBR latents from RGB conditioning."""
import gc, json, time, traceback
from pathlib import Path
import numpy as np, torch, trimesh
from PIL import Image
from trellis2.modules.sparse import SparseTensor
from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline
from tools.eval.eval_ledger import atomic_write_json
from neuralcarving.artifacts import sha

from neuralcarving.geometry import mesh_for


def cache(pipe, uid, ROOT, BASE):
    out = ROOT / "assets" / uid
    src = BASE / "inputs" / uid
    t = time.time()
    mesh = mesh_for(out)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    shape = pipe.encode_shape_slat(mesh, 1024)
    shape = SparseTensor(feats=shape.feats, coords=shape.coords)
    image = pipe.preprocess_image(Image.open(src / "color.png").convert("RGBA"))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        cond = pipe.get_cond([image], resolution=1024)
        texture = pipe.sample_tex_slat(
            cond, pipe.models["tex_slat_flow_model_1024"], shape
        )
    pipe.image_cond_model.cpu()
    assert (
        torch.equal(shape.coords, texture.coords)
        and torch.isfinite(texture.feats).all()
    )
    p = out / "rgb_latents.npz"
    np.savez_compressed(
        p,
        coords=shape.coords[:, 1:].cpu().numpy(),
        shape=shape.feats.float().cpu().numpy(),
        texture=texture.feats.float().cpu().numpy(),
    )
    atomic_write_json(
        out / "rgb_cache.json",
        dict(
            status="complete",
            uid=uid,
            seed=42,
            resolution=1024,
            source_sha256=sha(src / "gt.glb"),
            rgb_sha256=sha(src / "color.png"),
            mesh_sha256=sha(out / "mesh.npz"),
            latent_sha256=sha(p),
            wall_seconds=time.time() - t,
            shape_support="geometry only",
            rgb_support="shape decoder guidance",
            target_features_consumed=False,
        ),
    )
    print("CACHED", uid, round(time.time() - t, 1), flush=True)


def main(a):
    ROOT = Path(a.workdir)
    BASE = Path(a.inputs)
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    pipe = Trellis2TexturingPipeline.from_pretrained(
        a.pipeline, config_file="texturing_pipeline.json"
    )
    pipe.low_vram = True
    pipe.cuda()
    rows = json.loads((BASE / "selection.json").read_text())["assets"]
    rows = [r for r in rows if r["uid"] == a.uid] if a.uid else rows[a.shard :: 4]
    for row in rows:
        uid = row["uid"]
        out = ROOT / "assets" / uid
        if (out / "rgb_cache.json").exists():
            continue
        try:
            cache(pipe, uid, ROOT, BASE)
        except Exception as e:
            atomic_write_json(
                out / "rgb_error.json",
                dict(reason=repr(e), traceback=traceback.format_exc()),
            )
            print(traceback.format_exc(), flush=True)
            if a.uid:
                raise
        gc.collect()
        torch.cuda.empty_cache()
