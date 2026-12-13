"""Explicit approved high-image -> fixed low mesh adapter for ordinary D16_MS."""
import json, time, traceback, io
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
from neuralcarving.artifacts import sha
from neuralcarving.latents import normalize as norm


def write(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_suffix(".tmp")
    q.write_text(json.dumps(d, indent=2) + "\n")
    q.replace(p)


def run(a):
    from neuralcarving.artifacts import select_application_components

    select_application_components()
    import numpy as np, torch, trimesh
    from PIL import Image
    from safetensors.torch import load_file
    from trellis2 import models
    from trellis2.modules.sparse import SparseTensor, sparse_cat
    from trellis2.pipelines.trellis2_texturing import Trellis2TexturingPipeline
    from trellis2.pipelines.samplers import FlowEulerCfgSampler
    from trellis2.trainers.flow_matching.mixins.image_conditioned import (
        DinoV3FeatureExtractor,
    )
    from trellis2.datasets.structured_latent_svpbr import NormalDiffusionDataset
    from neuralcarving.export_current import bake_mesh, prepare_mesh, LAYOUT, BakedMesh
    from data_toolkit.method_d_perturbation import decoder_residual
    from data_toolkit.ws_perturbation import ENCODING
    from data_toolkit.synthetic import inherited_uv_glb as glb
    from types import SimpleNamespace

    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    manifest = json.loads(Path(a.manifest).read_text())
    case = next(
        c
        for c in manifest["cases"]
        if c["pair"]["asset"] == a.asset and c["pair"]["target"] == a.lod
    )
    ref = case["reference"]
    bundle = Path(manifest["bundle"])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    assert not (
        out / "result.json"
    ).exists(), (
        "Existing attempt must be retained; select a new attempt directory explicitly"
    )
    started = time.time()
    times = {}

    def stage(name):
        print(name, flush=True)
        times[name] = time.time()
        write(
            out / "stage.json",
            dict(stage=name, updated=time.time(), asset=a.asset, lod=a.lod),
        )

    try:
        stage("validate_inputs")
        for r in manifest["science_code_audit"]:
            assert sha(r["path"]) == r["current_sha256"], (
                "Scientific code changed",
                r["path"],
            )
        assert (
            sha(case["pair"]["low_geometry"])
            == case["geometry_preparation"]["low_sha256"]
        )
        assert (
            sha(case["geometry_cache"])
            == case["geometry_preparation"]["mesh_npz_sha256"]
        )
        for role, name in [
            ("rgb_reference", "rgb.png"),
            ("ws_normal_reference", "ws.png"),
        ]:
            assert sha(ref[role]) == ref["approval"]["image_hashes"][name]
        rgb = np.array(Image.open(ref["rgb_reference"]).convert("RGBA"))
        ws = np.array(Image.open(ref["ws_normal_reference"]).convert("RGBA"))
        assert np.array_equal(rgb[:, :, 3], ws[:, :, 3])
        cfg = json.loads((bundle / "training_config.json").read_text())
        sel = json.loads((bundle / "selected_normal_vae.json").read_text())
        weights = json.loads((bundle / "weights.json").read_text())
        stats = cfg["dataset"]["args"]
        assert (
            weights["denoiser_step0016000.pt"]["sha256"]
            == "f55dae05d06f2a046d44b9a55ba211f06f06d35d12d9082e3ed4db898d047368"
        )
        assert (
            weights["decoder.safetensors"]["sha256"]
            == "c6af1f6cdbccb9432e0a10b25198a969f211566c44862e6f19dd1af4859cc856"
        )
        for r in weights.values():
            assert sha(r["path"]) == r["sha256"]
        z = dict(np.load(case["geometry_cache"]))
        records = np.concatenate([z["positions"], z["normals"], z["uvs"]], 1)
        unique, inverse = np.unique(records, axis=0, return_inverse=True)
        mesh = trimesh.Trimesh(
            vertices=unique[:, :3],
            vertex_normals=unique[:, 3:6],
            faces=inverse.reshape(-1, 3),
            process=False,
            visual=trimesh.visual.TextureVisuals(uv=unique[:, 6:8]),
        )
        write(
            out / "input_receipt.json",
            dict(
                case=case,
                frozen_manifest=str(a.manifest),
                manifest_sha256=sha(a.manifest),
                adapter_sha256=sha(__file__),
                science_code=manifest["science_code_audit"],
                low_only_geometry=True,
                old_caches_consumed=False,
                oracle_textures_consumed=False,
                alpha_policy="Current audited exporter; explicit BLEND predicted alpha",
            ),
        )
        stage("load_models")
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
        stage("fresh_low_shape_and_rgb_pbr")
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        shape = pipe.encode_shape_slat(mesh, 1024)
        shape = SparseTensor(feats=shape.feats, coords=shape.coords)
        image = pipe.preprocess_image(Image.open(ref["rgb_reference"]).convert("RGBA"))
        image.save(out / "rgb_model_input.png")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cond = pipe.get_cond([image], resolution=1024)
            texture = pipe.sample_tex_slat(
                cond, pipe.models["tex_slat_flow_model_1024"], shape
            )
        pipe.image_cond_model.cpu()
        del cond
        assert (
            torch.equal(shape.coords, texture.coords)
            and torch.isfinite(shape.feats).all()
            and torch.isfinite(texture.feats).all()
        )
        np.savez_compressed(
            out / "rgb_latents.npz",
            coords=shape.coords[:, 1:].cpu().numpy(),
            shape=shape.feats.float().cpu().numpy(),
            texture=texture.feats.float().cpu().numpy(),
        )
        write(
            out / "rgb_cache.json",
            dict(
                fresh=True,
                low_geometry_sha256=sha(case["pair"]["low_geometry"]),
                mesh_sha256=sha(case["geometry_cache"]),
                rgb_sha256=sha(ref["rgb_reference"]),
                latent_sha256=sha(out / "rgb_latents.npz"),
                sampler=pipe.tex_slat_sampler_params,
                seed=42,
                active_tokens=len(shape.coords),
            ),
        )
        stage("normal_dit16k")
        s = norm(shape, stats["shape_slat_normalization"])
        t = norm(texture, stats["tex_slat_normalization"])
        concat = sparse_cat([s, t], dim=-1)
        normal_path = Path(ref["ws_normal_reference"])
        normal_input = (
            NormalDiffusionDataset._load_image(
                SimpleNamespace(image_size=512),
                str(normal_path.parent),
                dict(file_path=normal_path.name),
            )
            .unsqueeze(0)
            .cuda()
        )
        Image.fromarray(
            (normal_input[0].permute(1, 2, 0).cpu().numpy() * 255)
            .round()
            .clip(0, 255)
            .astype("uint8")
        ).save(out / "ws_model_input.png")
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
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = (
                FlowEulerCfgSampler(sigma_min=1e-5)
                .sample(
                    den,
                    noise=noise,
                    cond=normal_cond,
                    neg_cond=torch.zeros_like(normal_cond),
                    concat_cond=concat,
                    steps=12,
                    guidance_strength=3.0,
                    rescale_t=1.0,
                    verbose=False,
                )
                .samples
            )
        den.cpu()
        del s, t, concat, noise, normal_cond
        latent = norm(pred, stats["pbr_slat_normalization"], inverse=True)
        del pred
        assert torch.isfinite(latent.feats).all()
        np.savez_compressed(
            out / "normal_latents.npz",
            coords=latent.coords[:, 1:].cpu().numpy(),
            normal=latent.feats.float().cpu().numpy(),
        )
        stage("validate_export_atlas")
        # Validate/repack unsupported UV charts through the established backend; no surface repair.
        export_mesh = mesh
        uv_fallback = None
        try:
            prepared = prepare_mesh(mesh, uv_policy="preserve", texture_size=2048)
        except ValueError as failure:
            if not str(failure).startswith("input UV cannot encode voxel field:"):
                raise
            from data_toolkit.synthetic.triplanar_bake import (
                unwrap_nonoverlapping,
                load_policy,
            )

            chart_dir = out / "uv_partition"
            chart_dir.mkdir()
            destinations, mappings, atlas = unwrap_nonoverlapping(
                [mesh],
                load_policy(resolution=2048),
                chart_dir,
                timing=lambda label: print(label, flush=True),
            )
            mapped = mappings[0]
            dest_uv = np.asarray(destinations[0].visual.uv)[destinations[0].faces]
            restored_uv = np.empty((len(mesh.faces), 3, 2), float)
            for k in range(3):
                restored_uv[
                    mapped["clean_face_ids"], mapped["corner_permutation"][:, k]
                ] = dest_uv[:, k]
            export_mesh = trimesh.Trimesh(
                vertices=z["positions"],
                vertex_normals=z["normals"],
                faces=np.arange(len(z["positions"])).reshape(-1, 3),
                process=False,
                visual=trimesh.visual.TextureVisuals(uv=restored_uv.reshape(-1, 2)),
            )
            prepared = prepare_mesh(
                export_mesh, uv_policy="preserve", texture_size=2048
            )
            uv_fallback = dict(
                reason=str(failure),
                policy="existing unwrap_nonoverlapping with chart partition; triangle positions/normals/order retained",
                atlas=atlas,
            )
        write(
            out / "input_export_gate.json",
            dict(**prepared["audit"], uv_fallback=uv_fallback),
        )
        del prepared
        stage("decode_and_compose_low_residual")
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
        assert torch.isfinite(residual).all() and torch.isfinite(pbr.feats).all()
        stage("bake_preserved_low_uv")
        baked = bake_mesh(
            export_mesh,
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
            alpha_mode="BLEND",
        )
        # Restore original world geometry exactly per face corner after reversible model normalization.
        f = np.asarray(baked.faces).copy()
        model_from_export = np.array(
            [[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], float
        )
        restore = z["model_to_gltf"] @ model_from_export
        restored = trimesh.transform_points(baked.vertices, restore)
        extent = np.ptp(z["original_gltf_positions"], axis=0).max()
        error = float(
            np.abs(restored[f].reshape(-1, 3) - z["original_gltf_positions"]).max()
        )
        assert error < max(1e-6, extent * 2e-6)
        positions = np.empty_like(restored)
        normals = np.empty_like(restored)
        positions[f.reshape(-1)] = z["original_gltf_positions"]
        normals[f.reshape(-1)] = z["original_gltf_normals"]
        np.testing.assert_array_equal(
            positions[f].reshape(-1, 3), z["original_gltf_positions"]
        )
        np.testing.assert_array_equal(
            normals[f].reshape(-1, 3), z["original_gltf_normals"]
        )
        tangents = baked.bake_tangents.copy()
        tangents[:, :3] = tangents[:, :3] @ restore[:3, :3].T
        tangents[:, :3] /= np.linalg.norm(tangents[:, :3], axis=1, keepdims=True)
        final = BakedMesh(
            vertices=positions,
            vertex_normals=normals,
            faces=f,
            process=False,
            visual=trimesh.visual.TextureVisuals(
                uv=np.asarray(baked.visual.uv).copy(), material=baked.visual.material
            ),
        )
        final.bake_tangents = tangents
        final.metadata.update(baked.metadata)
        dest = out / "generated.glb"
        final.export(dest)
        stage("serialized_validation")
        document, binary = glb.unpack(dest.read_bytes())
        prim = list(glb.active_primitives(document))[0][1]
        attrs = prim["attributes"]
        faces = glb.accessor(document, binary, prim["indices"]).reshape(-1, 3)
        p = glb.accessor(document, binary, attrs["POSITION"])
        n = glb.accessor(document, binary, attrs["NORMAL"])
        uv = glb.accessor(document, binary, attrs["TEXCOORD_0"])
        tan = glb.accessor(document, binary, attrs["TANGENT"])
        np.testing.assert_array_equal(
            p[faces].reshape(-1, 3), z["original_gltf_positions"].astype("float32")
        )
        np.testing.assert_allclose(
            n[faces].reshape(-1, 3), z["original_gltf_normals"], atol=2e-7, rtol=0
        )
        expected_uv = np.asarray(final.visual.uv)[f].reshape(-1, 2).copy()
        expected_uv[:, 1] = 1 - expected_uv[:, 1]
        np.testing.assert_allclose(
            uv[faces].reshape(-1, 2), expected_uv, atol=1e-7, rtol=0
        )
        from eval.lib.normal_frames import uv_tangent_frame

        canonical_t, canonical_w = uv_tangent_frame(p, faces, uv, n, flip_v=True)
        assert np.isfinite(canonical_t).all()
        dots = (canonical_t * tan[faces, :3]).sum(-1)
        assert dots.min() > 0.999, "Restored Mikk tangent mismatch"
        np.testing.assert_array_equal(canonical_w, tan[faces, 3])
        maps = []
        for i, entry in enumerate(document["images"]):
            v = document["bufferViews"][entry["bufferView"]]
            start = v.get("byteOffset", 0)
            im = Image.open(io.BytesIO(binary[start : start + v["byteLength"]]))
            im.load()
            assert im.size == (2048, 2048)
            im.save(out / ("texture_" + str(i) + ".png"))
            maps.append(dict(index=i, size=list(im.size), mode=im.mode))
        assert document["materials"][0]["alphaMode"] == "BLEND"
        assert "normalTexture" in document["materials"][0]
        write(
            out / "result.json",
            dict(
                status="complete",
                asset=a.asset,
                lod=a.lod,
                triangles=len(faces),
                path=str(dest),
                sha256=sha(dest),
                method="D16_MS",
                step=16000,
                normal_vae_step=3000,
                weights=weights,
                settings=case["settings"],
                input_contract_sha256=case["input_contract_sha256"],
                geometry_positions_exact_float32=True,
                authored_normals_max_error=float(
                    abs(n[faces].reshape(-1, 3) - z["original_gltf_normals"]).max()
                ),
                uv_preserved=uv_fallback is None,
                uv_fallback=uv_fallback,
                tangent_min_dot=float(dots.min()),
                pre_restore_roundtrip_error=error,
                bake=baked.metadata["voxel_bake"],
                maps=maps,
                timings=times,
                wall_seconds=time.time() - started,
                peak_gpu_gib=torch.cuda.max_memory_allocated() / 2**30,
                oracle_textures_consumed=False,
                target_latents_consumed=False,
            ),
        )
        stage("complete")
    except Exception as e:
        write(
            out / "result.json",
            dict(
                status="failed",
                asset=a.asset,
                lod=a.lod,
                reason=repr(e),
                traceback=traceback.format_exc(),
                timings=times,
                wall_seconds=time.time() - started,
            ),
        )
        raise
