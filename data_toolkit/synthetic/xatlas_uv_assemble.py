"""Regenerated-policy assembly: final UVs, TPV, Mikk, export and explicit review."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from data_toolkit.synthetic import assembly_audit as audit
from data_toolkit.synthetic import inherited_uv_glb as glb
from data_toolkit.synthetic.inherited_uv_contract import (
    derivatives,
    weighted_quantile,
    load_policy as thresholds,
    policy_hash,
    require_pass,
)
from data_toolkit.synthetic.xatlas_uv_unwrap import (
    load_policy,
    make_mesh,
    unwrap,
    instrument,
)
from data_toolkit.synthetic.xatlas_uv_orientation import solve
from data_toolkit.synthetic.xatlas_uv_contract import geometry_audit, audit_mesh
from data_toolkit.synthetic.xatlas_uv_pack import pack


def implementation_hashes():
    from data_toolkit.synthetic.inherited_uv_assemble import (
        implementation_hashes as inherited,
    )

    root = Path(__file__).resolve().parents[2]
    result = inherited()
    for p in sorted(Path(__file__).parent.glob("xatlas_uv_*")):
        if p.is_file():
            result[str(p.relative_to(root))] = audit.sha_file(p)
    return result


def normalize_asset(meshes):
    bounds = np.array([m.bounds for m in meshes])
    lo = bounds[:, 0].min(0)
    hi = bounds[:, 1].max(0)
    extent = float(np.max(hi - lo))
    if extent <= 0:
        raise ValueError("invalid asset extent")
    center = (lo + hi) / 2
    scale = 0.99999 / extent
    for mesh in meshes:
        normals = np.array(mesh.vertex_normals)
        mesh.vertices = (mesh.vertices - center) * scale
        mesh._cache["vertex_normals"] = normals
    return dict(
        bounds=[lo.tolist(), hi.tolist()],
        center=center.tolist(),
        scale=scale,
        formula="(vertices - center) * scale",
        complete=True,
    )


def density(mesh, size, resolution):
    _, t, b = derivatives(mesh.vertices, mesh.faces, mesh.visual.uv)
    values = (
        size
        / resolution
        / np.sqrt(np.linalg.norm(t, axis=1) * np.linalg.norm(b, axis=1))
    )
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError("TPV-1:unmeasurable_density")
    return values


def finalize_part(mesh, charts, solver, material, cfg=None):
    cfg = cfg or load_policy()
    charts = np.asarray(charts, dtype=np.int64)
    directory = Path(material["dir"])
    files = material.get("files")
    names = ("basecolor.png", "normal.png", "roughness.png", "metallic.png")
    hashes = {
        n: audit.sha_file(directory / n) for n in names if (directory / n).exists()
    }
    if files is not None and files != hashes:
        raise ValueError("material_hash_mismatch")
    with Image.open(directory / "basecolor.png") as im:
        width, height = im.size
    with Image.open(directory / "normal.png") as im:
        normal_size = im.size
    if width != height or normal_size != (width, height):
        raise ValueError("TPV-1:incompatible_map_dimensions")
    values = density(mesh, width, cfg["tpv"]["resolution"])
    before = weighted_quantile(values, mesh.area_faces, 0.5)
    scale = cfg["tpv"]["target"] / before
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("TPV-1:invalid_scale")
    mesh.visual.uv = np.asarray(mesh.visual.uv) * scale
    uv, packing = pack(mesh, charts, cfg["packer"]["padding_texels"] / width)
    mesh.visual.uv = uv
    values = density(mesh, width, cfg["tpv"]["resolution"])
    median = weighted_quantile(values, mesh.area_faces, 0.5)
    if not np.isclose(
        median, cfg["tpv"]["target"], rtol=thresholds()["tpv_relative_tolerance"]
    ):
        raise ValueError("TPV-1:remeasurement_failed")
    report = audit_mesh(mesh, charts, "X3", solver, cfg)
    require_pass(report["anchor_aware"])
    # Import legacy material construction only; no legacy UV/tangent processing.
    from data_toolkit.synthetic.assemble import build_pbr_material

    info = dict(
        material,
        id=material["id"],
        has_roughness="roughness.png" in hashes,
        has_metallic="metallic.png" in hashes,
    )
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=uv, material=build_pbr_material(info, mat_name=material["id"])
    )
    _, t, b = derivatives(mesh.vertices, mesh.faces, uv)
    D = np.stack([t, b], axis=-1)
    singular = np.linalg.svd(D, compute_uv=False)
    return dict(
        TPV_target=cfg["tpv"]["target"],
        TPV_measured=median,
        tpv_scale=scale,
        tpv_before=before,
        texture_size=width,
        tpv_resolution=cfg["tpv"]["resolution"],
        tpv_band=cfg["tpv"]["band"],
        tpv_statistic="3D-area-weighted-median",
        tpv_quantiles={
            str(q): weighted_quantile(values, mesh.area_faces, q)
            for q in (0, 0.01, 0.05, 0.5, 0.95, 0.99, 1)
        },
        anisotropy_quantiles={
            str(q): weighted_quantile(
                singular[:, 0] / singular[:, 1], mesh.area_faces, q
            )
            for q in (0.5, 0.95, 1)
        },
        material_files=hashes,
        material_directory=str(directory.resolve()),
        material_id=material["id"],
        packing=packing,
        final_uv_audit=report,
        xatlas_context=dict(
            chart_ids=charts.tolist(),
            solver=solver,
            policy=cfg,
            instrument=instrument(),
        ),
    )


def validate_evidence(e, source_hash, cfg, implementation):
    from data_toolkit.synthetic.inherited_uv_assemble import (
        validate_evidence as inherited,
    )

    if (
        e.get("uv_policy") != "xatlas_regenerated"
        or e.get("xatlas_instrument") != instrument()
    ):
        raise ValueError("stale_or_incompatible_xatlas_evidence")
    return inherited(e, source_hash, cfg, implementation)


def inspect_export(blob, cfg, parts=None, meshes=None):
    """Continue independent final-UV, anchor, TBN and material checks per part."""
    j, binary = glb.unpack(blob)
    results = {}
    expected = {p["source_part_id"]: (p, m) for p, m in zip(parts or [], meshes or [])}
    from data_toolkit.synthetic.inherited_uv_contract import check_tangents

    for mesh, prim in glb.active_primitives(j):
        extra = mesh["extras"]
        ident = extra["source_part_id"]
        attrs = {
            k: glb.accessor(j, binary, prim["attributes"][k])
            for k in ("POSITION", "NORMAL", "TEXCOORD_0", "TANGENT")
        }
        f = glb.accessor(j, binary, prim["indices"]).reshape(-1, 3)
        uv = attrs["TEXCOORD_0"].astype(float)
        uv[:, 1] = 1 - uv[:, 1]
        m = make_mesh(attrs["POSITION"], f, attrs["NORMAL"], uv)
        context = extra["xatlas_context"]
        result = {}
        result["final_uv"] = audit_mesh(
            m, np.asarray(context["chart_ids"]), "X3", context["solver"], cfg
        )
        try:
            result["tbn"] = check_tangents(
                attrs["POSITION"],
                f,
                attrs["TEXCOORD_0"],
                attrs["NORMAL"],
                attrs["TANGENT"],
            )
            result["tbn_status"] = "pass"
        except Exception as exc:
            result.update(tbn_status="fail", tbn_reason=str(exc))
        try:
            glb.material_check(j, prim)
            result["material_status"] = "pass"
        except Exception as exc:
            result.update(material_status="fail", material_reason=str(exc))
        if ident in expected:
            part, original = expected[ident]
            original_uv = np.asarray(original.visual.uv)[original.faces].copy()
            original_uv[..., 1] = 1 - original_uv[..., 1]
            arrays = {
                "POSITION": np.asarray(original.vertices)[original.faces],
                "NORMAL": np.asarray(original.vertex_normals)[original.faces],
                "TEXCOORD_0": original_uv,
            }
            result["corner_roundtrip"] = {
                k: bool(
                    attrs[k][f].shape == v.shape
                    and np.allclose(
                        attrs[k][f], v, atol=thresholds()["roundtrip_atol"], rtol=0
                    )
                )
                for k, v in arrays.items()
            }
            values = density(m, part["texture_size"], cfg["tpv"]["resolution"])
            measured = weighted_quantile(values, m.area_faces, 0.5)
            result["tpv_serialized"] = measured
            result["tpv_serialized_status"] = (
                "pass"
                if np.isclose(
                    measured,
                    part["TPV_measured"],
                    rtol=thresholds()["tpv_relative_tolerance"],
                )
                else "fail"
            )
        results[ident] = result
    return results


def finalize_run(out):
    out = Path(out).resolve()
    cfg = load_policy()
    catalog = json.loads((out / "inventory.json").read_text())["assets"]
    materials = json.loads((out / "materials.json").read_text())
    summary = []
    for uid, inventory in catalog.items():
        destination = out / "x3" / uid
        destination.mkdir(parents=True, exist_ok=True)
        record = dict(
            uid=uid,
            uv_policy="xatlas_regenerated",
            status="rejected",
            parts=[],
            source_eligible=False,
            policy=cfg,
            implementation_sha256=implementation_hashes(),
            export_status="not_run",
            render_status="not_run",
            reconstruction_status="not_run",
        )
        try:
            meshes = []
            parts = []
            for r in inventory:
                directory = out / "intermediates" / uid / Path(r["part"]).stem
                decision = json.loads((directory / "result.json").read_text())
                if (
                    decision.get("arms", {})
                    .get("X3", {})
                    .get("anchor_aware", {})
                    .get("final_status")
                    != "pass"
                ):
                    raise ValueError("all_parts_source_eligibility_failed")
                arrays = np.load(directory / "x1.npz")
                uv = np.load(directory / "x3_uv.npz")["uv"]
                m = make_mesh(
                    arrays["positions"], arrays["faces"], arrays["normals"], uv
                )
                meshes.append(m)
                parts.append(
                    dict(
                        source_part_id=uid + "/" + r["part"],
                        source_path=str(
                            out / "source_parts/textured_part_glbs" / uid / r["part"]
                        ),
                        source_sha256=r["sha256"],
                        components=[
                            dict(id=x["component_id"]) for x in decision["origins"]
                        ],
                        source_corner_provenance=decision["origins"],
                        chart_ids=arrays["chart_ids"].tolist(),
                        solver=decision["arms"]["X3"]["solver"],
                        part_file=r["part"],
                    )
                )
            record["source_eligible"] = True
            record["normalization"] = normalize_asset(meshes)
            for m, part in zip(meshes, parts):
                mat = materials["materials"][
                    materials["assignments"][uid][part["part_file"]]
                ]
                part.update(
                    finalize_part(
                        m, part.pop("chart_ids"), part.pop("solver"), mat, cfg
                    )
                )
                part["source_geometry_sha256"] = audit.source_geometry_digest(
                    part["source_path"]
                )
                part["outcome"] = "prepared"
            record["parts"] = parts
            blob, reports = glb.export(
                meshes, parts, cfg, failure_path=destination / "rejected_export.glb"
            )
            path = destination / "candidate.glb"
            path.write_bytes(blob)
            # Remeasure on serialized float32 UVs, including the internal V flip.
            loaded, _ = glb.load_source(path)
            off = 0
            for m, part in zip(meshes, parts):
                j, b = glb.unpack(blob)
                me, prim = list(glb.active_primitives(j))[off]
                off += 1
                p = glb.accessor(j, b, prim["attributes"]["POSITION"])
                n = glb.accessor(j, b, prim["attributes"]["NORMAL"])
                uv = glb.accessor(j, b, prim["attributes"]["TEXCOORD_0"]).astype(float)
                uv[:, 1] = 1 - uv[:, 1]
                f = glb.accessor(j, b, prim["indices"]).reshape(-1, 3)
                reload = make_mesh(p, f, n, uv)
                v = density(reload, part["texture_size"], cfg["tpv"]["resolution"])
                med = weighted_quantile(v, reload.area_faces, 0.5)
                if not np.isclose(
                    med,
                    part["TPV_measured"],
                    rtol=thresholds()["tpv_relative_tolerance"],
                ):
                    raise ValueError("TPV-1:float32_roundtrip_failed")
                part.update(reports[part["source_part_id"]], tpv_serialized=med)
            record.update(
                status="pending_review",
                export_status="pass",
                candidate_path=str(path),
                output_sha256=hashlib.sha256(blob).hexdigest(),
                parts=parts,
                policy=cfg,
                policy_sha256=policy_hash(cfg),
                implementation_sha256=implementation_hashes(),
                render_status="pending_review",
            )
        except Exception as exc:
            record["reason"] = str(exc)
            if record["source_eligible"]:
                record["export_status"] = "fail"
                rejected = destination / "rejected_export.glb"
                if rejected.exists():
                    record["rejected_export_path"] = str(rejected)
                    record["rejected_export_sha256"] = audit.sha_file(rejected)
                    record["export_part_checks"] = inspect_export(
                        rejected.read_bytes(), cfg, parts, meshes
                    )
        audit.atomic_json(destination / "finalization.json", record)
        summary.append(record)
        print("FINALIZE", uid, record["status"], record.get("reason", ""), flush=True)
    audit.atomic_json(out / "finalization.json", summary)


def assemble(
    uid,
    variant_k,
    partverse_root,
    materials,
    output_root,
    *,
    _audit,
    policy_path=None,
    render_evidence=None,
    **options,
):
    a = _audit
    cfg = load_policy(policy_path)
    if (
        options.get("subdivide_max_edge") is not None
        or options.get("uv_gate", -1) != -1
        or options.get("uv_min_coverage", 0) != 0
    ):
        raise ValueError("regenerated strict UV cannot use legacy repairs/filters")
    if not materials:
        raise ValueError("empty_material_pool")
    a.data.update(
        uv_policy="xatlas_regenerated",
        xatlas_uv_policy=cfg,
        policy_sha256=policy_hash(cfg),
        implementation_sha256=implementation_hashes(),
        xatlas_instrument=instrument(),
    )
    # The regenerated pilot has its own pinned TPV configuration.
    a.data["requested_legacy_density_options"] = {
        k: options.get(k)
        for k in ("uv_density_target", "uv_density_res", "uv_density_band")
    }
    a.data["options"].update(
        uv_density_target=cfg["tpv"]["target"],
        uv_density_res=cfg["tpv"]["resolution"],
        uv_density_band=cfg["tpv"]["band"],
    )
    rng = np.random.default_rng(
        int.from_bytes(
            hashlib.sha256(f"{uid}:v{variant_k:02d}".encode()).digest()[:8], "big"
        )
    )
    selected = [materials[int(rng.integers(len(materials)))] for _ in a.data["parts"]]
    meshes = []
    for part, mat in zip(a.data["parts"], selected):
        part.update(material_id=mat["id"], uv_policy="xatlas_regenerated")
        if part["outcome"] == "rejected":
            continue
        try:
            a.stage("source_xatlas", part)
            source, origins = glb.load_source(part["source_path"], require_uv=False)
            require_pass(geometry_audit(source))
            mesh, arrays = unwrap(source, cfg)
            uv, solver = solve(mesh, arrays["chart_ids"], anchored=True, cfg=cfg)
            mesh.visual.uv = uv
            report = audit_mesh(mesh, arrays["chart_ids"], "X3", solver, cfg)
            part["source_uv_audit"] = report
            require_pass(report["anchor_aware"])
            part.update(
                source_geometry_sha256=audit.source_geometry_digest(
                    part["source_path"]
                ),
                source_corner_provenance=origins,
                chart_ids=arrays["chart_ids"].tolist(),
                solver=solver,
                outcome="prepared",
            )
            meshes.append(mesh)
        except Exception as exc:
            a.reject(str(exc), exc)
    if len(meshes) != len(a.data["parts"]):
        a.data["reason"] = "xatlas_source_failed"
        return None
    a.data["normalization"] = normalize_asset(meshes)
    a.data["normalization"]["source_part_ids"] = [
        p["source_part_id"] for p in a.data["parts"]
    ]
    for mesh, part, mat in zip(meshes, a.data["parts"], selected):
        a.stage("final_uv", part)
        part.update(
            finalize_part(mesh, part.pop("chart_ids"), part.pop("solver"), mat, cfg)
        )
        expected = a.data.get("expected_material_hashes")
        if expected is not None and expected.get(mat["id"]) != part["material_files"]:
            raise ValueError("material_hash_mismatch")
    blob, reports = glb.export(meshes, a.data["parts"], cfg)
    for part in a.data["parts"]:
        part.update(reports[part["source_part_id"]])
    a.data["assembled_part_ids"] = audit.verify_export(blob, a.data["parts"])
    a.data["output_sha256"] = hashlib.sha256(blob).hexdigest()
    candidate = a.output / "candidates" / f"{a.sha}.glb"
    candidate.parent.mkdir(exist_ok=True)
    candidate.write_bytes(blob)
    a.data["candidate_path"] = str(candidate.resolve())
    if render_evidence is None:
        a.data.update(pending_review=True, reason="render_evidence_required")
        return None
    evidence = validate_evidence(
        json.loads(Path(render_evidence).read_text()),
        a.data["output_sha256"],
        cfg,
        implementation_hashes(),
    )
    if set(evidence["part_visibility"]) != {
        p["source_part_id"] for p in a.data["parts"]
    }:
        raise ValueError("render_part_inventory_mismatch")
    a.data.update(normal_fixture_pass=True, render_evidence=evidence)
    for part in a.data["parts"]:
        part.update(final_status="pass_strict", normal_fixture_pass=True)
    output = Path(output_root) / f"{a.sha}.glb"
    output.write_bytes(blob)
    return dict(
        sha256=a.sha,
        uid=uid,
        variant_k=variant_k,
        local_path=str(output),
        num_parts=len(meshes),
        uv_policy="xatlas_regenerated",
        filter_rule_version=cfg["version"],
        final_status="pass_strict",
    )
