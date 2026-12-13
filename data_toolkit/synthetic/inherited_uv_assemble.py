"""Inherited-UV assembly implementation; candidates require separate visual evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

from data_toolkit.synthetic import assembly_audit as audit
from data_toolkit.synthetic import inherited_uv_contract as contract
from data_toolkit.synthetic import inherited_uv_glb as glb


def implementation_hashes():
    root = Path(__file__).resolve().parents[2]
    names = [
        "data_toolkit/synthetic/" + n
        for n in (
            "assemble.py",
            "assembly_audit.py",
            "inherited_uv_assemble.py",
            "inherited_uv_contract.py",
            "inherited_uv_glb.py",
            "inherited_uv_policy.json",
            "inherited_uv_fixture.py",
        )
    ]
    names += [
        "eval/lib/normal_frames.py",
        "tools/validation/inherited_uv_render_gate.py",
        "tools/validation/inherited_uv_blender.py",
        "eval/blender/modalities.py",
    ]
    # Include vendored Mikk source, not a host-dependent compiled-binary hash.
    names += [
        "third_party/mikktspace/" + n
        for n in ("mikktspace.c", "mikktspace.h", "mikk_wrapper.c", "build.sh")
    ]
    return {n: audit.sha_file(root / n) for n in names}


def tpv(mesh, resolution, tex_size):
    _, t, b = contract.derivatives(mesh.vertices, mesh.faces, mesh.visual.uv)
    value = (
        tex_size
        / resolution
        / np.sqrt(np.linalg.norm(t, axis=1) * np.linalg.norm(b, axis=1))
    )
    if not np.isfinite(value).all() or np.any(value <= 0):
        raise ValueError("TPV-1:unmeasurable_density")
    return contract.weighted_quantile(value, mesh.area_faces, 0.5)


def normalize(mesh, target, resolution, tex_size, band, policy):
    if (
        target is None
        or not np.isfinite(target)
        or target <= 0
        or not np.isfinite(resolution)
        or resolution <= 0
        or tex_size <= 0
        or len(band) != 2
        or not np.isfinite(band).all()
        or not 0 < band[0] <= target <= band[1]
    ):
        raise ValueError("TPV-1:invalid_target_resolution_or_band")
    before = tpv(mesh, resolution, tex_size)
    scale = 1.0 if band[0] <= before <= band[1] else target / before
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("TPV-1:invalid_scale")
    # One affine map for the whole part; origin anchor leaves chart offsets
    # unchanged up to the common scalar. No independent island operations.
    uv = np.asarray(mesh.visual.uv) * scale
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv)
    after = tpv(mesh, resolution, tex_size)
    expected = before * scale
    if not np.isclose(after, expected, rtol=policy["tpv_relative_tolerance"], atol=0):
        raise ValueError("TPV-1:remeasurement_failed")
    if (
        not band[0] * (1 - policy["tpv_relative_tolerance"])
        <= after
        <= band[1] * (1 + policy["tpv_relative_tolerance"])
    ):
        raise ValueError("TPV-1:outside_band")
    return dict(
        TPV_target=target,
        TPV_measured=after,
        tpv_before=before,
        tpv_scale=scale,
        tpv_resolution=resolution,
        texture_size=tex_size,
        tpv_statistic="3D-area-weighted-median",
        tpv_band=list(band),
    )


def verify_evidence(path, source_hash, policy, implementation):
    return validate_evidence(
        json.loads(Path(path).read_text()), source_hash, policy, implementation
    )


def validate_evidence(e, source_hash, policy, implementation):
    if (
        e.get("schema") != "inherited-uv-render-v1"
        or e.get("source_sha256") != source_hash
        or e.get("policy_sha256") != contract.policy_hash(policy)
        or e.get("implementation_sha256") != implementation
    ):
        raise ValueError("stale_or_incompatible_render_evidence")
    if (
        not e.get("normal_fixture_pass")
        or e.get("visual_review", {}).get("verdict") != "pass"
        or not e.get("visual_review", {}).get("reviewer")
        or not e.get("visual_review", {}).get("notes")
    ):
        raise ValueError("required_render_review_not_passed")
    if (
        not e.get("blender_version")
        or not e.get("instrument_sha256")
        or not e.get("artifacts")
    ):
        raise ValueError("missing_render_provenance")
    if not {"analytic", "directional", "material", "part_boundaries"} <= set(
        e.get("coverage", [])
    ):
        raise ValueError("incomplete_render_coverage")
    controls = e.get("measurements", [])
    if (
        len(controls) != 9
        or sum(bool(x.get("expected_negative")) for x in controls) != 1
        or not all(
            np.isfinite(x.get("mean_angle_deg", np.nan))
            and (
                x["mean_angle_deg"] > 10
                if x.get("expected_negative")
                else x["mean_angle_deg"] < 2
            )
            for x in controls
        )
    ):
        raise ValueError("analytic_control_evidence_incomplete")
    if not e.get("part_visibility") or any(
        count < 20 for count in e["part_visibility"].values()
    ):
        raise ValueError("missing_part_visibility_evidence")
    for p, digest in e["artifacts"].items():
        if audit.sha_file(p) != digest:
            raise ValueError("render_artifact_hash_mismatch")
    return e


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
    from data_toolkit.synthetic import assemble as legacy

    a = _audit
    cfg = contract.load_policy(policy_path)
    implementation = implementation_hashes()
    import subprocess

    a.data["code_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2], text=True
    ).strip()
    a.data.update(
        uv_policy="inherited",
        filter_rule_version=cfg["version"],
        inherited_uv_policy=cfg,
        policy_sha256=contract.policy_hash(cfg),
        implementation_sha256=implementation,
        normal_fixture_pass=False,
    )
    if options.get("subdivide_max_edge") is not None:
        raise ValueError("strict inherited UV does not permit subdivision")
    if options.get("uv_gate", -1) != -1 or options.get("uv_min_coverage", 0) != 0:
        raise ValueError("strict inherited UV cannot use legacy atlas filters")
    if not materials:
        raise ValueError("empty_material_pool")
    rng = np.random.default_rng(legacy._stable_hash(f"{uid}:v{variant_k:02d}"))
    # Draw for every intended semantic part, including failed ones.
    selected = [materials[int(rng.integers(len(materials)))] for _ in a.data["parts"]]
    meshes = []
    for part, material in zip(a.data["parts"], selected):
        part.update(
            material_id=material["id"],
            uv_policy="inherited",
            asset_id=a.sha,
            part_id=part["source_part_id"],
            source_mesh_hash=part.get("source_sha256"),
        )
        if part["outcome"] == "rejected":
            continue
        try:
            a.stage("source_uv_audit", part)
            mesh, part["source_corner_provenance"] = glb.load_source(
                part["source_path"]
            )
            if mesh is None:
                raise ValueError("missing_source_mesh")
            report = contract.audit_mesh(mesh, cfg)
            part["source_uv_audit"] = report
            part["source_geometry_sha256"] = audit.source_geometry_digest(
                part["source_path"]
            )
            if audit.triangle_digest(mesh) != part["source_geometry_sha256"]:
                raise ValueError("loaded_geometry_mismatch")
            contract.require_pass(report)
            part["outcome"] = "prepared"
            meshes.append(mesh)
        except Exception as e:
            a.reject(str(e), e)
    source_reports = [p.get("source_uv_audit", {}) for p in a.data["parts"]]
    summary = {
        "attempted_parts": len(source_reports),
        "passed_parts": sum(r.get("final_status") == "pass" for r in source_reports),
    }
    for metric in (
        "uv_degenerate_surface_area_ratio",
        "uv_foldover_surface_area_ratio",
    ):
        known = all(
            metric in r and r.get("surface_area", 0) > 0 for r in source_reports
        )
        summary[metric] = (
            (
                sum(r[metric] * r["surface_area"] for r in source_reports)
                / sum(r["surface_area"] for r in source_reports)
            )
            if known
            else None
        )
    a.data["source_uv_summary"] = summary
    a.checkpoint()
    if len(meshes) != len(a.data["parts"]) or not meshes:
        a.data["reason"] = "inherited_uv_source_failed"
        return None
    bounds = np.array([m.bounds for m in meshes])
    low, high = bounds[:, 0].min(0), bounds[:, 1].max(0)
    extent = (high - low).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("invalid_geometry_extent")
    center, scale = (high + low) / 2, 0.99999 / extent
    a.data["normalization"] = dict(
        source_part_ids=[p["source_part_id"] for p in a.data["parts"]],
        bounds=[low.tolist(), high.tolist()],
        center=center.tolist(),
        scale=float(scale),
        formula="(vertices - center) * scale",
        complete=True,
    )
    for mesh, part, material in zip(meshes, a.data["parts"], selected):
        try:
            a.stage("final_uv_audit", part)
            legacy.rescale_part_preserving_normals(mesh, center, scale)
            with Image.open(Path(material["dir"]) / "basecolor.png") as im:
                if im.width != im.height:
                    raise ValueError(
                        "TPV-1:non_square_material_requires_explicit_density_policy"
                    )
                tex_size = im.width
            info = normalize(
                mesh,
                options["uv_density_target"],
                options["uv_density_res"],
                tex_size,
                options["uv_density_band"],
                cfg,
            )
            final = contract.audit_mesh(mesh, cfg)
            part.update(info)
            part["final_uv_audit"] = final
            contract.require_pass(final)
            for key in (
                "num_uv_islands",
                "num_geom_components",
                "island_handedness_set",
                "seam_rotation_p95_deg",
                "seam_rotation_median_deg",
            ):
                if not np.allclose(
                    part["source_uv_audit"][key], final[key], atol=1e-5, rtol=0
                ):
                    raise ValueError("TPV-1:orientation_changed:" + key)
            part.update(final)
            part["code_commit"] = a.data["code_commit"]
            a.stage("material", part)
            part["material_files"] = {
                name: audit.sha_file(Path(material["dir"]) / name)
                for name in (
                    "basecolor.png",
                    "normal.png",
                    "roughness.png",
                    "metallic.png",
                )
                if (Path(material["dir"]) / name).exists()
            }
            expected = a.data.get("expected_material_hashes")
            if (
                expected is not None
                and expected.get(material["id"]) != part["material_files"]
            ):
                raise ValueError("material_hash_mismatch")
            pbr = legacy.build_pbr_material(
                material, mat_name=part["source_part_id"] + ":" + material["id"]
            )
            mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=pbr)
        except Exception as e:
            a.reject(str(e), e)
    a.checkpoint()
    if any(p["outcome"] == "rejected" for p in a.data["parts"]):
        a.data["reason"] = "inherited_uv_final_failed"
        return None
    a.stage("tangent_export_reload")
    blob, reports = glb.export(meshes, a.data["parts"], cfg)
    for part in a.data["parts"]:
        part.update(reports[part["source_part_id"]])
    a.data["assembled_part_ids"] = audit.verify_export(blob, a.data["parts"])
    a.data["output_sha256"] = hashlib.sha256(blob).hexdigest()
    candidate = a.output / "candidates" / f"{a.sha}.glb"
    candidate.parent.mkdir(exist_ok=True)
    candidate.write_bytes(blob)
    a.data["candidate_path"] = str(candidate.resolve())
    a.stage("render_admission")
    if render_evidence is None:
        a.data.update(pending_review=True, reason="render_evidence_required")
        return None
    evidence = verify_evidence(
        render_evidence, a.data["output_sha256"], cfg, implementation
    )
    if set(evidence["part_visibility"]) != {
        p["source_part_id"] for p in a.data["parts"]
    }:
        raise ValueError("render_part_inventory_mismatch")
    a.data.update(
        normal_fixture_pass=True,
        render_evidence=evidence,
        render_evidence_sha256=audit.sha_file(render_evidence),
    )
    for part in a.data["parts"]:
        part.update(
            normal_fixture_pass=True,
            blender_version=evidence["blender_version"],
            final_status="pass_strict",
        )
    out = Path(output_root) / f"{a.sha}.glb"
    out.write_bytes(blob)
    return dict(
        sha256=a.sha,
        uid=uid,
        variant_k=variant_k,
        local_path=str(out),
        num_parts=len(meshes),
        uv_policy="inherited",
        filter_rule_version=cfg["version"],
        policy_sha256=contract.policy_hash(cfg),
        final_status="pass_strict",
    )
