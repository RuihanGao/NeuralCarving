"""Original-surface B2 assembly, diagnostic candidates and fail-closed admission."""

import hashlib
import json
from pathlib import Path
import numpy as np
from data_toolkit.synthetic import assembly_audit as audit
from data_toolkit.synthetic import inherited_uv_glb as glb
from data_toolkit.synthetic import triplanar_bake as bake
from data_toolkit.synthetic.triplanar_material import load_material
from data_toolkit.synthetic.inherited_uv_contract import policy_hash
from data_toolkit.synthetic.triplanar_rejections import guard as geometry_guard


def implementation_hashes():
    from data_toolkit.synthetic.inherited_uv_assemble import (
        implementation_hashes as inherited,
    )

    root = Path(__file__).resolve().parents[2]
    result = inherited()
    for p in Path(__file__).parent.glob("triplanar*"):
        if p.is_file():
            result[str(p.relative_to(root))] = audit.sha_file(p)
    for name in (
        "data_toolkit/synthetic/strict_uv_policy.py",
        "data_toolkit/inherited_uv_dump.py",
        "data_toolkit/synthetic/geometry_failure_evidence.py",
    ):
        result[name] = audit.sha_file(root / name)
    return result


def serial(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    return value


def build(source_paths, materials, parts, output, cfg=None, *, timing=None,
          geometry_uid=None, rejection_root=None):
    """Build a candidate; identified curation calls require a shared rejection root.

    Anonymous analytic fixtures retain the original unfiltered path. Population
    callers must provide both geometry_uid and rejection_root across all variants.
    """
    if geometry_uid is None and rejection_root is None:
        return _build(source_paths, materials, parts, output, cfg, timing=timing)
    if geometry_uid is None or rejection_root is None:
        raise ValueError("geometry_uid and rejection_root must be supplied together")
    cfg = cfg or bake.load_policy()
    with geometry_guard(geometry_uid, rejection_root, source_paths, cfg,
                        artifacts=output, implementation=implementation_hashes()):
        return _build(source_paths, materials, parts, output, cfg, timing=timing)


def _build(source_paths, materials, parts, output, cfg=None, *, timing=None):
    if not (len(source_paths) == len(materials) == len(parts)) or not parts:
        raise ValueError("incomplete per-part assembly inputs")
    mark = timing or (lambda stage: None)
    mark("source_prepare")
    cfg = cfg or bake.load_policy()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sources = []
    for path, part, material in zip(source_paths, parts, materials):
        mesh, origins = glb.load_source(
            path, require_uv=False, generate_missing_normals=True
        )
        sources.append(mesh)
        part.update(
            source_path=str(path),
            source_sha256=audit.sha_file(path),
            material_id=material["id"],
            material_directory=material["dir"],
            components=[dict(id=o["component_id"]) for o in origins],
            source_corner_provenance=origins,
            material_files={
                name: audit.sha_file(Path(material["dir"]) / name)
                for name in (
                    "basecolor.png",
                    "normal.png",
                    "roughness.png",
                    "metallic.png",
                )
            },
        )
        if (
            material.get("files") is not None
            and material["files"] != part["material_files"]
        ):
            raise ValueError("material input hash mismatch")
    clean, lineage, transform = bake.prepare(sources, cfg)
    transform["source_part_ids"] = [p["source_part_id"] for p in parts]
    for i, (source, mapping) in enumerate(zip(sources, lineage)):
        np.savez_compressed(
            output / f"source_{i:02d}.npz",
            positions=source.vertices,
            normals=source.vertex_normals,
            faces=source.faces,
            original_face_ids=mapping["original_face_ids"],
            removed_face_ids=mapping["removed_face_ids"],
        )
    dest, mappings, atlas = bake.unwrap_nonoverlapping(clean, cfg, output, timing=timing)
    mark("atlas_audit_save")
    audit.atomic_json(output / "atlas.json", atlas)
    for i, mapping in enumerate(mappings):
        np.savez_compressed(output / f"mapping_{i:02d}.npz", **mapping)
    mark("material_decode")
    unique = {directory: load_material(directory) for directory in dict.fromkeys(m["dir"] for m in materials)}
    mark("triplanar_bake")
    maps, report = bake.bake(
        clean,
        dest,
        mappings,
        [unique[m["dir"]] for m in materials],
        atlas,
        cfg,
        output / "maps",
    )
    mark("assembly_audit_prepare")
    bake.attach_material(dest, maps)
    for mesh, part, line, mapping in zip(dest, parts, lineage, mappings):
        uv = mesh.visual.uv[mesh.faces] * [atlas["width"], atlas["height"]]
        uv_area = abs(np.cross(uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0])) * 0.5
        part.update(
            outcome="prepared",
            cleanup=serial(line),
            atlas_chart_count=len(np.unique(mapping["chart_ids"])),
            atlas_vertex_expansion=mapping["atlas_vertex_count"]
            / mapping["input_vertex_count"],
            texels_per_unit_quantiles=np.quantile(
                np.sqrt(uv_area / mesh.area_faces), [0, 0.5, 1]
            ).tolist(),
            triplanar_context=dict(
                policy=cfg,
                source_sha256=part["source_sha256"],
                normalization=transform,
                chart_ids=mapping["chart_ids"].tolist(),
                original_face_ids=line["original_face_ids"][
                    mapping["clean_face_ids"]
                ].tolist(),
                corner_permutation=mapping["corner_permutation"].tolist(),
                cleanup=serial(line),
                atlas=atlas,
                bake=report,
                material_id=part["material_id"],
                material_files=part["material_files"],
            ),
        )
    mark("assembled_glb_export_validate")
    blob, validation = glb.export(
        dest, parts, cfg, failure_path=output / "rejected_export.glb"
    )
    target = output / "assembled.glb"
    target.write_bytes(blob)
    audit.verify_export(blob, parts)
    record = dict(
        status="candidate",
        path=str(target),
        output_sha256=audit.sha_file(target),
        parts=parts,
        normalization=transform,
        atlas=atlas,
        bake=report,
        serialized_validation=validation,
        policy=cfg,
        implementation_sha256=implementation_hashes(),
    )
    audit.atomic_json(output / "audit.json", record)
    mark(None)
    return record


def validate_evidence(e, source_hash, cfg, implementation):
    from data_toolkit.synthetic.inherited_uv_assemble import (
        validate_evidence as inherited,
    )

    if (
        e.get("uv_policy") != "xatlas_triplanar_baked"
        or not e.get("original_surface_reference_pass")
        or not e.get("bake_sampling_gate_pass")
        or e.get("material_scope") != "reviewed_isotropic"
        or not e.get("isotropic_review")
    ):
        raise ValueError("B2 missing bake or isotropic production evidence")
    return inherited(e, source_hash, cfg, implementation)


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
    geometry_rejection_root=None,
    **options,
):
    a = _audit
    cfg = bake.load_policy(policy_path)
    if (
        options.get("subdivide_max_edge") is not None
        or options.get("uv_gate", -1) != -1
        or options.get("uv_min_coverage", 0) != 0
    ):
        raise ValueError("B2 cannot use legacy geometry/UV repairs")
    if not materials or any(p["outcome"] == "rejected" for p in a.data["parts"]):
        raise ValueError("B2 incomplete input inventory")
    candidate = a.output / "candidates" / a.sha
    sources = [p["source_path"] for p in a.data["parts"]]
    with geometry_guard(uid, geometry_rejection_root or a.output / "geometry_rejections",
                        sources, cfg, artifacts=candidate, implementation=implementation_hashes()):
        rng = np.random.default_rng(
            int.from_bytes(
                hashlib.sha256(f"{uid}:v{variant_k:02d}".encode()).digest()[:8], "big"
            )
        )
        selected = [materials[int(rng.integers(len(materials)))] for p in a.data["parts"]]
        row = _build(sources, selected, a.data["parts"], candidate, cfg)
    a.data.update(
        uv_policy="xatlas_triplanar_baked",
        triplanar_policy=cfg,
        policy_sha256=policy_hash(cfg),
        implementation_sha256=implementation_hashes(),
        normalization=row["normalization"],
        output_sha256=row["output_sha256"],
        candidate_path=row["path"],
        assembled_part_ids=[p["source_part_id"] for p in row["parts"]],
    )
    expected = a.data.get("expected_material_hashes")
    if expected is not None and any(
        expected.get(p["material_id"]) != p["material_files"] for p in row["parts"]
    ):
        raise ValueError("B2 material hashes differ from inventory")
    if render_evidence is None:
        a.data.update(pending_review=True, reason="render_evidence_required")
        return None
    evidence = validate_evidence(
        json.loads(Path(render_evidence).read_text()),
        row["output_sha256"],
        cfg,
        implementation_hashes(),
    )
    if set(evidence["part_visibility"]) != set(a.data["assembled_part_ids"]):
        raise ValueError("B2 incomplete part visibility")
    a.data.update(normal_fixture_pass=True, render_evidence=evidence)
    target = Path(output_root) / (a.sha + ".glb")
    target.write_bytes(Path(row["path"]).read_bytes())
    return dict(
        sha256=a.sha,
        uid=uid,
        variant_k=variant_k,
        local_path=str(target),
        num_parts=len(row["parts"]),
        uv_policy="xatlas_triplanar_baked",
        filter_rule_version=cfg["version"],
        final_status="pass_strict",
    )


def admission(raw, r):
    cfg = bake.load_policy()
    if r.get("triplanar_policy") != cfg:
        raise ValueError("stale B2 policy")
    ids = [p["source_part_id"] for p in r["parts"]]
    if (
        r.get("source_part_count") != len(ids)
        or len(ids) != len(set(ids))
        or set(r["normalization"]["source_part_ids"]) != set(ids)
    ):
        raise ValueError("B2 part inventory mismatch")
    inventory = r["inventory_provenance"]
    if "path" in inventory:
        if audit.sha_file(inventory["path"]) != inventory["sha256"]:
            raise ValueError("stale source inventory")
        files = set(json.loads(Path(inventory["path"]).read_text())["assets"][r["uid"]])
    else:
        files = set(inventory["files"])
    if files != {p["part_file"] for p in r["parts"]}:
        raise ValueError("B2 source file inventory mismatch")
    for part in r["parts"]:
        if audit.sha_file(part["source_path"]) != part["source_sha256"]:
            raise ValueError("stale B2 source")
        for name, digest in part["material_files"].items():
            if audit.sha_file(Path(part["material_directory"]) / name) != digest:
                raise ValueError("stale B2 material")
    glb.validate(raw.read_bytes(), policy=cfg)
    e = validate_evidence(
        r["render_evidence"], r["output_sha256"], cfg, implementation_hashes()
    )
    if set(e["part_visibility"]) != set(ids):
        raise ValueError("B2 part visibility mismatch")
    return r
