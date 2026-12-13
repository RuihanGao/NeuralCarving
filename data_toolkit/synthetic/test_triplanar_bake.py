"""B2 source correspondence, normal frames and atlas transport contracts."""

import copy
import numpy as np
import pytest
import trimesh
from data_toolkit.synthetic import triplanar_bake as bake
from data_toolkit.synthetic.triplanar_material import evaluate, sample_repeat


def tile(normal=(0, 0, 1)):
    return dict(
        basecolor=np.full((8, 8, 3), 0.4),
        normal=np.broadcast_to(normal, (8, 8, 3)).copy(),
        roughness=np.full((8, 8, 1), 0.7),
        metallic=np.zeros((8, 8, 1)),
    )


def test_flat_normal_all_octants_and_curved_transitions():
    rng = np.random.default_rng(17)
    n = rng.normal(size=(1000, 3))
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    p = rng.uniform(-0.5, 0.5, n.shape)
    result = evaluate(p, n, tile(), bake.load_policy()["material"])
    np.testing.assert_allclose(result["normal"], n, atol=1e-12)
    np.testing.assert_allclose(result["basecolor"], 0.4, atol=1e-12)


@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("sign", [-1, 1])
def test_signed_projection_direction(axis, sign):
    n = np.eye(3)[axis] * sign
    detail = np.array([0.3, 0.4, np.sqrt(0.75)])
    result = evaluate(
        np.zeros((1, 3)), n[None], tile(detail), bake.load_policy()["material"]
    )
    expected = (
        0.3 * np.eye(3)[(axis + 1) % 3]
        + 0.4 * sign * np.eye(3)[(axis + 2) % 3]
        + detail[2] * n
    )
    np.testing.assert_allclose(result["normal"][0], expected, atol=1e-12)


def test_repeat_pixel_center_and_seam_filter():
    image = np.arange(4).reshape(2, 2, 1).astype(float)
    np.testing.assert_allclose(
        sample_repeat(image, [[0.25, 0.75], [1.25, -0.25], [0, 0]])[:, 0], [0, 0, 1.5]
    )


def test_cleanup_is_derived_and_whole_asset_normalized():
    a = trimesh.creation.box()
    b = trimesh.creation.box()
    b.apply_translation([3, 0, 0])
    sources = [a, b]
    orig = [m.vertices.copy() for m in sources]
    clean, lineage, transform = bake.prepare(sources, bake.load_policy())
    for i, m in enumerate(clean):
        np.testing.assert_array_equal(sources[i].vertices, orig[i])
        np.testing.assert_allclose(
            m.vertices, (orig[i] - transform["center"]) * transform["scale"], atol=4e-8
        )
        np.testing.assert_array_equal(lineage[i]["original_face_ids"], np.arange(12))
    assert np.ptp(np.concatenate([m.vertices for m in clean]), axis=0).max() < 1


def test_corner_permutation_and_missing_face_rejected():
    source = np.array([[0, 1, 2], [2, 1, 3]])
    mapping, corners = bake.correspondence(source, np.arange(4), source[::-1, ::-1])
    np.testing.assert_array_equal(mapping, [1, 0])
    np.testing.assert_array_equal(corners, [[2, 1, 0], [2, 1, 0]])
    with pytest.raises(ValueError, match="correspondence"):
        bake.correspondence(source, np.arange(4), source[[0, 0]])


def test_shared_atlas_inherited_uv_independence_and_flat_bake(tmp_path):
    cfg = bake.load_policy(resolution=64)
    mesh = trimesh.creation.box()
    mesh.visual = trimesh.visual.TextureVisuals(
        uv=np.random.default_rng(1).random((8, 2))
    )
    clean, lineage, transform = bake.prepare([mesh], cfg)
    dest, mappings, info = bake.unwrap(clean, cfg)
    assert info["atlas_count"] == 1
    assert np.min(dest[0].visual.uv) >= 0 and np.max(dest[0].visual.uv) <= 1
    mesh.visual.uv[:] = 999
    other, _, _ = bake.unwrap(clean, cfg)
    np.testing.assert_array_equal(dest[0].visual.uv, other[0].visual.uv)
    maps, diagnostics = bake.bake(clean, dest, mappings, [tile()], info, cfg, tmp_path)
    assert diagnostics["conflicting_samples"] == 0
    assert diagnostics["uncovered_faces"] == 0
    mask = np.load(tmp_path / "coverage.npz")["coverage"] > 0
    np.testing.assert_allclose(
        np.asarray(maps["normal"])[mask],
        np.broadcast_to([128, 128, 255], (mask.sum(), 3)),
        atol=1,
    )


def test_overlap_rejected():
    uv = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    with pytest.raises(ValueError, match="overlap"):
        bake.rasterize(np.stack([uv, uv]), np.array([0, 1]), 8, 8, (0.5, 0.5))


def test_wrong_policy_rejected():
    cfg = copy.deepcopy(bake.load_policy())
    cfg["material"]["scale"] = 0
    with pytest.raises(ValueError):
        bake.check_policy(cfg)


@pytest.fixture
def exported_b2(tmp_path):
    from data_toolkit.synthetic.triplanar_assemble import build
    from PIL import Image

    source = tmp_path / "sphere.glb"
    trimesh.creation.icosphere(subdivisions=1).export(source)
    material = tmp_path / "material"
    material.mkdir()
    for name, color in [
        ("basecolor", (140, 160, 170)),
        ("normal", (150, 128, 252)),
        ("roughness", 170),
        ("metallic", 0),
    ]:
        Image.new("RGB" if isinstance(color, tuple) else "L", (16, 16), color).save(
            material / (name + ".png")
        )
    cfg = bake.load_policy(resolution=64)
    row = build(
        [source],
        [dict(id="test/directional", dir=str(material))],
        [dict(source_part_id="sphere/0.glb")],
        tmp_path / "output",
        cfg,
    )
    return row, cfg


def test_glb_roundtrip_and_stale_corner_and_map_rejection(exported_b2):
    from pathlib import Path
    from data_toolkit.synthetic import inherited_uv_glb as glb

    row, cfg = exported_b2
    blob = Path(row["path"]).read_bytes()
    assert glb.validate(blob, policy=cfg)["sphere/0.glb"]["source_correspondence_pass"]
    j, binary = glb.unpack(blob)
    mesh, prim = next(glb.active_primitives(j))
    mesh["extras"]["triplanar_context"]["serialized_corners_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stale corner"):
        glb.validate(glb.pack(j, binary), policy=cfg)
    j, binary = glb.unpack(blob)
    mesh, prim = next(glb.active_primitives(j))
    mesh["extras"]["triplanar_context"]["serialized_maps"]["normal"]["sha256"] = (
        "0" * 64
    )
    with pytest.raises(ValueError, match="stale baked maps"):
        glb.validate(glb.pack(j, binary), policy=cfg)


def test_b2_never_admits_test_policy_or_missing_review(exported_b2):
    from pathlib import Path
    from data_toolkit.synthetic.strict_uv_policy import policy_for_glb
    from data_toolkit.synthetic.triplanar_assemble import validate_evidence

    row, cfg = exported_b2
    with pytest.raises(ValueError, match="stale baked policy"):
        policy_for_glb(Path(row["path"]).read_bytes())
    with pytest.raises(ValueError, match="missing bake"):
        validate_evidence({}, row["output_sha256"], cfg, {})


def test_missing_normals_generation_is_explicit_and_deterministic(tmp_path):
    from data_toolkit.synthetic import inherited_uv_glb as glb

    source = trimesh.creation.icosphere(subdivisions=1).export(file_type="glb")
    j, binary = glb.unpack(source)
    for _, prim in glb.active_primitives(j):
        prim["attributes"].pop("NORMAL", None)
    path = tmp_path / "missing.glb"
    path.write_bytes(glb.pack(j, binary))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="missing_authored"):
        glb.load_source(path, require_uv=False)
    a, origins = glb.load_source(path, require_uv=False, generate_missing_normals=True)
    b, _ = glb.load_source(path, require_uv=False, generate_missing_normals=True)
    np.testing.assert_array_equal(a.vertex_normals, b.vertex_normals)
    assert origins[0]["normals_provenance"] == "generated-area-weighted"
    assert path.read_bytes() == original


def test_cleanup_accounts_for_native_xatlas_ignored_face():
    p = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [0, 1, 0],
            [0.2, 0.2, 0],
            [0.201, 0.2, 0],
            [0.2, 0.200001, 0],
        ]
    )
    mesh = trimesh.Trimesh(
        p,
        [[0, 1, 2], [3, 4, 5]],
        vertex_normals=np.tile([0, 0, 1], (6, 1)),
        process=False,
    )
    # Preserve the original v1 regression; v2 retains this positive-area face.
    legacy = bake.load_policy()
    legacy["version"] = "original-surface-triplanar-xatlas-v1"
    legacy["geometry"]["area_min"] = float(np.finfo(np.float32).eps)
    clean, lineage, _ = bake.prepare([mesh], legacy)
    np.testing.assert_array_equal(lineage[0]["removed_face_ids"], [1])
    assert len(mesh.faces) == 2 and len(clean[0].faces) == 1
    assert 0 < lineage[0]["removed_area_ratio"] < 1e-6

    cfg = bake.load_policy(resolution=64)
    clean, lineage, _ = bake.prepare([mesh], cfg)
    assert len(clean[0].faces) == 2
    assert len(lineage[0]["removed_face_ids"]) == 0
    dest, mappings, info = bake.unwrap(clean, cfg)
    assert info["coordinate_conditioning"]["scale"] > 1
    assert sorted(mappings[0]["clean_face_ids"]) == [0, 1]
    np.testing.assert_array_equal(dest[0].vertices[dest[0].faces], clean[0].vertices[clean[0].faces])


def test_chart_conditioning_refuses_degenerate_input():
    from data_toolkit.synthetic.xatlas_conditioning import chart_scale
    with pytest.raises(ValueError, match="positive-area"):
        chart_scale([np.zeros((1, 3, 3))])


def test_canvas_embedding_preserves_xatlas_pixel_scale():
    cfg = bake.load_policy(resolution=64)
    sources, _, _ = bake.prepare([trimesh.creation.icosphere(subdivisions=1)], cfg)
    dest, _, atlas = bake.unwrap(sources, cfg)
    assert (
        atlas["width"] == atlas["height"]
        and (atlas["width"] & (atlas["width"] - 1)) == 0
    )
    uv = dest[0].visual.uv
    assert (uv[:, 0] * atlas["width"]).max() <= atlas["packed_width"]
    assert ((1 - uv[:, 1]) * atlas["height"]).max() <= atlas["packed_height"] + 1e-6


def test_continuous_overlap_detects_subpixel_and_excludes_shared_edge():
    first = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    adjacent = np.array([[1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    tiny = first * 0.00001 + [0.4, 0.4]
    assert (
        bake.overlapping_charts(np.array([first, adjacent]), np.array([0, 0]), bins=8)
        == set()
    )
    assert bake.overlapping_charts(
        np.array([first, tiny]), np.array([0, 1]), bins=8
    ) == {0, 1}


def test_source_triangle_partition_preserves_parts_and_corners():
    cfg = bake.load_policy(resolution=64)
    sources, _, _ = bake.prepare([trimesh.creation.icosphere(subdivisions=1)], cfg)
    dest, mapping, _ = bake.unwrap(sources, cfg, isolated=[{0, 1, 2}])
    mp = mapping[0]
    sf = sources[0].faces[mp["clean_face_ids"][:, None], mp["corner_permutation"]]
    np.testing.assert_array_equal(
        dest[0].vertices[dest[0].faces], sources[0].vertices[sf]
    )
    assert sorted(mp["clean_face_ids"].tolist()) == list(range(len(sources[0].faces)))
    assert not bake.overlapping_charts(
        dest[0].visual.uv[dest[0].faces], mp["chart_ids"]
    )


def test_assembly_dispatch_stays_pending_without_review(exported_b2, tmp_path):
    import json
    import shutil
    from pathlib import Path
    from data_toolkit.synthetic.assemble import assemble_one

    row, cfg = exported_b2
    root = tmp_path / "partverse"
    source = root / "textured_part_glbs/fixture/0.glb"
    source.parent.mkdir(parents=True)
    shutil.copy2(row["parts"][0]["source_path"], source)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(cfg))
    output = tmp_path / "assembly"
    result = assemble_one(
        "fixture",
        0,
        str(root),
        [dict(id="test/directional", dir=row["parts"][0]["material_directory"])],
        str(output),
        uv_policy="xatlas_triplanar_baked",
        triplanar_policy=str(policy),
        expected_source_parts=["0.glb"],
    )
    assert result is None
    record = json.loads(next((output / "assembly_audit").glob("*.json")).read_text())
    assert record["status"] == "pending_review", record
    assert Path(record["candidate_path"]).exists()
    assert not list((output / "raw").glob("*.glb"))


def test_real_collapsed_uv_guard_is_persisted(tmp_path):
    import json
    from data_toolkit.synthetic import triplanar_rejections as reject
    mesh = bake.make_mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                          np.array([[0, 1, 2]]), np.tile([0, 0, 1], (3, 1)),
                          np.array([[0.5, 0], [0.5, 0.5], [0.5, 1]]))
    cfg = bake.load_policy()
    with pytest.raises(reject.GeometryValidationError, match="invalid atlas UV"):
        with reject.guard("collapsed", tmp_path, [], cfg, artifacts=tmp_path, implementation={}):
            bake.validate_uv(mesh, cfg)
    assert json.loads((tmp_path / "collapsed.json").read_text())["reason"] == "atlas_uv"


def test_actual_mikk_zero_tangent_guard_records_before_material_sampling(tmp_path):
    import json
    from pathlib import Path
    from data_toolkit.synthetic import triplanar_rejections as reject
    import os
    fixture = os.environ.get("NC_MIKK_SLIVER_FIXTURE")
    if not fixture:
        pytest.skip("Set NC_MIKK_SLIVER_FIXTURE to the authenticated private sliver fixture")
    data = np.load(fixture, allow_pickle=False)
    mesh = bake.make_mesh(data["vertices"], data["faces"], data["normals"], data["uvs"])
    mapping = dict(clean_face_ids=np.array([0]), corner_permutation=np.array([[0, 1, 2]]),
                   chart_ids=np.array([0]))
    cfg = bake.load_policy(resolution=64)
    with pytest.raises(reject.GeometryValidationError, match="invalid bake Mikk frame"):
        with reject.guard("sliver", tmp_path, [], cfg, artifacts=tmp_path, implementation={}):
            # No material exists: the actual native Mikk/length check must stop first.
            bake.bake([mesh], [mesh], [mapping], [None], dict(width=64, height=64), cfg, tmp_path / "maps")
    assert json.loads((tmp_path / "sliver.json").read_text())["reason"] == "bake_tangent"


def test_actual_serialized_tangent_validation_is_persisted(exported_b2, tmp_path):
    import json
    import struct
    from pathlib import Path
    from data_toolkit.synthetic import inherited_uv_glb as glb
    from data_toolkit.synthetic import triplanar_glb
    from data_toolkit.synthetic import triplanar_rejections as reject
    row, cfg = exported_b2
    j, binary = glb.unpack(Path(row["path"]).read_bytes())
    _, prim = next(glb.active_primitives(j))
    acc = j["accessors"][prim["attributes"]["TANGENT"]]
    offset = j["bufferViews"][acc["bufferView"]].get("byteOffset", 0) + acc.get("byteOffset", 0)
    struct.pack_into("<3f", binary, offset, 0, 0, 0)
    triplanar_glb.seal(j, binary)  # Test the frame guard, not the stale-evidence guard.
    with pytest.raises(reject.GeometryValidationError, match="final Mikk tangents"):
        with reject.guard("export", tmp_path, [], cfg, artifacts=tmp_path, implementation={}):
            glb.validate(glb.pack(j, binary), policy=cfg)
    assert json.loads((tmp_path / "export.json").read_text())["reason"] == "export_tangent"


def test_rejection_guard_preserves_successful_geometry_frames_and_maps(exported_b2, tmp_path):
    from pathlib import Path
    from data_toolkit.synthetic import inherited_uv_glb as glb
    from data_toolkit.synthetic import triplanar_glb
    from data_toolkit.synthetic.triplanar_assemble import build
    row, cfg = exported_b2
    part = row["parts"][0]
    guarded = build([part["source_path"]],
                    [dict(id=part["material_id"], dir=part["material_directory"])],
                    [dict(source_part_id=part["source_part_id"])], tmp_path / "guarded", cfg,
                    geometry_uid="sphere", rejection_root=tmp_path / "ledger")
    a, ab = glb.unpack(Path(row["path"]).read_bytes())
    b, bb = glb.unpack(Path(guarded["path"]).read_bytes())
    # JSON extras contain measured wall times. The embedded maps and serialized
    # geometry/frame buffer must be bitwise identical despite those timestamps.
    assert ab == bb
    for (_, pa), (_, pb) in zip(glb.active_primitives(a), glb.active_primitives(b)):
        aa, af = triplanar_glb.arrays(a, ab, pa)
        ba, bf = triplanar_glb.arrays(b, bb, pb)
        np.testing.assert_array_equal(af, bf)
        for key in aa:
            np.testing.assert_array_equal(aa[key][af], ba[key][bf])
        assert triplanar_glb.texture_identity(a, ab, a["materials"][pa["material"]]) == \
            triplanar_glb.texture_identity(b, bb, b["materials"][pb["material"]])
    assert not list((tmp_path / "ledger").glob("*.json"))
