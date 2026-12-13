"""Focused actual native, codec and baker tests. CUDA checks run in PSC snapshot."""
import copy
import os

import numpy as np
import pytest

from data_toolkit.ws_perturbation import (
    ENCODING, KEY, compose_normal, coordinate_order, decode_byte, encode_byte,
    read_field, validate_residual, write_field,
)


@pytest.fixture(scope="module")
def torch():
    return pytest.importorskip("torch")


@pytest.fixture(scope="module")
def backend():
    if os.environ.get("INHERITED_UV_CPU_BUILD"):
        from tools.validation.inherited_uv_cpu_backend import load_backend
        return load_backend()
    try:
        import o_voxel
        from o_voxel.convert import volumetic_attr
    except ImportError:
        pytest.skip("native extension required; run immutable CPU/PSC build")
    return volumetic_attr, o_voxel._C


@pytest.fixture
def dump(tmp_path):
    from data_toolkit.synthetic.inherited_uv_fixture import analytic
    from data_toolkit.inherited_uv_dump import glb_to_dump
    return glb_to_dump(analytic(tmp_path / "fixture")[1]["source"])


def test_native_pointwise_inverse_curved_hard_and_magnitude(torch, backend):
    _, kernel = backend
    rng = np.random.default_rng(20260926)
    normals = rng.normal(size=(40, 3, 3)).astype(np.float32)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    tangents = np.cross(normals, [1, 0, 0]).astype(np.float32)
    tangents /= np.linalg.norm(tangents, axis=-1, keepdims=True)
    handed = np.where(np.arange(40) % 2, -1., 1.).astype(np.float32)
    tangents = np.concatenate([tangents, np.broadcast_to(handed[:, None, None], (40, 3, 1))], -1)
    bary = np.tile(np.float32([.2, .3, .5]), (40, 1))
    decoded = np.tile(np.float32([.25, -.12, .96]), (40, 1))
    inputs = [torch.from_numpy(a) for a in (normals, tangents, bary, decoded)]
    detailed = kernel.inherited_uv_surface_normals(*inputs)
    r = kernel.inherited_uv_surface_normals(*inputs, True)
    n = torch.nn.functional.normalize((inputs[0] * inputs[2][..., None]).sum(1), dim=-1)
    result, flags = compose_normal(n, r)
    torch.testing.assert_close(result, detailed, atol=3e-7, rtol=0)
    torch.testing.assert_close(r, detailed - n, atol=3e-7, rtol=0)
    assert bool((r.norm(dim=-1) < .4).all())  # would fail if residual normalized
    assert not any(bool(v.any()) for v in flags.values())


def test_native_analytic_flat_is_exact_but_128_texture_tilts(torch, backend):
    _, kernel = backend
    n = torch.tensor([[[0., .6, .8]] * 3])
    t = torch.tensor([[[1., 0., 0., -1.]] * 3])
    bary = torch.tensor([[.2, .3, .5]])
    zero = kernel.inherited_uv_surface_normals(n, t, bary, torch.tensor([[0., 0., 1.]]), True)
    assert torch.equal(zero, torch.zeros_like(zero))
    rgb = torch.tensor([[128., 128., 255.]]) / 255 * 2 - 1
    tilted = kernel.inherited_uv_surface_normals(n, t, bary, rgb, True)
    assert .005 < float(tilted.norm()) < .006


def test_native_reparameterization_and_mirrored_handedness(torch, backend):
    _, kernel = backend
    n = torch.tensor([[[0., 0., 1.]] * 3])
    t = torch.tensor([[[1., 0., 0., 1.]] * 3])
    b = torch.tensor([[.2, .3, .5]])
    m = torch.tensor([[.3, .4, .8660254]])
    r = kernel.inherited_uv_surface_normals(n, t, b, m, True)
    rotated = torch.tensor([[[0., 1., 0., 1.]] * 3])
    r2 = kernel.inherited_uv_surface_normals(n, rotated, b, torch.tensor([[.4, -.3, .8660254]]), True)
    mirrored = t.clone(); mirrored[..., 3] = -1
    m2 = m.clone(); m2[..., 1] *= -1
    r3 = kernel.inherited_uv_surface_normals(n, mirrored, b, m2, True)
    torch.testing.assert_close(r, r2, atol=1e-7, rtol=0)
    assert torch.equal(r, r3)


def test_native_accumulates_direct_residual_and_preserves_other_attributes(torch, backend, dump):
    from data_toolkit.inherited_uv_dump import corner_hash
    module, _ = backend
    # Coincident surfaces with a hard shading discontinuity have identical
    # spatial weights. This checks the real aggregation, not only a helper.
    second = copy.deepcopy(dump["objects"][0])
    rotation = np.float32([[1, 0, 0], [0, .6, -.8], [0, .8, .6]])
    second["normals"] = second["normals"] @ rotation.T
    second["tangents"][..., :3] = second["tangents"][..., :3] @ rotation.T
    dump["objects"].append(second)
    dump["corner_sha256"] = corner_hash(dump)
    from neuralcarving.data import native_adapter
    options = dict(adapter=native_adapter, grid_size=16, aabb=[[-.5] * 3, [.5] * 3])
    c, a = module.blender_dump_to_volumetric_attr(dump, **options)
    ce, ae = module.blender_dump_to_volumetric_attr(dump, normal_encoding="absolute-ws-v1", **options)
    cr, ar = module.blender_dump_to_volumetric_attr(dump, normal_encoding=ENCODING, **options)
    assert torch.equal(c, ce) and torch.equal(c, cr)
    assert all(torch.equal(a[k], ae[k]) for k in a)
    assert all(torch.equal(a[k], ar[k]) for k in ("base_color", "roughness", "metallic", "alpha"))
    assert "normal" not in ar and "normal_moment" not in ar
    mean_n = torch.from_numpy(np.stack([o["normals"][0, 0] for o in dump["objects"]]).mean(0))
    torch.testing.assert_close(ar[KEY], a["normal_moment"] - mean_n, atol=4e-7, rtol=0)
    assert bool((ar[KEY].norm(dim=-1) < .6).all())
    for material in dump["materials"]:
        material["normalTexture"] = None
    dump["corner_sha256"] = corner_hash(dump)
    _, flat = module.blender_dump_to_volumetric_attr(dump, normal_encoding=ENCODING, **options)
    assert torch.equal(flat[KEY], torch.zeros_like(flat[KEY]))


def test_codec_endpoints_zero_rounding_and_bound():
    r = np.array([[-2, 0, 2], [1, -1, .3]], np.float32)
    q, stats = encode_byte(r)
    np.testing.assert_array_equal(q[0], [1, 128, 255])
    np.testing.assert_array_equal(q[1, :2], [192, 64])  # +/-63.5 ties to even
    np.testing.assert_array_equal(decode_byte(q)[0], r[0])
    assert stats["max_abs_error"] <= 1/127 + 1e-7
    assert stats["range_violations"] == 0
    edge = np.array([[2+1e-6, -2-1e-6, 0]], np.float32)
    assert encode_byte(edge)[1]["range_violations"] == 2


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, 2.001, -2.001])
def test_codec_rejects_invalid_without_clamp(value):
    with pytest.raises(ValueError):
        encode_byte(np.array([[value, 0, 0]], np.float32))


def test_codec_rejects_zero_sentinel_and_wrong_type():
    with pytest.raises(ValueError):
        decode_byte(np.zeros((1, 3), np.uint8))
    with pytest.raises(ValueError):
        decode_byte(np.full((1, 3), 128., np.float32))
    with pytest.raises(ValueError):
        validate_residual(np.ones((3,)))
    with pytest.raises(ValueError, match="duplicate"):
        coordinate_order(np.zeros((2, 3), np.int32))


@pytest.mark.parametrize("precision", ["float32", "byte"])
def test_persistence_and_coordinate_alignment(tmp_path, precision):
    if precision == "byte":
        pytest.importorskip("o_voxel")
    c = np.int32([[3, 1, 2], [0, 4, 2], [1, 1, 1]])
    r = np.float32([[.001, .3, -.07], [-2, 0, 2], [0, 0, 0]])
    pbr = {k: np.full((3, 3 if k == "base_color" else 1), i*13, np.uint8)
           for i, k in enumerate(("base_color", "roughness", "metallic", "alpha"))}
    path = tmp_path / ("field.npz" if precision == "float32" else "field.vxz")
    write_field(path, c, r, pbr, precision=precision, identity={"normal_encoding": ENCODING})
    rc, rr, ra, _ = read_field(path)
    left, right = coordinate_order(c), coordinate_order(rc)
    np.testing.assert_array_equal(c[left], rc[right])
    expected = r if precision == "float32" else decode_byte(encode_byte(r)[0])
    np.testing.assert_array_equal(expected[left], rr[right])
    for key in pbr:
        np.testing.assert_array_equal(pbr[key][left], ra[key][right])
    with pytest.raises(FileExistsError):
        write_field(path, c, r, pbr, precision=precision, identity={"normal_encoding": ENCODING})
    with path.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        read_field(path)


def test_composition_invalid_missing_nearzero_and_partial_support(torch):
    n = torch.tensor([[0., 0., 1.]]*4)
    r = torch.tensor([[float("nan"), 0., 0.], [0., 0., -1.], [.5, 0., 0.], [.5, 0., 0.]])
    result, flags = compose_normal(n, r, torch.tensor([1., 1., 0., .5]))
    assert torch.equal(result[:3], n[:3])
    torch.testing.assert_close(result[3], torch.nn.functional.normalize(n[3]+r[3], dim=0))
    assert {k: int(v.sum()) for k, v in flags.items()} == dict(nonfinite=1, near_zero=1, unsupported=1)
    with pytest.raises(ValueError, match="base"):
        compose_normal(torch.zeros_like(n), r)


def test_composition_feature_gradient(torch):
    n = torch.tensor([[0., .6, .8]], dtype=torch.float64)
    r = torch.tensor([[.07, -.03, -.01]], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda f: compose_normal(n, f)[0], (r,))


def test_sampling_missing_support_and_feature_gradients(torch):
    if not torch.cuda.is_available():
        pytest.skip("real sparse CUDA sampling required")
    from data_toolkit.mesh_voxel_bake import sample_perturbation_field
    coords = torch.tensor([[0, 1, 1, 1]], dtype=torch.int32, device="cuda")
    q = np.array([[128, 128, 128]], np.uint8)
    # Byte128 must decode before interpolation; a missing neighbor is zero.
    values = torch.tensor(decode_byte(q), device="cuda", requires_grad=True)
    # Backend voxel centers are integer+0.5; keep the established zero offset.
    positions = torch.tensor([[1.5, 1.5, 1.5], [2., 1.5, 1.5], [3., 3., 3.]], device="cuda")
    sampled, support = sample_perturbation_field(values, coords, positions,
        origin=[0, 0, 0], voxel_size=1, resolution=4)
    # Existing flex_gemm normalizes by valid-neighbor weight mass. Preserve it.
    # The partial-support query therefore has normalized weight 1, not 0.5.
    torch.testing.assert_close(support, torch.tensor([1., 1., 0.], device="cuda"))
    assert torch.equal(sampled, torch.zeros_like(sampled))
    n = torch.tensor([[0., 0., 1.]]*3, device="cuda")
    result, _ = compose_normal(n, sampled, support)
    result[:, 0].sum().backward()
    torch.testing.assert_close(values.grad, torch.tensor([[2., 0., 0.]], device="cuda"))
    # Independent dense value/feature-gradient oracle at nonzero detail.
    values2 = torch.tensor([[.2, -.1, -.03]], device="cuda", requires_grad=True)
    sampled2, s2 = sample_perturbation_field(values2, coords, positions,
        origin=[0, 0, 0], voxel_size=1, resolution=4)
    expected = values2 * support[:, None]
    torch.testing.assert_close(sampled2, expected)
    direction, _ = compose_normal(n, sampled2, s2)
    oracle = torch.nn.functional.normalize(n+expected, dim=-1)
    torch.testing.assert_close(direction, oracle)
    weight = torch.tensor([[.2, .3, .4]], device="cuda")
    g1 = torch.autograd.grad((direction*weight).sum(), values2, retain_graph=True)[0]
    g2 = torch.autograd.grad((oracle*weight).sum(), values2)[0]
    torch.testing.assert_close(g1, g2)
    # Multiple nonconstant neighbors; independently normalized trilinear oracle.
    # Repeat first-use shapes to cover the installed native backward autotuning
    # failure without warming up or discarding a failing gradient.
    from data_toolkit.mesh_voxel_bake import sample_voxel_field
    for count in (2, 3, 5, 7):
        xyz = torch.cartesian_prod(*[torch.arange(3, device="cuda", dtype=torch.int32)]*3)
        xyz = xyz[xyz[:, 0] != 2].contiguous()
        query = torch.linspace(.8, 2.1, count, device="cuda")[:, None].expand(-1, 3).contiguous()
        weights = (1-(query[:, None]-.5-xyz[None]).abs()).clamp_min(0).prod(-1)
        weights /= weights.sum(-1, keepdim=True).clamp_min(1e-12)
        for _ in range(3):
            feature = (torch.arange(len(xyz)*3, device="cuda").reshape(-1, 3).float()/300).requires_grad_()
            actual, _ = sample_perturbation_field(feature, xyz, query,
                origin=[0, 0, 0], voxel_size=1, resolution=4)
            oracle = weights @ feature
            torch.testing.assert_close(actual, oracle, atol=1e-6, rtol=1e-6)
            ordinary = sample_voxel_field(feature.detach(), xyz, query,
                origin=[0, 0, 0], voxel_size=1, shape=torch.Size([1, 3, 4, 4, 4]))[0]
            assert torch.equal(actual.detach(), ordinary)
            actual.square().sum().backward()
            torch.testing.assert_close(feature.grad, weights.T @ (2*oracle.detach()), atol=1e-6, rtol=1e-6)


def test_xatlas_fixture_preserves_normals_and_uv_frame():
    from data_toolkit.test_mesh_voxel_bake import quad
    from data_toolkit.mesh_voxel_bake import prepare_mesh
    mesh = quad(False)
    mesh.vertex_normals = np.tile([0, .6, .8], (4, 1))
    prep = prepare_mesh(mesh, texture_size=4096)
    assert prep["audit"]["uv_action"] == "xatlas"
    np.testing.assert_array_equal(prep["vertices"][prep["faces"]], np.float32(mesh.vertices[mesh.faces]))
    np.testing.assert_array_equal(prep["normals"][prep["faces"]], np.float32(mesh.vertex_normals[mesh.faces]))
    assert np.isfinite(prep["tangents"]).all()


def test_residual_bake_cache_cannot_be_consumed_as_absolute(tmp_path):
    from data_toolkit.mesh_voxel_bake import BakedMesh, POLICY, is_current_bake
    from data_toolkit.test_mesh_voxel_bake import quad
    source = quad()
    m = BakedMesh(vertices=source.vertices, faces=source.faces, process=False)
    m.bake_tangents = np.tile([1, 0, 0, 1], (len(source.vertices), 1))
    m.metadata["voxel_bake"] = dict(policy=POLICY, normal_encoding=ENCODING)
    path = tmp_path / "residual.glb"
    m.export(path)
    assert not is_current_bake(path)
    assert is_current_bake(path, normal_encoding=ENCODING)
