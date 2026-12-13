"""Strict assembly dispatch and shared authored-normal/material helpers.

Use neuralcarving.data.cli with frozen assignments. Historical repair and population
sampling launch paths are intentionally outside the release interface.
"""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import trimesh
from PIL import Image
from data_toolkit.synthetic import assembly_audit as audit

DEFAULT_UV_POLICY = "xatlas_triplanar_baked"

def _stable_hash(s: str) -> int:
    """Deterministic 64-bit hash for RNG seeding."""
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], 'big')

def _sha256_of(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()

def _load_image(path):
    with Image.open(path) as im:
        im.load()
        return im.convert('RGB')

def _load_gray(path):
    with Image.open(path) as im:
        im.load()
        return im.convert('L')

def _merge_metallic_roughness(metallic_path, roughness_path, size=None):
    """Build a glTF metallicRoughness texture: G=roughness, B=metallic."""
    base_size = size
    if roughness_path and os.path.isfile(roughness_path):
        r = _load_gray(roughness_path)
        base_size = base_size or r.size
    else:
        r = None
    if metallic_path and os.path.isfile(metallic_path):
        m = _load_gray(metallic_path)
        base_size = base_size or m.size
    else:
        m = None
    if r is None and m is None:
        return None
    size = base_size or (1024, 1024)
    if r is None:
        r = Image.new('L', size, 128)  # default roughness = 0.5
    elif r.size != size:
        r = r.resize(size, Image.LANCZOS)
    if m is None:
        m = Image.new('L', size, 0)    # default metallic = 0
    elif m.size != size:
        m = m.resize(size, Image.LANCZOS)
    # glTF: R=unused, G=roughness, B=metallic
    zero = Image.new('L', size, 0)
    return Image.merge('RGB', (zero, r, m))

def build_pbr_material(mat_info, mat_name=None):
    """Construct a trimesh.visual.material.PBRMaterial from a MatSynth material dir."""
    from trimesh.visual.material import PBRMaterial

    mdir = mat_info['dir']
    base_color = _load_image(os.path.join(mdir, 'basecolor.png'))
    normal = _load_image(os.path.join(mdir, 'normal.png'))

    metallic_path = os.path.join(mdir, 'metallic.png') if mat_info['has_metallic'] else None
    roughness_path = os.path.join(mdir, 'roughness.png') if mat_info['has_roughness'] else None
    mr = _merge_metallic_roughness(metallic_path, roughness_path, size=base_color.size)

    return PBRMaterial(
        name=mat_name or mat_info['id'],
        baseColorTexture=base_color,
        normalTexture=normal,
        metallicRoughnessTexture=mr,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode='OPAQUE',
        doubleSided=False,
    )

def part_has_authored_normals(mesh) -> bool:
    """Did this part ship a `NORMAL` accessor that survived the load?

    Reads the CACHE, never the property: `mesh.vertex_normals` is a getter that
    computes a topology average on miss, so touching it turns "no authored
    normals" into "authored normals" and makes the fallback unreachable.
    """
    # `in mesh._cache`, not `in mesh._cache.cache`: the raw dict bypasses
    # `Cache.verify()` and reports True for an array left over from before a
    # vertex-count change. The property is deliberately NOT touched -- it is a
    # getter that computes a topology average on miss, which would turn "no
    # authored normals" into "authored normals" and make the fallback dead code.
    return 'vertex_normals' in mesh._cache

def rescale_part_preserving_normals(mesh, center, scale):
    """`v -> (v - center) * scale`, keeping the authored vertex normals.

    D1's second, independent loss point. Assigning to `mesh.vertices`
    invalidates the cache, so the authored array is gone and the next read of
    `mesh.vertex_normals` returns a topology average instead -- up to 100 deg
    off on 68% of vertices, measured on the pool.

    `scale` is a SCALAR and the transform is a uniform scale plus a translation,
    so the inverse-transpose is `I / scale`: the normal direction is unchanged
    and saving before / re-assigning after is EXACT, not an approximation. No
    inverse-transpose is computed, and the restored array is bit-identical to
    the saved one (`test_a_uniform_scale_and_translation_leaves_normals_
    invariant`). A non-uniform scale would need the real inverse-transpose --
    hence the assertion rather than a silent per-axis broadcast.

    A part that ships no authored normals gains none here: that is the signal
    the Phase 3 fallback keys off, and destroying it would make the fallback
    unreachable.
    """
    scale = np.asarray(scale, dtype=np.float64)
    # `raise`, not `assert`: `python -O` strips assertions, and under `-O` an
    # assert-only guard would silently apply a per-axis scale and keep the old
    # normals -- a wrong answer with no error, which is D1's own failure shape.
    if not (scale.ndim == 0 or scale.size == 1):
        raise ValueError(
            'normals are only invariant under a UNIFORM scale; a per-axis '
            f'scale needs the inverse-transpose (got shape {scale.shape})')
    authored = (np.array(mesh._cache.cache['vertex_normals'], copy=True)
                if 'vertex_normals' in mesh._cache else None)
    mesh.vertices = (mesh.vertices - center) * scale
    if authored is not None:
        mesh.vertex_normals = authored
        # trimesh's setter is a SILENT no-op on a shape mismatch. `raise`, not
        # `assert`, for the same reason as above.
        if not part_has_authored_normals(mesh):
            raise RuntimeError('the rescale dropped the authored normals')
    return mesh

UV_DENSITY_TARGET = 1.0

UV_DENSITY_BAND = (0.297, 1.318)

UV_DENSITY_RES_DEFAULT = 1024

UV_DENSITY_FIX_BAND = UV_DENSITY_BAND

UV_GATE_DEFAULT = -1.0

UV_MIN_COVERAGE_DEFAULT = 0.0

def assemble_one(uid, variant_k, partverse_root, materials, output_root,
                 subdivide_max_edge=None, uv_gate=UV_GATE_DEFAULT,
                 uv_min_coverage=UV_MIN_COVERAGE_DEFAULT,
                 uv_density_target=UV_DENSITY_TARGET,
                 uv_density_res=UV_DENSITY_RES_DEFAULT,
                 uv_density_band=UV_DENSITY_FIX_BAND, uv_orient=True,
                 expected_source_parts=None, expected_source_hashes=None,
                 expected_material_hashes=None, uv_policy=DEFAULT_UV_POLICY,
                 inherited_uv_policy=None, render_evidence=None, xatlas_uv_policy=None, triplanar_policy=None,
                 geometry_rejection_root=None):
    """Fail-closed assembly. Every call records an attempt, including total failure.

    Expected files come from a PartVerse archive catalog or explicit pinned inventory.
    Existing outputs are revalidated by rebuilding; bare GLBs never permit skipping.
    No permissive part-loss mode or material retries are supported.
    Defaults to triplanar material mapping baked to xatlas UVs, like the CLI.
    Inherited and xatlas comparison methods require an explicit uv_policy.
    """
    import tempfile
    import fcntl
    a = audit.Attempt(uid, variant_k, partverse_root, output_root, expected_source_parts)
    options = dict(subdivide_max_edge=subdivide_max_edge, uv_gate=uv_gate,
                   uv_min_coverage=uv_min_coverage, uv_density_target=uv_density_target,
                   uv_density_res=uv_density_res, uv_density_band=uv_density_band,
                   uv_orient=uv_orient)
    a.data['options'] = dict(options, uv_policy=uv_policy)
    if uv_policy not in ('inherited', 'xatlas_regenerated', 'xatlas_triplanar_baked'):
        raise ValueError('unknown UV policy')
    a.data['implementation_sha256'] = {p.name: audit.sha_file(p) for p in
                                      (Path(__file__), Path(audit.__file__))}
    a.data['material_pool_count'] = len(materials)
    a.data['material_pool_order_sha256'] = _sha256_of(json.dumps([m['id'] for m in materials]))
    a.data['expected_material_hashes'] = expected_material_hashes
    a.output.mkdir(parents=True, exist_ok=True)
    locks = a.output/'assembly_locks'
    locks.mkdir(exist_ok=True)
    with open(locks/f'{a.sha}.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        raw = a.output/'raw'/f'{a.sha}.glb'
        # Preserve stale/previous generated outputs as evidence, outside raw/.
        if raw.exists():
            quarantine = a.output/'assembly_previous'/a.sha
            quarantine.mkdir(parents=True, exist_ok=True)
            os.replace(raw, quarantine/f'{len(list(quarantine.glob("*.glb"))):06d}.glb')
            a.data['existing_action'] = 'quarantined_and_rebuilt'
        record = None
        try:
            a.data['status'] = 'running'
            a.checkpoint()
            a.inventory()
            if expected_source_hashes is not None:
                for part in a.data['parts']:
                    if (part.get('source_sha256') != expected_source_hashes.get(part['part_file'])
                            or expected_source_hashes.get(part['part_file']) is None):
                        part.update(outcome='rejected', reason='source_hash_mismatch', stage='inventory')
            a.checkpoint()
            with tempfile.TemporaryDirectory(dir=a.output, prefix='.assembly-') as tmp:
                if uv_policy == 'xatlas_triplanar_baked':
                    from data_toolkit.synthetic.triplanar_assemble import assemble as baked_assemble
                    record = baked_assemble(uid, variant_k, partverse_root, materials, tmp,
                        _audit=a, policy_path=triplanar_policy, render_evidence=render_evidence,
                        geometry_rejection_root=geometry_rejection_root, **options)
                elif uv_policy == 'xatlas_regenerated':
                    from data_toolkit.synthetic.xatlas_uv_assemble import assemble as xatlas_assemble
                    record = xatlas_assemble(uid, variant_k, partverse_root, materials, tmp,
                        _audit=a, policy_path=xatlas_uv_policy, render_evidence=render_evidence, **options)
                elif uv_policy == 'inherited':
                    from data_toolkit.synthetic.inherited_uv_assemble import assemble as strict_assemble
                    record = strict_assemble(uid, variant_k, partverse_root, materials, tmp,
                        _audit=a, policy_path=inherited_uv_policy, render_evidence=render_evidence, **options)
                else:
                    raise ValueError('Unsupported historical assembly policy')
                if record is not None:
                    a.stage('publish')
                    raw.parent.mkdir(exist_ok=True)
                    os.replace(record['local_path'], raw)
                    record['local_path'] = str(raw.resolve())
                    record['uv_policy'] = uv_policy
                    record['assembly_audit_schema'] = audit.SCHEMA
                    record['assembly_audit_path'] = str(a.path.resolve())
                    record['source_part_count'] = len(a.data['parts'])
                    record['source_component_count'] = sum(len(p['components']) for p in a.data['parts'])
                    record['source_part_ids'] = json.dumps([p['source_part_id'] for p in a.data['parts']])
                    record['normalization'] = json.dumps(a.data['normalization'])
        except Exception as e:
            record = None
            a.data['reason'] = a.data['stage'] + '_exception'
            a.data['exception'] = f'{type(e).__name__}: {e}'
            from data_toolkit.synthetic.triplanar_rejections import GeometryRejected, GeometryValidationError
            if isinstance(e, GeometryRejected):
                a.data.update(reason='known_geometry_rejection', geometry_rejection=e.record,
                              geometry_rejection_path=e.path)
            elif isinstance(e, GeometryValidationError):
                a.data.update(reason=e.reason, geometry_rejection_rule='triplanar-geometry-rejection-v1')
        a.finish(record)
        return record
