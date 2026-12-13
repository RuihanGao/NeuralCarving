"""Strict downstream source/build identity and cache validation."""

from __future__ import annotations
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kernel_source_hash():
    return hashlib.sha256(
        b"".join(
            (ROOT / "o-voxel/src/convert" / n).read_bytes()
            for n in ("api.h", "volumetic_attr.cpp", "tangent_frame.h", "surface_projection.h")
        )
    ).hexdigest()


def verify_kernel(kernel):
    if not hasattr(kernel, "inherited_uv_kernel_fingerprint"):
        raise ValueError("strict tangent kernel missing; rebuild O-Voxel")
    result = kernel.inherited_uv_kernel_fingerprint()
    if result != kernel_source_hash():
        raise ValueError("stale strict tangent kernel; rebuild O-Voxel")
    return result


def voxel_identity(dump, resolution, kernel):
    from data_toolkit.inherited_uv_dump import validate_dump

    validate_dump(dump)
    return dict(
        schema="inherited-uv-voxel-v1",
        source_sha256=dump["source_sha256"],
        uv_policy=dump.get("uv_policy", "inherited"),
        uv_policy_config=dump.get("uv_policy_config"),
        corner_sha256=dump["corner_sha256"],
        kernel_sha256=verify_kernel(kernel),
        dump_adapter_sha256=sha(ROOT / "data_toolkit/inherited_uv_dump.py"),
        wrapper_sha256=sha(ROOT / "o-voxel/o_voxel/convert/volumetic_attr.py"),
        resolution=int(resolution),
        mip_level_offset=0,
        aabb=[[-0.5] * 3, [0.5] * 3],
    )


def require_source_admission(dump, source):
    from data_toolkit.synthetic.assembly_audit import strict_admission

    strict_admission(source)
    if sha(source) != dump["source_sha256"]:
        raise ValueError("strict dump differs from admitted GLB")


def cache_matches(path, identity):
    path = Path(path)
    side = Path(str(path) + ".provenance.json")
    if not path.exists():
        return False
    if not side.exists():
        raise ValueError("unversioned voxel cache in strict output root")
    r = json.loads(side.read_text())
    if r.get("identity") != identity or r.get("output_sha256") != sha(path):
        raise ValueError("stale/corrupt strict voxel cache; select fresh output root")
    return True


def record_cache(path, identity):
    Path(str(path) + ".provenance.json").write_text(
        json.dumps(dict(identity=identity, output_sha256=sha(path)), indent=2)
    )


def latent_input_identity(source_root, voxel_root, uid, resolution, encoder, script):
    """Return None for legacy sources; strict caches require current source/voxel identity."""
    from data_toolkit.inherited_uv_dump import is_strict_glb

    source = Path(source_root) / "raw" / (uid + ".glb")
    if not source.exists() or not is_strict_glb(source):
        return None
    from data_toolkit.synthetic.assembly_audit import strict_admission

    strict_admission(source)
    voxel = Path(voxel_root) / f"pbr_voxels_{resolution}" / (uid + ".vxz")
    side = Path(str(voxel) + ".provenance.json")
    if not side.exists():
        raise ValueError("strict latent input has no voxel provenance")
    record = json.loads(side.read_text())
    identity = record["identity"]
    if (
        identity.get("source_sha256") != sha(source)
        or identity.get("kernel_sha256") != kernel_source_hash()
        or identity.get("wrapper_sha256")
        != sha(ROOT / "o-voxel/o_voxel/convert/volumetic_attr.py")
        or identity.get("dump_adapter_sha256")
        != sha(ROOT / "data_toolkit/inherited_uv_dump.py")
    ):
        raise ValueError("strict latent input has stale source/kernel/adapter")
    if not cache_matches(voxel, identity):
        raise ValueError("missing strict voxel input")
    return dict(
        schema="inherited-uv-latent-v1",
        voxel=record,
        encoder=encoder,
        encoder_script_sha256=sha(script),
    )


def latent_cache_matches(path, identity):
    return Path(path).exists() if identity is None else cache_matches(path, identity)


def record_latent_cache(path, identity):
    if identity is not None:
        record_cache(path, identity)


def reconstruction_tangent_mode(source, voxel):
    from data_toolkit.inherited_uv_dump import is_strict_glb
    if not is_strict_glb(source):
        return 'legacy'
    from data_toolkit.synthetic.assembly_audit import strict_admission
    strict_admission(source)
    side=Path(str(voxel)+'.provenance.json')
    if not side.exists():
        raise ValueError('strict reconstruction requires voxel provenance')
    identity=json.loads(side.read_text())['identity']
    if (identity.get('source_sha256')!=sha(source) or identity.get('kernel_sha256')!=kernel_source_hash()
            or identity.get('wrapper_sha256')!=sha(ROOT/'o-voxel/o_voxel/convert/volumetic_attr.py')
            or identity.get('dump_adapter_sha256')!=sha(ROOT/'data_toolkit/inherited_uv_dump.py')):
        raise ValueError('strict reconstruction has stale source/kernel/adapter')
    if not cache_matches(voxel,identity):
        raise ValueError("missing strict voxel input")
    return 'mikk'


def shape_input_identity(source_root, grid_root, uid, resolution, encoder, script):
    from data_toolkit.inherited_uv_dump import is_strict_glb
    source=Path(source_root)/'raw'/(uid+'.glb')
    if not source.exists() or not is_strict_glb(source):
        return None
    from data_toolkit.synthetic.assembly_audit import strict_admission
    strict_admission(source)
    grid=Path(grid_root)/f'dual_grid_{resolution}'/(uid+'.vxz')
    side=Path(str(grid)+'.provenance.json')
    if not side.exists():raise ValueError('strict shape input requires dual-grid provenance')
    record=json.loads(side.read_text());identity=record['identity']
    if identity.get('source_sha256')!=sha(source) or identity.get('driver_sha256')!=sha(ROOT/'data_toolkit/dual_grid.py'):
        raise ValueError('stale strict shape input')
    if not cache_matches(grid,identity):
        raise ValueError("missing strict dual-grid input")
    return dict(schema='inherited-uv-shape-latent-v1',grid=record,encoder=encoder,encoder_script_sha256=sha(script))
