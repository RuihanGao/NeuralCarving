"""Remove the animation clips from a GLB so Blender imports its DEFAULT state.

WS1 Phase 4k. Blender's glTF importer always imports animation -- there is no
operator flag to skip it (`bpy.ops.import_scene.gltf` exposes
`guess_original_bind_pose` and friends, but nothing for clips) -- and that leaks
into the dump two different ways:

* **Armature pose.** `obj.evaluated_get(depsgraph).to_mesh()` applies the
  Armature modifier at the scene's CURRENT FRAME, so a skinned asset is dumped
  mid-walk-cycle.
* **Object-level transforms.** The importer bakes the first animation sample into
  the object's own transform. `c7a6427785bb4e45a1035058c5c4f7f2` is the worked
  example: its display base `pCylinder1` carries no `scale` in the file, but the
  `Walk_01` clip animates that scale to 0, and the imported EMPTY comes out with
  `scale = 1e-10` -- the 322-unit base collapses to a point and the dumped scene
  bbox loses its largest object.

Every downstream consumer of the same GLB reads the file's default node
transforms instead: `trimesh.load(force="mesh")` ignores animation and skinning,
and the web viewer runs with `autoplay_animations: false`. Stripping
`animations` from the JSON chunk before import is what makes Blender agree with
them, and it fixes both leaks at once -- which forcing the armature to rest
(`rest_pose.py`) does not, because that touches only the first.

Only the JSON chunk is rewritten; the BIN chunk is copied byte for byte. The
accessors the samplers used are left in place as unreferenced data, which is
valid glTF and keeps every other accessor index stable.

Pure stdlib on purpose: this module is imported by the dump scripts inside
Blender's own Python AND unit-tested outside it.
"""
import hashlib
import json
import os
import struct
from pathlib import Path

JSON_CHUNK = 0x4E4F534A
BIN_CHUNK = 0x004E4942


def read_chunks(path):
    """[(chunk_type, payload)] for a binary glTF, header validated."""
    raw = Path(path).read_bytes()
    if len(raw) < 12:
        raise ValueError(f"not a GLB (too short): {path}")
    magic, version, _total = struct.unpack_from("<4sII", raw, 0)
    if magic != b"glTF":
        raise ValueError(f"not a GLB (bad magic {magic!r}): {path}")
    if version != 2:
        raise ValueError(f"unsupported GLB version {version}: {path}")
    off, chunks = 12, []
    while off + 8 <= len(raw):
        length, ctype = struct.unpack_from("<II", raw, off)
        off += 8
        chunks.append((ctype, raw[off:off + length]))
        off += length
    if not chunks:
        raise ValueError(f"GLB carries no chunks: {path}")
    return chunks


def write_chunks(path, chunks) -> Path:
    """Repack chunks into a GLB, padding each to the 4-byte alignment glTF wants."""
    body = b""
    for ctype, data in chunks:
        pad = (b" " if ctype == JSON_CHUNK else b"\0") * ((-len(data)) % 4)
        data = data + pad
        body += struct.pack("<II", len(data), ctype) + data
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body)
    return path


def strip_animations(src, dst) -> int:
    """Write `src` to `dst` without its animation clips. Returns how many went.

    A file with no clips is copied unchanged (return 0) rather than special-cased
    by the caller, so the dump path stays branch-free.
    """
    out, n = [], 0
    for ctype, data in read_chunks(src):
        if ctype == JSON_CHUNK:
            gltf = json.loads(data)
            n = len(gltf.pop("animations", []) or [])
            data = json.dumps(gltf, separators=(",", ":")).encode()
        out.append((ctype, data))
    write_chunks(dst, out)
    return n


def cache_name(src) -> str:
    """Cache filename for one source GLB: its stem, plus a digest of its path.

    The stem alone is NOT a key. `probe_cond_render_frame.py` writes its stripped
    copy as `<out_dir>/<uid>/static.glb`, so five assets in one job all resolved
    to `static.noanim.glb` and `static_copy` served the first asset's geometry to
    the other four -- a comparison that must read 0.000/255 came back at 26-43
    instead (job 44003025). The digest is of the RESOLVED absolute path, so two
    files with one name in different directories get different entries; the stem
    stays in front so a cache listing is still readable.
    """
    src = Path(src)
    digest = hashlib.sha1(str(src.resolve()).encode()).hexdigest()[:12]
    return f"{src.stem}.{digest}.noanim.glb"


def static_copy(src, cache_dir) -> Path:
    """Path to an animation-free copy of `src`, created on first use.

    Cached because a full dump runs `dump_pbr.py` and `dump_mesh.py` over the
    same GLB and neither should pay for the rewrite twice.
    """
    src, cache_dir = Path(src), Path(cache_dir)
    dst = cache_dir / cache_name(src)
    if not dst.exists():
        # Write beside the target and rename: a shard killed at the walltime
        # must not leave a truncated GLB that the resumed run then imports.
        tmp = dst.with_suffix(f".{os.getpid()}.part")
        try:
            strip_animations(src, tmp)
            os.replace(tmp, dst)
        finally:
            if tmp.exists():
                tmp.unlink()
    return dst


def _default_cache_dir() -> Path:
    """Node-local scratch when a job provides it, else the system temp dir.

    `$LOCAL` is the per-job local disk on PSC; writing the stripped copies there
    keeps the rewrite off Lustre, which handles many small files badly.
    """
    import tempfile

    base = os.environ.get("LOCAL") or tempfile.gettempdir()
    return Path(base) / "glb_static_cache"


def static_import_path(object_path, cache_dir=None):
    """The path `load_object` should hand to the glTF importer.

    Returns an animation-free copy for a `.glb`, and `object_path` itself for
    anything else. A file that cannot be parsed as a GLB is also passed through
    unchanged: one corrupt asset must degrade to the old (posed) behaviour rather
    than abort a batch dump of hundreds.

    The return type is `str` so it can be dropped straight into the importer call.
    """
    src = Path(object_path)
    if src.suffix.lower() != ".glb":
        return str(src)
    cache = Path(cache_dir) if cache_dir is not None else _default_cache_dir()
    try:
        cache.mkdir(parents=True, exist_ok=True)
        return str(static_copy(src, cache))
    except (ValueError, OSError, struct.error, json.JSONDecodeError, KeyError) as exc:
        print(f"[WARN] glb_static: importing {src.name} as-is ({type(exc).__name__}: {exc})")
        return str(src)
