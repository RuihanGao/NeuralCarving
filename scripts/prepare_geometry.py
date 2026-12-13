"""Blender: exact saved conditioning camera, material-aware Raw normal, evaluated mesh."""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace
import bpy, numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from eval.blender import render_compare as rc

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--out", required=True)
a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
src = Path(a.input)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
saved = json.loads((src / "transforms.json").read_text())
frame = saved["frames"][0]
# Conditioning uses its saved object-bounds normalization; metric rendering uses
# tight vertex bounds. Reuse the original affine transform, never mix the two.
from mathutils import Vector


def saved_normalization():
    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    if len(roots) > 1:
        parent = bpy.data.objects.new("ConditioningParent", None)
        bpy.context.collection.objects.link(parent)
        for obj in roots:
            obj.parent = parent
    else:
        parent = roots[0]
    parent.scale *= saved["scale"]
    bpy.context.view_layer.update()
    parent.matrix_world.translation += Vector(saved["offset"])
    bpy.context.view_layer.update()


rc.normalize_scene = saved_normalization
old = rc.init_render


def init(*args, **kwargs):
    old(*args, **kwargs)
    s = bpy.context.scene
    s.cycles.seed = 42
    s.render.threads_mode = "FIXED"
    s.render.threads = 4
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "CUDA"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("No CUDA render device")


rc.init_render = init
rc.main(
    SimpleNamespace(
        glb=str(src / "gt.glb"),
        out_dir=str(out),
        modalities="tex_normal_world",
        size=1024,
        distance=2.0,
        fov=45.0,
        num_views=1,
        pitch_deg=15.0,
        overwrite=True,
        force_eevee=False,
        camera_matrix=",".join(
            str(v) for row in frame["transform_matrix"] for v in row
        ),
        camera_angle_x=frame["camera_angle_x"],
        view_name="conditioning",
    )
)
# Obtain evaluated world-space corners, including authored split normals and skin pose.
# rc.main leaves the source normalized and materials restored; no geometry is changed.
bpy.context.view_layer.update()
dg = bpy.context.evaluated_depsgraph_get()
positions = []
normals = []
uvs = []
have_uv = True
for obj in list(bpy.context.scene.objects):
    if obj.type != "MESH" or obj.hide_render:
        continue
    evaluated = obj.evaluated_get(dg)
    mesh = evaluated.to_mesh(preserve_all_data_layers=True, depsgraph=dg)
    mesh.calc_loop_triangles()
    mat = evaluated.matrix_world
    normal_matrix = mat.to_3x3().inverted().transposed()
    for tri in mesh.loop_triangles:
        for li in tri.loops:
            positions.append(list(mat @ mesh.vertices[mesh.loops[li].vertex_index].co))
            normals.append(
                list((normal_matrix @ mesh.corner_normals[li].vector).normalized())
            )
            if mesh.uv_layers.active:
                uvs.append(list(mesh.uv_layers.active.data[li].uv))
            else:
                have_uv = False
                uvs.append([0.0, 0.0])
    evaluated.to_mesh_clear()
p = np.asarray(positions, np.float32)
n = np.asarray(normals, np.float32)
uv = np.asarray(uvs, np.float32)
# Exact same curation unit-cube margin used by shape encoding / mesh_voxel_bake.
p = (p - (p.min(0) + p.max(0)) / 2) * (0.99999 / np.ptp(p, axis=0).max())
np.savez_compressed(out / "mesh.npz", positions=p, normals=n, uvs=uv, have_uv=have_uv)
(out / "conditioning.json").write_text(
    json.dumps(
        dict(
            source=str(src / "gt.glb"),
            source_frame="blender-z-up",
            normal_color_space="linear",
            frame=frame,
            geometry="evaluated Blender corners; authored normals; unit cube margin 0.99999",
            vertices=len(p),
        ),
        indent=2,
    )
)
