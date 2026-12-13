"""Frozen four-view metric renderer, using the canonical material-aware passes."""
import argparse, json, os, sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import bpy
from eval.blender import render_compare as rc

p = argparse.ArgumentParser()
p.add_argument("--glb", required=True)
p.add_argument("--out", required=True)
p.add_argument("--normal", action="store_true")
a = p.parse_args(sys.argv[sys.argv.index("--") + 1 :])
original_init = rc.init_render
frames = []


def init(*args, **kwargs):
    original_init(*args, **kwargs)
    scene = bpy.context.scene
    scene.cycles.seed = 42
    scene.cycles.use_animated_seed = False
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "CUDA"
    if not any(d.use for d in prefs.devices):
        raise RuntimeError("No CUDA render device")
    scene.render.image_settings.color_depth = "8"
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4


original_camera = rc.set_camera_view


def camera(cam, yaw, pitch, distance):
    original_camera(cam, yaw, pitch, distance)
    frames.append(
        dict(
            view=str(len(frames)),
            yaw=yaw,
            pitch=pitch,
            distance=distance,
            matrix_world=[list(r) for r in cam.matrix_world],
            angle_x=cam.data.angle_x,
        )
    )


rc.init_render = init
rc.set_camera_view = camera
rc.main(
    SimpleNamespace(
        glb=a.glb,
        out_dir=a.out,
        modalities="shaded,tex_normal_world" if a.normal else "shaded",
        size=512,
        distance=2.0,
        fov=40.0,
        num_views=4,
        pitch_deg=15.0,
        overwrite=True,
        force_eevee=False,
    )
)
p = Path(a.out) / "render_meta.json"
m = json.loads(p.read_text())
m.update(
    frames=frames,
    normal_frame="blender-z-up",
    lighting_seed=42,
    material_normal="imported Principled Normal input; per material UV/strength/alpha preserved",
    source_glb=a.glb,
    ocio=os.environ.get("OCIO"),
    cycles_samples_shaded=64,
    cycles_samples_normal=8,
)
p.write_text(json.dumps(m, indent=2))
