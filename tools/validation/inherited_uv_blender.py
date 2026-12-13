"""Run only inside pinned Blender: imported GLB analytic and visual passes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "eval/blender"))
import modalities


def material_pass(mode, wrong=False, colors=None):
    labels = {}
    for oi, obj in enumerate(o for o in bpy.context.scene.objects if o.type == "MESH"):
        for slot in obj.material_slots:
            mat = slot.material
            if mat is None:
                raise ValueError("missing material")
            mat = mat.copy()
            slot.material = mat
            tree = mat.node_tree
            nodes, links = tree.nodes, tree.links
            bsdf = next(n for n in nodes if n.type == "BSDF_PRINCIPLED")
            if mode == "directional":
                color = nodes.new("ShaderNodeTexImage")
                color.image = bpy.data.images.load(colors[0], check_existing=True)
                normal = nodes.new("ShaderNodeTexImage")
                normal.image = bpy.data.images.load(colors[1], check_existing=True)
                normal.image.colorspace_settings.name = "Non-Color"
                normalmap = nodes.new("ShaderNodeNormalMap")
                links.new(normal.outputs["Color"], normalmap.inputs["Color"])
                links.new(normalmap.outputs["Normal"], bsdf.inputs["Normal"])
                links.new(color.outputs["Color"], bsdf.inputs["Base Color"])
                bsdf.inputs["Metallic"].default_value = 0
                bsdf.inputs["Roughness"].default_value = 0.7
            if mode in ("material", "directional"):
                continue
            emission = nodes.new("ShaderNodeEmission")
            output = next(n for n in nodes if n.type == "OUTPUT_MATERIAL")
            if mode == "parts":
                # deterministic, distinct flat labels for boundary overlays
                if oi >= 251:
                    raise ValueError("part-label instrument supports at most 251 parts")
                labels[obj.name] = [
                    (oi * 73 + 37) % 251,
                    (oi * 131 + 89) % 251,
                    (oi * 47 + 157) % 251,
                ]
                emission.inputs["Color"].default_value = (
                    ((oi * 73 + 37) % 251) / 255,
                    ((oi * 131 + 89) % 251) / 255,
                    ((oi * 47 + 157) % 251) / 255,
                    1,
                )
            elif mode == "basecolor":
                color = bsdf.inputs["Base Color"]
                if color.is_linked:
                    links.new(color.links[0].from_socket, emission.inputs["Color"])
                else:
                    emission.inputs["Color"].default_value = color.default_value
            elif mode in ("roughness", "metallic", "normal_ts"):
                if mode == "normal_ts":
                    if not bsdf.inputs["Normal"].is_linked:
                        raise ValueError("missing normal-map shader connection")
                    normal_node = bsdf.inputs["Normal"].links[0].from_node
                    if normal_node.type != "NORMAL_MAP":
                        raise ValueError("unsupported normal graph")
                    value = normal_node.inputs["Color"]
                    if not value.is_linked:
                        raise ValueError("missing tangent normal texture")
                    image = value.links[0].from_node.image
                    if image.colorspace_settings.name not in ("Non-Color", "Raw"):
                        raise ValueError("normal texture is not data")
                else:
                    value = bsdf.inputs[mode.title()]
                if value.is_linked:
                    links.new(value.links[0].from_socket, emission.inputs["Color"])
                else:
                    emission.inputs["Color"].default_value = (value.default_value,) * 3 + (1,)
            else:
                if not bsdf.inputs["Normal"].is_linked:
                    raise ValueError("missing normal-map shader connection")
                normal = bsdf.inputs["Normal"].links[0].from_socket
                normal_node = normal.node
                if normal_node.type != "NORMAL_MAP":
                    raise ValueError("unsupported normal graph")
                image = normal_node.inputs["Color"].links[0].from_node.image
                if wrong:
                    image.colorspace_settings.name = "sRGB"
                elif image.colorspace_settings.name not in ("Non-Color", "Raw"):
                    raise ValueError("normal texture is not data")
                scale = nodes.new("ShaderNodeVectorMath")
                scale.operation = "SCALE"
                scale.inputs[3].default_value = 0.5
                add = nodes.new("ShaderNodeVectorMath")
                add.operation = "ADD"
                add.inputs[1].default_value = (0.5, 0.5, 0.5)
                links.new(normal, scale.inputs[0])
                links.new(scale.outputs[0], add.inputs[0])
                links.new(add.outputs[0], emission.inputs["Color"])
            links.new(emission.outputs[0], output.inputs["Surface"])

    return labels


def render(job, out, resolution):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=job["source"])
    if job.get("isolate_part"):
        matches = [o for o in bpy.context.scene.objects if o.type == "MESH" and o.name == job["isolate_part"]]
        if len(matches) != 1:
            raise ValueError("isolated render part identity mismatch")
        for obj in list(bpy.context.scene.objects):
            if obj.type == "MESH" and obj != matches[0]:
                bpy.data.objects.remove(obj, do_unlink=True)
    scene = bpy.context.scene
    if job.get("triplanar_reference"):
        sys.path.insert(0, str(ROOT / "tools/validation"))
        from triplanar_reference_blender import material_pass as direct_surface
        labels = direct_surface(job)
    else:
        labels = material_pass(
            job["mode"], job.get("wrong_colorspace", False), job.get("colors")
        )
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = job.get("samples", 8)
    scene.cycles.seed = job.get("seed", 0)
    # Denoising can spread silhouette/background values into Raw data passes.
    # Fidelity gates compare actual sampled shading with deterministic seeds.
    scene.cycles.use_denoising = False
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    modalities.apply_color_policy(
        scene, "tex_normal_world" if job["mode"] in
        ("normal", "parts", "normal_ts", "roughness", "metallic") else "shaded"
    )
    if job["mode"] == "basecolor":
        # Linear shader color -> sRGB PNG, without a photographic tone curve.
        scene.view_settings.view_transform = "Standard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0
        scene.view_settings.gamma = 1
    points = [
        obj.matrix_world @ Vector(p)
        for obj in scene.objects
        if obj.type == "MESH"
        for p in obj.bound_box
    ]
    xyz = np.array(points)
    center = Vector((xyz.min(0) + xyz.max(0)) / 2)
    size = float(np.ptp(xyz, axis=0).max())
    if "camera_bounds" in job:
        center = Vector(job["camera_bounds"]["center"])
        size = float(job["camera_bounds"]["size"])
        if not np.isfinite(size) or size <= 0 or not np.isfinite(center).all():
            raise ValueError("invalid shared camera bounds")
    cam_data = bpy.data.cameras.new("camera")
    cam = bpy.data.objects.new("camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(size * 1.65, 0.1)
    if job["mode"] == "normal" and not job.get("oblique", False):
        direction = Vector((0, -1, 0))
    else:
        yaw = math.radians(job.get("yaw", 0))
        direction = Vector((math.sin(yaw), -math.cos(yaw), 0.55)).normalized()
    cam.location = center + direction * max(size * 3, 1)
    cam.rotation_euler = (center - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.world = bpy.data.worlds.new("world")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs["Color"].default_value = (
        0.35,
        0.35,
        0.35,
        1,
    )
    scene.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.5
    light_data = bpy.data.lights.new("key", "AREA")
    light_data.energy = 500 * size * size
    light_data.shape = "DISK"
    light_data.size = size * 3
    light = bpy.data.objects.new("key", light_data)
    scene.collection.objects.link(light)
    light.location = center + Vector((1, -2, 3)) * size
    light.rotation_euler = (center - light.location).to_track_quat("-Z", "Y").to_euler()
    path = out / (job["name"] + ".png")
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    return dict(
        part_labels=labels,
        name=job["name"],
        path=str(path),
        mode=job["mode"],
        negative=job.get("negative", False),
        expected_world=job.get("expected_world"),
        color_state=modalities.color_state(scene),
        camera_bounds=dict(center=list(center), size=size),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resolution", type=int, default=128)
    args = ap.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = json.loads(Path(args.jobs).read_text())
    ocio = (
        Path(bpy.utils.resource_path("LOCAL")) / "datafiles/colormanagement/config.ocio"
    )
    if not ocio.exists():
        raise ValueError("production OCIO config unavailable")
    rows = [render(j, out, args.resolution) for j in jobs]
    (out / "blender_report.json").write_text(
        json.dumps(
            dict(
                blender_version=bpy.app.version_string,
                blender_build_hash=bpy.app.build_hash.decode(),
                ocio_sha256=hashlib.sha256(ocio.read_bytes()).hexdigest(),
                rows=rows,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
