import argparse, sys, os, math, re, glob
from typing import *
import bpy
from mathutils import Vector, Matrix
import numpy as np
import json
import glob

# Blender runs this file with `-P <path>`, which does not put its directory on
# sys.path the way importing a module would.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lighting_seed import sample_lighting
# WS1 Phase 4k: the conditioning render has to sit in the same pose as the voxels,
# and dump_pbr.py / dump_mesh.py already import through this. See glb_static.py.
from glb_static import static_import_path
# The view-transform rule (which passes are display-referred and which are data)
# is shared with eval/blender/render_compare.py. This script had its own correct
# copy while its siblings had wrong ones — one table, imported, is the fix.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    'eval', 'blender'))
import conditioning_provenance as _provenance
import modalities as _modalities  # noqa: E402  (needs the sys.path line above)


"""=============== BLENDER ==============="""

IMPORT_FUNCTIONS: Dict[str, Callable] = {
    "obj": bpy.ops.import_scene.obj,
    "glb": bpy.ops.import_scene.gltf,
    "gltf": bpy.ops.import_scene.gltf,
    "usd": bpy.ops.import_scene.usd,
    "fbx": bpy.ops.import_scene.fbx,
    "stl": bpy.ops.import_mesh.stl,
    "usda": bpy.ops.import_scene.usda,
    "dae": bpy.ops.wm.collada_import,
    "ply": bpy.ops.import_mesh.ply,
    "abc": bpy.ops.wm.alembic_import,
    "blend": bpy.ops.wm.append,
}

EXT = {
    'PNG': 'png',
    'JPEG': 'jpg',
    'OPEN_EXR': 'exr',
    'TIFF': 'tiff',
    'BMP': 'bmp',
    'HDR': 'hdr',
    'TARGA': 'tga'
}


def init_render(engine='CYCLES', resolution=512):
    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.image_settings.color_mode = 'RGBA'
    bpy.context.scene.render.film_transparent = True

    bpy.context.scene.cycles.device = 'GPU'
    bpy.context.scene.cycles.samples = 32
    bpy.context.scene.cycles.filter_type = 'BOX'
    bpy.context.scene.cycles.filter_width = 1
    bpy.context.scene.cycles.diffuse_bounces = 1
    bpy.context.scene.cycles.glossy_bounces = 1
    bpy.context.scene.cycles.transparent_max_bounces = 3
    bpy.context.scene.cycles.transmission_bounces = 3
    bpy.context.scene.cycles.use_denoising = True

    # Keep the Cycles session (compiled render + denoising kernels, device
    # buffers, BVH) resident across successive render() calls. Without this,
    # background mode tears the session down after every frame and reloads both
    # kernel sets per view -- which dominated wall time (see per-frame "Loading
    # render kernels" / "Loading denoising kernels" in render logs). Cycles still
    # re-syncs any changed data (camera, materials swapped per channel pass), so
    # output is byte-identical; only the redundant reloads are eliminated. Works
    # for a single asset (many views) and per-asset in batch runs alike.
    bpy.context.scene.render.use_persistent_data = True

    bpy.context.preferences.addons['cycles'].preferences.get_devices()
    bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'
    

def init_scene() -> None:
    """Resets the scene to a clean state.

    Returns:
        None
    """
    # delete everything
    for obj in bpy.data.objects:
        bpy.data.objects.remove(obj, do_unlink=True)

    # delete all the materials
    for material in bpy.data.materials:
        bpy.data.materials.remove(material, do_unlink=True)

    # delete all the textures
    for texture in bpy.data.textures:
        bpy.data.textures.remove(texture, do_unlink=True)

    # delete all the images
    for image in bpy.data.images:
        bpy.data.images.remove(image, do_unlink=True)
        

def init_camera():
    cam = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.data.sensor_height = cam.data.sensor_width = 32
    cam_constraint = cam.constraints.new(type='TRACK_TO')
    cam_constraint.track_axis = 'TRACK_NEGATIVE_Z'
    cam_constraint.up_axis = 'UP_Y'
    cam_empty = bpy.data.objects.new("Empty", None)
    cam_empty.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(cam_empty)
    cam_constraint.target = cam_empty
    return cam


def init_uniform_lighting():
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()
    
    # Create environment light
    if bpy.context.scene.world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    else:
        world = bpy.context.scene.world
        
    # Enabling nodes
    world.use_nodes = True
    node_tree = world.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    
    # Remove default nodes
    for node in nodes:
        nodes.remove(node)

    # Create background node
    bg_node = nodes.new(type="ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_node.inputs["Strength"].default_value = 1.0
    output_node = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg_node.outputs["Background"], output_node.inputs["Surface"])


def init_random_lighting(camera_dir: np.ndarray, seed=None) -> None:
    """Build a random point-light rig for one view.

    ``seed=None`` keeps the historical unseeded global-np.random behaviour, which
    makes the shaded pass irreproducible run to run. Pass ``[asset_seed, view_index]``
    (see lighting_seed.py) to make it repeatable; the sampling itself is unchanged.
    """
    # Clear existing lights
    bpy.ops.object.select_all(action="DESELECT")
    bpy.ops.object.select_by_type(type="LIGHT")
    bpy.ops.object.delete()
    
    # Create environment light
    if bpy.context.scene.world is None:
        world = bpy.data.worlds.new("World")
        bpy.context.scene.world = world
    else:
        world = bpy.context.scene.world
        
    # Enabling nodes
    world.use_nodes = True
    node_tree = world.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    
    # Remove default nodes
    for node in nodes:
        nodes.remove(node)
    
    # Random place lights. The sampling itself is in lighting_seed.py so it can be
    # unit-tested without Blender; here we only create the datablocks.
    rig = sample_lighting(camera_dir, seed=seed)
    for i, lt in enumerate(rig["lights"]):
        new_light = bpy.data.objects.new(f"Light_{i}", bpy.data.lights.new(f"Light_{i}", type="POINT"))
        bpy.context.collection.objects.link(new_light)

        new_light.location = tuple(float(c) for c in lt["location"])
        new_light.data.color = lt["color"]
        new_light.data.energy = lt["energy"]
        new_light.data.shadow_soft_size = lt["shadow_soft_size"]

    # Create background node
    bg_node = nodes.new(type="ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_node.inputs["Strength"].default_value = rig["bg_strength"]
    output_node = nodes.new(type="ShaderNodeOutputWorld")
    links.new(bg_node.outputs["Background"], output_node.inputs["Surface"])


def load_object(object_path: str) -> None:
    """Loads a model with a supported file extension into the scene.

    Args:
        object_path (str): Path to the model file.

    Raises:
        ValueError: If the file extension is not supported.

    Returns:
        None
    """
    file_extension = object_path.split(".")[-1].lower()
    if file_extension is None:
        raise ValueError(f"Unsupported file type: {object_path}")

    if file_extension == "usdz":
        # install usdz io package
        dirname = os.path.dirname(os.path.realpath(__file__))
        usdz_package = os.path.join(dirname, "io_scene_usdz.zip")
        bpy.ops.preferences.addon_install(filepath=usdz_package)
        # enable it
        addon_name = "io_scene_usdz"
        bpy.ops.preferences.addon_enable(module=addon_name)
        # import the usdz
        from io_scene_usdz.import_usdz import import_usdz

        import_usdz(context, filepath=object_path, materials=True, animations=True)
        return None

    # load from existing import functions
    import_function = IMPORT_FUNCTIONS[file_extension]

    print(f"Loading object from {object_path}")
    if file_extension == "blend":
        import_function(directory=object_path, link=False)
    elif file_extension in {"glb", "gltf"}:
        # WS1 Phase 4k: import a copy with the animation clips removed, the same
        # way dump_pbr.py and dump_mesh.py do. Blender's glTF importer always
        # imports animation -- it poses the armature at the scene's current frame
        # and bakes the first animation sample into each animated object's own
        # transform -- so an animated asset would otherwise be RENDERED in a pose
        # its voxels are no longer in.
        import_function(filepath=static_import_path(object_path), merge_vertices=True, import_shading='NORMALS')
    else:
        import_function(filepath=object_path)
        

def delete_gltf_not_exported() -> None:
    """Delete objects in the 'glTF_not_exported' collection.

    Blender's glTF importer creates this collection for helper objects
    (e.g. environment domes, collision meshes) that are not part of the
    actual model.  If left in the scene they pollute scene_bbox() and
    normalize_scene(), causing the real model to be mis-framed or invisible.
    """
    col = bpy.data.collections.get("glTF_not_exported")
    if col is None:
        return
    objs = list(col.objects)
    if objs:
        print(f"[INFO] Removing {len(objs)} objects from glTF_not_exported: "
              f"{[o.name for o in objs]}")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objs:
        obj.hide_viewport = False
        obj.hide_select = False
        obj.select_set(True)
    bpy.ops.object.delete()
    bpy.data.collections.remove(col)


def delete_invisible_objects() -> None:
    """Deletes all invisible objects in the scene.

    Returns:
        None
    """
    # bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        if obj.hide_viewport or obj.hide_render:
            obj.hide_viewport = False
            obj.hide_render = False
            obj.hide_select = False
            obj.select_set(True)
    bpy.ops.object.delete()

    # Delete invisible collections
    invisible_collections = [col for col in bpy.data.collections if col.hide_viewport]
    for col in invisible_collections:
        bpy.data.collections.remove(col)


def unhide_all_objects() -> None:
    """Unhides all objects in the scene.

    Returns:
        None
    """
    for obj in bpy.context.scene.objects:
        obj.hide_set(False)
        
        
def convert_to_meshes() -> None:
    """Converts all objects in the scene to meshes.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    bpy.context.view_layer.objects.active = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"][0]
    for obj in bpy.context.scene.objects:
        obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    
        
def triangulate_meshes() -> None:
    """Triangulates all meshes in the scene.

    Returns:
        None
    """
    bpy.ops.object.select_all(action="DESELECT")
    objs = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bpy.context.view_layer.objects.active = objs[0]
    for obj in objs:
        obj.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.reveal()
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris(quad_method="BEAUTY", ngon_method="BEAUTY")
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    

def scene_bbox() -> Tuple[Vector, Vector]:
    """Returns the bounding box of the scene.

    Taken from Shap-E rendering script
    (https://github.com/openai/shap-e/blob/main/shap_e/rendering/blender/blender_script.py#L68-L82)

    Returns:
        Tuple[Vector, Vector]: The minimum and maximum coordinates of the bounding box.
    """
    bbox_min = (math.inf,) * 3
    bbox_max = (-math.inf,) * 3
    found = False
    scene_meshes = [obj for obj in bpy.context.scene.objects.values() if isinstance(obj.data, bpy.types.Mesh)]
    for obj in scene_meshes:
        found = True
        for coord in obj.bound_box:
            coord = Vector(coord)
            coord = obj.matrix_world @ coord
            bbox_min = tuple(min(x, y) for x, y in zip(bbox_min, coord))
            bbox_max = tuple(max(x, y) for x, y in zip(bbox_max, coord))
    if not found:
        raise RuntimeError("no objects in scene to compute bounding box for")
    return Vector(bbox_min), Vector(bbox_max)


def normalize_scene() -> Tuple[float, Vector]:
    """Normalizes the scene by scaling and translating it to fit in a unit cube centered
    at the origin.

    Mostly taken from the Point-E / Shap-E rendering script
    (https://github.com/openai/point-e/blob/main/point_e/evals/scripts/blender_script.py#L97-L112),
    but fix for multiple root objects: (see bug report here:
    https://github.com/openai/shap-e/pull/60).

    Returns:
        Tuple[float, Vector]: The scale factor and the offset applied to the scene.
    """
    scene_root_objects = [obj for obj in bpy.context.scene.objects.values() if not obj.parent]
    if len(scene_root_objects) > 1:
        # create an empty object to be used as a parent for all root objects
        scene = bpy.data.objects.new("ParentEmpty", None)
        bpy.context.scene.collection.objects.link(scene)

        # parent all root objects to the empty object
        for obj in scene_root_objects:
            obj.parent = scene
    else:
        scene = scene_root_objects[0]

    bbox_min, bbox_max = scene_bbox()
    scale = 1 / max(bbox_max - bbox_min)
    scene.scale = scene.scale * scale

    # Apply scale to matrix_world.
    bpy.context.view_layer.update()
    bbox_min, bbox_max = scene_bbox()
    offset = -(bbox_min + bbox_max) / 2
    scene.matrix_world.translation += offset
    bpy.ops.object.select_all(action="DESELECT")
    
    return scale, offset


def get_transform_matrix(obj: bpy.types.Object) -> list:
    pos, rt, _ = obj.matrix_world.decompose()
    rt = rt.to_matrix()
    matrix = []
    for ii in range(3):
        a = []
        for jj in range(3):
            a.append(rt[ii][jj])
        a.append(pos[ii])
        matrix.append(a)
    matrix.append([0, 0, 0, 1])
    return matrix


def center_and_zoom(cam, scene, margin=0.92):
    """Center the object in frame and zoom so it fills `margin` of the frame.

    Pass 1: project all mesh vertices, move the TrackTo target so the projected
            bbox center lands at (0.5, 0.5).
    Pass 2: re-project, then adjust lens so the largest extent == margin.
    Returns the updated horizontal FOV in radians.
    """
    from bpy_extras.object_utils import world_to_camera_view

    def _project(cam):
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        xs, ys = [], []
        for obj in scene.objects:
            if obj.type != 'MESH':
                continue
            # Use the evaluated (modifier-applied) mesh so that
            # armature-deformed vertices are at their rendered positions.
            eval_obj = obj.evaluated_get(depsgraph)
            eval_mesh = eval_obj.to_mesh()
            mat = obj.matrix_world
            for v in eval_mesh.vertices:
                ndc = world_to_camera_view(scene, cam, mat @ v.co)
                if ndc.z > 0:
                    xs.append(ndc.x)
                    ys.append(ndc.y)
            eval_obj.to_mesh_clear()
        return xs, ys

    fallback_fov = 2 * math.atan(cam.data.sensor_width / (2 * cam.data.lens))

    # --- Pass 1: center ---
    xs, ys = _project(cam)
    if not xs:
        return fallback_fov

    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2

    # Move TrackTo target to shift projected center → (0.5, 0.5)
    # At depth d, NDC shift Δ corresponds to world shift Δ * sensor/lens * d
    cam_empty = cam.constraints['Track To'].target
    right = cam.matrix_world.col[0].xyz
    up    = cam.matrix_world.col[1].xyz
    depth = cam.location.length  # distance to origin (initial target)
    dx = (cx - 0.5) * cam.data.sensor_width / cam.data.lens * depth
    dy = (cy - 0.5) * cam.data.sensor_width / cam.data.lens * depth
    cam_empty.location = cam_empty.location + dx * right + dy * up

    # --- Pass 2: zoom ---
    xs, ys = _project(cam)
    if not xs:
        return fallback_fov

    obj_extent = max(max(xs) - min(xs), max(ys) - min(ys))
    if obj_extent > 0:
        cam.data.lens = cam.data.lens * margin / obj_extent

    bpy.context.view_layer.update()
    return 2 * math.atan(cam.data.sensor_width / (2 * cam.data.lens))


def main(arg):
    init_render(engine=arg.engine, resolution=arg.cond_resolution)
    provenance = _provenance.request(bpy, arg, __file__)
    if _provenance.prepare(arg, provenance):
        return
    pass_frames = []
    if arg.object.endswith(".blend"):
        delete_invisible_objects()
    else:
        init_scene()
        load_object(arg.object)
        delete_gltf_not_exported()
    print('[INFO] Scene initialized.')

    # normalize scene
    scale, offset = normalize_scene()
    print('[INFO] Scene normalized.')

    # Initialize camera and lighting
    cam = init_camera()
    init_uniform_lighting()
    print('[INFO] Camera and lighting initialized.')

    # ============= Render conditional views =============
    # Create a list of views
    to_export = {
        "aabb": [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
        "scale": scale,
        "offset": [offset.x, offset.y, offset.z],
        "frames": []
    }
    views = json.loads(arg.cond_views)
    cam_empty = cam.constraints['Track To'].target
    for i, view in enumerate(views):
        cam_dir = np.array([
            np.cos(view['yaw']) * np.cos(view['pitch']),
            np.sin(view['yaw']) * np.cos(view['pitch']),
            np.sin(view['pitch'])
        ])
        # Per-view seed so each view still gets its own rig while the whole asset
        # stays reproducible. <0 means "no seed" (legacy irreproducible behaviour).
        init_random_lighting(
            cam_dir,
            seed=None if arg.lighting_seed < 0 else [arg.lighting_seed, i],
        )
        cam.location = (
            view['radius'] * cam_dir[0],
            view['radius'] * cam_dir[1],
            view['radius'] * cam_dir[2]
        )
        cam.data.lens = 16 / np.tan(view['fov'] / 2)
        cam_empty.location = Vector((0, 0, 0))  # reset target before each view

        # Center object in frame and zoom to fill it
        actual_fov = center_and_zoom(cam, bpy.context.scene, margin=0.92)
        view['actual_fov'] = actual_fov           # store for normal pass alignment
        view['cam_target'] = list(cam_empty.location)  # store for normal pass alignment

        bpy.context.scene.render.filepath = os.path.join(arg.cond_output_folder, f'{i:03d}.png')

        # RGB is display-referred, independent of imported/default scene state.
        _modalities.apply_color_policy(bpy.context.scene, 'shaded')
        bpy.ops.render.render(write_still=True)
        pass_frames.append(_provenance.frame(bpy, cam, i))
        bpy.context.view_layer.update()

        # Save camera parameters (use actual post-zoom FOV)
        metadata = {
            "file_path": f'{i:03d}.png',
            "camera_angle_x": actual_fov,
            "transform_matrix": get_transform_matrix(cam)
        }
        to_export["frames"].append(metadata)
    
    # Save the camera parameters
    with open(os.path.join(arg.cond_output_folder, 'transforms.json'), 'w') as f:
        json.dump(to_export, f, indent=4)

    _provenance.write(arg.cond_output_folder, 'shaded', provenance, pass_frames)

    # ============= Render channel conditioning views (emission passes) =========
    # Per-material node-reuse bake: each mesh/slot keeps its OWN atlas, uv_map,
    # Mapping and strength (see _material_channel_emission / _replace_materials).
    # No global single-atlas lookup, no rebuilt texture node.
    if arg.normal_cond_output_folder:          # tangent (backward compat)
        _render_channel_pass(cam, views, arg.normal_cond_output_folder, 'tangent', provenance=provenance)
    if arg.normal_world_cond_output_folder:    # world
        _render_channel_pass(cam, views, arg.normal_world_cond_output_folder, 'world', provenance=provenance)
    if arg.normal_view_cond_output_folder:     # view
        _render_channel_pass(cam, views, arg.normal_view_cond_output_folder, 'view', provenance=provenance)
    if arg.geom_world_cond_output_folder:      # geometry-normal world space
        _render_channel_pass(cam, views, arg.geom_world_cond_output_folder, 'geom_world', provenance=provenance)
    if arg.albedo_cond_output_folder:          # albedo / base color (new)
        _render_channel_pass(cam, views, arg.albedo_cond_output_folder, 'base_color', provenance=provenance)


# ---------------------------------------------------------------------------
# Per-material node-reuse channel bake.
#
# The RGB shaded render trusts each material's imported node graph verbatim
# (its texture atlas, ``uv_map``, ``Mapping``/``UVMAP`` wiring, ``Strength``).
# The normal + albedo passes now do the same: instead of rebuilding a texture
# node from scratch (which silently used the *active* UV layer and
# ``strength=1.0``), we CLONE the source material and splice only
#   <channel tap> -> [encode] -> Emission -> Material Output.
# Everything upstream of the tap (image, colorspace, UV map, Mapping, strength)
# is the material's own, so multi-material / multi-UV-set assets bake correctly
# by construction -- consistent with the RGB path.
# ---------------------------------------------------------------------------

_NORMAL_CHANNELS = ('tangent', 'world', 'view')


def _flat_emission_mat(channel):
    """Fallback flat-emission material when the source graph can't be tapped.

    Blue (0.5,0.5,1.0) = neutral tangent-space normal for the normal channels;
    mid-grey for base_color when a material has no base-color info.
    """
    mat = bpy.data.materials.new(f'_NV_{channel}_fallback')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    emit = nodes.new('ShaderNodeEmission')
    if channel == 'base_color':
        emit.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
    else:
        emit.inputs['Color'].default_value = (0.5, 0.5, 1.0, 1.0)
    out = nodes.new('ShaderNodeOutputMaterial')
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


def _geom_emission_mat(to_camera=False):
    """GEOMETRY (interpolated surface) normal as emission, encoded 0.5+0.5*N.

    ``to_camera=False`` -> world space; ``True`` -> view/camera space
    (WORLD->CAMERA transform, matching the 'view' channel of
    _material_channel_emission). ShaderNodeNewGeometry.Normal is the interpolated
    surface normal, texture-free, so this works on bare meshes regardless of
    material.

    This is the CORRECT world/view fallback for a material carrying NO normal-map
    texture: a flat tangent normal equals the geometry normal in world space, so
    the WS->TS bake only round-trips to a flat tangent normal if the WS GT shows
    the GEOMETRY here (a constant flat-blue fill would bake to a tilted, corrupt
    tangent normal on every surface not facing world +Z)."""
    mat = bpy.data.materials.new('_NV_geom_view' if to_camera else '_NV_geom_world')
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    geom = nodes.new('ShaderNodeNewGeometry')
    src = geom.outputs['Normal']
    if to_camera:
        vt = nodes.new('ShaderNodeVectorTransform')
        vt.vector_type = 'NORMAL'
        vt.convert_from = 'WORLD'
        vt.convert_to = 'CAMERA'
        links.new(src, vt.inputs['Vector'])
        src = vt.outputs['Vector']
    mul = nodes.new('ShaderNodeVectorMath')
    mul.operation = 'MULTIPLY'
    mul.inputs[1].default_value = (0.5, 0.5, 0.5)
    add = nodes.new('ShaderNodeVectorMath')
    add.operation = 'ADD'
    add.inputs[1].default_value = (0.5, 0.5, 0.5)
    emit = nodes.new('ShaderNodeEmission')
    out = nodes.new('ShaderNodeOutputMaterial')
    links.new(src, mul.inputs[0])
    links.new(mul.outputs['Vector'], add.inputs[0])
    links.new(add.outputs['Vector'], emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return mat


def _geom_world_mat():
    """World-space geometry-normal material (the 'geom_world' channel path)."""
    return _geom_emission_mat(to_camera=False)


def _find_output_node(nodes):
    """Active Material Output, else any, else create one."""
    active = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    if active is not None:
        return active
    any_out = next((n for n in nodes if n.type == 'OUTPUT_MATERIAL'), None)
    if any_out is not None:
        return any_out
    return nodes.new('ShaderNodeOutputMaterial')


def _material_channel_emission(src_mat, channel):
    """Clone ``src_mat`` and splice its own graph into an Emission of ``channel``.

    channel:
      'tangent'    -> raw TS normal texture (the TEX_IMAGE feeding NORMAL_MAP)
      'world'      -> NORMAL_MAP.Normal (world-space, honors uv_map + strength),
                      encoded 0.5+0.5*N
      'view'       -> world normal transformed WORLD->CAMERA, encoded 0.5+0.5*N
      'base_color' -> the Principled 'Base Color' upstream link (or its default)

    Reuses the material's own image / colorspace / UV map / Mapping / strength.
    Returns a new material named ``_NV_<channel>_<srcname>`` (cleaned up by the
    ``_NV_`` prefix in _restore_materials). Falls back to _flat_emission_mat
    when the required tap is absent."""
    if src_mat is None or not src_mat.use_nodes:
        return _flat_emission_mat(channel)

    # Decide up-front whether the source can supply the requested tap, so we
    # don't clone a material we'd immediately discard.
    snt = src_mat.node_tree
    nm_src = next((n for n in snt.nodes if n.type == 'NORMAL_MAP'), None)
    if channel in _NORMAL_CHANNELS and nm_src is None:
        # Material carries NO normal-map texture. Correct GT fallback per channel:
        #   tangent -> flat blue (0,0,1): genuinely no tangent-space detail.
        #   world/view -> the GEOMETRY normal. A flat tangent normal equals the
        #     geometry normal in world space, so the WS/view GT must show the
        #     geometry here (not a constant flat-blue fill) for the WS->TS bake to
        #     round-trip to a flat tangent normal. See _geom_emission_mat.
        if channel == 'world':
            return _geom_emission_mat(to_camera=False)
        if channel == 'view':
            return _geom_emission_mat(to_camera=True)
        return _flat_emission_mat('tangent')

    clone = src_mat.copy()
    clone.name = f'_NV_{channel}_{src_mat.name}'
    nt = clone.node_tree
    nodes, links = nt.nodes, nt.links

    nm_node = next((n for n in nodes if n.type == 'NORMAL_MAP'), None)
    principled = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    out = _find_output_node(nodes)
    emit = nodes.new('ShaderNodeEmission')

    if channel == 'tangent':
        # Tap the TEX_IMAGE color that feeds the NORMAL_MAP node's Color input.
        tex_sock = None
        for link in links:
            if link.to_node == nm_node and link.to_socket.name == 'Color':
                tex_sock = link.from_socket
                break
        if tex_sock is None:
            bpy.data.materials.remove(clone, do_unlink=True)
            return _flat_emission_mat('tangent')
        links.new(tex_sock, emit.inputs['Color'])

    elif channel in ('world', 'view'):
        src_vec = nm_node.outputs['Normal']  # world-space; honors uv_map+strength
        if channel == 'view':
            vt = nodes.new('ShaderNodeVectorTransform')
            vt.vector_type = 'NORMAL'
            vt.convert_from = 'WORLD'
            vt.convert_to = 'CAMERA'
            links.new(src_vec, vt.inputs['Vector'])
            src_vec = vt.outputs['Vector']
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        links.new(src_vec, mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])

    elif channel == 'base_color':
        bc = principled.inputs.get('Base Color') if principled is not None else None
        if bc is not None and bc.is_linked:
            links.new(bc.links[0].from_socket, emit.inputs['Color'])
        elif bc is not None:
            emit.inputs['Color'].default_value = bc.default_value
        else:
            # No Principled / no base color -> neutral grey (matches fallback).
            emit.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)

    else:
        bpy.data.materials.remove(clone, do_unlink=True)
        raise ValueError(f'Unknown channel: {channel!r}')

    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    return clone


def _replace_materials(channel):
    """Swap every mesh's materials for PER-SLOT channel-emission materials.

    Builds one emission material per (channel, source material) and reassigns it
    into the same slot index, so per-face material_index still maps to the right
    atlas. Returns a {obj.name: [orig materials]} dict for restoration."""
    cache = {}  # (channel, id(src_mat) | None) -> emission material

    def _emit_for(src_mat):
        if channel == 'geom_world':
            # Texture-free; all slots share one geometry-normal material.
            key = ('geom_world', None)
            if key not in cache:
                cache[key] = _geom_world_mat()
            return cache[key]
        key = (channel, id(src_mat) if src_mat is not None else None)
        if key not in cache:
            cache[key] = _material_channel_emission(src_mat, channel)
        return cache[key]

    saved = {}
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        slots = list(obj.data.materials)
        saved[obj.name] = slots
        if slots:
            # Reassign IN PLACE. `obj.data.materials.clear()` resets every
            # polygon's material_index to 0, which would collapse a single mesh
            # carrying multiple material slots onto slot 0. In-place assignment
            # leaves slot count and per-face material_index untouched.
            for i, src in enumerate(slots):
                obj.data.materials[i] = _emit_for(src)
        else:
            obj.data.materials.append(_emit_for(None))
    return saved


def _restore_materials(saved):
    """Restore original materials and remove temporary _NV_ materials."""
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or obj.name not in saved:
            continue
        orig = saved[obj.name]
        if orig:
            # In-place restore (same slot count) so material_index is preserved.
            for i, mat in enumerate(orig):
                obj.data.materials[i] = mat
        else:
            obj.data.materials.clear()  # we had appended a lone fallback slot
    for mat in list(bpy.data.materials):
        if mat.name.startswith('_NV_'):
            bpy.data.materials.remove(mat, do_unlink=True)


def _render_channel_pass(cam, views, output_folder, channel, provenance=None):
    """Full channel pass: replace materials, render all views, restore materials.

    channel: 'tangent' | 'world' | 'view' | 'geom_world' | 'base_color'.

    Colorspace (view transform) per channel:
      - normal channels (tangent/world/view/geom_world) render under 'Raw'. They
        are Non-Color geometric vector data; the consumer
        (trellis2/datasets/structured_latent_svpbr.py) reads the PNG bytes with
        NO gamma decode, so the encoded value must be written LINEARLY. 'Raw'
        writes byte == value (neutral normal 0.5 -> 128). 'Standard'/AgX would
        apply an sRGB/tonemap curve (0.5 -> 187) and corrupt every normal.
      - base_color renders under 'Standard'. It is authored sRGB (its TEX_IMAGE
        decodes sRGB on read); 'Standard' re-applies the sRGB OETF on write so
        the stored bytes round-trip to the authored PNG.
    The rule now comes from `eval/blender/modalities.view_transform_for()` so it
    cannot diverge from the eval renderers again. It did diverge: this file had
    it right while eval/blender/render_compare.py used 'Standard' for normals
    (F19, ~34° of decode error) and render_normal_variants.py set nothing at all.
    The scene default on Blender 4.x is AgX, so setting the transform explicitly
    (rather than inheriting it) is load-bearing."""
    os.makedirs(output_folder, exist_ok=True)
    scene = bpy.context.scene
    prev_color = _modalities.color_state(scene)
    prev_samples = scene.cycles.samples
    prev_path = scene.render.filepath
    cam_empty = cam.constraints['Track To'].target
    prev_camera = (cam.location.copy(), cam.data.lens, cam_empty.location.copy())
    # Snapshot before replacement so even a partially failed material build rolls back.
    saved = {obj.name: list(obj.data.materials) for obj in scene.objects if obj.type == 'MESH'}
    frames = []
    try:
        scene.cycles.samples = 1
        _modalities.apply_color_policy(scene, channel)
        _replace_materials(channel)
        # Pure emission needs no lighting change. Preserve the shaded rig/world.
        for i, view in enumerate(views):
            cam_dir = np.array([
                np.cos(view['yaw']) * np.cos(view['pitch']),
                np.sin(view['yaw']) * np.cos(view['pitch']),
                np.sin(view['pitch'])
            ])
            cam.location = (
                view['radius'] * cam_dir[0],
                view['radius'] * cam_dir[1],
                view['radius'] * cam_dir[2]
            )
            # Restore exact camera state from RGB pass so renders are pixel-aligned
            fov_to_use = view.get('actual_fov', view['fov'])
            cam.data.lens = 16 / np.tan(fov_to_use / 2)
            cam_empty.location = Vector(view.get('cam_target', (0, 0, 0)))
            bpy.context.view_layer.update()
            bpy.context.scene.render.filepath = os.path.join(output_folder, f'{i:03d}.png')
            bpy.ops.render.render(write_still=True)
            if provenance is not None:
                frames.append(_provenance.frame(bpy, cam, i))
        if provenance is not None:
            _provenance.write(output_folder, channel, provenance, frames)
    finally:
        try:
            _restore_materials(saved)
        finally:
            _modalities.restore_color_state(scene, prev_color)
            scene.cycles.samples = prev_samples
            scene.render.filepath = prev_path
            cam.location, cam.data.lens, cam_empty.location = prev_camera
            bpy.context.view_layer.update()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
    parser.add_argument('--regenerate', action='store_true', help='Explicitly replace stale conditioning outputs; prefer a fresh versioned root.')
    parser.add_argument('--object', type=str, help='Path to the 3D model file to be rendered.')
    parser.add_argument('--cond_views', type=str, help='JSON string of views. Contains a list of {yaw, pitch, radius, fov} object.')
    parser.add_argument('--cond_output_folder', type=str, default='/tmp', help='The path the output will be dumped to.')
    parser.add_argument('--normal_cond_output_folder', type=str, default='', help='If set, render tangent-space normal as emission to this folder.')
    parser.add_argument('--normal_world_cond_output_folder', type=str, default='', help='If set, render world-space normal as emission to this folder.')
    parser.add_argument('--normal_view_cond_output_folder', type=str, default='', help='If set, render view-space normal as emission to this folder.')
    parser.add_argument('--geom_world_cond_output_folder', type=str, default='', help='If set, render world-space GEOMETRY normal (no texture map needed) as emission to this folder.')
    parser.add_argument('--albedo_cond_output_folder', type=str, default='', help='If set, render per-material base color (albedo) as unlit emission (Standard view transform) to this folder.')
    parser.add_argument('--cond_resolution', type=int, default=1024, help='Resolution of the conditional images.')
    parser.add_argument('--engine', type=str, default='CYCLES', help='Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...')
    parser.add_argument('--lighting_seed', type=int, default=-1, help='Seed for the shaded pass\'s random lighting, making it reproducible. Should be per-asset (see lighting_seed.asset_seed); each view derives its own stream from it. -1 (default) keeps the legacy UNSEEDED behaviour, so the shaded pass differs every run. The emission passes use uniform lighting and are unaffected either way.')
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
    