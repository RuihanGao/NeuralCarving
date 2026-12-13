import argparse, sys, os, math, re, glob
from typing import *
import bpy
from mathutils import Vector, Matrix
import numpy as np
import json
import glob

# Blender does not put the -P script's directory on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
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


def init_random_lighting(camera_dir: np.ndarray) -> None:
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
    
    # Random place lights
    num_lights = np.random.randint(1, 4)
    total_strength = 1.5
    for i in range(num_lights):
        new_light = bpy.data.objects.new(f"Light_{i}", bpy.data.lights.new(f"Light_{i}", type="POINT"))
        bpy.context.collection.objects.link(new_light)
        
        new_light_distance = 1 / np.random.uniform(1/100, 1/10)
        new_light_dir = np.random.randn(3)
        new_light_dir[2] += 0.6
        new_light_dir = new_light_dir / np.linalg.norm(new_light_dir)
        new_light_location = new_light_dir * new_light_distance
        new_light_camera_strength_ratio = max(np.sum(camera_dir * new_light_dir) * 0.5 + 0.5, 0)
        new_light_max_energy = total_strength / (np.sum(camera_dir * new_light_dir) * 0.45 + 0.55)
        new_light_strength = np.sqrt(np.random.uniform(0.01, 1)) * new_light_max_energy
        new_light_camera_strength = new_light_camera_strength_ratio * new_light_strength
        total_strength -= new_light_camera_strength
        
        new_light.location = (new_light_location[0], new_light_location[1], new_light_location[2])
        new_light.data.color = (1.0, 1.0, 1.0)
        new_light.data.energy = new_light_strength * new_light_distance**2 * 31.4
        new_light.data.shadow_soft_size = np.random.uniform(0.1, 0.1 * new_light_distance)
        
    # Create background node
    bg_node = nodes.new(type="ShaderNodeBackground")
    bg_node.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    bg_node.inputs["Strength"].default_value = total_strength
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
        import_function(filepath=object_path, merge_vertices=True, import_shading='NORMALS')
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
        init_random_lighting(cam_dir)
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

        # Appearance pass: sRGB on write. Explicit rather than inherited — the
        # Blender 4.2 default is AgX, a film tone curve, which this script was
        # silently applying to colour AND to every normal pass below.
        _modalities.apply_color_policy(bpy.context.scene, 'shaded')

        # Render the scene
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

    # ============= Render normal conditioning views (emission pass) =============
    nm_img = _find_normal_texture()
    if arg.normal_cond_output_folder:          # tangent (backward compat)
        _render_normal_pass(cam, views, arg.normal_cond_output_folder, nm_img, 'tangent', provenance=provenance)
    if arg.normal_world_cond_output_folder:    # world (new)
        _render_normal_pass(cam, views, arg.normal_world_cond_output_folder, nm_img, 'world', provenance=provenance)
    if arg.normal_view_cond_output_folder:     # view (new)
        _render_normal_pass(cam, views, arg.normal_view_cond_output_folder, nm_img, 'view', provenance=provenance)
    if arg.geom_world_cond_output_folder:      # geometry-normal world space
        _render_normal_pass(cam, views, arg.geom_world_cond_output_folder, None, 'geom_world', provenance=provenance)


def _find_normal_texture():
    """Search all materials for a normal map image texture node."""
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image is not None:
                # Check if this node is connected to a normal map node
                for link in mat.node_tree.links:
                    if link.from_node == node:
                        if link.to_node.type == 'NORMAL_MAP':
                            return node.image
    # Fallback: return the first image texture named with 'normal' in it
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image is not None:
                if 'normal' in (node.image.name or '').lower():
                    return node.image
    return None


def _make_normal_emission_mat(nm_img, modality):
    """Build emission material for the given normal modality.

    modality: 'tangent' | 'world' | 'view'
    Falls back to solid blue (0.5, 0.5, 1.0) emission if nm_img is None.
    """
    if nm_img is None:
        # Fallback: flat blue (tangent-space neutral)
        mat = bpy.data.materials.new('_NV_Fallback')
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        emit = nodes.new('ShaderNodeEmission')
        emit.inputs['Color'].default_value = (0.5, 0.5, 1.0, 1.0)
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        return mat

    if modality == 'tangent':
        # Raw tangent-space normal map texture as emission
        mat = bpy.data.materials.new('_NV_TangentTex')
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = nm_img
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(tex.outputs['Color'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        return mat

    elif modality == 'world':
        # Texture normal → NORMAL_MAP (tangent→world) → encode 0.5+0.5*N → EMISSION
        mat = bpy.data.materials.new('_NV_WorldTex')
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = nm_img
        nm_node = nodes.new('ShaderNodeNormalMap')
        nm_node.space = 'TANGENT'
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(tex.outputs['Color'], nm_node.inputs['Color'])
        links.new(nm_node.outputs['Normal'], mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        return mat

    elif modality == 'geom_world':
        # GEOMETRY (not texture) normal in world space:
        # ShaderNodeNewGeometry.Normal is the interpolated surface normal in world coords.
        # Encode 0.5+0.5*N → EMISSION. Independent of any normal map; works on bare meshes.
        mat = bpy.data.materials.new('_NV_GeomWorld')
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        geom = nodes.new('ShaderNodeNewGeometry')
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(geom.outputs['Normal'], mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        return mat

    elif modality == 'view':
        # Texture normal → NORMAL_MAP → VectorTransform(world→camera) → encode → EMISSION
        mat = bpy.data.materials.new('_NV_ViewTex')
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = nm_img
        nm_node = nodes.new('ShaderNodeNormalMap')
        nm_node.space = 'TANGENT'
        vt = nodes.new('ShaderNodeVectorTransform')
        vt.vector_type = 'NORMAL'
        vt.convert_from = 'WORLD'
        vt.convert_to = 'CAMERA'
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(tex.outputs['Color'], nm_node.inputs['Color'])
        links.new(nm_node.outputs['Normal'], vt.inputs['Vector'])
        links.new(vt.outputs['Vector'], mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        return mat

    else:
        raise ValueError(f'Unknown normal modality: {modality!r}')


def _replace_materials_with_normal(nm_img, modality):
    """Replace all mesh materials with a normal emission mat. Returns saved dict."""
    mat = _make_normal_emission_mat(nm_img, modality)
    saved = {}
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH':
            continue
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return saved


def _restore_materials(saved):
    """Restore original materials and remove temporary _NV_ materials."""
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or obj.name not in saved:
            continue
        obj.data.materials.clear()
        for mat in saved[obj.name]:
            obj.data.materials.append(mat)
    for mat in list(bpy.data.materials):
        if mat.name.startswith('_NV_'):
            bpy.data.materials.remove(mat, do_unlink=True)


def _render_normal_pass(cam, views, output_folder, nm_img, modality, provenance=None):
    """Full normal pass: replace materials, render all views, restore materials.

    Colour management: normals are geometric vector data, so they go out under
    ``'Raw'`` (identity — byte/255 IS the value, neutral normal 0.5 → 128). This
    script previously set **no** view transform at all, so it inherited the scene
    default: AgX on Blender 4.2, a film tone curve, over every normal it wrote.
    See ``modalities.view_transform_for`` and F19/F24.
    """
    os.makedirs(output_folder, exist_ok=True)
    scene = bpy.context.scene
    previous = _modalities.color_state(scene)
    samples, filepath = scene.cycles.samples, scene.render.filepath
    cam_empty = cam.constraints['Track To'].target
    camera = (cam.location.copy(), cam.data.lens, cam_empty.location.copy())
    saved = {obj.name: list(obj.data.materials) for obj in scene.objects if obj.type == 'MESH'}
    frames = []
    try:
        scene.cycles.samples = 1
        _modalities.apply_color_policy(scene, modality)
        _replace_materials_with_normal(nm_img, modality)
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
            _provenance.write(output_folder, modality, provenance, frames)
    finally:
        try:
            _restore_materials(saved)
        finally:
            _modalities.restore_color_state(scene, previous)
            scene.cycles.samples, scene.render.filepath = samples, filepath
            cam.location, cam.data.lens, cam_empty.location = camera
            bpy.context.view_layer.update()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Renders given obj file by rotation a camera around it.')
    parser.add_argument('--regenerate', action='store_true', help='Explicitly replace stale conditioning outputs.')
    parser.add_argument('--object', type=str, help='Path to the 3D model file to be rendered.')
    parser.add_argument('--cond_views', type=str, help='JSON string of views. Contains a list of {yaw, pitch, radius, fov} object.')
    parser.add_argument('--cond_output_folder', type=str, default='/tmp', help='The path the output will be dumped to.')
    parser.add_argument('--normal_cond_output_folder', type=str, default='', help='If set, render tangent-space normal as emission to this folder.')
    parser.add_argument('--normal_world_cond_output_folder', type=str, default='', help='If set, render world-space normal as emission to this folder.')
    parser.add_argument('--normal_view_cond_output_folder', type=str, default='', help='If set, render view-space normal as emission to this folder.')
    parser.add_argument('--geom_world_cond_output_folder', type=str, default='', help='If set, render world-space GEOMETRY normal (no texture map needed) as emission to this folder.')
    parser.add_argument('--cond_resolution', type=int, default=1024, help='Resolution of the conditional images.')
    parser.add_argument('--engine', type=str, default='CYCLES', help='Blender internal engine for rendering. E.g. CYCLES, BLENDER_EEVEE, ...')
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = parser.parse_args(argv)

    main(args)
    