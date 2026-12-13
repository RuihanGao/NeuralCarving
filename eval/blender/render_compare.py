"""
Blender script: render a GLB from fixed viewpoints with multiple modalities.

Called by render_glb_compare.py via subprocess.  Not to be run directly.

Modalities (canonical list + descriptions live in ``eval/blender/modalities.py``,
which both this script and its driver validate against):
  base_color       - base color texture as emission (unlit albedo, matches webviewer albedo view)
  normal_map       - baked tangent-space normal map as emission
  tex_normal_world - tangent-space normal map transformed to world space
  roughness        - roughness channel (G of metallicRoughness texture) as grayscale
  metallic         - metallic channel (B of metallicRoughness texture) as grayscale
  alpha            - alpha channel of base_color as grayscale (1.0 if texture is RGB-only)
  geo_normal       - face normals visualized as RGB  (0.5+0.5*N)
  geo_normal_world - smooth world-space shading normal (the base tex_normal_world perturbs)
  ao               - baked ambient occlusion as unlit grayscale
  shaded           - full PBR Cycles render
  shaded_flat      - `shaded` with every normal map disconnected (ablation twin)

`normal_world` is **not** accepted: it is a logical `compute_metrics.py` name
that resolves to `tex_normal_world` (or `geo_normal` for method A). Passing it
used to fall through the dispatch chain and render leftover scene state into a
file nothing reads; it is now a hard error naming the on-disk substitute.

Views (Blender Z-up yaw/pitch):
  front  yaw=0   pitch=20
  right  yaw=90  pitch=20
  back   yaw=180 pitch=20
  left   yaw=270 pitch=20

Usage (via subprocess):
  blender -b -P render_compare.py -- --glb path.glb --out_dir /tmp/out
                                      [--modalities base_color,normal_map,geo_normal,shaded]
                                      [--size 512] [--distance 2.0] [--fov 40]
"""

import argparse
import sys
import os
import math
import json
import numpy as np
import bpy
import mathutils
from mathutils import Vector

# Blender does not put the -P script's directory on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import modalities as _modalities  # noqa: E402  (needs the sys.path line above)


# ---------------------------------------------------------------------------
# Scene helpers (adapted from render_cond.py)
# ---------------------------------------------------------------------------

def init_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat, do_unlink=True)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img, do_unlink=True)


def load_glb(path):
    bpy.ops.import_scene.gltf(filepath=path, merge_vertices=False)
    # The importer creates non-rendering armature display meshes. They must
    # not enter normalization bounds or the material passes. Match the source
    # conditioning renderer's established visible/exported-object policy.
    from render_cond import delete_gltf_not_exported, delete_invisible_objects
    delete_gltf_not_exported()
    delete_invisible_objects()


def apply_yz_unswap():
    """Compensate for the Y/Z swap applied by trellis2's preprocess_mesh.

    trellis2_texturing.py:118-120 does (X, Y, Z) → (X, -Z, Y) on the input mesh
    before texturing, and the predicted GLB is exported in that swapped frame.
    Blender's glTF importer then applies its own Y-up → Z-up convention swap,
    leaving the asset rotated 90° around X relative to the unswapped (GT) GLB
    when both are imported.

    Apply a -90° rotation around X to all root objects of the imported scene
    to put the predicted asset into the same Blender-frame orientation as a
    naturally-imported glTF asset.
    """
    rot = mathutils.Euler((-math.radians(90.0), 0.0, 0.0), 'XYZ').to_matrix().to_4x4()
    for obj in bpy.context.scene.objects:
        if obj.parent is None:
            obj.matrix_world = rot @ obj.matrix_world
    bpy.context.view_layer.update()


def normalize_scene():
    """Scale + center to fit in [-0.5, 0.5]^3 (same as render_cond.py)."""
    scene_root_objects = [o for o in bpy.context.scene.objects if not o.parent]
    if len(scene_root_objects) > 1:
        parent = bpy.data.objects.new("_Parent", None)
        bpy.context.scene.collection.objects.link(parent)
        for o in scene_root_objects:
            o.parent = parent
    else:
        parent = scene_root_objects[0]

    # Compute the *tight* world-space AABB from actual vertices, NOT obj.bound_box.
    #
    # obj.bound_box is the object-LOCAL axis-aligned box; pushing its 8 corners
    # through matrix_world gives the AABB-of-a-rotated-AABB, which over-estimates
    # the true extent whenever a node carries an off-axis rotation. GT GLBs that
    # bake such rotations into their node transforms (e.g. the glove asset,
    # 3 rotated mesh nodes) then normalize ~15% too small relative to
    # predicted GLBs (identity node transforms), breaking cross-method scale
    # alignment and the reference metrics (LPIPS/CLIP-FID/CMMD). Transforming the
    # real vertices yields the exact silhouette-bounding extent, identical to
    # obj.bound_box for axis-aligned nodes (no change for predicted GLBs / the
    # 5 non-rotated GT), correct for the rotated ones.
    def scene_bbox():
        bmin = np.full(3, math.inf)
        bmax = np.full(3, -math.inf)
        for obj in bpy.context.scene.objects:
            if not isinstance(obj.data, bpy.types.Mesh):
                continue
            n = len(obj.data.vertices)
            if n == 0:
                continue
            co = np.empty(n * 3, dtype=np.float64)
            obj.data.vertices.foreach_get('co', co)
            co = co.reshape(n, 3)
            M = np.array(obj.matrix_world)  # 4x4
            world = co @ M[:3, :3].T + M[:3, 3]
            bmin = np.minimum(bmin, world.min(axis=0))
            bmax = np.maximum(bmax, world.max(axis=0))
        return Vector(bmin.tolist()), Vector(bmax.tolist())

    bmin, bmax = scene_bbox()
    scale = 1.0 / max(bmax - bmin)
    parent.scale *= scale
    bpy.context.view_layer.update()
    bmin, bmax = scene_bbox()
    parent.matrix_world.translation += -(bmin + bmax) / 2
    bpy.context.view_layer.update()


def init_camera(fov_deg, distance):
    cam_data = bpy.data.cameras.new('Camera')
    cam = bpy.data.objects.new('Camera', cam_data)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam_data.sensor_width = cam_data.sensor_height = 32
    cam_data.lens = 16 / math.tan(math.radians(fov_deg) / 2)

    # TrackTo constraint → always looks at origin
    ct = cam.constraints.new('TRACK_TO')
    ct.track_axis = 'TRACK_NEGATIVE_Z'
    ct.up_axis = 'UP_Y'
    empty = bpy.data.objects.new('Target', None)
    empty.location = (0, 0, 0)
    bpy.context.scene.collection.objects.link(empty)
    ct.target = empty
    return cam


def set_camera_view(cam, yaw_deg, pitch_deg, distance):
    """Position camera using Blender Z-up spherical coords (same as render_cond.py)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cam.location = (
        distance * math.cos(yaw) * math.cos(pitch),
        distance * math.sin(yaw) * math.cos(pitch),
        distance * math.sin(pitch),
    )
    bpy.context.view_layer.update()


def _set_emission_render_mode():
    """Configure Cycles for fast emission-only rendering (no GI/AA noise on unlit shaders)."""
    bpy.context.scene.render.engine = 'CYCLES'
    bpy.context.scene.cycles.samples = 8     # cycles emission still needs >1 sample for texture filter
    bpy.context.scene.cycles.use_denoising = False


def _set_shaded_render_mode(engine='CYCLES'):
    """Restore higher Cycles sample count for PBR-shaded rendering."""
    bpy.context.scene.render.engine = engine
    if engine == 'CYCLES':
        bpy.context.scene.cycles.samples = 64
        bpy.context.scene.cycles.use_denoising = True


def init_render(resolution, engine='CYCLES'):
    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.resolution_percentage = 100
    bpy.context.scene.render.image_settings.file_format = 'PNG'
    bpy.context.scene.render.image_settings.color_mode = 'RGBA'
    bpy.context.scene.render.film_transparent = True
    # Appearance default only. Every modality re-asserts its own transform in the
    # dispatch loop via modalities.view_transform_for() — 'Standard' here is not
    # a global setting, it is the value the appearance passes happen to want.
    # (F19: 'Standard' is the sRGB OETF, not pass-through. It is wrong for every
    # data pass — see modalities.DATA_REFERRED.)
    bpy.context.scene.view_settings.view_transform = \
        _modalities.view_transform_for('shaded')
    if engine == 'CYCLES':
        bpy.context.scene.cycles.device = 'GPU'
        bpy.context.scene.cycles.samples = 64
        bpy.context.scene.cycles.use_denoising = True
        bpy.context.preferences.addons['cycles'].preferences.get_devices()
        bpy.context.preferences.addons['cycles'].preferences.compute_device_type = 'CUDA'


def set_uniform_lighting(strength=1.0):
    if bpy.context.scene.world is None:
        bpy.context.scene.world = bpy.data.worlds.new("World")
    w = bpy.context.scene.world
    w.use_nodes = True
    nodes = w.node_tree.nodes
    links = w.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    bg = nodes.new('ShaderNodeBackground')
    bg.inputs['Color'].default_value = (1, 1, 1, 1)
    bg.inputs['Strength'].default_value = strength
    out = nodes.new('ShaderNodeOutputWorld')
    links.new(bg.outputs['Background'], out.inputs['Surface'])


def clear_point_lights():
    for obj in list(bpy.context.scene.objects):
        if obj.type == 'LIGHT':
            bpy.data.objects.remove(obj, do_unlink=True)


def set_pbr_lighting():
    """Three directional lights + soft ambient, matching the brightness of the
    mesh_webviewer (Three.js DirectionalLight + AmbientLight). Earlier version
    used `energy / 10.5` which produced very dark Cycles renders (PSNR/LPIPS
    fine, but the eyeball view of base colors was muddied)."""
    clear_point_lights()
    # Soft ambient (~ Three.js AmbientLight @ ~0.4) so shadows stay readable.
    set_uniform_lighting(strength=0.4)

    light_configs = [
        ((3, 4, 2), 5.0),
        ((-3, -4, 2), 3.5),
        ((0, 5, -5), 2.5),
    ]
    for (x, y, z), energy in light_configs:
        ld = bpy.data.lights.new(name='DirLight', type='SUN')
        # Keep configured energy as-is; previous /10.5 made everything ~10× too dark.
        ld.energy = energy
        lo = bpy.data.objects.new('DirLight', ld)
        bpy.context.scene.collection.objects.link(lo)
        # SUN direction = -Z axis of the light object; point it at the scene
        import mathutils
        direction = mathutils.Vector((x, y, z)).normalized()
        lo.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()


# ---------------------------------------------------------------------------
# Material helpers
# ---------------------------------------------------------------------------

def _find_normal_map_texture():
    """Return the normal map bpy.types.Image from scene materials, or None."""
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        for node in mat.node_tree.nodes:
            if node.type != 'TEX_IMAGE' or node.image is None:
                continue
            for link in mat.node_tree.links:
                if link.from_node == node and link.to_node.type == 'NORMAL_MAP':
                    return node.image
    return None


def _find_metallic_roughness_texture():
    """Return the metallicRoughness bpy.types.Image (G=rough, B=metal), or None.

    Blender's glTF importer wires: TEX_IMAGE → SeparateColor → BSDF.Roughness / BSDF.Metalness.
    """
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        for socket_name in ('Roughness', 'Metallic'):
            inp = bsdf.inputs.get(socket_name)
            if inp is None or not inp.links:
                continue
            sep_node = inp.links[0].from_node
            # Accept SeparateColor or SeparateRGB (older Blender)
            if sep_node.type not in ('SEPARATE_COLOR', 'SEPRGB'):
                continue
            color_inp = sep_node.inputs.get('Color') or sep_node.inputs.get('Image')
            if color_inp is None or not color_inp.links:
                continue
            tex_node = color_inp.links[0].from_node
            if tex_node.type == 'TEX_IMAGE' and tex_node.image is not None:
                return tex_node.image
    return None


def _make_channel_emission_mat(image, channel):
    """Build an emission mat that shows one channel (R/G/B/A) of image as grayscale."""
    mat = bpy.data.materials.new(f'_Chan_{channel}')
    mat.use_nodes = True
    mat.blend_method = 'OPAQUE'
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    tex  = nodes.new('ShaderNodeTexImage')
    tex.image = image
    comb = nodes.new('ShaderNodeCombineColor')
    emit = nodes.new('ShaderNodeEmission')
    out  = nodes.new('ShaderNodeOutputMaterial')
    if channel == 'a':
        # Alpha is read directly from the TEX_IMAGE node's Alpha output socket.
        ch_out = tex.outputs['Alpha']
    else:
        sep = nodes.new('ShaderNodeSeparateColor')
        links.new(tex.outputs['Color'], sep.inputs['Color'])
        ch_out = sep.outputs[{'r': 'Red', 'g': 'Green', 'b': 'Blue'}[channel]]
    links.new(ch_out, comb.inputs['Red'])
    links.new(ch_out, comb.inputs['Green'])
    links.new(ch_out, comb.inputs['Blue'])
    links.new(comb.outputs['Color'], emit.inputs['Color'])
    links.new(emit.outputs['Emission'], out.inputs['Surface'])
    mat.blend_method = 'OPAQUE'  # must be set AFTER image assignment
    return mat


def _replace_materials_with_channel_emission(image, channel, objects=None):
    """Replace all mesh materials with an emission showing one channel of image as grayscale."""
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    mat = _make_channel_emission_mat(image, channel)
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        obj.data.materials.append(mat)
    return saved


def _find_base_color_texture():
    """Return the baseColor bpy.types.Image (or None) by walking BSDF.Base Color.

    Mirrors _find_normal_map_texture / _find_metallic_roughness_texture. Handles
    direct TEX_IMAGE → BSDF and TEX_IMAGE → MIX(MULTIPLY) → BSDF wirings (the
    latter is what Blender's glTF importer emits when baseColorFactor != [1,1,1]).
    """
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        bc_input = bsdf.inputs.get('Base Color')
        if bc_input is None or not bc_input.links:
            continue
        src = bc_input.links[0].from_node
        if src.type == 'TEX_IMAGE' and src.image is not None:
            return src.image
        if src.type in ('MIX', 'MIX_RGB', 'MIXRGB'):
            for inp in src.inputs:
                if inp.name in ('A', 'Color1') and inp.links:
                    tn = inp.links[0].from_node
                    if tn.type == 'TEX_IMAGE' and tn.image is not None:
                        return tn.image
    return None


def _strip_alpha(img):
    """Return an RGB-only Blender Image (alpha channel set to 1.0).

    Blender 4.2 automatically sets blend_method=HASHED for any material that
    uses an RGBA image, and this cannot be overridden via the Python API.
    Stripping the alpha channel before assigning to TEX_IMAGE prevents the
    auto-detection entirely, keeping blend_method=OPAQUE.
    """
    if img is None or img.channels != 4:
        return img
    name = f'_RGB_{img.name}'
    if name in bpy.data.images:
        return bpy.data.images[name]
    w, h = img.size
    pixels = np.array(img.pixels[:], dtype=np.float32).reshape(h * w, 4)
    rgb1 = np.concatenate([pixels[:, :3], np.ones((h * w, 1), dtype=np.float32)], axis=1)
    new_img = bpy.data.images.new(name, width=w, height=h, alpha=False)
    new_img.pixels = rgb1.flatten().tolist()
    new_img.colorspace_settings.name = img.colorspace_settings.name
    # Blender 4.2 needs an explicit update() and pack() so the render system
    # actually reads the new pixel data. Without this the texture renders as
    # zero (silhouette black) even though node graph + img.pixels look right.
    new_img.update()
    try:
        new_img.pack()
    except RuntimeError:
        pass
    return new_img


def _make_base_color_emission_mat(orig_mat):
    """Build an emission material that faithfully reproduces orig_mat's PBR base color.

    Handles cases produced by Blender's GLTF importer:
      1. No nodes / constant Base Color  → emit constant rgba
      2. TEX_IMAGE -> BSDF.Base Color    → emit texture (factor == 1)
      3. TEX_IMAGE -> MIX(MULTIPLY) -> BSDF.Base Color  → emit texture * factor
         Handles both Blender 3.x ('MIX_RGB', sockets 'Color1'/'Color2') and
         Blender 4.x ('MIX', sockets 'A'/'B') node types.
         Factor is only applied when it differs from [1,1,1] (assets with factor=1
         are unaffected).  Only base_color is touched; roughness/metallic are read
         directly from the MR texture channel and are never passed through here.
    """
    new_mat = bpy.data.materials.new(f'_Emit_{orig_mat.name}')
    new_mat.use_nodes = True
    # Blender 4.2 auto-sets blend_method=HASHED for any material using an RGBA texture.
    # Force OPAQUE so emission renders correctly regardless of texture alpha channel.
    new_mat.blend_method = 'OPAQUE'
    nodes = new_mat.node_tree.nodes
    links = new_mat.node_tree.links
    for n in list(nodes):
        nodes.remove(n)
    emit = nodes.new('ShaderNodeEmission')
    out  = nodes.new('ShaderNodeOutputMaterial')
    links.new(emit.outputs['Emission'], out.inputs['Surface'])

    if not orig_mat.use_nodes:
        emit.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
        return new_mat

    bsdf = next((n for n in orig_mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        emit.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)
        return new_mat

    bc_input = bsdf.inputs['Base Color']
    if not bc_input.links:
        # Constant base color — emit it directly
        emit.inputs['Color'].default_value = bc_input.default_value[:]
        return new_mat

    src_node = bc_input.links[0].from_node
    print(f"[base_color_emit] mat={orig_mat.name!r}  src_node.type={src_node.type!r}  "
          f"blend_type={getattr(src_node, 'blend_type', 'N/A')!r}")

    if src_node.type == 'TEX_IMAGE':
        # Direct: texture -> BSDF (baseColorFactor == [1,1,1])
        # NOTE (2026-05-05): use src_node.image directly. Going through
        # _strip_alpha (creating a new in-memory image) renders as black
        # silhouette in both Cycles and EEVEE — the new image's pixel data
        # never makes it to the GPU/renderer side. Forcing blend_method='OPAQUE'
        # on the new emission material is sufficient to prevent the
        # auto-HASHED issue _strip_alpha was trying to work around.
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = src_node.image
        links.new(tex.outputs['Color'], emit.inputs['Color'])

    elif src_node.type in ('MIX', 'MIX_RGB', 'MIXRGB') and \
            getattr(src_node, 'blend_type', None) == 'MULTIPLY':
        # Texture -> MIX(MULTIPLY) -> BSDF  (baseColorFactor stored in the B/Color2 socket)
        # Socket names: Blender 4.x MIX uses 'A'/'B'; Blender 3.x MIX_RGB uses 'Color1'/'Color2'
        A_NAMES = ('A', 'Color1')
        B_NAMES = ('B', 'Color2')
        img = None
        factor = None
        for inp in src_node.inputs:
            if inp.name in A_NAMES and inp.links:
                tn = inp.links[0].from_node
                if tn.type == 'TEX_IMAGE':
                    img = tn.image
            if inp.name in B_NAMES and not inp.links:
                val = getattr(inp, 'default_value', None)
                if val is not None and hasattr(val, '__len__') and len(val) >= 3:
                    factor = tuple(float(v) for v in val[:3])
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = img   # was _strip_alpha(img); see note above
        print(f"[base_color_emit]   → MIX node: img={img}  factor={factor}")
        # Only apply multiply when factor meaningfully differs from [1,1,1]
        if factor is not None and any(abs(f - 1.0) > 1e-4 for f in factor):
            print(f"[base_color_emit]   → applying baseColorFactor {factor}")
            mul = nodes.new('ShaderNodeMixRGB')
            mul.blend_type = 'MULTIPLY'
            mul.inputs['Fac'].default_value = 1.0
            mul.inputs['Color2'].default_value = (*factor, 1.0)
            links.new(tex.outputs['Color'], mul.inputs['Color1'])
            links.new(mul.outputs['Color'], emit.inputs['Color'])
        else:
            links.new(tex.outputs['Color'], emit.inputs['Color'])
    else:
        emit.inputs['Color'].default_value = (0.8, 0.8, 0.8, 1.0)

    # Set AFTER node tree is fully built: Blender 4.2 auto-resets blend_method=HASHED
    # when an RGBA image is assigned to a TEX_IMAGE node. Setting it last ensures it sticks.
    new_mat.blend_method = 'OPAQUE'
    return new_mat


def _replace_materials_with_base_color_emission(objects=None):
    """Per-material: replace each PBR material with an emission showing its base color."""
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    mat_cache = {}  # original mat name -> emission mat
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        for slot_idx in range(len(obj.data.materials)):
            orig_mat = obj.data.materials[slot_idx]
            if orig_mat is None:
                continue
            if orig_mat.name not in mat_cache:
                mat_cache[orig_mat.name] = _make_base_color_emission_mat(orig_mat)
            obj.data.materials[slot_idx] = mat_cache[orig_mat.name]
    return saved


def _replace_materials_with_emission(image, objects=None):
    """Replace all mesh materials with an emission node connected to `image`."""
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        mat = bpy.data.materials.new(f'_Emit_{obj.name}')
        mat.use_nodes = True
        mat.blend_method = 'OPAQUE'
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        tex = nodes.new('ShaderNodeTexImage')
        tex.image = image
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(tex.outputs['Color'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        mat.blend_method = 'OPAQUE'  # must be set AFTER image assignment
        obj.data.materials.append(mat)
    return saved


def _replace_materials_with_tex_normal_world(nm_img=None, objects=None):
    """Encode each imported material's actual shading normal in world space.

    Do not reconstruct a shader from the first image in the scene: that loses
    material assignment, UV selection/transforms, normal strength and alpha.
    Copy each material's graph and read its Principled Normal socket instead.
    ``nm_img`` remains accepted for old callers, but never selects a texture.
    """
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    saved, cache = {}, {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        if not obj.data.materials:
            raise ValueError(f"normal pass requires imported material: {obj.name}")
        for slot, original in enumerate(saved[obj.name]):
            if original is None or not original.use_nodes:
                raise ValueError(f"unsupported normal material: {obj.name}/{slot}")
            key = original.as_pointer()
            if key not in cache:
                mat = original.copy()
                mat.name = '_Emit_WorldNormal_' + original.name
                nodes, links = mat.node_tree.nodes, mat.node_tree.links
                outs = [n for n in nodes if n.type == 'OUTPUT_MATERIAL' and n.is_active_output]
                if len(outs) != 1 or not outs[0].inputs['Surface'].is_linked:
                    raise ValueError(f"unsupported material output: {original.name}")
                out = outs[0]
                bsdf = out.inputs['Surface'].links[0].from_node
                if bsdf.type != 'BSDF_PRINCIPLED':
                    raise ValueError(f"normal pass expects glTF Principled: {original.name}")
                normal = bsdf.inputs['Normal']
                source = (normal.links[0].from_socket if normal.is_linked
                          else nodes.new('ShaderNodeNewGeometry').outputs['Normal'])
                mul = nodes.new('ShaderNodeVectorMath')
                mul.operation = 'SCALE'
                mul.inputs['Scale'].default_value = 0.5
                add = nodes.new('ShaderNodeVectorMath')
                add.operation = 'ADD'
                add.inputs[1].default_value = (0.5, 0.5, 0.5)
                emit = nodes.new('ShaderNodeEmission')
                emit.inputs['Strength'].default_value = 1.0
                links.new(source, mul.inputs[0])
                links.new(mul.outputs['Vector'], add.inputs[0])
                links.new(add.outputs['Vector'], emit.inputs['Color'])
                alpha = bsdf.inputs['Alpha']
                transparent = nodes.new('ShaderNodeBsdfTransparent')
                mix = nodes.new('ShaderNodeMixShader')
                if alpha.is_linked:
                    links.new(alpha.links[0].from_socket, mix.inputs[0])
                else:
                    mix.inputs[0].default_value = alpha.default_value
                links.new(transparent.outputs[0], mix.inputs[1])
                links.new(emit.outputs[0], mix.inputs[2])
                links.new(mix.outputs[0], out.inputs['Surface'])
                cache[key] = mat
            obj.data.materials[slot] = cache[key]
    return saved


def _replace_materials_with_ao_emission(objects=None, samples=32, distance=0.5):
    """Ambient-occlusion factor as an unlit grayscale emission (criterion C).

    Uses Cycles' ShaderNodeAmbientOcclusion (local, `distance` in the normalized
    [-1,1] frame) so crevices read dark. corr(base_color luminance, AO) then
    reveals baked ambient occlusion: a clean albedo is uncorrelated with the
    geometric AO, a photoscanned/baked albedo darkens exactly where AO is low."""
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        mat = bpy.data.materials.new(f'_Emit_AO_{obj.name}')
        mat.use_nodes = True
        mat.blend_method = 'OPAQUE'
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        ao = nodes.new('ShaderNodeAmbientOcclusion')
        ao.samples = samples
        ao.only_local = True
        ao.inputs['Distance'].default_value = distance
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(ao.outputs['AO'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        mat.blend_method = 'OPAQUE'
        obj.data.materials.append(mat)
    return saved


def _replace_materials_with_geo_normal(objects=None):
    """Face normals → 0.5+0.5*N → emission."""
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        mat = bpy.data.materials.new(f'_GeoNorm_{obj.name}')
        mat.use_nodes = True
        mat.blend_method = 'OPAQUE'
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        geo = nodes.new('ShaderNodeNewGeometry')
        # Use True Normal for flat/face normals
        # Multiply by 0.5 + add 0.5
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(geo.outputs['True Normal'], mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        obj.data.materials.append(mat)
    return saved


def _replace_materials_with_geo_normal_world(objects=None):
    """World-space SMOOTH shading normal → 0.5+0.5*N → emission.

    Fallback for the ``tex_normal_world`` modality on meshes that carry no normal
    map (baselines without a predicted texture-normal: org Trellis2 / MVPainter /
    HY3D-Paint). Uses ShaderNodeNewGeometry 'Normal' (the interpolated shading
    normal, world space) rather than 'True Normal' (faceted) so it matches the
    base normal that ``_replace_materials_with_tex_normal_world`` perturbs — i.e.
    the same surface a flat (0,0,1) tangent map would yield. This makes the WS-
    normal pass comparable across methods: detail-bearing for normal-conditioned
    methods, smooth geometry for those without, instead of a constant flat color.
    """
    if objects is None:
        objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
    saved = {}
    for obj in objects:
        saved[obj.name] = list(obj.data.materials)
        obj.data.materials.clear()
        mat = bpy.data.materials.new(f'_GeoNormWorld_{obj.name}')
        mat.use_nodes = True
        mat.blend_method = 'OPAQUE'
        nodes = mat.node_tree.nodes
        links = mat.node_tree.links
        for n in list(nodes):
            nodes.remove(n)
        geo = nodes.new('ShaderNodeNewGeometry')
        mul = nodes.new('ShaderNodeVectorMath')
        mul.operation = 'MULTIPLY'
        mul.inputs[1].default_value = (0.5, 0.5, 0.5)
        add = nodes.new('ShaderNodeVectorMath')
        add.operation = 'ADD'
        add.inputs[1].default_value = (0.5, 0.5, 0.5)
        emit = nodes.new('ShaderNodeEmission')
        out = nodes.new('ShaderNodeOutputMaterial')
        links.new(geo.outputs['Normal'], mul.inputs[0])
        links.new(mul.outputs['Vector'], add.inputs[0])
        links.new(add.outputs['Vector'], emit.inputs['Color'])
        links.new(emit.outputs['Emission'], out.inputs['Surface'])
        obj.data.materials.append(mat)
    return saved


def _disconnect_normal_maps():
    """Ablation helper for the `shaded_flat` modality: remove the link feeding
    each Principled BSDF's 'Normal' input (the tangent-space normal map), so the
    subsequent shaded render uses only the interpolated geometry shading normal.

    Returns a restore list consumed by `_reconnect_normal_maps` (node names +
    socket names, so it survives the render). Does NOT touch albedo / MRA /
    lighting — only the normal channel — so LPIPS(shaded, shaded_flat) isolates
    exactly the normal map's contribution to lit appearance (the eval-set A
    oracle Δ). A mesh with no normal map yields an empty list, so shaded_flat is
    then pixel-identical to shaded and Δ≈0 (correctly = "normal adds nothing").
    """
    restore = []
    for mat in bpy.data.materials:
        if not mat.use_nodes:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            continue
        ninp = bsdf.inputs.get('Normal')
        if ninp is None or not ninp.links:
            continue
        for link in list(ninp.links):
            restore.append((nt, link.from_node.name, link.from_socket.name,
                            bsdf.name, 'Normal'))
            nt.links.remove(link)
    return restore


def _reconnect_normal_maps(restore):
    for nt, from_node_name, from_socket_name, to_node_name, to_socket_name in restore:
        fn = nt.nodes.get(from_node_name)
        tn = nt.nodes.get(to_node_name)
        if fn is None or tn is None:
            continue
        fs = fn.outputs.get(from_socket_name)
        ts = tn.inputs.get(to_socket_name)
        if fs is not None and ts is not None:
            nt.links.new(fs, ts)


def _restore_materials(saved):
    for obj in bpy.context.scene.objects:
        if obj.type != 'MESH' or obj.name not in saved:
            continue
        original = saved[obj.name]
        if len(obj.data.materials) == len(original):
            for slot, mat in enumerate(original):
                obj.data.materials[slot] = mat
        else:
            obj.data.materials.clear()
            for mat in original:
                obj.data.materials.append(mat)
    # Remove temporary materials
    for mat in list(bpy.data.materials):
        if mat.name.startswith(('_Emit_', '_GeoNorm_')):
            bpy.data.materials.remove(mat, do_unlink=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

VIEWS = [
    (  0, 20, 'front'),
    ( 90, 20, 'right'),
    (180, 20, 'back'),
    (270, 20, 'left'),
]


def main(args):
    os.makedirs(args.out_dir, exist_ok=True)
    # Allow caller to override pitch (e.g. eval pipeline uses pitch=15° per
    # _plans/eval_pipeline_siggraph.md). Falls back to the original 20° default.
    global VIEWS
    pitch_override = getattr(args, 'pitch_deg', None)
    if pitch_override is not None:
        VIEWS = [(yaw, pitch_override, name) for yaw, _p, name in VIEWS]
    # Optional: replace the 4-view turntable with an explicit yaw list (the
    # coarse-mesh app uses 8 yaws per the paper protocol). Pitch falls back
    # to --pitch_deg if set, else 20°.
    yaws_str = getattr(args, 'yaws', None)
    if yaws_str:
        yaws = [float(y) for y in yaws_str.split(',')]
        eff_pitch = pitch_override if pitch_override is not None else 20.0
        VIEWS = [(y, eff_pitch, f'yaw{int(round(y)):03d}') for y in yaws]
    # Validate before touching the scene: an unknown name used to fall through
    # the dispatch chain below and render whatever state the previous modality
    # left behind, into a PNG no consumer reads.
    try:
        modalities = _modalities.validate(m.strip() for m in args.modalities.split(','))
    except ValueError as e:
        print(f"[render_compare] FATAL: {e}", file=sys.stderr)
        sys.exit(2)
    distance = args.distance
    size = args.size

    # --- Setup scene ---
    init_scene()
    load_glb(args.glb)
    if getattr(args, 'apply_yz_unswap', False):
        apply_yz_unswap()
    if not getattr(args, 'no_normalize', False):
        normalize_scene()
    # Material-less GLBs (e.g. the bare decimated geometry from
    # tools/decimate_for_coarse_mesh.py) render with Blender's no-material
    # fallback shader, which uses *face* normals — even when the GLB stores
    # per-vertex NORMAL attributes and Blender's import sets use_smooth=True
    # on every polygon. Assign a neutral Principled BSDF so the standard PBR
    # path picks up the per-vertex normals and the simplified surface no
    # longer reads as a Voronoi of ellipsoidal patches.
    #
    # Also defensively toggle use_smooth=True on every polygon — the glTF
    # importer already does this when NORMAL is present, but we want it on
    # for material-stripped variants (e.g. *_full_geomonly.glb) too.
    if getattr(args, 'shade_smooth', False):
        for obj in bpy.context.scene.objects:
            if not isinstance(obj.data, bpy.types.Mesh):
                continue
            for poly in obj.data.polygons:
                poly.use_smooth = True
            obj.data.update()
            if len(obj.data.materials) == 0:
                mat = bpy.data.materials.new(f"_DefaultGray_{obj.name}")
                mat.use_nodes = True
                nodes = mat.node_tree.nodes
                bsdf = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
                if bsdf is not None:
                    bsdf.inputs['Base Color'].default_value = (0.72, 0.72, 0.72, 1.0)
                    # High roughness → matte appearance; specular highlights
                    # otherwise emphasise per-triangle orientation discontinuities
                    # and make the simplified surface look like a Voronoi of
                    # ellipsoidal patches even when shading is smooth.
                    if 'Roughness' in bsdf.inputs:
                        bsdf.inputs['Roughness'].default_value = 0.95
                    if 'Metallic' in bsdf.inputs:
                        bsdf.inputs['Metallic'].default_value = 0.0
                    if 'Specular' in bsdf.inputs:
                        bsdf.inputs['Specular'].default_value = 0.0
                    if 'Specular IOR Level' in bsdf.inputs:
                        bsdf.inputs['Specular IOR Level'].default_value = 0.0
                obj.data.materials.append(mat)

    cam = init_camera(args.fov, distance)
    force_eevee = getattr(args, 'force_eevee', False)
    # Use Cycles by default; EEVEE needs libEGL which is missing on headless Linux.
    init_render(size, engine='BLENDER_EEVEE_NEXT' if force_eevee else 'CYCLES')

    nm_img = _find_normal_map_texture()
    mr_img = _find_metallic_roughness_texture()
    bc_img = _find_base_color_texture()
    print(f"[render_compare] normal_map_tex: {nm_img}")
    print(f"[render_compare] metallic_roughness_tex: {mr_img}")
    print(f"[render_compare] base_color_tex: {bc_img}")

    # Custom-camera mode: render a single view at the given matrix (and FOV),
    # bypassing the turntable. Use for the "input view" matching the
    # conditioning image's camera (read from a transforms.json frame).
    custom_matrix_str = getattr(args, 'camera_matrix', None)
    custom_matrix = None
    if custom_matrix_str:
        custom_matrix = [float(x) for x in custom_matrix_str.split(',')]
        if len(custom_matrix) != 16:
            raise ValueError(f"--camera_matrix expects 16 comma-separated floats, got {len(custom_matrix)}")
    if custom_matrix is not None:
        # Disable the TrackTo constraint (custom matrix encodes orientation directly)
        for c in list(cam.constraints):
            cam.constraints.remove(c)
        # 16 floats laid out row-major
        m4 = mathutils.Matrix([custom_matrix[i*4:(i+1)*4] for i in range(4)])
        cam.matrix_world = m4
        # Override FOV if camera_angle_x provided
        cax = getattr(args, 'camera_angle_x', None)
        if cax is not None and cax > 0:
            cam.data.lens = 16 / math.tan(cax / 2)
        view_name = getattr(args, 'view_name', None) or 'input'
        bpy.context.view_layer.update()
        views = [(None, None, view_name)]   # marker that we use the custom matrix
    else:
        views = VIEWS[:args.num_views]

    for vi, (yaw, pitch, vname) in enumerate(views):
        if custom_matrix is None:
            set_camera_view(cam, yaw, pitch, distance)

        # Custom-camera mode names files view_<view_name>_<mod>.png; turntable
        # uses the legacy view{i}_<mod>.png so existing outputs and grids continue to work.
        view_tag = vname if custom_matrix is not None else f'view{vi}'
        if custom_matrix is not None and not view_tag.startswith('view'):
            view_tag = f'view_{view_tag}'

        for mod in modalities:
            out_path = os.path.join(args.out_dir, f'{view_tag}_{mod}.png')
            if os.path.exists(out_path) and not args.overwrite:
                print(f"[render_compare] skip existing {out_path}")
                continue

            saved = None
            nm_restore = None

            if mod == 'base_color':
                saved = _replace_materials_with_base_color_emission()
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'normal_map':
                if nm_img is not None:
                    saved = _replace_materials_with_emission(nm_img)
                else:
                    # No normal map: render a solid blue (flat tangent normal)
                    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
                    saved_tmp = {}
                    for obj in objects:
                        saved_tmp[obj.name] = list(obj.data.materials)
                        obj.data.materials.clear()
                        mat = bpy.data.materials.new(f'_FlatNorm_{obj.name}')
                        mat.use_nodes = True
                        mat.blend_method = 'OPAQUE'
                        nodes = mat.node_tree.nodes
                        links = mat.node_tree.links
                        for n in list(nodes):
                            nodes.remove(n)
                        emit = nodes.new('ShaderNodeEmission')
                        emit.inputs['Color'].default_value = (0.5, 0.5, 1.0, 1.0)
                        out_n = nodes.new('ShaderNodeOutputMaterial')
                        links.new(emit.outputs['Emission'], out_n.inputs['Surface'])
                        obj.data.materials.append(mat)
                    saved = saved_tmp
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'tex_normal_world':
                saved = _replace_materials_with_tex_normal_world(nm_img)
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'roughness':
                if mr_img is not None:
                    saved = _replace_materials_with_channel_emission(mr_img, 'g')
                else:
                    # No MR texture: emit mid-gray (roughness=0.5)
                    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
                    saved_tmp = {}
                    for obj in objects:
                        saved_tmp[obj.name] = list(obj.data.materials)
                        obj.data.materials.clear()
                        mat = bpy.data.materials.new(f'_FlatRough_{obj.name}')
                        mat.use_nodes = True
                        mat.blend_method = 'OPAQUE'
                        for n in list(mat.node_tree.nodes): mat.node_tree.nodes.remove(n)
                        emit = mat.node_tree.nodes.new('ShaderNodeEmission')
                        emit.inputs['Color'].default_value = (0.5, 0.5, 0.5, 1.0)
                        out_n = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
                        mat.node_tree.links.new(emit.outputs['Emission'], out_n.inputs['Surface'])
                        obj.data.materials.append(mat)
                    saved = saved_tmp
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'metallic':
                if mr_img is not None:
                    saved = _replace_materials_with_channel_emission(mr_img, 'b')
                else:
                    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
                    saved_tmp = {}
                    for obj in objects:
                        saved_tmp[obj.name] = list(obj.data.materials)
                        obj.data.materials.clear()
                        mat = bpy.data.materials.new(f'_FlatMetal_{obj.name}')
                        mat.use_nodes = True
                        mat.blend_method = 'OPAQUE'
                        for n in list(mat.node_tree.nodes): mat.node_tree.nodes.remove(n)
                        emit = mat.node_tree.nodes.new('ShaderNodeEmission')
                        emit.inputs['Color'].default_value = (0.0, 0.0, 0.0, 1.0)
                        out_n = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
                        mat.node_tree.links.new(emit.outputs['Emission'], out_n.inputs['Surface'])
                        obj.data.materials.append(mat)
                    saved = saved_tmp
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'alpha':
                # Render the alpha channel of the base_color texture as grayscale.
                # When baseColor has no alpha (RGB-only) emit fully opaque (white) so PSNR
                # against a similarly-opaque GT silhouette is well-defined.
                if bc_img is not None and bc_img.channels == 4:
                    saved = _replace_materials_with_channel_emission(bc_img, 'a')
                else:
                    objects = [o for o in bpy.context.scene.objects if o.type == 'MESH']
                    saved_tmp = {}
                    for obj in objects:
                        saved_tmp[obj.name] = list(obj.data.materials)
                        obj.data.materials.clear()
                        mat = bpy.data.materials.new(f'_FlatAlpha_{obj.name}')
                        mat.use_nodes = True
                        mat.blend_method = 'OPAQUE'
                        for n in list(mat.node_tree.nodes): mat.node_tree.nodes.remove(n)
                        emit = mat.node_tree.nodes.new('ShaderNodeEmission')
                        emit.inputs['Color'].default_value = (1.0, 1.0, 1.0, 1.0)
                        out_n = mat.node_tree.nodes.new('ShaderNodeOutputMaterial')
                        mat.node_tree.links.new(emit.outputs['Emission'], out_n.inputs['Surface'])
                        obj.data.materials.append(mat)
                    saved = saved_tmp
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'geo_normal':
                saved = _replace_materials_with_geo_normal()
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'geo_normal_world':
                # World-space SMOOTH shading normal (0.5+0.5*N). This is the
                # base that `tex_normal_world` perturbs, so
                # acos(tex_normal_world, geo_normal_world) is the pure
                # texture-normal perturbation angle — unlike `geo_normal`
                # (faceted True Normal), which would fold in per-face faceting
                # and falsely flag the detail-in-geometry trap.
                saved = _replace_materials_with_geo_normal_world()
                set_uniform_lighting(1.0)
                clear_point_lights()
                _set_emission_render_mode()

            elif mod == 'ao':
                saved = _replace_materials_with_ao_emission()
                clear_point_lights()
                # AO node evaluates geometry occlusion directly; a Cycles pass
                # with a few samples renders it as an unlit grayscale map.
                bpy.context.scene.render.engine = 'CYCLES'
                bpy.context.scene.cycles.samples = 16
                bpy.context.scene.cycles.use_denoising = False

            elif mod == 'shaded':
                set_pbr_lighting()
                _set_shaded_render_mode('BLENDER_EEVEE_NEXT' if args.force_eevee else 'CYCLES')

            elif mod == 'shaded_flat':
                # Ablation twin of `shaded`: identical albedo / MRA / mesh /
                # lighting, but the tangent-space normal map is disconnected from
                # every BSDF so shading uses the plain geometry normal.
                # LPIPS(shaded, shaded_flat) = the eval-set A oracle Δ.
                nm_restore = _disconnect_normal_maps()
                set_pbr_lighting()
                _set_shaded_render_mode('BLENDER_EEVEE_NEXT' if args.force_eevee else 'CYCLES')

            else:
                # Unreachable via the CLI (validate() gates it), so this catches
                # the *other* way the fall-through bug appears: a name added to
                # modalities.MODALITIES with no dispatch branch here. Rendering
                # on would emit leftover scene state under a trusted filename.
                raise AssertionError(
                    f"modality {mod!r} is in modalities.MODALITIES but has no "
                    f"dispatch branch in render_compare.py — add one, or remove "
                    f"it from the canonical list."
                )

            # Colour management, per modality. Appearance passes go out through
            # the sRGB OETF ('Standard'); data passes — normals, roughness,
            # metallic, alpha, AO — go out linearly ('Raw') so byte/255 IS the
            # value. Set here rather than in each branch so no branch can forget.
            vt = _modalities.view_transform_for(mod)
            bpy.context.scene.view_settings.view_transform = vt
            bpy.context.scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            print(f"[render_compare] saved {out_path} (view_transform={vt})")

            if nm_restore is not None:
                _reconnect_normal_maps(nm_restore)
                nm_restore = None
            if saved is not None:
                _restore_materials(saved)

    # Declare the encoding next to the pixels. Without this a consumer has to
    # *guess* the transfer function from the bytes, which is what F19 was: the
    # decode was wrong by ~34° and nothing on disk said otherwise. Renders made
    # before this file existed are 'Standard' for every modality — see
    # eval/metrics/render_meta.py, which falls back to that and to a unit-norm
    # probe. Merged, not overwritten: a partial re-render of one modality must
    # not erase the others' declarations.
    meta_path = os.path.join(args.out_dir, 'render_meta.json')
    meta = {'view_transform': {}}
    if os.path.exists(meta_path):
        try:
            with open(meta_path) as f:
                meta = json.load(f)
            meta.setdefault('view_transform', {})
        except (ValueError, OSError):
            meta = {'view_transform': {}}
    for mod in modalities:
        meta['view_transform'][mod] = _modalities.view_transform_for(mod)
    meta['renderer'] = 'eval/blender/render_compare.py'
    meta['blender'] = bpy.app.version_string
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    print(f"[render_compare] wrote {meta_path}")

    print(f"[render_compare] done → {args.out_dir}")


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument('--glb',        required=True)
    parser.add_argument('--out_dir',    required=True)
    parser.add_argument('--modalities', default='base_color,normal_map,geo_normal,shaded')
    parser.add_argument('--size',       type=int,   default=512)
    parser.add_argument('--distance',   type=float, default=2.0)
    parser.add_argument('--fov',        type=float, default=40.0)
    parser.add_argument('--num_views',  type=int,   default=4)
    parser.add_argument('--pitch_deg',  type=float, default=None,
                        help='Override the default 20° pitch for all views '
                             '(eval pipeline uses 15°).')
    parser.add_argument('--yaws',       type=str, default=None,
                        help='Comma-separated yaw degrees, e.g. "0,45,90,135,180,225,270,315". '
                             'Replaces the default 4-view turntable; output files are named '
                             'view{i}_<mod>.png in the order given. Combine with '
                             '--num_views and --pitch_deg for the paper-protocol 8-view '
                             '(yaw step 45°, pitch 30°).')
    parser.add_argument('--apply_yz_unswap', action='store_true',
                        help='Apply -90° rotation around X to compensate for '
                             'trellis2 preprocess_mesh Y/Z swap. Use for predicted GLBs.')
    parser.add_argument('--shade_smooth', action='store_true',
                        help='Toggle every polygon use_smooth=True after import so '
                             'Blender uses per-vertex NORMAL attributes (smooth '
                             'shading). Needed for material-less low-poly GLBs '
                             'whose smoothness is encoded only in their vertex '
                             'normals — without it, Blender falls back to flat '
                             'per-face shading and the simplified surface reads '
                             'as a "Voronoi of ellipsoids".')
    parser.add_argument('--no_normalize', action='store_true',
                        help='Skip normalize_scene(). Use when the input GLB '
                             'is already in canonical [-0.5,0.5]^3 frame '
                             '(e.g. GT pre-aligned to trellis2 frame).')
    parser.add_argument('--camera_matrix', type=str, default=None,
                        help='Override turntable with a single camera at this '
                             '4x4 matrix, passed as 16 comma-separated floats '
                             '(row-major). Used for the "input view" matching '
                             'the conditioning camera.')
    parser.add_argument('--camera_angle_x', type=float, default=None,
                        help='Horizontal FOV (radians) when --camera_matrix is set. '
                             'Reads from transforms.json frame[i].camera_angle_x.')
    parser.add_argument('--view_name', type=str, default='input',
                        help='Filename tag for the custom-camera view '
                             '(produces view_<name>_<mod>.png).')
    parser.add_argument('--overwrite',    action='store_true')
    parser.add_argument('--force_eevee',  action='store_true',
                        help='Use BLENDER_EEVEE_NEXT for all modalities including shaded '
                             '(avoids Cycles GPU usage; useful when GPU is reserved for training)')
    args = parser.parse_args(argv)
    main(args)
