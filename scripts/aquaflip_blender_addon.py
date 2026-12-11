# Blender add-on: File > Import > AquaFLIP particles (.ply)
# Pick any frame_XXXXX.ply of a run; the whole sequence plays as animated, coloured particles.
# Install once: Edit > Preferences > Add-ons > (v menu, top right) > Install from Disk > this file.
# Colour = how far each particle moved since the previous frame: dark blue (still) -> cyan (fast).
# A run with a ball (--body sphere) also gets an orange sphere that follows it.

from pathlib import Path

import bmesh
import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import StringProperty
from bpy_extras.io_utils import ImportHelper

bl_info = {
    "name": "AquaFLIP particles",
    "version": (1, 0, 0),
    "blender": (4, 2, 0),
    "location": "File > Import > AquaFLIP particles (.ply)",
    "description": "Import an aquaflip PLY sequence as animated, coloured water particles",
    "category": "Import-Export",
}

DIR_KEY = "aquaflip_dir"  # custom property on the object: folder of its PLY files
WATER_ALPHA = 0.06  # see-through water when there's a ball (GGUI view: 0.03), 1 = solid


# Read one of our binary PLY files -> (N, 3) positions
def read_points(path):
    header, body = path.read_bytes().split(b"end_header\n", 1)
    n_props = sum(line.startswith(b"property") for line in header.splitlines())
    table = np.frombuffer(body, "<f4").reshape(-1, n_props)
    return np.ascontiguousarray(table[:, :3])


# How far each particle moved since the previous frame (same particle order in every file)
def speed_of(folder, frame, pts):
    prev = folder / f"frame_{frame - 1:05d}.ply"
    if frame == 0 or not prev.exists():
        return np.zeros(len(pts), np.float32)
    prev_pts = read_points(prev)
    if len(prev_pts) != len(pts):
        return np.zeros(len(pts), np.float32)
    return np.linalg.norm(pts - prev_pts, axis=1).astype(np.float32)


# Put frame `frame` into the object's mesh (vertices only; its modifier makes spheres of them)
def load_frame(obj, frame):
    folder = Path(obj[DIR_KEY])
    path = folder / f"frame_{frame:05d}.ply"
    if not path.exists():
        return
    pts = read_points(path)
    mesh = obj.data
    mesh.clear_geometry()
    mesh.vertices.add(len(pts))
    mesh.vertices.foreach_set("co", pts.ravel())
    attr = mesh.attributes.new("speed", "FLOAT", "POINT")
    attr.data.foreach_set("value", speed_of(folder, frame, pts))
    mesh.update()


# The ball from a frame's PLY header ("comment body x y z radius"), or None if the run had none
def read_body(path):
    with open(path, "rb") as f:
        header = f.read(1024).split(b"end_header", 1)[0]
    for line in header.splitlines():
        parts = line.split()
        if parts[:2] == [b"comment", b"body"]:
            return [float(v) for v in parts[2:6]]
    return None


# The ball: a smooth sphere with its position keyframed in every frame
def add_ball(context, name, files):
    bodies = [read_body(f) for f in files]
    if bodies[0] is None:
        return
    mesh = bpy.data.meshes.new(name + " ball")
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=bodies[0][3])
    bm.to_mesh(mesh)
    bm.free()
    mesh.shade_smooth()
    mat = bpy.data.materials.new(name + " ball")
    mat.diffuse_color = (0.9, 0.35, 0.1, 1)  # viewport colour
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.9, 0.35, 0.1, 1)
    mesh.materials.append(mat)
    ball = bpy.data.objects.new(name + " ball", mesh)
    context.scene.collection.objects.link(ball)
    for path, body in zip(files, bodies, strict=True):
        if body is not None:
            ball.location = body[:3]
            ball.keyframe_insert("location", frame=int(path.stem.split("_")[1]))


# Runs on every frame change, also after reopening a saved .blend (persistent)
@persistent
def on_frame_change(scene, *args):
    for obj in scene.objects:
        if DIR_KEY in obj and obj.type == "MESH":
            load_frame(obj, scene.frame_current)


# Water material: colour from the "speed" attribute, dark blue (slow) -> light cyan (fast)
# alpha < 1 makes it see-through: 1 = solid, 0 = invisible
def make_material(name, vmax, alpha):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    attr = nodes.new("ShaderNodeAttribute")
    attr.attribute_name = "speed"
    attr.attribute_type = "GEOMETRY"
    scale = nodes.new("ShaderNodeMapRange")  # speed 0..vmax -> 0..1
    scale.inputs["From Max"].default_value = vmax
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (0.01, 0.08, 0.35, 1)
    ramp.color_ramp.elements[1].color = (0.6, 0.95, 1.0, 1)
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(attr.outputs["Fac"], scale.inputs["Value"])
    links.new(scale.outputs["Result"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    # mix the water with "nothing" (transparent); alpha = how much of the water is kept
    clear = nodes.new("ShaderNodeBsdfTransparent")
    mix = nodes.new("ShaderNodeMixShader")
    mix.inputs["Fac"].default_value = alpha
    links.new(clear.outputs["BSDF"], mix.inputs[1])
    links.new(bsdf.outputs["BSDF"], mix.inputs[2])
    links.new(mix.outputs["Shader"], out.inputs["Surface"])
    return mat


# Geometry nodes: mesh vertices -> point cloud spheres with the water material
def add_points_modifier(obj, mat, radius):
    tree = bpy.data.node_groups.new(obj.name, "GeometryNodeTree")
    tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
    tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    nodes, links = tree.nodes, tree.links
    group_in = nodes.new("NodeGroupInput")
    to_points = nodes.new("GeometryNodeMeshToPoints")
    to_points.inputs["Radius"].default_value = radius
    set_mat = nodes.new("GeometryNodeSetMaterial")
    set_mat.inputs["Material"].default_value = mat
    group_out = nodes.new("NodeGroupOutput")
    links.new(group_in.outputs["Geometry"], to_points.inputs["Mesh"])
    links.new(to_points.outputs["Points"], set_mat.inputs["Geometry"])
    links.new(set_mat.outputs["Geometry"], group_out.inputs["Geometry"])
    obj.modifiers.new("AquaFLIP points", "NODES").node_group = tree


class ImportAquaflip(bpy.types.Operator, ImportHelper):
    """Import an aquaflip PLY sequence (pick any frame of the run)"""

    bl_idname = "import_scene.aquaflip_ply"
    bl_label = "Import AquaFLIP particles"
    bl_options = {"REGISTER", "UNDO"}

    filename_ext = ".ply"
    filter_glob: StringProperty(default="*.ply", options={"HIDDEN"})

    def execute(self, context):
        folder = Path(self.filepath).parent
        files = sorted(folder.glob("frame_*.ply"))
        if not files:
            self.report({"ERROR"}, f"no frame_*.ply files in {folder}")
            return {"CANCELLED"}

        # object named after the run folder (output/run1/blender -> "run1")
        name = folder.parent.name if folder.name == "blender" else folder.name
        obj = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        obj[DIR_KEY] = str(folder)
        context.scene.collection.objects.link(obj)

        # particle radius: half the particle spacing in frame 0 (2D runs are flat)
        first = read_points(files[0])
        sizes = [s for s in np.ptp(first, axis=0) if s > 1e-6]
        radius = 0.5 * (np.prod(sizes) / len(first)) ** (1 / len(sizes))
        # colour scale: a fast particle in the middle of the run counts as "full speed"
        mid = len(files) // 2
        vmax = float(np.percentile(speed_of(folder, mid, read_points(files[mid])), 99)) or 1.0
        # see-through water only when there's a ball to see through to
        alpha = WATER_ALPHA if read_body(files[0]) is not None else 1.0
        add_points_modifier(obj, make_material(name, vmax, alpha), radius)
        add_ball(context, name, files)

        scene = context.scene
        scene.frame_start, scene.frame_end = 0, len(files) - 1
        scene.render.use_lock_interface = True  # needed when a handler changes data in a render
        scene.cycles.transparent_max_bounces = 256  # Cycles: let rays through many particles
        scene.frame_set(0)
        load_frame(obj, 0)
        # show the colours in the viewport right away (Material Preview)
        for area in context.screen.areas if context.screen else []:
            if area.type == "VIEW_3D":
                area.spaces.active.shading.type = "MATERIAL"
        self.report({"INFO"}, f"AquaFLIP: {len(files)} frames from {folder}")
        return {"FINISHED"}


def menu_entry(self, context):
    self.layout.operator(ImportAquaflip.bl_idname, text="AquaFLIP particles (.ply)")


def register():
    bpy.utils.register_class(ImportAquaflip)
    bpy.types.TOPBAR_MT_file_import.append(menu_entry)
    bpy.app.handlers.frame_change_pre.append(on_frame_change)


def unregister():
    bpy.app.handlers.frame_change_pre.remove(on_frame_change)
    bpy.types.TOPBAR_MT_file_import.remove(menu_entry)
    bpy.utils.unregister_class(ImportAquaflip)
