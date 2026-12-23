"""Render photographic props (marbles, dice) with transparent backgrounds.

  blender -b --factory-startup -P blender/props.py -- marbles 4
  blender -b --factory-startup -P blender/props.py -- dice 3
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector

LIB = Path(__file__).resolve().parent.parent / "library"
args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
KIND, COUNT = (args + ["marbles", "4"])[:2] if args else ("marbles", "4")
COLOURS = [(0.8, 0.05, 0.03), (0.02, 0.25, 0.7), (0.9, 0.55, 0.02), (0.03, 0.45, 0.2), (0.5, 0.05, 0.45)]


def material(name, colour, rough=0.3, glass=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*colour, 1)
    b.inputs["Roughness"].default_value = rough
    if glass:
        b.inputs["Transmission Weight"].default_value = 1.0
        b.inputs["IOR"].default_value = 1.45
    return m


def setup():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 96
    s.cycles.use_denoising = True
    s.render.resolution_x = s.render.resolution_y = 640
    s.render.film_transparent = True
    s.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("w")
    s.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs["Color"].default_value = (0.55, 0.52, 0.48, 1)
    cam = bpy.data.cameras.new("cam")
    cam.type = "ORTHO"
    cam.ortho_scale = 2.3
    c = bpy.data.objects.new("cam", cam)
    s.collection.objects.link(c)
    c.location = (0, -6, 3)
    c.rotation_euler = Vector((0, 6, -3)).to_track_quat("-Z", "Y").to_euler()
    s.camera = c
    for loc, power, size in [((-3, -3, 4), 220, 1.5), ((3, -1, 1), 50, 3)]:
        light = bpy.data.lights.new("l", "AREA")
        light.energy, light.size = power, size
        o = bpy.data.objects.new("l", light)
        o.location = loc
        o.rotation_euler = Vector(loc).to_track_quat("Z", "Y").to_euler()
        s.collection.objects.link(o)
    return s


def marble(rng, i):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=0.95)
    ball = bpy.context.object
    bpy.ops.object.shade_smooth()
    ball.data.materials.append(material("glass", (0.85, 0.93, 0.9), 0.02, glass=True))
    for j in range(3):     # twisted ribbons of colour suspended inside the glass
        pts = []
        for k in range(24):
            u = k / 23 * 2 - 1
            a = u * 2.6 + j * 2.1 + i
            r = 0.45 * math.cos(u * 1.3)
            pts.append((r * math.cos(a), r * math.sin(a), u * 0.66))
        cu = bpy.data.curves.new("v", "CURVE")
        cu.dimensions, cu.bevel_depth, cu.use_fill_caps = "3D", 0.085, True
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        for k, p in enumerate(pts):
            sp.points[k].co = (*p, 1)
            sp.points[k].radius = math.sin(math.pi * (k + 0.5) / len(pts))
        o = bpy.data.objects.new("v", cu)
        o.data.materials.append(material(f"c{j}", COLOURS[(i + j) % len(COLOURS)], 0.4))
        o.rotation_euler = Euler((0.5, 0.35, rng.random() * 6))
        bpy.context.scene.collection.objects.link(o)


def die(rng, i):
    root = bpy.data.objects.new("die", None)
    bpy.context.scene.collection.objects.link(root)
    bpy.ops.mesh.primitive_cube_add(size=1.15)
    cube = bpy.context.object
    mod = cube.modifiers.new("bevel", "BEVEL")
    mod.width, mod.segments = 0.16, 8
    cube.data.materials.append(material("ivory", (0.82, 0.77, 0.65)))
    cube.parent = root
    pip = material("pip", (0.02, 0.015, 0.012))
    g = 0.29
    layouts = {1: [(0, 0)], 2: [(-g, -g), (g, g)], 3: [(-g, -g), (0, 0), (g, g)],
               4: [(-g, -g), (-g, g), (g, -g), (g, g)], 5: [(-g, -g), (-g, g), (0, 0), (g, -g), (g, g)],
               6: [(-g, -g), (-g, 0), (-g, g), (g, -g), (g, 0), (g, g)]}
    faces = {1: (0, 0, 1), 6: (0, 0, -1), 2: (0, -1, 0), 5: (0, 1, 0), 3: (1, 0, 0), 4: (-1, 0, 0)}
    for n, normal in faces.items():
        nv = Vector(normal)
        q = nv.to_track_quat("Z", "Y")
        for x, y in layouts[n]:
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.09)
            p = bpy.context.object
            p.data.materials.append(pip)
            p.scale.z = 0.25
            p.rotation_euler = q.to_euler()
            p.location = nv * 0.575 + q @ Vector((x, y, 0))
            p.parent = root
    root.rotation_euler = (rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15), rng.uniform(0.3, 1.2))


def main():
    LIB.mkdir(exist_ok=True)
    for i in range(int(COUNT)):
        s = setup()
        (die if KIND == "dice" else marble)(random.Random(i + 7), i)
        name = f"{'die' if KIND == 'dice' else 'marble'}{i + 1}"
        s.render.filepath = str(LIB / f"{name}.png")
        bpy.ops.render.render(write_still=True)
        (LIB / f"{name}.json").write_text(json.dumps(
            dict(source="rendered in Blender", title=name, license="original", page="blender/props.py")))
        print("saved", name)


main()
