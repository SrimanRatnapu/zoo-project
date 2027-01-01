"""Blender side: turn skinned chimps and props into meshes that update every frame."""
from __future__ import annotations

import bpy
import numpy as np

from .body import EAR, FACE, FUR, HAND
from .rig import REST, V, skin


def reset(width=640, height=360, samples=12):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = samples
    s.cycles.use_denoising = False
    s.cycles.max_bounces = 1
    s.cycles.debug_bvh_type = "DYNAMIC_BVH"
    s.cycles.use_adaptive_sampling = True
    s.render.use_persistent_data = True
    s.render.resolution_x, s.render.resolution_y = width, height
    s.view_settings.view_transform = "AgX"
    s.view_settings.exposure = 0.8
    s.world = bpy.data.worlds.new("world")
    return s


def use_gpu() -> str:
    """Switch Cycles to the best GPU present. Returns what it chose."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA", "HIP", "METAL", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except TypeError:
            continue
        if any(d.type == kind for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return kind
    return "CPU"


def material(name, color, rough=0.8, attr=None, noise=0.0, scale=6.0, emit=None):
    m = bpy.data.materials.get(name)
    if m:
        return m
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    if attr:
        a = nt.nodes.new("ShaderNodeAttribute")
        a.attribute_name = attr
        nt.links.new(a.outputs["Color"], b.inputs["Base Color"])
    elif noise:
        tc, nz, mix = nt.nodes.new("ShaderNodeTexCoord"), nt.nodes.new("ShaderNodeTexNoise"), nt.nodes.new("ShaderNodeValToRGB")
        nz.inputs["Scale"].default_value, nz.inputs["Detail"].default_value = scale, 6
        lo, hi = mix.color_ramp.elements
        lo.position, hi.position = 0.35, 0.68
        lo.color = (*[c * (1 - noise) for c in color], 1)
        hi.color = (*[min(1, c * (1 + noise)) for c in color], 1)
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        nt.links.new(nz.outputs["Fac"], mix.inputs["Fac"])
        nt.links.new(mix.outputs["Color"], b.inputs["Base Color"])
    return m


def mesh(name, verts, faces, mat=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], faces.tolist() if isinstance(faces, np.ndarray) else faces)
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if mat:
        me.materials.append(mat)
    return ob


def ball(name, at, r, mat, squash=(1, 1, 1)):
    n, m = 12, 7
    th, ph = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, m), indexing="ij")
    v = np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], -1).reshape(-1, 3) * r * np.array(squash)
    f = [(i * m + j, i * m + j + 1, (i + 1) % n * m + j + 1, (i + 1) % n * m + j) for i in range(n) for j in range(m - 1)]
    ob = mesh(name, v, f, mat, True)
    ob.location = at
    return ob


class ChimpMesh:
    """One chimp on stage. Call `update(pose)` each frame."""

    def __init__(self, body: dict, cid: str, size=1.0, fur=(0.018, 0.015, 0.013), skin_color=(0.10, 0.065, 0.05), girth=1.0, gray=0.0, seed=0):
        self.b, self.size, self.id = body, size, cid
        rng = np.random.default_rng(seed)
        v = body["verts"].copy()
        torso = (np.abs(v[:, 0]) < 0.17) & (v[:, 2] > 0.45) & (v[:, 2] < 1.0)
        v[torso, 1] *= girth
        self.rest = v
        color = np.zeros((len(v), 4))
        color[:, 3] = 1
        base = {FUR: np.array(fur), FACE: np.array(skin_color), HAND: np.array(skin_color) * 0.55, EAR: np.array(skin_color) * 1.15}
        for k, c in base.items():
            color[body["part"] == k, :3] = c
        # Dark sockets and lips, so the face still reads when it is small and blurry.
        for c, r, k in ((V(0.026, 0.137, 1.164), 0.017, 0.35), (V(-0.026, 0.137, 1.164), 0.017, 0.35)):
            color[np.linalg.norm(v - c, axis=1) < r, :3] *= k
        lips = (body["part"] == FACE) & (v[:, 1] > 0.145) & (np.abs(v[:, 2] - 1.107) < 0.005)
        color[lips, :3] *= 0.35
        back = (v[:, 1] < -0.02) & (v[:, 2] > 0.5) & (v[:, 2] < 0.8)
        color[back & (body["part"] == FUR), :3] += gray * 0.12
        color[:, :3] *= rng.uniform(0.85, 1.15, (len(v), 1))
        skin_mat = material(f"skin_{cid}", fur, 0.65, attr="col")
        self.ob = mesh(f"chimp_{cid}", v, body["faces"], skin_mat, True)
        self.ob.data.color_attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", color.ravel())
        h = body["hair_verts"]
        n = len(h)
        self.hair = mesh(f"hair_{cid}", h, np.arange(n).reshape(-1, 3), material(f"hair_{cid}", fur, 0.45, attr="col"))
        hc = np.ones((n, 4))
        gray_here = gray * 0.16 * np.repeat((h[::3, 1] < 0) & (h[::3, 2] > 0.5) & (h[::3, 2] < 0.85), 3)
        hc[:, :3] = (np.array(fur) + gray_here[:, None]) * np.repeat(rng.uniform(0.6, 1.7, n // 3), 3)[:, None]
        self.hair.data.color_attributes.new("col", "FLOAT_COLOR", "POINT").data.foreach_set("color", hc.ravel())
        eye = material("eye", (0.01, 0.006, 0.004), 0.08)
        self.eyes = [ball(f"eye_{cid}{i}", (0, 0, 0), 0.0105 * size, eye) for i in range(2)]

    def update(self, pose):
        b = self.b
        v, J = skin(self.rest, b["weights"], b["idx"], pose, self.size)
        self._set(self.ob, v)
        h, _ = skin(b["hair_verts"], b["hair_weights"], b["hair_idx"], pose, self.size)
        self._set(self.hair, h)
        from .rig import solve
        J, R = solve(pose, self.size)
        for ob, e in zip(self.eyes, b["eyes"]):
            ob.location = J["head"] + R["head"] @ ((e - REST["head"]) * self.size)
        self.v, self.J = v, J
        return v, J

    @staticmethod
    def _set(ob, v):
        ob.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        ob.data.update()


def camera(at, look, fov=60.0):
    from mathutils import Vector
    cam = bpy.data.cameras.new("cam")
    cam.angle = np.radians(fov)
    ob = bpy.data.objects.new("cam", cam)
    bpy.context.scene.collection.objects.link(ob)
    ob.location = at
    ob.rotation_euler = (Vector(look) - Vector(at)).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = ob
    return ob


def sun(elevation=50, azimuth=130, strength=4.0, sky=(0.55, 0.68, 0.9), sky_strength=0.9, soft=2.0):
    w = bpy.context.scene.world
    w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs[0].default_value, bg.inputs[1].default_value = (*sky, 1), sky_strength
    l = bpy.data.lights.new("sun", "SUN")
    l.energy, l.angle = strength, np.radians(soft)
    ob = bpy.data.objects.new("sun", l)
    bpy.context.scene.collection.objects.link(ob)
    ob.rotation_euler = (np.radians(90 - elevation), 0, np.radians(azimuth))
    return ob


def save(path):
    s = bpy.context.scene
    s.render.image_settings.file_format = "PNG"
    s.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
