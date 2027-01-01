"""Build the two enclosures in Blender. Positions match the spots in plan.py."""
from __future__ import annotations

import numpy as np

from . import stage
from .stage import ball, material, mesh


def box(name, c, size, mat, yaw=0.0):
    c, h = np.array(c, float), np.array(size, float) / 2
    v = np.array([(x, y, z) for z in (-1, 1) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))], float) * h
    r = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    return mesh(name, v @ r.T + c, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], mat)


def rod(name, a, b, r, mat, n=10, r2=None):
    a, b = np.array(a, float), np.array(b, float)
    d = (b - a) / np.linalg.norm(b - a)
    u = np.cross(d, (0, 0, 1) if abs(d[2]) < 0.9 else (1, 0, 0))
    u /= np.linalg.norm(u)
    w = np.cross(d, u)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.cos(t)[:, None] * u + np.sin(t)[:, None] * w
    v = np.vstack([a + ring * r, b + ring * (r if r2 is None else r2)])
    return mesh(name, v, [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))], mat, True)


def grass(rng, bounds, n, mat, avoid=()):
    x0, x1, y0, y1 = bounds
    c = np.column_stack([rng.uniform(x0 - 1, x1 + 1, n), rng.uniform(y0 - 1, y1 + 1, n)])
    patch = np.sin(c[:, 0] * 1.3 + 2) * np.cos(c[:, 1] * 1.1) + rng.normal(0, 0.5, n) > -0.1
    for x, y, r in avoid:
        patch &= np.hypot(c[:, 0] - x, c[:, 1] - y) > r
    c = c[patch]
    n = len(c)
    a, h = rng.uniform(0, np.pi, n), rng.uniform(0.04, 0.13, n)
    w = np.column_stack([np.cos(a), np.sin(a)]) * 0.008
    v = np.zeros((n, 3, 3))
    v[:, 0, :2], v[:, 1, :2] = c - w, c + w
    v[:, 2, :2], v[:, 2, 2] = c + rng.normal(0, 0.035, (n, 2)), h
    return mesh("grass", v.reshape(-1, 3), np.arange(3 * n).reshape(-1, 3), mat)


def leaves(rng, center, spread, n, mat):
    c = np.array(center) + rng.normal(0, 1, (n, 3)) * np.array(spread)
    a, b = rng.normal(0, 1, (n, 3)), rng.normal(0, 1, (n, 3))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = np.cross(a, b)
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    v = np.stack([c - a * 0.09, c + b * 0.05, c + a * 0.09, c - b * 0.05], 1)
    return mesh("leaves", v.reshape(-1, 3), np.arange(4 * n).reshape(-1, 4), mat)


def yard(seed: int):
    rng = np.random.default_rng(seed)
    dry = rng.uniform(0, 1)
    ground = np.array([0.13, 0.12, 0.05]) * (1 - dry) + np.array([0.27, 0.19, 0.11]) * dry
    wood = material("wood", (0.23, 0.14, 0.08), noise=0.35, scale=9)
    rock = material("rock", tuple(np.array([0.24, 0.22, 0.20]) * rng.uniform(0.8, 1.3)), noise=0.4, scale=3)
    mesh("ground", [(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [(0, 1, 2, 3)], material("ground", tuple(ground), 0.95, noise=0.4, scale=1.6))
    grass(rng, (-6.5, 6.5, -4.5, 4.8), int(26000 * (1.2 - dry)), material("blade", (0.10 + 0.14 * dry, 0.17, 0.04)), [(0.4, -1.3, 1.2), (4.3, -2.2, .8)])
    # rockwork wall behind and at the sides
    for x in np.arange(-8, 8.1, 1.1):
        box("wall", (x, 5.6 + rng.uniform(-.2, .2), 1.6), (1.25, 0.9, 3.6 + rng.uniform(-.5, .5)), rock, rng.uniform(-.12, .12))
    for y in np.arange(-4, 5.5, 1.1):
        box("wall", (-7.6 + rng.uniform(-.2, .2), y, 1.4), (0.9, 1.25, 3.0 + rng.uniform(-.5, .5)), rock, rng.uniform(-.12, .12))
        box("wall", (7.6 + rng.uniform(-.2, .2), y, 1.4), (0.9, 1.25, 3.0 + rng.uniform(-.5, .5)), rock, rng.uniform(-.12, .12))
    for x in np.arange(-7, 7.1, 1.3):  # low barrier on the visitor side
        box("wall", (x, -5.3, 0.35), (1.4, 0.5, 0.9 + rng.uniform(-.15, .15)), rock, rng.uniform(-.08, .08))
    # climbing frame: posts, top bar at 2.75, platform with its top at 1.66
    for x in (-3.9, -1.5):
        for y in (1.1, 2.9):
            rod("post", (x, y, 0), (x, y, 3.1), 0.06, wood)
    rod("bar", (-4.2, 1.1, 2.75), (-1.2, 1.1, 2.75), 0.028, wood)
    rod("bar", (-4.2, 2.9, 2.75), (-1.2, 2.9, 2.75), 0.028, wood)
    rod("bar", (-3.9, 0.5, 2.75), (-1.5, 0.5, 2.75), 0.028, wood)  # the swinging bar, clear of the platform
    for x in (-3.9, -1.5):
        rod("arm", (x, 1.1, 2.75), (x, 0.45, 2.75), 0.035, wood)
    for i in range(9):
        box("plank", (-3.78 + i * 0.27, 2.05, 1.63), (0.24, 1.75, 0.06), wood)
    # the line the chimps swing along, from the frame to the tree
    rod("rope", (-1.5, 2.0, 2.55), (3.3, 2.0, 2.55), 0.026, material("rope", (0.33, 0.26, 0.15)))
    rod("rope_post", (-1.5, 1.1, 2.55), (-1.5, 2.9, 2.55), 0.04, wood)
    # tree
    bark = material("bark", (0.14, 0.10, 0.07), noise=0.5, scale=8)
    rod("trunk", (3.3, 2.3, -0.1), (3.3, 2.3, 3.6), 0.18, bark, 14, 0.14)
    for k in range(6):
        a = k * 1.05 + rng.uniform(-.2, .2)
        rod("branch", (3.3, 2.3, 3.0 + 0.1 * k), (3.3 + 1.5 * np.cos(a), 2.3 + 1.5 * np.sin(a), 4.0 + 0.15 * k), 0.07, bark, 8, 0.03)
    leaves(rng, (3.3, 2.3, 4.5), (0.95, 0.95, 0.38), 2600, material("leaf", (0.07, 0.16, 0.035)))
    # water trough, logs, boulders
    gray = material("concrete", (0.34, 0.33, 0.31), noise=0.2, scale=5)
    for dx, dy, sx, sy in ((0, .38, 1.0, .1), (0, -.38, 1.0, .1), (.45, 0, .1, .86), (-.45, 0, .1, .86)):
        box("trough", (4.3 + dx, -2.2 + dy, 0.09), (sx, sy, 0.18), gray)
    box("water", (4.3, -2.2, 0.06), (0.85, 0.72, 0.12), material("water", (0.03, 0.06, 0.06), 0.05))
    rod("log", (-6.0, -2.1, 0.16), (-4.8, -1.1, 0.16), 0.17, bark)
    for x, y, r in ((1.0, 3.6, .5), (1.5, 3.9, .35)):
        ball("boulder", (x, y, 0.1), r, rock, (1, .8, .75))


def room(seed: int):
    rng = np.random.default_rng(seed)
    tint = rng.choice(np.array([[0.48, 0.50, 0.44], [0.42, 0.48, 0.52], [0.55, 0.50, 0.40]]))
    wall = material("wall", tuple(tint * rng.uniform(.7, 1.0)), 0.6, noise=0.1, scale=2)
    floor = material("floor", (0.25, 0.24, 0.22), 0.5, noise=0.25, scale=2.5)
    metal = material("metal", (0.30, 0.31, 0.32), 0.35)
    wood = material("wood", (0.27, 0.17, 0.09), noise=0.35, scale=9)
    mesh("floor", [(-4.2, -3.2, 0), (4.2, -3.2, 0), (4.2, 3.2, 0), (-4.2, 3.2, 0)], [(0, 1, 2, 3)], floor)
    box("wall", (0, 3.25, 1.5), (8.6, 0.1, 3.1), wall)
    box("wall", (-4.25, 0, 1.5), (0.1, 6.6, 3.1), wall)
    box("wall", (4.25, 0, 1.5), (0.1, 6.6, 3.1), wall)
    box("wall", (0, -3.25, 1.5), (8.6, 0.1, 3.1), wall)
    box("door", (-0.3, 3.17, 0.6), (0.9, 0.06, 1.2), metal)
    for y in (0.95, 1.45, 1.95, 2.45):
        box("plank", (-2.6, y, 0.90), (1.9, 0.44, 0.06), wood)
    for x, y in ((-3.45, 0.85), (-1.75, 0.85), (-3.45, 2.55), (-1.75, 2.55)):
        rod("leg", (x, y, 0), (x, y, 0.88), 0.04, metal)
    rod("pole", (2.4, 1.3, 0), (2.4, 1.3, 3.0), 0.055, metal)
    rod("bar", (-1.7, 1.4, 2.6), (2.4, 1.4, 2.6), 0.026, metal)
    box("drinker", (3.2, -1.6, 0.08), (0.7, 0.9, 0.16), metal)
    box("water", (3.2, -1.6, 0.12), (0.55, 0.75, 0.085), material("water", (0.03, 0.06, 0.06), 0.05))
    n = 5000  # straw
    c = np.column_stack([rng.normal(-0.3, 1.5, n).clip(-4, 4), rng.normal(-0.5, 1.1, n).clip(-3, 3), rng.uniform(0.003, 0.03, n)])
    a = rng.uniform(0, np.pi, n)
    d, w = np.column_stack([np.cos(a), np.sin(a), a * 0]) * 0.07, np.column_stack([-np.sin(a), np.cos(a), a * 0]) * 0.004
    mesh("straw", np.stack([c - d, c + w, c + d, c - w], 1).reshape(-1, 3), np.arange(4 * n).reshape(-1, 4), material("straw", (0.42, 0.33, 0.13)))


def lights(plan):
    import bpy
    l = plan.light
    if plan.enclosure == "yard":
        k = 0.35 if l["cloudy"] else 1.0
        stage.sun(l["elevation"], l["azimuth"], 4.2 * k * l["dim"], (0.62, 0.68, 0.76) if l["cloudy"] else (0.5, 0.66, 0.92), (1.1 if l["cloudy"] else 0.8) * l["dim"], 30 if l["cloudy"] else 1.5)
        return
    stage.sun(60, 0, 0.0, (0.5, 0.5, 0.5), 0.10 * l["dim"])
    for x in (-2.0, 2.0):
        a = bpy.data.lights.new("lamp", "AREA")
        a.energy, a.size, a.color = 95 * l["dim"], 1.2, (1.0, 0.95, 0.85)
        o = bpy.data.objects.new("lamp", a)
        o.location = (x, 0, 2.95)
        bpy.context.scene.collection.objects.link(o)
