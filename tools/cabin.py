#!/usr/bin/env python3
"""The coupe's cabin (the first-person view's interior), modelled with signed
distance functions: smooth unions give one moulded, rounded surface (a
dashboard flowing into its instrument cowl and centre stack, the door's
armrest out of its card) rather than boxes. Meshed by marching cubes,
each vertex's normal from the field's gradient (smooth), its ambient
occlusion baked from the field (crevices and footwells darker), its
material; then simplified where none of those change much.

Writes assets/cars/interiors/coupe.mesh (binary) and coupe.txt (materials,
the eye, the steering wheel, the UI anchors); interior.cpp reads them.

Needs numpy, scikit-image and meshoptimizer (pip install numpy scikit-image meshoptimizer).
Model frame: x left, y up, z forward (metres); left-hand drive (driver at +x).
"""
import os
import struct
import sys

import numpy as np
from skimage.measure import marching_cubes

# ---------------------------------------------------------------- SDF kit
# A field is a function of points (N x 3) giving (distance, material).


def length(v):
    return np.sqrt(np.sum(v * v, axis=-1))


def rbox(c, h, r, mat, rot=None):
    """A box rounded by r: centre, half extents (the rounding inside them), rotation (3x3, local to model)."""
    c, h = np.asarray(c, float), np.asarray(h, float) - r
    R = None if rot is None else np.asarray(rot, float)

    def f(p):
        q = p - c
        if R is not None:
            q = q @ R  # model to local
        q = np.abs(q) - h
        d = length(np.maximum(q, 0)) + np.minimum(np.max(q, axis=-1), 0) - r
        return d, np.full(len(p), mat, np.int32)
    return f


def capsule(a, b, r, mat):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ab = b - a

    def f(p):
        t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
        return length(p - (a + t[:, None] * ab)) - r, np.full(len(p), mat, np.int32)
    return f


def ellipsoid(c, rad, mat):
    c, rad = np.asarray(c, float), np.asarray(rad, float)

    def f(p):
        q = (p - c) / rad
        k0, k1 = length(q), length(q / rad)
        return k0 * (k0 - 1) / np.maximum(k1, 1e-9), np.full(len(p), mat, np.int32)
    return f


def frame(axis):
    """An orthonormal frame (columns: u, v, axis) about an axis."""
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    u = np.cross(a, [0, 1, 0]) if abs(a[1]) < 0.9 else np.cross(a, [1, 0, 0])
    u /= np.linalg.norm(u)
    return np.stack([u, np.cross(a, u), a], axis=1)


def torus(c, axis, R, rr, ra, mat):
    """A ring: centre, axis, radius; its tube's half thickness radially, axially (an ellipse)."""
    c, F = np.asarray(c, float), frame(axis)

    def f(p):
        q = (p - c) @ F
        e = np.stack([length(q[:, :2]) - R, q[:, 2]], axis=-1) / [rr, ra]
        return (length(e) - 1) * min(rr, ra), np.full(len(p), mat, np.int32)
    return f


def cyl(c, axis, r, h, rnd, mat):
    """A cylinder rounded by rnd: centre, axis, radius, half length."""
    c, F = np.asarray(c, float), frame(axis)

    def f(p):
        q = (p - c) @ F
        d = np.stack([length(q[:, :2]) - (r - rnd), np.abs(q[:, 2]) - (h - rnd)], axis=-1)
        return length(np.maximum(d, 0)) + np.minimum(np.max(d, axis=-1), 0) - rnd, np.full(len(p), mat, np.int32)
    return f


def polygon2(px, py, poly):
    """The signed distance to a polygon in 2D (inside negative)."""
    poly = np.asarray(poly, float)
    d = (px - poly[0, 0]) ** 2 + (py - poly[0, 1]) ** 2
    s = np.ones_like(px)
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[i - 1]
        ex, ey = b[0] - a[0], b[1] - a[1]
        wx, wy = px - a[0], py - a[1]
        t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), 0, 1)
        bx, by = wx - ex * t, wy - ey * t
        d = np.minimum(d, bx * bx + by * by)
        c1, c2, c3 = py >= a[1], py < b[1], ex * wy > ey * wx
        flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
        s = np.where(flip, -s, s)
    return s * np.sqrt(d)


def sweep(poly_zy, x0, x1, r, mat):
    """A (z, y) profile swept across x0..x1, its edges rounded by r (the profile inset by r first)."""
    poly = np.asarray(poly_zy, float)

    def f(p):
        d2 = polygon2(p[:, 2], p[:, 1], poly)
        dx = np.abs(p[:, 0] - 0.5 * (x0 + x1)) - (0.5 * (x1 - x0) - r)
        w = np.stack([d2, dx], axis=-1)
        return length(np.maximum(w, 0)) + np.minimum(np.max(w, axis=-1), 0) - r, np.full(len(p), mat, np.int32)
    return f


def U(*fs, k=0.0):
    """Union (smooth over k): the material of the nearer."""
    def f(p):
        d, m = fs[0](p)
        for g in fs[1:]:
            d2, m2 = g(p)
            m = np.where(d2 < d, m2, m)
            if k > 0:
                h = np.clip(0.5 + 0.5 * (d2 - d) / k, 0, 1)
                d = d2 * (1 - h) + d * h - k * h * (1 - h)
            else:
                d = np.minimum(d, d2)
        return d, m
    return f


def S(a, b, k=0.0, wall=None):
    """a minus b (smooth over k); the cut's walls b's material (or `wall`)."""
    def f(p):
        d1, m1 = a(p)
        d2, m2 = b(p)
        if wall is not None:
            m2 = np.full(len(p), wall, np.int32)
        m = np.where(-d2 > d1 - 0.002, m2, m1)
        if k > 0:
            h = np.clip(0.5 - 0.5 * (d1 + d2) / k, 0, 1)
            d = d1 * (1 - h) - d2 * h + k * h * (1 - h)
        else:
            d = np.maximum(d1, -d2)
        return d, m
    return f


def I(a, b):
    def f(p):
        d1, m1 = a(p)
        d2, _ = b(p)
        return np.maximum(d1, d2), m1
    return f


def paint(a, region, mat):
    """a, its material `mat` where region(p) holds (a colour region on a surface)."""
    def f(p):
        d, m = a(p)
        return d, np.where(region(p), mat, m)
    return f


def rotx(deg):
    t = np.radians(deg)
    return [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]


def roty(deg):
    t = np.radians(deg)
    return [[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]]


# ---------------------------------------------------------------- materials
# name: colour (sRGB 0..255), roughness, metalness
MATS = [
    ("dash", (40, 41, 44), 0.75, 0.0),        # 0 soft-touch plastic
    ("dashtop", (30, 31, 33), 0.85, 0.0),     # 1 the dash's top (less glare)
    ("pillar", (80, 78, 73), 0.85, 0.0),     # 2 pillars, headliner trim (light, as the photo's)
    ("chrome", (74, 75, 79), 0.25, 0.9),   # 3 bezels, handles, the badge (darkish: no reflections in here)
    ("leather", (31, 30, 30), 0.55, 0.0),     # 4 the wheel's rim, the seats
    ("gloss", (9, 10, 12), 0.08, 0.0),        # 5 the screen, piano black
    ("cluster", (13, 13, 15), 0.4, 0.0),      # 6 the cluster's face
    ("satin", (56, 57, 61), 0.4, 0.5),        # 7 the doors' and console's silver trim
    ("carpet", (27, 27, 29), 0.95, 0.0),      # 8
    ("headliner", (82, 80, 76), 0.9, 0.0),  # 9
    ("seatin", (46, 44, 43), 0.7, 0.0),       # 10 the seats' inserts
    ("vent", (16, 16, 18), 0.6, 0.0),         # 11 the vents' insides
    ("grey", (58, 59, 62), 0.6, 0.0),         # 12 the stack's controls' panel, the lower dash
]
M = {n: i for i, (n, *_ ) in enumerate(MATS)}

# ---------------------------------------------------------------- the cabin
D = 0.38  # the driver's seat's middle (left: + x)
EYE = np.array([D, 1.25, -0.55])
WC = np.array([D, 0.935, -0.07])               # the steering wheel's centre
WAX = (EYE - WC) / np.linalg.norm(EYE - WC)     # its column, toward the driver


def vent(c, axis, r, mat_ring=M["chrome"]):
    """A round vent: a chrome bezel standing proud, a dark throat cut in, two louvre vanes across it."""
    c, F = np.asarray(c, float), frame(axis)
    ring = torus(c + F[:, 2] * 0.004, axis, r, 0.0085, 0.0085, mat_ring)
    throat = cyl(c - F[:, 2] * 0.03, axis, r - 0.004, 0.04, 0.0, M["vent"])
    vanes = U(*[rbox(c - F[:, 2] * 0.012 + F[:, 1] * o, [r, 0.003, 0.003], 0.002, M["dash"], rot=F) for o in (-0.012, 0.012)])
    return ring, throat, vanes


def scene():
    # The dashboard: one swept profile (its top up to the windscreen's foot,
    # a rolled edge toward the driver, the face down to the knees).
    dash = sweep([(1.00, 1.055), (0.66, 1.06), (0.53, 1.045), (0.475, 1.005), (0.465, 0.90),
                  (0.50, 0.77), (0.58, 0.66), (0.68, 0.58), (1.00, 0.56)], -0.83, 0.83, 0.03, M["dash"])
    dash = paint(dash, lambda p: (p[:, 1] > 1.06) & (p[:, 2] > 0.56), M["dashtop"])
    dash = paint(dash, lambda p: p[:, 1] < 0.80, M["grey"])
    # The instrument cowl over the cluster (a hump flowing out of the top),
    # the cluster's hollow under it, open to the driver.
    cowl = rbox([D, 1.095, 0.55], [0.20, 0.055, 0.12], 0.045, M["dashtop"])
    hollow = rbox([D, 1.0, 0.43], [0.168, 0.068, 0.11], 0.035, M["cluster"])
    # The centre stack: a column out of the dash down to the console, its
    # screen set into it, a control panel under that, two round vents over it.
    stack = rbox([0, 0.80, 0.47], [0.165, 0.26, 0.09], 0.035, M["dash"], rot=rotx(-6))
    screen = rbox([0, 0.885, 0.375], [0.112, 0.062, 0.012], 0.006, M["gloss"])
    panel = rbox([0, 0.715, 0.385], [0.125, 0.07, 0.01], 0.008, M["grey"])
    knobs = U(*[cyl([s * 0.085, 0.70, 0.372], [0, 0, -1], 0.017, 0.012, 0.004, M["satin"]) for s in (-1, 1)],
              *[rbox([s * 0.03 * i, 0.745, 0.374], [0.012, 0.007, 0.006], 0.003, M["gloss"]) for s in (-1, 1) for i in (0.5, 1.5)])
    # (the vents seated on the surface as it is there: found along their axes)
    shell = U(dash, cowl, stack, k=0.05)
    vents = []
    for x, y, ax in ((0.088, 0.995, [0, -0.08, -1]), (-0.088, 0.995, [0, -0.08, -1]), (0.735, 0.985, [0.25, 0.0, -1]), (-0.735, 0.985, [-0.25, 0.0, -1])):
        zs = np.linspace(0.2, 0.7, 2001)
        d = shell(np.stack([np.full_like(zs, x), np.full_like(zs, y), zs], axis=-1))[0]
        z = zs[np.argmax(d < 0)]
        vents.append(vent([x, y, z], ax, 0.042))
    # The console between the seats, its armrest, the selector and its boot.
    console = rbox([0, 0.47, -0.12], [0.115, 0.17, 0.50], 0.045, M["dash"])
    console = paint(console, lambda p: (p[:, 1] > 0.60) & (np.abs(p[:, 0]) > 0.09), M["satin"])
    arm = rbox([0, 0.665, -0.63], [0.12, 0.045, 0.20], 0.04, M["leather"])
    boot = cyl([0, 0.64, 0.02], [0, 1, 0.1], 0.045, 0.012, 0.01, M["leather"])
    lever = U(capsule([0, 0.64, 0.02], [0, 0.75, -0.005], 0.011, M["satin"]),
              ellipsoid([0, 0.775, -0.012], [0.025, 0.032, 0.03], M["leather"]), k=0.01)
    # Doors: a card each side, the sill rolled over at the belt, a silver
    # strip, an armrest moulded out of it, the handle, a pull.
    doors = []
    for s in (1, -1):
        card = rbox([s * 0.86, 0.72, -0.07], [0.06, 0.41, 0.99], 0.035, M["dash"])
        card = paint(card, lambda p, s=s: (p[:, 1] > 0.865) & (p[:, 1] < 0.905), M["satin"])
        card = paint(card, lambda p: p[:, 1] > 1.05, M["dashtop"])
        rest = rbox([s * 0.775, 0.735, -0.32], [0.045, 0.03, 0.34], 0.025, M["dash"])
        pull = capsule([s * 0.79, 0.80, -0.05], [s * 0.79, 0.775, 0.12], 0.018, M["dash"])
        handle = rbox([s * 0.802, 0.905, 0.26], [0.012, 0.014, 0.05], 0.008, M["chrome"])
        doors.append(U(U(card, rest, pull, k=0.04), handle, k=0.006))
    # Pillars: the A-pillars' trim along the windscreen's sides, the B-pillars'.
    pillars = U(*[capsule([s * 0.845, 1.10, 0.90], [s * 0.60, 1.455, 0.28], 0.048, M["pillar"]) for s in (1, -1)],
                *[capsule([s * 0.80, 1.10, -1.10], [s * 0.66, 1.455, -1.10], 0.05, M["pillar"]) for s in (1, -1)])
    # The headliner, the sun visors, the rear-view mirror on its stalk.
    head = rbox([0, 1.50, -0.50], [0.68, 0.04, 0.82], 0.035, M["headliner"])
    visors = U(*[rbox([s * 0.37, 1.437, 0.24], [0.17, 0.011, 0.075], 0.009, M["headliner"]) for s in (1, -1)])
    mirror = U(rbox([0.0, 1.355, 0.27], [0.125, 0.036, 0.016], 0.013, M["dash"], rot=roty(-9)),
               capsule([0, 1.37, 0.28], [0, 1.46, 0.31], 0.008, M["dash"]), k=0.01)
    mglass = rbox([-0.0, 1.355, 0.255], [0.112, 0.027, 0.003], 0.002, M["gloss"], rot=roty(-9))
    # Seats: a cushion and a reclined back each, bolsters flowing out of
    # them, a headrest on posts; the rear bench.
    seats = []
    for x in (D, -D):
        cush = rbox([x, 0.44, -0.15], [0.22, 0.065, 0.26], 0.05, M["leather"])
        cush = paint(cush, lambda p, x=x: np.abs(p[:, 0] - x) < 0.13, M["seatin"])
        cb = U(*[capsule([x + s * 0.20, 0.52, -0.38], [x + s * 0.20, 0.52, 0.05], 0.05, M["leather"]) for s in (1, -1)])
        back = rbox([x, 0.84, -0.53], [0.23, 0.36, 0.07], 0.055, M["leather"], rot=rotx(-22))
        back = paint(back, lambda p, x=x: np.abs(p[:, 0] - x) < 0.14, M["seatin"])
        bb = U(*[capsule([x + s * 0.205, 0.56, -0.40], [x + s * 0.19, 1.08, -0.62], 0.055, M["leather"]) for s in (1, -1)])
        hr = rbox([x, 1.30, -0.73], [0.13, 0.085, 0.055], 0.045, M["leather"], rot=rotx(-10))
        posts = U(*[capsule([x + s * 0.07, 1.16, -0.70], [x + s * 0.07, 1.24, -0.72], 0.007, M["satin"]) for s in (1, -1)])
        seats.append(U(U(cush, cb, k=0.05), U(back, bb, k=0.05), hr, posts, k=0.02))
    bench = U(rbox([0, 0.42, -1.18], [0.72, 0.075, 0.26], 0.06, M["leather"]),
              rbox([0, 0.80, -1.45], [0.72, 0.34, 0.08], 0.06, M["leather"], rot=rotx(-14)), k=0.05)
    # The floor and footwells, the firewall up under the dash.
    floor = U(rbox([0, 0.31, -0.35], [0.85, 0.03, 1.38], 0.02, M["carpet"]),
              rbox([0, 0.48, 0.82], [0.85, 0.03, 0.28], 0.02, M["carpet"], rot=rotx(-50)), k=0.06)
    # The steering column's shroud and its stalks.
    col = U(capsule(WC - WAX * 0.06, WC - WAX * 0.34, 0.048, M["dash"]),
            *[capsule(WC - WAX * 0.10 + [s * 0.04, 0.01, 0], WC - WAX * 0.085 + [s * 0.17, 0.0, 0], 0.007, M["dash"]) for s in (1, -1)], k=0.015)

    body = U(dash, cowl, stack, console, k=0.05)
    body = S(body, hollow, k=0.012, wall=M["cluster"])
    body = U(body, col, k=0.02)
    body = S(body, screen, k=0.004, wall=M["gloss"])
    body = S(body, panel, k=0.004, wall=M["grey"])
    body = U(body, knobs, k=0.004)
    for ring, throat, vanes in vents:
        body = U(S(body, throat, k=0.006, wall=M["vent"]), ring, k=0.006)
        body = U(body, vanes)
    body = U(body, arm, boot, k=0.02)
    body = U(body, lever)
    body = U(body, *doors, pillars, k=0.04)
    body = U(body, head, visors, mirror, k=0.02)
    body = U(body, mglass)
    body = U(body, *seats, bench, floor)
    # (all inside the body's shell)
    bound = rbox([0, 0.95, -0.35], [0.875, 0.70, 1.40], 0.02, 0)
    return I(body, bound)


def wheel():
    """The steering wheel, in its own frame (z along the column toward the driver)."""
    rim = torus([0, 0, 0], [0, 0, 1], 0.183, 0.015, 0.02, M["leather"])
    hub = cyl([0, 0, 0.022], [0, 0, 1], 0.088, 0.032, 0.022, M["leather"])
    pad = ellipsoid([0, -0.005, 0.05], [0.075, 0.062, 0.018], M["leather"])
    spokes = U(*[rbox([s * 0.13, -0.012, 0.004], [0.06, 0.026, 0.012], 0.01, M["leather"]) for s in (1, -1)],
               *[capsule([s * 0.035, -0.06, 0.01], [s * 0.05, -0.17, 0.0], 0.016, M["leather"]) for s in (1, -1)])
    w = U(rim, spokes, k=0.018)
    w = U(w, hub, pad, k=0.02)
    # (silver trim on the side spokes' faces, as the photo's; the badge)
    w = paint(w, lambda p: (np.abs(p[:, 0]) > 0.095) & (np.abs(p[:, 0]) < 0.165) & (np.abs(p[:, 1] + 0.012) < 0.022) & (p[:, 2] > 0.012), M["satin"])
    badge = ellipsoid([0, -0.005, 0.068], [0.024, 0.011, 0.004], M["chrome"])
    return U(w, badge)


# ---------------------------------------------------------------- meshing
def evaluate(f, pts, chunk=1 << 20):
    d = np.empty(len(pts), np.float32)
    m = np.empty(len(pts), np.int32)
    for i in range(0, len(pts), chunk):
        dd, mm = f(pts[i:i + chunk])
        d[i:i + chunk], m[i:i + chunk] = dd, mm
    return d, m


def grid_mesh(f, lo, hi, step):
    """Marching cubes over the field (indexed, the vertices shared)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    n = np.ceil((hi - lo) / step).astype(int) + 1
    print(f"  grid {n[0]}x{n[1]}x{n[2]} ({n.prod() / 1e6:.1f} M)", flush=True)
    vol = np.empty(n[::-1], np.float32)  # (z, y, x)
    xs = lo[0] + np.arange(n[0]) * step
    ys = lo[1] + np.arange(n[1]) * step
    X, Y = np.meshgrid(xs, ys)
    for k in range(n[2]):
        pts = np.stack([X.ravel(), Y.ravel(), np.full(X.size, lo[2] + k * step)], axis=-1)
        vol[k] = evaluate(f, pts)[0].reshape(n[1], n[0])
    v, t, _, _ = marching_cubes(vol, 0.0, spacing=(step, step, step))
    print(f"  marching cubes: {len(t)} triangles, {len(v)} vertices", flush=True)
    return v[:, ::-1] + lo, t[:, ::-1].astype(np.uint32)


def shade(f, v):
    """Per vertex: the normal (the field's gradient), ambient occlusion, the material (just inside)."""
    e = 5e-4
    g = np.stack([evaluate(f, v + d)[0] - evaluate(f, v - d)[0] for d in np.eye(3) * e], axis=-1)
    n = g / np.maximum(length(g)[:, None], 1e-12)
    occ = np.zeros(len(v))
    for i in range(1, 6):  # (the field along the normal: how much nearer than open space)
        h = 0.012 * i
        occ += (h - evaluate(f, v + n * h)[0]) / (1.6 ** i)
    ao = np.clip(1.0 - 4.0 * occ, 0.0, 1.0)
    mat = evaluate(f, v - n * 0.0015)[1]
    return n, ao, mat


def simplify(v, t, n, ao, mat, target):
    """Down to about `target` triangles, kept where the normals, the occlusion or the material change (meshoptimizer)."""
    import ctypes as C
    from meshoptimizer._loader import lib  # (its own wrapper declares no argument types: called directly)
    col = np.array([MATS[k][1] for k in range(len(MATS))], float)[mat] / 255.0
    attr = np.ascontiguousarray(np.concatenate([n, ao[:, None], col], axis=1).astype(np.float32))
    w = np.array([0.5, 0.5, 0.5, 1.0, 2.0, 2.0, 2.0], np.float32)
    pos = np.ascontiguousarray(v.astype(np.float32))
    idx = np.ascontiguousarray(t.ravel().astype(np.uint32))
    dst = np.zeros_like(idx)
    fn = lib.meshopt_simplifyWithAttributes
    P = lambda ty: C.POINTER(ty)
    fn.argtypes = [P(C.c_uint), P(C.c_uint), C.c_size_t, P(C.c_float), C.c_size_t, C.c_size_t, P(C.c_float), C.c_size_t, P(C.c_float),
                   C.c_size_t, P(C.c_ubyte), C.c_size_t, C.c_float, C.c_uint, P(C.c_float)]
    fn.restype = C.c_size_t
    ptr = lambda a, ty: a.ctypes.data_as(P(ty))
    cnt = fn(ptr(dst, C.c_uint), ptr(idx, C.c_uint), idx.size, ptr(pos, C.c_float), len(pos), 12, ptr(attr, C.c_float), attr.shape[1] * 4,
             ptr(w, C.c_float), len(w), None, 3 * target, 0.05, 0, None)
    tt = dst[:cnt].reshape(-1, 3)
    used = np.unique(tt)
    remap = np.zeros(len(v), np.int64)
    remap[used] = np.arange(len(used))
    print(f"  simplified: {len(tt)} triangles, {len(used)} vertices", flush=True)
    return used, remap[tt]


def part(f, lo, hi, step, target):
    v, t = grid_mesh(f, lo, hi, step)
    n, ao, mat = shade(f, v)
    keep, t = simplify(v, t, n, ao, mat, target)
    return v[keep], n[keep], ao[keep], mat[keep], t


def write(path, parts):
    """Binary: 'RGCI', version 2, part count; each part: id, nv, nt, then nv x (pos 3f, normal 3f, ao f, material f), nt x 3 u32."""
    with open(path, "wb") as fo:
        fo.write(b"RGCI" + struct.pack("<II", 2, len(parts)))
        for pid, v, n, ao, mat, t in parts:
            fo.write(struct.pack("<III", pid, len(v), len(t)))
            fo.write(np.concatenate([v, n, ao[:, None], mat[:, None]], axis=1).astype("<f4").tobytes())
            fo.write(t.astype("<u4").tobytes())


def main():
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "cars", "interiors")
    os.makedirs(root, exist_ok=True)
    step = float(sys.argv[1]) if len(sys.argv) > 1 else 0.006
    print("cabin:", flush=True)
    f = scene()
    v, n, ao, mat, t = part(f, [-0.89, 0.24, -1.78], [0.89, 1.56, 1.06], step, 200000)
    # (enclosed: less of the sky's light low down and toward the back)
    ao *= np.clip(0.45 + 0.55 * (v[:, 1] - 0.3) / 0.8, 0.45, 1.0)
    print("steering wheel:", flush=True)
    wv, wn, wao, wmat, wt = part(wheel(), [-0.21, -0.21, -0.04], [0.21, 0.21, 0.09], 0.0022, 30000)
    up = np.array([0, 1, 0]) - WAX * WAX[1]
    up /= np.linalg.norm(up)
    Rw = np.stack([np.cross(up, WAX), up, WAX], axis=1)  # (its frame to the model's: x across, y up the wheel, z the column)
    wv = wv @ Rw.T + WC
    wn = wn @ Rw.T
    write(os.path.join(root, "coupe.mesh"), [(0, v, n, ao, mat, t), (5, wv, wn, wao, wmat, wt)])
    # The text: materials, the eye, the wheel, the anchors (centre, right and up half extents).
    with open(os.path.join(root, "coupe.txt"), "w") as fo:
        fo.write("# the coupe's cabin (tools/cabin.py): model frame x left, y up, z forward\n")
        for i, (name, c, r, m) in enumerate(MATS):
            fo.write(f"mat {i} {c[0]} {c[1]} {c[2]} {r} {m} {name}\n")
        fo.write("eye %.4f %.4f %.4f\n" % tuple(EYE))
        fo.write("wheel %.4f %.4f %.4f %.4f %.4f %.4f\n" % (*WC, *WAX))
        fo.write("ratio 13\n")

        def anchor(name, c, right, upv):
            fo.write("anchor %s %s\n" % (name, " ".join("%.4f" % x for x in (*c, *right, *upv))))
        tilt = np.array([0, 0.11, 0.035])
        anchor("cluster", [D, 1.0, 0.53], [-0.15, 0, 0], tilt / np.linalg.norm(tilt) * 0.06)
        anchor("screen", [0, 0.885, 0.362], [-0.105, 0, 0], [0, 0.056, 0])
        R9 = np.array(roty(-9))
        anchor("mirror_rear", [0, 1.355, 0.251], R9 @ [-0.108, 0, 0], [0, 0.025, 0])
        for s, nm in ((1, "mirror_left"), (-1, "mirror_right")):
            anchor(nm, [s * 0.98, 1.12, 0.70], [-s * 0.09, 0, 0.02], [0, 0.055, 0])
    print("written", flush=True)


if __name__ == "__main__":
    main()
