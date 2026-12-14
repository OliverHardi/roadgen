#!/usr/bin/env python3
"""Wildflower meshes for the scatter system: assets/foliage/flower.obj (full),
flower_low.obj and flower_lower.obj (levels of detail), plus flower.mtl.

A thin, slightly leaning stem with a couple of grass-like leaves, topped by a
cupped daisy head (an everlasting daisy: a ring of petals round a domed
centre, a shorter inner ring more upright), nodding a little toward the lean.

The materials name the parts the renderer colours differently: "stem"
(the stem and leaves: the scatter type's colour), "petal" (the flower's
petal colour, picked per flower from a palette) and "centre". Written y up,
as Blender writes OBJ; sizes in metres, about 1 m tall (the scatter scales
the height to its setting; the footprint keeps these sizes, times its
footprint scale).

Run from the repository: python3 tools/flower_obj.py
"""
import math
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "foliage")


def norm(v):
    l = math.sqrt(sum(c * c for c in v)) or 1.0
    return tuple(c / l for c in v)


def add(a, b, s=1.0):
    return tuple(x + y * s for x, y in zip(a, b))


def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class Mesh:
    def __init__(self):
        self.v, self.n, self.faces = [], [], {"stem": [], "petal": [], "centre": []}

    def vert(self, p, n):
        self.v.append(p)
        self.n.append(norm(n))
        return len(self.v)  # (1-based)

    def tri(self, mat, a, b, c):
        self.faces[mat].append((a, b, c))

    def tris(self):
        return sum(len(f) for f in self.faces.values())

    def write(self, path, note):
        with open(path, "w") as f:
            f.write("# %s (tools/flower_obj.py): %d triangles\nmtllib flower.mtl\n" % (note, self.tris()))
            for x, y, z in self.v:  # z up here, y up in the file
                f.write("v %.5f %.5f %.5f\n" % (x, z, -y))
            for x, y, z in self.n:
                f.write("vn %.4f %.4f %.4f\n" % (x, z, -y))
            for mat, fs in self.faces.items():
                if not fs:
                    continue
                f.write("usemtl %s\n" % mat)
                for a, b, c in fs:
                    f.write("f %d//%d %d//%d %d//%d\n" % (a, a, b, b, c, c))


H = 1.0       # stem height
LEAN = 0.07   # the stem's top leans this far (+x)


def stem_point(s):
    return (LEAN * s * s, 0.0, H * s)


def stem_tangent(s):
    return norm((2.0 * LEAN * s, 0.0, H))


def stem(m, segs, sides, r0, r1):
    rings = []
    for i in range(segs + 1):
        s = i / segs
        c, t = stem_point(s), stem_tangent(s)
        a = norm(cross(t, (0.0, 1.0, 0.0)))
        b = cross(t, a)
        r = r0 + (r1 - r0) * s
        ring = []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            d = add(tuple(x * math.cos(ang) for x in a), b, math.sin(ang))
            ring.append(m.vert(add(c, d, r), d))
        rings.append(ring)
    for i in range(segs):
        for k in range(sides):
            a, b = rings[i][k], rings[i][(k + 1) % sides]
            c, d = rings[i + 1][k], rings[i + 1][(k + 1) % sides]
            m.tri("stem", a, b, d)
            m.tri("stem", a, d, c)


def ribbon_stem(m, yaw):
    """Far level: the stem as one flat strip (two crossed ones make a cross)."""
    side = (math.cos(yaw), math.sin(yaw), 0.0)
    w = 0.004
    top = stem_point(1.0)
    n = cross(side, (0.0, 0.0, 1.0))
    a = m.vert(add((0.0, 0.0, 0.0), side, -w), n)
    b = m.vert(add((0.0, 0.0, 0.0), side, w), n)
    c = m.vert(add(top, side, -w * 0.6), n)
    d = m.vert(add(top, side, w * 0.6), n)
    m.tri("stem", a, b, d)
    m.tri("stem", a, d, c)


def leaf(m, yaw, length, width, segs):
    """A grass-like leaf from the base, arching out (two-sided strip)."""
    out = (math.cos(yaw), math.sin(yaw), 0.0)
    side = (-math.sin(yaw), math.cos(yaw), 0.0)
    prev = None
    for i in range(segs + 1):
        s = i / segs
        c = add((0.0, 0.0, 0.02), out, length * 0.55 * s)
        c = (c[0], c[1], c[2] + length * (0.85 * s - 0.4 * s * s))
        t = norm(add(tuple(x * 0.55 for x in out), (0.0, 0.0, 0.85 - 0.8 * s)))
        n = cross(side, t)
        w = width * (1.0 - s) ** 0.6 * (0.6 + 0.4 * math.sin(math.pi * min(1.0, s * 1.6)))
        l = m.vert(add(c, side, -w), n)
        r = m.vert(add(c, side, w), n)
        if prev:
            m.tri("stem", prev[0], prev[1], r)
            m.tri("stem", prev[0], r, l)
        prev = (l, r)


def head_frame(nod):
    """The head's centre, facing and an in-plane basis: on the stem's top,
    facing up nodded by `nod` radians toward the lean."""
    c = stem_point(1.0)
    f = norm((math.sin(nod), 0.0, math.cos(nod)))
    u = norm(cross((0.0, 1.0, 0.0), f))
    v = cross(f, u)
    return c, f, u, v


def ring_dir(u, v, ang):
    return add(tuple(x * math.cos(ang) for x in u), v, math.sin(ang))


def centre(m, c, f, u, v, rc, hc, segs, base=0.0):
    apex = m.vert(add(c, f, base + hc), f)
    ring = []
    for k in range(segs):
        d = ring_dir(u, v, 2.0 * math.pi * k / segs)
        ring.append(m.vert(add(add(c, f, base), d, rc), add(f, d, 0.8)))
    for k in range(segs):
        m.tri("centre", apex, ring[k], ring[(k + 1) % segs])


def petals(m, c, f, u, v, count, r0, length, width, cup, phase, two=True):
    """A ring of petals from radius r0, rising by `cup` (radians) from the
    head's plane; each a kite (2 triangles) or, with two=False, a wedge (1)."""
    for k in range(count):
        ang = 2.0 * math.pi * (k + phase) / count
        d = ring_dir(u, v, ang)
        s = ring_dir(u, v, ang + math.pi / 2.0)
        along = add(tuple(x * math.cos(cup) for x in d), f, math.sin(cup))
        n = cross(along, s)
        base = add(c, d, r0)
        tip = add(base, along, length)
        if two:
            mid = add(base, along, length * 0.55)
            b = m.vert(base, n)
            l = m.vert(add(mid, s, -width), n)
            r = m.vert(add(mid, s, width), n)
            t = m.vert(tip, n)
            m.tri("petal", b, r, l)
            m.tri("petal", l, r, t)
        else:
            b = m.vert(base, n)
            l = m.vert(add(tip, s, -width), n)
            r = m.vert(add(tip, s, width), n)
            m.tri("petal", b, r, l)


def sepals(m, c, f, u, v, rc, segs):
    apex = m.vert(add(c, f, -0.018), tuple(-x for x in f))
    ring = []
    for k in range(segs):
        d = ring_dir(u, v, 2.0 * math.pi * (k + 0.5) / segs)
        ring.append(m.vert(add(add(c, f, 0.002), d, rc), add(d, f, -0.5)))
    for k in range(segs):
        m.tri("stem", apex, ring[(k + 1) % segs], ring[k])


NOD = math.radians(24)


def full():
    m = Mesh()
    stem(m, 6, 4, 0.0035, 0.0022)
    leaf(m, math.radians(20), 0.26, 0.006, 3)
    leaf(m, math.radians(200), 0.19, 0.005, 3)
    c, f, u, v = head_frame(NOD)
    sepals(m, c, f, u, v, 0.009, 7)
    centre(m, c, f, u, v, 0.008, 0.006, 8)
    petals(m, c, f, u, v, 14, 0.007, 0.022, 0.0045, math.radians(28), 0.0)
    petals(m, c, f, u, v, 10, 0.006, 0.015, 0.004, math.radians(58), 0.5)
    return m


def low():
    m = Mesh()
    stem(m, 3, 3, 0.0035, 0.0024)
    leaf(m, math.radians(20), 0.24, 0.006, 2)
    c, f, u, v = head_frame(NOD)
    centre(m, c, f, u, v, 0.008, 0.005, 5)
    petals(m, c, f, u, v, 10, 0.006, 0.022, 0.0075, math.radians(32), 0.0, two=False)
    return m


def lower():
    m = Mesh()
    ribbon_stem(m, 0.0)
    ribbon_stem(m, math.pi / 2.0)
    c, f, u, v = head_frame(NOD)
    # The head as a shallow cup, petal coloured: a hexagon fan.
    centre_v = m.vert(add(c, f, 0.002), f)
    ring = []
    for k in range(6):
        d = ring_dir(u, v, 2.0 * math.pi * k / 6)
        ring.append(m.vert(add(add(c, f, 0.012), d, 0.027), add(f, d, 0.3)))
    for k in range(6):
        m.tri("petal", centre_v, ring[k], ring[(k + 1) % 6])
    return m


MTL = """# tools/flower_obj.py: the parts the renderer colours (these colours are only for viewing)
newmtl stem
Kd 0.25 0.42 0.12
newmtl petal
Kd 0.90 0.55 0.65
newmtl centre
Kd 0.85 0.70 0.20
"""

if __name__ == "__main__":
    for name, make, note in (("flower.obj", full, "wildflower, full detail"),
                             ("flower_low.obj", low, "wildflower, low detail"),
                             ("flower_lower.obj", lower, "wildflower, lowest detail")):
        m = make()
        m.write(os.path.join(OUT, name), note)
        print("%s: %d triangles" % (name, m.tris()))
    with open(os.path.join(OUT, "flower.mtl"), "w") as f:
        f.write(MTL)
