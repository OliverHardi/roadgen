"""The coupe's cabin (the first-person view's interior), modelled in Blender
from designed surfaces: each part is a set of cross-sections that change
continuously along it (the dashboard's across the car: its brow rising into
the instrument cowl over the driver, its face swelling into the centre stack,
curving forward into the doors), lofted into a quad cage and smoothed by
subdivision, with creases where the trim lines run.

Run:  Blender -b --python tools/cabin_blender.py [-- --preview out.png]
Writes assets/cars/interiors/coupe.mesh and coupe.txt (interior.cpp reads
them): per vertex its position, normal, ambient occlusion (rays against the
cabin and the car's own shell: the roof over it, light through the windows)
and material.

Model frame: x left, y up, z forward (metres); left-hand drive (the driver at + x).
"""
import math
import os
import struct
import sys

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "assets", "cars", "interiors")
CAR = os.path.join(ROOT, "assets", "cars", "coupe.glb")
REAL_LENGTH = 4.6  # carmodel.cpp's realLength for the coupe

# ---------------------------------------------------------------- materials
# name: colour (sRGB 0..255), roughness, metalness
MATS = [
    ("dash", (36, 37, 40), 0.8, 0.0),        # 0 soft-touch plastic
    ("dashtop", (30, 31, 33), 0.85, 0.0),     # 1 the dash's top, the cowl (less glare)
    ("pillar", (84, 82, 77), 0.85, 0.0),      # 2 pillars
    ("chrome", (72, 73, 77), 0.35, 0.0),      # 3 bezels, the badge
    ("leather", (28, 27, 27), 0.7, 0.0),     # 4 the wheel's rim, the seats
    ("gloss", (9, 10, 12), 0.08, 0.0),        # 5 the screen, piano black
    ("cluster", (13, 13, 15), 0.4, 0.0),      # 6 the cluster's face
    ("satin", (62, 63, 67), 0.5, 0.0),        # 7 the silver trim
    ("carpet", (27, 27, 29), 0.95, 0.0),      # 8
    ("headliner", (86, 84, 80), 0.9, 0.0),    # 9
    ("seatin", (46, 44, 43), 0.7, 0.0),       # 10 the seats' inserts
    ("vent", (16, 16, 18), 0.6, 0.0),         # 11 the vents' insides
    ("grey", (30, 31, 33), 0.8, 0.0),         # 12 the door's inserts, the lower dash
]
M = {n: i for i, (n, *_) in enumerate(MATS)}

D = 0.38                                  # the driver's seat's middle
EYE = Vector((D, 1.25, -0.55))
WC = Vector((D, 0.94, -0.06))             # the steering wheel's centre
WAX = (EYE - WC).normalized()             # its column, toward the driver


def smooth(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def bump(x, c, half, edge):
    """1 within half of c, easing to 0 over edge beyond."""
    return 1.0 - smooth(half, half + edge, abs(x - c))


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- the cage kit
PARTS = []  # (object, part id)


def loft(name, rows, mat, creases=(), closed=False, subd=2, part=0, crease_cols=(), toward_eye=None):
    """A quad cage through rows of points (each row one section, the same count),
    smoothed by subdivision. mat(i, j): the material of the quad from row i,
    point j. creases: the j whose edges along the loft are sharp (a trim
    line); crease_cols: the rows i whose edges across are."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    vs = [[bm.verts.new(p) for p in row] for row in rows]
    n = len(rows[0])
    cr = bm.edges.layers.float.new("crease_edge")
    for i in range(len(rows) - 1):
        for j in range(n if closed else n - 1):
            j1 = (j + 1) % n
            f = bm.faces.new((vs[i][j], vs[i + 1][j], vs[i + 1][j1], vs[i][j1]))
            f.material_index = mat(i, j) if callable(mat) else mat
            f.smooth = True
    bm.edges.ensure_lookup_table()
    for i in range(len(rows) - 1):
        for j in creases:
            e = bm.edges.get((vs[i][j], vs[i + 1][j]))
            if e:
                e[cr] = 1.0
    for i in crease_cols:
        for j in range(n - 1):
            e = bm.edges.get((vs[i][j], vs[i][j + 1]))
            if e:
                e[cr] = 1.0
    # Faces out of a solid; an open surface's toward the driver's eye.
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    if (not closed) if toward_eye is None else toward_eye:
        side = sum((f.normal.dot(EYE - f.calc_center_median()) * f.calc_area() for f in bm.faces))
        if side < 0:
            bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    if subd:
        md = ob.modifiers.new("subd", "SUBSURF")
        md.levels = md.render_levels = subd
        md.boundary_smooth = "PRESERVE_CORNERS"
    PARTS.append((ob, part))
    return ob


def ring(c, u, v, pts):
    """A section: 2D points (a, b) in the plane through c along u, v."""
    return [c + u * a + v * b for a, b in pts]


def superellipse(w, h, n, k=4.0, start=0.0):
    out = []
    for i in range(n):
        t = start + 2 * math.pi * i / n
        ct, st = math.cos(t), math.sin(t)
        out.append((w * math.copysign(abs(ct) ** (2 / k), ct), h * math.copysign(abs(st) ** (2 / k), st)))
    return out


def blob(name, c, half, mat, k=3.0, n=16, layers=7, subd=2, part=0, rot=None):
    """A soft rounded solid (a pillow, a knob): superellipse sections stacked, closed at the ends."""
    rows = []
    for i in range(layers):
        t = -1 + 2 * i / (layers - 1)
        r = (1 - abs(t) ** k) ** (1 / k)
        sec = superellipse(half[0] * max(r, 0.02), half[1] * max(r, 0.02), n, k)
        rows.append([Vector((a, b, half[2] * t)) for a, b in sec])
    R = rot if rot is not None else Matrix.Identity(3)
    rows = [[c + R @ p for p in row] for row in rows]
    return loft(name, rows, mat, closed=True, subd=subd, part=part)


# ---------------------------------------------------------------- the dashboard
def dash_section(x):
    """The dashboard's section at x: from the windscreen's foot back over the
    top, the brow, (the cluster's hollow, over the driver), down the face, the
    knee bolster, under to the firewall. Returns points (z, y) and the
    cowl's and the stack's weights there (the stack's at the vents' height).

    The cowl rises broadly out of the top over the driver; the centre stack
    swells out of the face, wide at the top (round the vents) and narrowing
    down to the console (a V), so it flows from the dash rather than standing
    on it; the face leans forward and curves round into the doors."""
    ax = abs(x)
    wc = bump(x, D, 0.12, 0.12)                       # the cowl (broad)
    wch = bump(x, D, 0.15, 0.03)                      # its hollow (the cluster's opening: crisper)

    def stack(y):  # the stack's swell at height y: half width 0.19 at the top, 0.12 at the knees
        hw = lerp(0.115, 0.19, smooth(0.62, 1.0, y))
        return bump(x, 0.0, hw - 0.03, 0.07)
    plan = 0.11 * (ax / 0.84) ** 2.5                 # (curving forward toward the doors)

    def face(y):  # the face's z at height y: leaning forward low down, the stack swelling back
        return 0.45 + plan + 0.06 * smooth(1.0, 0.62, y) - 0.03 * stack(y)
    # The brow: the top's edge rolling over; over the driver the cowl's peak,
    # standing back over the cluster (a hood), the cluster set into the face under it.
    brow_y = 1.035 + 0.08 * wc
    brow_z = face(1.0) - 0.015 - 0.11 * wc
    top_y = 1.068 + 0.05 * wc
    pts = [
        (0.99, 1.052),                                     # 0 the windscreen's foot
        (0.82, 1.066 + 0.01 * wc),                         # 1 the top
        (lerp(0.64, 0.58, wc), top_y),                     # 2
        (brow_z + 0.045, brow_y + 0.016),                  # 3 rolling over to the brow
        (brow_z, brow_y - 0.006),                          # 4 the brow's edge (a crease)
    ]
    # The cluster's hollow under the cowl (elsewhere: points down the face).
    fc = face(0.96)
    hollow = [(brow_z + 0.035, brow_y - 0.03), (fc + 0.035, brow_y - 0.05), (fc + 0.035, 0.925), (fc - 0.002, 0.905)]
    flat = [(lerp(brow_z, face(0.96), f), lerp(brow_y - 0.006, 0.96, f)) for f in (0.2, 0.4, 0.6, 0.8)]
    pts += [(lerp(a[0], b[0], wch), lerp(a[1], b[1], wch)) for a, b in zip(flat, hollow)]  # 5..8
    pts += [
        (face(0.96), 0.96),                                # 9 the trim line's top (a crease)
        (face(0.915), 0.915),                              # 10 its foot (a crease)
        (face(0.80), 0.80),                                # 11
        (face(0.68) + 0.01, 0.68),                         # 12 the knee bolster
        (lerp(0.66, 0.42, stack(0.55)), lerp(0.575, 0.53, stack(0.55))),  # 13 under (the stack: down to the console)
        (0.99, 0.52),                                      # 14 to the firewall
    ]
    return pts, wch, stack(1.0)


def dashboard():
    xs = []
    # (denser over the cowl's and the stack's edges)
    for k in range(57):
        xs.append(0.845 - 1.69 * k / 56)
    rows, info = [], []
    for x in xs:
        pts, wc, ws = dash_section(x)
        rows.append([Vector((x, y, z)) for z, y in pts])
        info.append((wc, ws))

    def mat(i, j):
        wc, ws = info[i]
        if j <= 2:
            return M["dashtop"]
        if j == 3 and wc > 0.3:
            return M["dashtop"]
        if 5 <= j <= 7 and wc > 0.6:
            return M["cluster"]
        if j == 9:
            return M["satin"] if ws < 0.2 else M["dash"]
        if j >= 11:
            return M["grey"] if ws < 0.5 else M["dash"]
        return M["dash"]
    loft("dashboard", rows, mat, creases=(4, 9, 10))


def surface_point(x, y):
    """Where the dashboard's face is at x, height y (its cage's section; a point and the way out of it)."""
    pts, _, _ = dash_section(x)
    best = None
    for a, b in zip(pts[3:13], pts[4:14]):
        if (a[1] - y) * (b[1] - y) <= 0 and a[1] != b[1]:
            t = (y - a[1]) / (b[1] - a[1])
            z = lerp(a[0], b[0], t)
            nrm = Vector((0, -(b[0] - a[0]), (b[1] - a[1]))).normalized()  # (z, y) tangent turned
            if nrm.z > 0:
                nrm = -nrm
            if best is None or z < best[0].z:
                best = (Vector((x, y, z)), nrm)
    return best


def vent(name, c, out, r):
    """A round vent: a bezel (a ring standing proud), its dark throat, two vanes."""
    out = out.normalized()
    u = out.cross(Vector((0, 1, 0))).normalized()
    v = u.cross(out).normalized()
    # The bezel: a ring section swept round (a rounded lip).
    sec = [(0.0, -0.003), (0.006, -0.002), (0.010, 0.004), (0.006, 0.010), (-0.002, 0.012), (-0.010, 0.006), (-0.012, -0.004)]
    rows = []
    for k in range(32):
        t = 2 * math.pi * k / 32
        radial = u * math.cos(t) + v * math.sin(t)
        rows.append([c + radial * (r + a) + out * b for a, b in sec])
    loft(name + "_bezel", list(map(list, zip(*rows))), M["chrome"], closed=True)
    # The throat: a short tube in, closed at the back.
    rows = []
    for depth, rr in ((0.002, r - 0.008), (-0.03, r - 0.008), (-0.035, r - 0.02), (-0.036, 0.001)):
        rows.append([c + (u * math.cos(t) + v * math.sin(t)) * rr + out * depth for t in [2 * math.pi * k / 24 for k in range(24)]])
    loft(name + "_throat", rows, M["vent"], closed=True, subd=1, toward_eye=True)
    for o in (-0.011, 0.011):  # (vanes: thin slats across)
        blob(name + "_vane", c + v * o - out * 0.012, (r - 0.012, 0.0035, 0.004), M["dash"], k=6, n=12, layers=5, subd=1,
             rot=Matrix((u, v, out)).transposed())


# ---------------------------------------------------------------- doors
def door(s):
    """A door card: lofted along the car, its section from the floor to the sill
    (a map pocket low at the front, the armrest moulded out of it, an insert
    band, the sill rolled over at the belt)."""
    zs = [-1.06 + (0.90 + 1.06) * k / 40 for k in range(41)]
    rows = []
    for z in zs:
        a = bump(z, -0.33, 0.30, 0.10)     # the armrest
        pk = bump(z, 0.38, 0.28, 0.08)     # the pocket
        fr = smooth(0.70, 0.90, z)         # (the front end: tucking under the dash's end)
        sec = [
            (0.848, 0.33), (0.835 - 0.035 * pk, 0.40), (0.83 - 0.035 * pk, 0.47), (0.838, 0.50), (0.835, 0.60),
            (0.832 - 0.07 * a, 0.66), (0.826 - 0.085 * a, 0.705), (0.828 - 0.08 * a, 0.735), (0.834 - 0.02 * a, 0.762),
            (0.832, 0.80),                    # 9 the insert's foot (a crease)
            (0.828, 0.96),                    # 10 its top (a crease)
            (0.824, 1.02), (0.812, 1.075), (0.808, 1.10), (0.832, 1.125),
        ]
        rows.append([Vector((s * (x - 0.022 + 0.02 * fr), y, z)) for x, y in sec])  # (inboard of the body's own panel parts)

    def mat(i, j):
        if j == 9:
            return M["grey"]
        if j >= 12:
            return M["dashtop"]
        return M["dash"]
    loft("door%+d" % s, rows, mat, creases=(9, 10, 11))
    # The handle: a satin lever in a dish; the pull under it.
    blob("handle%+d" % s, Vector((s * 0.818, 0.895, 0.30)), (0.008, 0.013, 0.055), M["chrome"], k=3)


# ---------------------------------------------------------------- the console
def console():
    """Lofted back from the stack's foot: its section across, the top dipping
    round the selector, rising into the armrest at the back."""
    zs = [0.46 - 1.32 * k / 33 for k in range(34)]
    rows = []
    for z in zs:
        ar = smooth(-0.30, -0.42, z)       # the armrest
        hw = 0.115 + 0.012 * ar
        top = lerp(0.60, 0.675, ar)
        sec = [(hw + 0.01, 0.31), (hw, 0.45), (hw - 0.004, top - 0.05), (hw - 0.02, top - 0.008), (0.06, top), (0.0, top + 0.004)]
        sec = sec + [(-a, b) for a, b in reversed(sec[:-1])]
        rows.append([Vector((x, y, z)) for x, y in sec])

    def mat(i, j):
        z = zs[i]
        if j in (2, 8) and z > -0.35:
            return M["satin"]
        return M["leather"] if z < -0.38 and 3 <= j <= 7 else M["dash"]
    loft("console", rows, mat, creases=(2, 3, 7, 8))
    # The selector: a boot, the lever, the knob.
    blob("boot", Vector((0, 0.612, 0.02)), (0.045, 0.05, 0.018), M["leather"], k=2.5, rot=Matrix.Rotation(math.radians(90), 3, "X"))
    blob("lever", Vector((0, 0.68, 0.0)), (0.011, 0.011, 0.06), M["satin"], k=8, rot=Matrix.Rotation(math.radians(90 + 8), 3, "X"))
    blob("knob", Vector((0, 0.755, -0.012)), (0.026, 0.034, 0.03), M["leather"], k=2.3)


# ---------------------------------------------------------------- the steering wheel (part 5)
def steering_wheel():
    """In its own frame (x across, y up the wheel, z along the column toward
    the driver), placed at WC: a rim of oval section, swelling a little at the
    grips; two side spokes and a lower one lofted from the hub out into it;
    the airbag's pad, a soft shield; satin inserts on the side spokes."""
    up = Vector((0, 1, 0)) - WAX * WAX.y
    up.normalize()
    R = Matrix((up.cross(WAX), up, WAX)).transposed()
    T = lambda p: WC + R @ Vector(p)
    rows = []
    for k in range(64):
        t = 2 * math.pi * k / 64
        grip = 1.0 + 0.18 * (math.cos(t) ** 8)               # (thicker at 9 and 3)
        rr, ra = 0.0155 * grip, 0.021 * grip
        c, rad = Vector((0.183 * math.cos(t), 0.183 * math.sin(t), 0)), Vector((math.cos(t), math.sin(t), 0))
        rows.append([T(c + rad * (rr * math.cos(a)) + Vector((0, 0, ra * math.sin(a)))) for a in [2 * math.pi * j / 12 for j in range(12)]])
    loft("rim", rows, M["leather"], closed=True, part=5)
    # Spokes: sections (rounded rectangles) from the hub's edge out to the rim, thinning.
    for s in (1, -1):
        rows = []
        for k in range(7):
            f = k / 6
            x = lerp(0.06, 0.178, f)
            h = lerp(0.062, 0.040, f) * (1 + 0.15 * math.sin(math.pi * f))
            th = lerp(0.03, 0.018, f)
            yc = lerp(-0.012, -0.005, f)
            rows.append([T((s * x, yc + b, a + 0.006)) for a, b in superellipse(th, h / 2, 12, 3.5)])
        loft("spoke%+d" % s, rows, lambda i, j: M["satin"] if (2 <= i <= 4 and 3 <= j <= 5) else M["leather"], closed=True, part=5)
    rows = []
    for k in range(7):  # the lower spoke: a broad tongue down into the rim
        f = k / 6
        y = lerp(-0.05, -0.176, f)
        w = lerp(0.10, 0.075, f) * (1 - 0.25 * math.sin(math.pi * f))
        rows.append([T((a, y, b + 0.004)) for a, b in superellipse(w / 2, lerp(0.026, 0.017, f), 12, 3.5, start=math.pi / 2)])
    loft("spoke_low", rows, M["leather"], closed=True, part=5)
    # The pad: a soft shield, wider at the top.
    pad = []
    for i in range(6):
        t = i / 5
        z = lerp(-0.02, 0.058, t)
        sc = math.sqrt(max(1 - (t * 0.95) ** 3, 0.02))
        sec = []
        for a, b in superellipse(0.083, 0.068, 20, 3.2, start=-math.pi / 2):
            widen = 1 + 0.12 * (b / 0.068)
            sec.append(T((a * widen * sc, (b - 0.004) * sc, z)))
        pad.append(sec)
    pad.append([T((0, -0.004, 0.060))] * 20)
    loft("pad", pad, M["leather"], closed=True, part=5)
    blob("badge", T((0, -0.006, 0.061)), (0.024, 0.011, 0.003), M["chrome"], k=2.2, part=5, rot=R)
    # The column's shroud (the car's, part 0) and the stalks.
    blob("shroud", WC - WAX * 0.16 + Vector((0, -0.01, 0)), (0.06, 0.055, 0.13), M["dash"], k=2.6, rot=Matrix((up.cross(WAX), up, WAX)).transposed())
    for s in (1, -1):
        blob("stalk%+d" % s, WC - WAX * 0.10 + Vector((s * 0.12, -0.005, 0)), (0.075, 0.008, 0.008), M["dash"], k=2.5)


# ---------------------------------------------------------------- pillars, roof, mirror
def pillar(name, a, b, inward, w0, w1, d0, d1):
    """A pillar's trim: a D section (flat against the glass, rounded toward
    the cabin) swept from a to b, w and depth tapering."""
    ax = (b - a).normalized()
    n = (inward - ax * inward.dot(ax)).normalized()
    u = ax.cross(n).normalized()
    rows = []
    for k in range(9):
        f = k / 8
        c = a.lerp(b, f)
        w, d = lerp(w0, w1, f), lerp(d0, d1, f)
        sec = [(-w, -0.004), (-w * 0.9, d * 0.55), (-w * 0.45, d * 0.95), (0, d), (w * 0.45, d * 0.95), (w * 0.9, d * 0.55), (w, -0.004)]
        rows.append([c + u * p + n * (q + 0.012) for p, q in sec])
    loft(name, rows, M["pillar"])


def roof():
    # The headliner: lofted along the car, its section across dropping at the
    # sides to the glass; the front edge rolled into the header.
    rows = []
    for k in range(16):
        z = lerp(0.36, -1.32, k / 15)
        y0 = 1.478 - 0.06 * smooth(-0.95, -1.32, z) - 0.015 * smooth(0.0, 0.36, z)
        sec = [(0.80, y0 - 0.09), (0.77, y0 - 0.045), (0.70, y0 - 0.02), (0.60, y0 - 0.004), (0.3, y0 + 0.006), (0.0, y0 + 0.008)]
        sec = sec + [(-a, b) for a, b in reversed(sec[:-1])]
        rows.append([Vector((x, y, z)) for x, y in sec])
    loft("headliner", rows, M["headliner"])
    for s in (1, -1):
        blob("visor%+d" % s, Vector((s * 0.37, 1.452, 0.25)), (0.165, 0.011, 0.075), M["headliner"], k=4)
    # The rear-view mirror: a soft housing, its glass, the stalk.
    Rm = Matrix.Rotation(math.radians(-9), 3, "Y")
    blob("mirror", Vector((0, 1.36, 0.27)), (0.125, 0.036, 0.018), M["dash"], k=3.2, rot=Rm)
    blob("mirror_glass", Vector((0, 1.36, 0.2535)) + Rm @ Vector((0, 0, 0)), (0.113, 0.028, 0.002), M["gloss"], k=5, subd=1, rot=Rm)
    blob("mirror_stalk", Vector((0, 1.42, 0.29)), (0.012, 0.05, 0.012), M["dash"], k=2.5)


# ---------------------------------------------------------------- seats, floor
def seat(x):
    """A sports seat: the cushion and back lofted across, their bolsters rising at the sides; a headrest."""
    def section(w, lo, hi, bol, ins):
        # across the seat: bolster, the insert's dip, bolster (a, b: across, up)
        return [(-w, lo), (-w, hi * 0.6 + lo * 0.4), (-w * 0.9, hi + bol), (-w * 0.62, hi + bol * 0.6), (-w * 0.5, hi), (0, hi - ins),
                (w * 0.5, hi), (w * 0.62, hi + bol * 0.6), (w * 0.9, hi + bol), (w, hi * 0.6 + lo * 0.4), (w, lo)]
    rows = []
    for k in range(8):  # the cushion, front to back
        z = lerp(0.14, -0.42, k / 7)
        rows.append([Vector((x + a, b, z)) for a, b in section(0.24, 0.34, 0.49 - 0.04 * (k / 7), 0.05, 0.01)])
    loft("cushion%+.1f" % x, rows, lambda i, j: M["seatin"] if 4 <= j <= 5 else M["leather"], creases=(4, 6))
    rows = []
    for k in range(9):  # the back, bottom to top, reclined
        f = k / 8
        y = lerp(0.48, 1.16, f)
        z = lerp(-0.40, -0.66, f)
        w = lerp(0.25, 0.21, f)
        rows.append([Vector((x + a, y, z + (b - 0.0) * 1.0)) for a, b in [(a, -b) for a, b in section(w, 0.0, 0.08, 0.06 * (1 - f * 0.6), 0.012)]])
    loft("back%+.1f" % x, rows, lambda i, j: M["seatin"] if 4 <= j <= 5 else M["leather"], creases=(4, 6))
    blob("headrest%+.1f" % x, Vector((x, 1.30, -0.73)), (0.13, 0.085, 0.05), M["leather"], k=3, rot=Matrix.Rotation(math.radians(-10), 3, "X"))


def floor():
    rows = []
    for k in range(6):
        z = lerp(-1.6, 0.98, k / 5)
        y = 0.31 + 0.25 * smooth(0.55, 0.98, z)
        rows.append([Vector((xx, y, z)) for xx in (0.85, 0.5, 0.0, -0.5, -0.85)])
    loft("floor", rows, M["carpet"], subd=1)
    blob("bench", Vector((0, 0.43, -1.2)), (0.7, 0.07, 0.26), M["leather"], k=4)
    blob("benchback", Vector((0, 0.80, -1.46)), (0.7, 0.33, 0.08), M["leather"], k=4, rot=Matrix.Rotation(math.radians(-14), 3, "X"))


# ---------------------------------------------------------------- the stack's face
def seated(x, y):
    """A frame on the dashboard's face at x, y: its centre, across (toward - x), up the face, out of it."""
    c, n = surface_point(x, y)
    u = Vector((0, 1, 0)).cross(n).normalized()          # (n points back at the driver: u then points to - x)
    v = n.cross(u).normalized()
    return c, u, v, n


def stack_face():
    # The screen: a gloss pane in a thin bezel standing proud of the stack.
    c, u, v, n = seated(0.0, 0.885)
    R = Matrix((u, v, n)).transposed()
    blob("screen_bezel", c + n * 0.004, (0.118, 0.068, 0.009), M["gloss"], k=5, rot=R)
    # The control panel below: a soft-edged plate, its buttons in a row, two knobs.
    c, u, v, n = seated(0.0, 0.765)
    R = Matrix((u, v, n)).transposed()
    blob("panel", c + n * 0.002, (0.12, 0.045, 0.008), M["grey"], k=4, rot=R)
    for i in range(6):
        blob("button", c + n * 0.009 + u * (-0.075 + 0.03 * i) + v * 0.014, (0.012, 0.007, 0.004), M["gloss"], k=4, subd=1, rot=R)
    for sx in (-0.095, 0.095):
        k = c + u * sx - v * 0.018 + n * 0.006
        rows = [[k + (u * math.cos(t) + v * math.sin(t)) * r + n * d for t in [2 * math.pi * j / 16 for j in range(16)]]
                for r, d in ((0.017, 0.0), (0.017, 0.014), (0.015, 0.018), (0.001, 0.019))]
        loft("knob", rows, M["satin"], closed=True, subd=1)


# ---------------------------------------------------------------- export
def export():
    """Evaluate (subdivide) every part, split the vertices along material
    boundaries, ray-cast ambient occlusion against the whole cabin, write."""
    dg = bpy.context.evaluated_depsgraph_get()
    meshes = []
    allv, allt = [], []
    for ob, pid in PARTS:
        ev = ob.evaluated_get(dg)
        me = ev.to_mesh()
        me.calc_loop_triangles()
        verts = [ob.matrix_world @ v.co for v in me.vertices]
        normals = [(ob.matrix_world.to_3x3() @ v.normal).normalized() for v in me.vertices]
        key, vv, tris = {}, [], []
        for lt in me.loop_triangles:
            m = me.polygons[lt.polygon_index].material_index
            tri = []
            for vi in lt.vertices:
                k = (vi, m)
                if k not in key:
                    key[k] = len(vv)
                    vv.append((verts[vi], normals[vi], m))
                tri.append(key[k])
            tris.append(tri)
        base = len(allv)
        allv += [v for v, _, _ in vv]
        allt += [[base + a for a in t] for t in tris]
        meshes.append((pid, vv, tris))
        ev.to_mesh_clear()
    bvh = BVHTree.FromPolygons(allv, allt, epsilon=0.0)
    # (fixed directions: a hemisphere's worth, cosine weighted, turned to each normal)
    dirs = []
    N = 28
    for i in range(N):
        a = 2.399963 * i
        z = math.sqrt((i + 0.5) / N)
        r = math.sqrt(1 - z * z)
        dirs.append(Vector((r * math.cos(a), r * math.sin(a), z)))
    parts = {}
    for pid, vv, tris in meshes:
        rows = []
        for p, nrm, m in vv:
            t = nrm.orthogonal().normalized()
            b = nrm.cross(t)
            o = p + nrm * 0.002
            open_ = 0.0
            for d in dirs:
                w = t * d.x + b * d.y + nrm * d.z
                hit = bvh.ray_cast(o, w, 0.6)
                if hit[0] is None:
                    open_ += 1.0
                else:
                    open_ += min(hit[3] / 0.6, 1.0) ** 2 * 0.7
            ao = 0.25 + 0.75 * open_ / N
            ao *= min(max(0.5 + 0.5 * (p.y - 0.3) / 0.8, 0.5), 1.0)  # (enclosed low down)
            rows.append((p.x, p.y, p.z, nrm.x, nrm.y, nrm.z, ao, float(m)))
        pp = parts.setdefault(pid, ([], []))
        b0 = len(pp[0])
        pp[0].extend(rows)
        pp[1].extend([[b0 + a for a in t] for t in tris])
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "coupe.mesh"), "wb") as fo:
        fo.write(b"RGCI" + struct.pack("<II", 2, len(parts)))
        for pid, (rows, tris) in sorted(parts.items()):
            fo.write(struct.pack("<III", pid, len(rows), len(tris)))
            fo.write(b"".join(struct.pack("<8f", *r) for r in rows))
            fo.write(b"".join(struct.pack("<3I", *t) for t in tris))
            print("part %d: %d vertices, %d triangles" % (pid, len(rows), len(tris)))
    with open(os.path.join(OUT, "coupe.txt"), "w") as fo:
        fo.write("# the coupe's cabin (tools/cabin_blender.py): model frame x left, y up, z forward\n")
        for i, (name, c, r, m) in enumerate(MATS):
            fo.write(f"mat {i} {c[0]} {c[1]} {c[2]} {r} {m} {name}\n")
        fo.write("eye %.4f %.4f %.4f\n" % tuple(EYE))
        fo.write("wheel %.4f %.4f %.4f %.4f %.4f %.4f\n" % (*WC, *WAX))
        fo.write("ratio 13\n")

        def anchor(name, c, right, upv):
            fo.write("anchor %s %s\n" % (name, " ".join("%.4f" % x for x in (*c, *right, *upv))))
        c, u, v, n = seated(D, 0.985)
        anchor("cluster", c + n * 0.03, u * 0.15, v * 0.055)
        c, u, v, n = seated(0.0, 0.885)
        anchor("screen", c + n * 0.0135, u * 0.105, v * 0.056)
        Rm = Matrix.Rotation(math.radians(-9), 3, "Y")
        anchor("mirror_rear", Vector((0, 1.36, 0.251)), Rm @ Vector((-0.105, 0, 0)), Vector((0, 0.025, 0)))
        for sd, nm in ((1, "mirror_left"), (-1, "mirror_right")):
            anchor(nm, Vector((sd * 0.98, 1.12, 0.70)), Vector((-sd * 0.09, 0, 0.02)), Vector((0, 0.055, 0)))
    print("written")


# ---------------------------------------------------------------- build
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    dashboard()
    for x in (0.088, -0.088):
        sp = surface_point(x, 0.995)
        vent("vent%+.2f" % x, sp[0] + sp[1] * 0.003, sp[1], 0.042)
    for x in (0.74, -0.74):
        sp = surface_point(x, 0.985)
        vent("vent%+.2f" % x, sp[0] + sp[1] * 0.003, sp[1], 0.042)
    stack_face()
    door(1), door(-1)
    console()
    steering_wheel()
    for sd in (1, -1):
        pillar("apillar%+d" % sd, Vector((sd * 0.80, 1.07, 0.80)), Vector((sd * 0.595, 1.46, 0.29)), Vector((-sd, -0.4, -0.6)), 0.055, 0.04, 0.045, 0.032)
        pillar("bpillar%+d" % sd, Vector((sd * 0.805, 1.10, -1.12)), Vector((sd * 0.69, 1.45, -1.12)), Vector((-sd, 0, 0)), 0.06, 0.05, 0.025, 0.02)
    roof()
    seat(D), seat(-D)
    floor()


# ---------------------------------------------------------------- preview
def preview(path):
    """A quick look from the driver's eyes (workbench), for shaping."""
    cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye"))
    bpy.context.collection.objects.link(cam)
    f = Vector((0, -math.sin(0.10), math.cos(0.10)))
    up = Vector((0, math.cos(0.10), math.sin(0.10)))
    # (the model frame as it is: the camera looks down its -z, up its y)
    R = Matrix((f.cross(up), up, -f)).transposed()
    cam.matrix_world = Matrix.Translation(EYE) @ R.to_4x4()
    cam.data.angle_y = math.radians(60)
    cam.data.sensor_fit = "VERTICAL"
    cam.data.clip_start = 0.02
    sc = bpy.context.scene
    sc.camera = cam
    sc.render.engine = "BLENDER_WORKBENCH"
    sc.render.resolution_x, sc.render.resolution_y = 1400, 900
    sh = sc.display.shading
    sh.light = "MATCAP"
    sh.studio_light = "clay_studio.exr"
    sh.color_type = "MATERIAL"
    sh.show_cavity = True
    sh.show_object_outline = False
    for i, (n, c, r, m) in enumerate(MATS):
        mt = bpy.data.materials.new(n)
        mt.diffuse_color = (*(pow(x / 255, 2.2) * 2.2 for x in c), 1)
        mt.roughness = r
    for ob, _ in PARTS:
        for i in range(len(MATS)):
            ob.data.materials.append(bpy.data.materials[MATS[i][0]])
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    build()
    if "--preview" in argv:
        preview(argv[argv.index("--preview") + 1])
    if "--export" in argv:
        export()
