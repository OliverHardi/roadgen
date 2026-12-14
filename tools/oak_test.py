"""Oak look test: an opaque-clump canopy, rendered with and without a thin
alpha fringe of leaf cards along its outer shell.

The canopy is about twenty lumpy blobs (geodesic spheres, about 180
triangles each, faces buried inside a neighbour removed), lit with normals
blended between each blob's centre and the canopy's, so the light wraps
softly over each mass instead of showing facets. A tiling leaf texture,
box-projected and opaque, suggests the leaves on the blobs. The fringe:
hexagonal cards with a leaf-cluster cut-out, only on the blobs' exposed
outer surface, so cut-out overdraw stays one layer deep over the opaque
blobs.

Run: Blender --background --factory-startup --python tools/oak_test.py -- OUTDIR
Writes OUTDIR/oak_nofringe.png, oak_fringe.png, oak_compare.png, oak.blend.
"""
import math
import os
import random
import sys

import bpy
import numpy as np
from mathutils import Vector, noise

OUT = sys.argv[sys.argv.index("--") + 1] if "--" in sys.argv else "."
os.makedirs(OUT, exist_ok=True)
rng = random.Random(7)


def s2l(c):  # sRGB -> linear
    return tuple(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c)


# ---------------------------------------------------------------- skeleton
segs = []  # (a, b, ra, rb, sides)


def branch(a, d, length, ra, rb, n, sides, wobble):
    """A bent branch of n segments from a along d; returns its tip."""
    p = Vector(a)
    d = Vector(d).normalized()
    for i in range(n):
        t0, t1 = i / n, (i + 1) / n
        dd = (d + Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-0.3, 0.6))) * wobble).normalized()
        q = p + dd * (length / n)
        segs.append((p.copy(), q.copy(), ra + (rb - ra) * t0, ra + (rb - ra) * t1, sides))
        p = q
        d = dd
    return p


def dirv(az, el):
    az, el = math.radians(az), math.radians(el)
    return Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)))


clumps = []  # (centre, radius)
# Canopy first: clump centres spread over a broad dome (an ellipsoid with a
# flattish underside), so the outline is the oak's; then limbs grow to them.
CAN = Vector((0, 0, 7.4))
RAD = Vector((6.6, 6.6, 3.6))
cand = []
for i in range(400):
    z = 1 - 2 * (i + 0.5) / 400
    a = i * math.pi * (3 - 5 ** 0.5)
    s = math.sqrt(1 - z * z)
    cand.append(Vector((math.cos(a) * s, math.sin(a) * s, z)))
rng.shuffle(cand)
for d in cand:
    if d.z < -0.55:
        continue
    zz = d.z * (0.55 if d.z < 0 else 1.0)
    c = CAN + Vector((d.x * RAD.x, d.y * RAD.y, zz * RAD.z)) * rng.uniform(0.78, 0.9)
    r = rng.uniform(1.35, 1.95)
    if all((c - c2).length > (r + r2) * 0.62 for c2, r2 in clumps):
        clumps.append((c, r))
for k in range(4):  # a few inner ones so gaps never show through
    a = k * 90 + 45
    clumps.append((CAN + dirv(a, 0) * 2.5 + Vector((0, 0, -0.8)), 1.8))

segs.append((Vector((0, 0, 0)), Vector((0, 0, 0.8)), 1.05, 0.62, 10))  # root flare
top = branch((0, 0, 0.8), (0.04, 0.02, 1), 2.4, 0.62, 0.5, 2, 10, 0.04)
# limbs: one per sector of clumps, then a twig into each clump
NL = 5
for i in range(NL):
    a0 = i * 360 / NL
    mine = [(c, r) for c, r in clumps if ((math.degrees(math.atan2(c.y, c.x)) - a0 + 180) % 360) - 180 < 180 / NL
            and ((math.degrees(math.atan2(c.y, c.x)) - a0 + 180) % 360) - 180 >= -180 / NL]
    if not mine:
        continue
    cen = sum((c for c, _ in mine), Vector()) / len(mine)
    start = top - Vector((0, 0, rng.uniform(0, 0.7)))
    goal = start + (cen - start) * 0.6
    tip = branch(start, goal - start, (goal - start).length, 0.34, 0.16, 3, 6, 0.18)
    for c, r in mine:
        if (c - tip).length > 1.0 and c.z > tip.z - 1.5:
            branch(tip, c - tip, (c - tip).length - r * 0.4, 0.13, 0.05, 2, 5, 0.25)

C = sum((c for c, _ in clumps), Vector()) / len(clumps)

# ---------------------------------------------------------------- meshes


def tube_mesh():
    verts, faces = [], []
    for a, b, ra, rb, n in segs:
        ax = (b - a).normalized()
        u = ax.cross(Vector((0, 0, 1)) if abs(ax.z) < 0.9 else Vector((1, 0, 0))).normalized()
        v = ax.cross(u)
        base = len(verts)
        for p, r in ((a, ra), (b, rb)):
            for k in range(n):
                ang = 2 * math.pi * k / n
                rr = r * (1 + (0.35 * abs(math.sin(ang * 3)) if r > 0.9 else 0))  # flare lobes
                verts.append(p + (u * math.cos(ang) + v * math.sin(ang)) * rr)
        for k in range(n):
            k1 = (k + 1) % n
            faces.append((base + k, base + k1, base + n + k1))
            faces.append((base + k, base + n + k1, base + n + k))
    return verts, faces


def geodesic(freq):
    """Unit icosahedron with each face cut into freq^2 triangles."""
    t = (1 + 5 ** 0.5) / 2
    iv = [Vector(p).normalized() for p in [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                                            (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]]
    ifc = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6),
           (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10),
           (8, 6, 7), (9, 8, 1)]
    verts, index, faces = [], {}, []

    def vid(p):
        key = tuple(round(c, 5) for c in p)
        if key not in index:
            index[key] = len(verts)
            verts.append(p)
        return index[key]

    for a, b, c in ifc:
        A, B, Cc = iv[a], iv[b], iv[c]
        grid = {}
        for i in range(freq + 1):
            for j in range(freq + 1 - i):
                p = (A * (freq - i - j) + B * i + Cc * j) / freq
                grid[i, j] = vid(p.normalized())
        for i in range(freq):
            for j in range(freq - i):
                faces.append((grid[i, j], grid[i + 1, j], grid[i, j + 1]))
                if i + j < freq - 1:
                    faces.append((grid[i + 1, j], grid[i + 1, j + 1], grid[i, j + 1]))
    return verts, faces


def blend_normal(p, c):
    nc = (p - c).normalized()
    ncan = (p - C).normalized()
    return (nc * 0.55 + ncan * 0.45).normalized()


def shade(p, c, r):
    """Painted light: each clump lit on top, dark under; the canopy darker
    inside and low. An RGB multiplier: warm on light, cool in shade."""
    h = max(0.0, min(1.0, (p.z - (C.z - 3.5)) / 7))
    q = p - CAN
    out = math.sqrt((q.x / RAD.x) ** 2 + (q.y / RAD.y) ** 2 + (q.z / RAD.z) ** 2)
    under = (p - c).normalized().z
    s = 0.25 + 0.3 * h + 0.3 * max(0.0, min(1.0, (out - 0.6) / 0.5)) + 0.3 * (0.5 + 0.5 * under)
    s = max(0.2, min(1.15, s))
    t = max(0.0, min(1.0, (s - 0.2) / 0.95))
    return (s * (0.85 + 0.25 * t), s * (0.92 + 0.12 * t), s * (1.15 - 0.45 * t))


def clump_mesh():
    gv, gf = geodesic(3)
    verts, norms, cols, faces = [], [], [], []
    for ci, (c, r) in enumerate(clumps):
        base = len(verts)
        local = []
        for d in gv:
            n = noise.noise(d * 1.6 + Vector((ci * 3.1, 0, 0)))
            n2 = noise.noise(d * 4.0 + Vector((0, ci * 1.7, 0)))
            rr = r * (1 + 0.16 * n + 0.07 * n2)
            p = c + Vector((d.x, d.y, d.z * (0.8 if d.z < 0 else 0.95))) * rr  # flatter underside
            local.append(p)
        for p in local:
            verts.append(p)
            norms.append(blend_normal(p, c))
            cols.append(shade(p, c, r))
        for f in gf:
            ps = [local[i] for i in f]
            buried = False
            for cj, (c2, r2) in enumerate(clumps):
                if cj != ci and all((q - c2).length < r2 * 0.82 for q in ps):
                    buried = True
                    break
            if not buried:
                faces.append(tuple(base + i for i in f))
    return verts, norms, cols, faces


def fringe_mesh():
    """Hexagon leaf cards on the blobs' exposed outward surface."""
    verts, norms, cols, uvs, faces = [], [], [], [], []
    m = 30
    dirs = []
    for i in range(m):  # fibonacci sphere
        z = 1 - 2 * (i + 0.5) / m
        a = i * math.pi * (3 - 5 ** 0.5)
        s = math.sqrt(1 - z * z)
        dirs.append(Vector((math.cos(a) * s, math.sin(a) * s, z)))
    for ci, (c, r) in enumerate(clumps):
        for d in dirs:
            d = (d + Vector((rng.uniform(-.2, .2), rng.uniform(-.2, .2), rng.uniform(-.2, .2)))).normalized()
            p = c + d * r * 1.02
            if d.dot((p - C).normalized()) < 0.15 or d.z < -0.6:
                continue
            if any(cj != ci and (p - c2).length < r2 * 1.0 for cj, (c2, r2) in enumerate(clumps)):
                continue
            tang = d.cross(Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1)))).normalized()
            nrm = (d * 0.55 + tang * 0.85).normalized()  # tilted: half the card stands proud of the blob
            u = nrm.cross(Vector((0, 0, 1)) if abs(nrm.z) < 0.9 else Vector((1, 0, 0))).normalized()
            v = nrm.cross(u)
            rot = rng.uniform(0, 2 * math.pi)
            u, v = u * math.cos(rot) + v * math.sin(rot), v * math.cos(rot) - u * math.sin(rot)
            size = rng.uniform(0.75, 1.0)
            base = len(verts)
            for k in range(6):
                ang = 2 * math.pi * k / 6
                q = p + (u * math.cos(ang) + v * math.sin(ang)) * size
                verts.append(q)
                norms.append(blend_normal(q, c))
                cols.append(shade(q, c, r))
                uvs.append((0.5 + 0.5 * math.cos(ang), 0.5 + 0.5 * math.sin(ang)))
            faces += [(base, base + 1, base + 2), (base, base + 2, base + 3), (base, base + 3, base + 5),
                      (base + 3, base + 4, base + 5)]
    return verts, norms, cols, uvs, faces


# ---------------------------------------------------------------- textures
LEAF_COLS = [(0.42, 0.56, 0.18), (0.52, 0.66, 0.22), (0.34, 0.48, 0.16), (0.60, 0.72, 0.30), (0.28, 0.42, 0.15)]


def draw_leaf(img, hgt, alpha, cx, cy, ang, L, W, col, layer, wrap):
    S = img.shape[0]
    half = int(L * 0.6) + 2
    xs = np.arange(int(cx) - half, int(cx) + half)
    ys = np.arange(int(cy) - half, int(cy) + half)
    if not wrap:
        xs = xs[(xs >= 0) & (xs < S)]
        ys = ys[(ys >= 0) & (ys < S)]
    X, Y = np.meshgrid(xs, ys)
    dx, dy = X - cx, Y - cy
    ca, sa = math.cos(ang), math.sin(ang)
    u = (dx * ca + dy * sa) / L + 0.5  # 0 stem .. 1 tip
    v = (-dx * sa + dy * ca) / W
    uc = np.clip(u, 0, 1)
    w = np.sqrt(np.sin(np.pi * uc ** 0.85)) * (0.72 + 0.28 * np.abs(np.cos(np.pi * 3.5 * uc)))
    mask = (u > 0) & (u < 1) & (np.abs(v) < 0.5 * w)
    if not mask.any():
        return
    shadeL = (0.82 + 0.25 * uc) * (1 - 0.18 * (np.abs(v) < 0.03))  # brighter tip, dark midrib
    yi, xi = Y[mask] % S, X[mask] % S
    c = np.array(col)[None, :] * shadeL[mask][:, None]
    img[yi, xi, :3] = c
    hgt[yi, xi] = layer + 0.3 * (1 - (2 * v[mask] / np.maximum(w[mask], 1e-3)) ** 2)
    alpha[yi, xi] = 1


def leaf_tile(S=512, n=260):
    img = np.zeros((S, S, 4), np.float32)
    img[..., :3] = np.array(LEAF_COLS[4]) * 0.6
    img[..., 3] = 1
    hgt = np.zeros((S, S), np.float32)
    al = np.zeros((S, S), np.float32)
    for i in range(n):
        layer = i / n
        col = np.array(rng.choice(LEAF_COLS)) * (0.78 + 0.3 * layer)
        draw_leaf(img, hgt, al, rng.uniform(0, S), rng.uniform(0, S), rng.uniform(0, 2 * math.pi),
                  rng.uniform(55, 85), rng.uniform(30, 44), col, layer, True)
    return img, hgt


def leaf_sprite(S=256, n=34):
    img = np.zeros((S, S, 4), np.float32)
    hgt = np.zeros((S, S), np.float32)
    al = np.zeros((S, S), np.float32)
    for i in range(n):
        layer = i / n
        rad = S * 0.30 * math.sqrt(rng.random())
        a = rng.uniform(0, 2 * math.pi)
        cx, cy = S / 2 + math.cos(a) * rad, S / 2 + math.sin(a) * rad
        L = rng.uniform(60, 84)
        col = np.array(rng.choice(LEAF_COLS)) * (0.65 + 0.45 * layer)
        # leaves point outward from the cluster centre, stem inward
        draw_leaf(img, hgt, al, cx, cy, a + rng.uniform(-0.5, 0.5), L, L * 0.52, col, layer, False)
    img[..., 3] = al
    return img, hgt


def to_image(name, arr, non_color=False):
    S = arr.shape[0]
    im = bpy.data.images.new(name, S, S, alpha=True)
    if arr.ndim == 2:
        a = np.ones((S, S, 4), np.float32)
        a[..., 0] = a[..., 1] = a[..., 2] = arr
        arr = a
    im.pixels.foreach_set(np.flipud(arr).ravel())
    if non_color:
        im.colorspace_settings.name = "Non-Color"
    im.pack()
    return im


# ---------------------------------------------------------------- scene
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def make_obj(name, verts, faces, norms=None, cols=None, uvs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()
    me.shade_smooth()
    if cols is not None:
        ca = me.color_attributes.new("shade", "FLOAT_COLOR", "POINT")
        for i, s in enumerate(cols):
            ca.data[i].color = (*s, 1)
    if uvs is not None:
        uv = me.uv_layers.new(name="uv")
        for poly in me.polygons:
            for li in poly.loop_indices:
                uv.data[li].uv = uvs[me.loops[li].vertex_index]
    if norms is not None:
        me.normals_split_custom_set_from_vertices([tuple(n) for n in norms])
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    return ob


def node_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links


tile_img, tile_h = leaf_tile()
spr_img, spr_h = leaf_sprite()
TILE = to_image("leaf_tile", tile_img)
TILEH = to_image("leaf_tile_h", tile_h / max(tile_h.max(), 1e-3), True)
SPR = to_image("leaf_sprite", spr_img)
SPRH = to_image("leaf_sprite_h", spr_h / max(spr_h.max(), 1e-3), True)


def leaf_material(name, img, himg, box):
    m, N, Lk = node_mat(name)
    bsdf = N["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.75
    tex = N.new("ShaderNodeTexImage")
    tex.image = img
    htex = N.new("ShaderNodeTexImage")
    htex.image = himg
    if box:
        tc = N.new("ShaderNodeTexCoord")
        mp = N.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (0.32, 0.32, 0.32)
        Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
        for t in (tex, htex):
            t.projection = "BOX"
            t.projection_blend = 0.35
            Lk.new(mp.outputs["Vector"], t.inputs["Vector"])
    vc = N.new("ShaderNodeVertexColor")
    vc.layer_name = "shade"
    mul = N.new("ShaderNodeMix")
    mul.data_type = "RGBA"
    mul.blend_type = "MULTIPLY"
    mul.inputs["Factor"].default_value = 1
    Lk.new(tex.outputs["Color"], mul.inputs["A"])
    Lk.new(vc.outputs["Color"], mul.inputs["B"])
    Lk.new(mul.outputs["Result"], bsdf.inputs["Base Color"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    bump.inputs["Distance"].default_value = 0.05
    Lk.new(htex.outputs["Color"], bump.inputs["Height"])
    Lk.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if not box:
        gt = N.new("ShaderNodeMath")
        gt.operation = "GREATER_THAN"
        gt.inputs[1].default_value = 0.5
        Lk.new(tex.outputs["Alpha"], gt.inputs[0])
        Lk.new(gt.outputs["Value"], bsdf.inputs["Alpha"])
    return m


def bark_material():
    m, N, Lk = node_mat("bark")
    bsdf = N["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = 0.9
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 6
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (3, 3, 0.6)
    Lk.new(tc.outputs["Object"], mp.inputs["Vector"])
    Lk.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*s2l((0.25, 0.17, 0.11)), 1)
    ramp.color_ramp.elements[1].color = (*s2l((0.45, 0.33, 0.22)), 1)
    Lk.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    Lk.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.5
    Lk.new(nz.outputs["Fac"], bump.inputs["Height"])
    Lk.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return m


tv, tf = tube_mesh()
trunk = make_obj("trunk", tv, tf)
trunk.data.materials.append(bark_material())
cv, cn, cc, cf = clump_mesh()
canopy = make_obj("canopy", cv, cf, cn, cc)
canopy.data.materials.append(leaf_material("leaves", TILE, TILEH, True))
fv, fn, fc, fu, ff = fringe_mesh()
fringe = make_obj("fringe", fv, ff, fn, fc, fu)
fringe.data.materials.append(leaf_material("fringe", SPR, SPRH, False))

# ground
bpy.ops.mesh.primitive_circle_add(vertices=48, radius=9, fill_type="NGON")
g = bpy.context.object
gm, N, Lk = node_mat("ground")
N["Principled BSDF"].inputs["Base Color"].default_value = (*s2l((0.45, 0.55, 0.25)), 1)
g.data.materials.append(gm)

sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
sun.data.energy = 3.5
sun.data.angle = math.radians(3)
sun.rotation_euler = (math.radians(45), 0, math.radians(-35))
sc.collection.objects.link(sun)
sc.world = bpy.data.worlds.new("w")
sc.world.use_nodes = True
sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (*s2l((0.80, 0.84, 0.88)), 1)
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.9

cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
cam.data.lens = 50
sc.collection.objects.link(cam)
sc.camera = cam
cam.location = Vector((0, -34, 4.5))
cam.rotation_euler = (Vector((0, 0, 5.6)) - cam.location).to_track_quat("-Z", "Y").to_euler()

sc.render.engine = "BLENDER_EEVEE"
sc.render.resolution_x, sc.render.resolution_y = 900, 900
sc.eevee.taa_render_samples = 32
sc.view_settings.view_transform = "Standard"


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


print("TRIS trunk %d canopy %d fringe %d (cards %d) clumps %d" % (tris(trunk), tris(canopy), tris(fringe),
                                                                  len(ff) // 4, len(clumps)))

shots = []
for name, show in (("oak_nofringe", False), ("oak_fringe", True)):
    fringe.hide_render = not show
    sc.render.filepath = os.path.join(OUT, name + ".png")
    bpy.ops.render.render(write_still=True)
    shots.append(sc.render.filepath)

# side-by-side
ims = [bpy.data.images.load(p) for p in shots]
arrs = [np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], 4) for im in ims]
both = np.concatenate(arrs, axis=1)
out = bpy.data.images.new("cmp", both.shape[1], both.shape[0], alpha=True)
out.pixels.foreach_set(both.ravel())
out.filepath_raw = os.path.join(OUT, "oak_compare.png")
out.file_format = "PNG"
out.save()
bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "oak.blend"))
