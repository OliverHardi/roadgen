#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in float vHeight;
layout(location = 3) in float vForest;  // how wooded (hill country), 0..1
layout(location = 4) in float vWater;   // the water surface here
layout(location = 5) in vec2 vWorld;    // world position modulo 4096 m
layout(location = 6) in vec2 vCanopy;   // the canopy: woods' cover (the mesh's: coarse), its rise (0..1)
layout(location = 7) in vec3 vNodeUV;   // position across the node, its tile's layer
layout(location = 8) in float vMorph;   // how far into its morph to the coarser level (0..1)
// params: fog density, water level, wireframe, portal count. Portals: per
// tunnel mouth, (face centre - camera xy, crown - camera z, half width) and
// (direction into the tunnel, the vault's rise, its walls' height) and
// (the road's grade into it, its bank: rise per m to the left, -, -).
// ground: textures on (0 / 1), repeat near the camera (m), growing from (m), normal strength;
// groundMore: the grass texture's mean colour (rgb), the repeat's growth rate (doublings per doubling of distance).
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; vec4 uGround; vec4 uGroundMore; vec4 uWind; vec4 uWindMore; vec4 uGrassMul; vec4 uCamMod; vec4 uCanopyCol; vec4 uCanopyMore; };
// uCanopyCol: the canopy's colour (the trees' slices' mean); uCanopyMore: crown size (m), crown contrast
// uGrassMul: the grass's overall colour multiplier (rgb; the tufts take it too)
// uWind: direction (xy), strength, time x speed; uWindMore: ground bend, out to (m), -, -
// (NO_PORTALS: the variant for nodes with no tunnel opening, without the
// discard, so the GPU can still skip pixels hidden behind others.)
layout(set = 2, binding = 0) uniform sampler2D uGrassDiff;   // grass ground: colour (anisotropic)
layout(set = 2, binding = 1) uniform sampler2D uGrassPlain;  // ... the same, plain trilinear (for the brightness variation)
layout(set = 2, binding = 3) uniform sampler2DArray uCover;  // the woods' cover for trees, fine (128^2 a tile), for the canopy's colour
layout(set = 2, binding = 2) uniform sampler2D uGrassNrm;    // ... and normals (tangent space, OpenGL convention: +y up the image; trilinear)
layout(set = 2, binding = 4) uniform sampler2DArray uSlope;  // the ground's slope (dz/dx, dz/dy) per height sample, per tile (linear)
layout(location = 0) out vec4 frag;

vec3 ramp(float h) {
    const float H[7] = float[](0.0, 150.0, 400.0, 800.0, 1300.0, 1800.0, 2300.0);
    const vec3 C[7] = vec3[](vec3(104, 148, 88), vec3(128, 164, 94), vec3(168, 174, 116), vec3(166, 142, 102),
                             vec3(140, 122, 106), vec3(162, 157, 152), vec3(240, 240, 240));
    if (h <= H[0]) return C[0] / 255.0;
    for (int i = 1; i < 7; ++i)
        if (h <= H[i]) return mix(C[i - 1], C[i], (h - H[i - 1]) / (H[i] - H[i - 1])) / 255.0;
    return C[6] / 255.0;
}

// A ground texture sampled with its repeat growing with distance: from
// uGround.z out, the repeat doubles every 1 / rate doublings of distance,
// blending between the two nearest powers of two (all divide 4096 m, so no
// seam where the camera's offset wraps). Gradients come from the world
// position's own derivatives (not the scaled UV's), so no seam where the
// level changes either. Near: the plain repeat (uGround.y).
struct Scale { float s0, s1, f; vec2 dx, dy; };
Scale groundScale(float dist) {
    float lvl = max(0.0, log2(max(dist, 1.0) / uGround.z)) * uGroundMore.w;
    Scale sc;
    sc.f = fract(lvl);
    sc.s0 = uGround.y * exp2(floor(lvl));
    sc.s1 = sc.s0 * 2.0;
    sc.dx = dFdx(vWorld), sc.dy = dFdy(vWorld);
    return sc;
}
// Value noise and the grass cover's broken-up edge, as scatter.comp has
// them (so the tufts grow where the ground is grass).
float hash(vec2 c, float period) {
    c = mod(c, period);
    return fract(sin(dot(c, vec2(127.1, 311.7))) * 43758.5453) * 2.0 - 1.0;
}
float vnoise(vec2 p, float cell) {
    vec2 q = p / cell, c = floor(q), f = q - c;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float period = 4096.0 / cell;
    float a = hash(c, period), b = hash(c + vec2(1, 0), period), d = hash(c + vec2(0, 1), period), e = hash(c + vec2(1, 1), period);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}
float grassEdge(float c, vec2 w) {
    if (c <= 0.0) return 0.0;
    float n = 0.6 * vnoise(w + vec2(211.0, 37.0), 3.0) + 0.4 * vnoise(w + vec2(59.0, 401.0), 1.2);
    return smoothstep(0.0, 1.0, c * 1.3 - 0.15 + 0.3 * n) * smoothstep(0.0, 0.08, c);
}

vec4 groundSample(sampler2D t, Scale sc, vec2 offset) {
    vec2 w = vec2(vWorld.x, -vWorld.y), gx = vec2(sc.dx.x, -sc.dx.y), gy = vec2(sc.dy.x, -sc.dy.y);  // (v up the image is +y)
    vec4 a = textureGrad(t, w / sc.s0 + offset, gx / sc.s0, gy / sc.s0);
    vec4 b = textureGrad(t, w / sc.s1 + offset, gx / sc.s1, gy / sc.s1);
    return mix(a, b, sc.f);
}

void main() {
#ifndef NO_PORTALS
    // A tunnel's opening: no ground in front of its face or just inside,
    // below its roof (the headwall and the tube cover the cut's edges).
    int np = int(uParams.w);
    for (int i = 0; i < np; ++i) {
        vec4 a = uPortal[3 * i], b = uPortal[3 * i + 1], g = uPortal[3 * i + 2];
        vec2 d = vRel.xy - a.xy;
        float along = dot(d, b.xy), latS = dot(d, vec2(-b.y, b.x)), lat = abs(latS);
        if (along < -6.0 || along > 25.0 || lat > a.w) continue;
        // Under the vault (crown a.z, rise b.z over walls b.w high) ...
        // (Following the road's grade and bank: g.x per m in, g.y per m to the left.)
        float x = min(1.0, lat / a.w), slope = g.x * max(along, 0.0) + g.y * latS;
        float ceil = a.z + slope - b.z * (1.0 - sqrt(max(0.0, 1.0 - x * x)));
        // ... and, in front of the face (where the hillside's last grid
        // cell slopes down across the opening), above the road only.
        // (Over the carriageway, which hides what's below, down to just under it.)
        float floorZ = along < 0.0 ? a.z + g.x * along + g.y * latS - b.z - b.w + (lat < a.w - 1.2 ? -1.2 : 0.2) : -1e9;
        if (vRel.z < ceil && vRel.z > floorZ) discard;
    }
#endif
    // The normal per pixel: the slope at the height samples, blended
    // across them (not along the mesh's triangles, whose diagonals show on
    // steep or suddenly changing ground); the mesh's own where the node
    // morphs into the coarser level (so the levels still meet).
    vec2 slopeUV = (vNodeUV.xy * 32.0 + 2.5) / 37.0;  // (32 cells a node, a 2-sample border, 37 samples a tile)
    vec2 sl = texture(uSlope, vec3(slopeUV, vNodeUV.z)).xy;
    vec3 n = normalize(mix(normalize(vNormal), normalize(vec3(-sl, 1.0)), 1.0 - vMorph));
    vec3 nl = n;  // the normal the light sees
    float dist = length(vRel);
    // The ground as layered materials, each with its own colour: a texture
    // where it has one, else a placeholder colour. Each layer covers what's
    // under it by its weight; only that layer's colour changes when it
    // gets a texture.
    //   land:  the height palette (placeholder for dry ground, scree, snow)
    //   grass: lowland, not steep, clear of the water's edge (texture)
    //   woods: hill country under trees, any height up to the tree line:
    //          the grass texture for its floor too (the trees will stand on it)
    //   rock:  steep slopes
    //   beds:  sand to silt under lakes and the sea
    vec3 c = ramp(vHeight) * 0.85;
    float flat_ = 1.0 - smoothstep(0.30, 0.50, 1.0 - n.z);
    float clear = smoothstep(0.1, 0.6, vHeight - vWater);  // (clear of the water's edge)
    float wGrass = flat_ * (1.0 - smoothstep(300.0, 700.0, vHeight)) * clear;
    float trees = vForest * (1.0 - smoothstep(1300.0, 1900.0, vHeight));
    float wWoods = trees * flat_ * clear;
    if (wGrass > 0.0 || wWoods > 0.0) {
        vec3 g = c;  // (placeholder: the palette's green)
        vec3 gn = n;
        if (uGround.x > 0.5) {
            Scale sc = groundScale(dist);
            g = groundSample(uGrassDiff, sc, vec2(0.0)).rgb;
            // Its brightness varied by one sample of the texture itself, 64
            // times the near repeat (a fixed size, so it doesn't swim), so
            // the repeat doesn't show.
            vec2 vw = vec2(vWorld.x, -vWorld.y) / (uGround.y * 64.0) + vec2(0.37, 0.71);
            float v = dot(texture(uGrassPlain, vw).rgb, vec3(1.0)) / max(dot(uGroundMore.rgb, vec3(1.0)), 1e-3);
            g *= mix(1.0, v, 0.6);
            // The normal map, fading out by 150 m (not sampled beyond).
            float nf = uGround.w * (1.0 - smoothstep(100.0, 150.0, dist));
            if (nf > 0.0) {
                vec3 tn = groundSample(uGrassNrm, sc, vec2(0.0)).xyz * 2.0 - 1.0;
                tn.xy *= nf;
                vec3 T = normalize(vec3(1.0, 0.0, 0.0) - n * n.x), B = cross(n, T);
                gn = normalize(T * tn.x + B * tn.y + n * max(tn.z, 0.05));
            }
        } else {
            g = mix(g, vec3(0.20, 0.33, 0.17), wWoods / max(wGrass + wWoods, 1e-3));  // (no textures: the woods' placeholder)
        }
        // Wind: the same gusts as bend the tufts (grass.comp) tilt the
        // ground's normal toward the wind, out to a radius.
        float wr = uWindMore.x * uWind.z * (1.0 - smoothstep(0.7 * uWindMore.y, uWindMore.y, dist));
        if (wr > 0.0) {
            vec2 wd = uWind.xy, ww = vWorld;
            float t = uWind.w;
            float gust = 0.5 + 0.5 * sin(dot(ww, wd) * 0.09 - t * 1.7 + 1.3 * sin(dot(ww, vec2(-wd.y, wd.x)) * 0.05 + t * 0.3));
            gust *= gust;
            gn = normalize(gn + vec3(wd * (0.25 + 0.75 * gust) * wr, 0.0));
        }
        float w = grassEdge(max(wGrass, wWoods), vWorld);
        c = mix(c, g * uGrassMul.rgb, w);
        nl = normalize(mix(n, gn, w));
    }
    // The canopy (past the trees): the woods seen from afar, crowns about
    // crownSize across, each a lit dome with dark gaps between, its edge
    // broken up by noise; the pattern fades to its mean as a pixel covers
    // several crowns.
    float wCanopy = 0.0;
    if (vCanopy.y > 0.0) {
        float cov = texture(uCover, vec3(vNodeUV.xy, floor(vNodeUV.z + 0.5))).r;  // (per pixel: the mesh is far coarser)
        float edge = smoothstep(0.25, 0.6, cov + 0.16 * vnoise(vWorld + vec2(91.0, 17.0), 32.0) + 0.08 * vnoise(vWorld, 8.0));
        wCanopy = edge * vCanopy.y;
    }
    if (wCanopy > 0.0) {
        float cs = 4096.0 / max(1.0, floor(4096.0 / uCanopyMore.x + 0.5));  // (divides 4096: no seam where vWorld wraps)
        vec2 q = vWorld / cs, ci = floor(q), f = q - ci;
        float best = 9.0, bh = 0.0;
        vec2 bo = vec2(0.0);
        for (int dy = -1; dy <= 1; ++dy)
            for (int dx = -1; dx <= 1; ++dx) {
                vec2 cc = ci + vec2(dx, dy);
                float h1 = hash(cc, 4096.0 / cs) * 0.5 + 0.5, h2 = hash(cc + vec2(17.0, 5.0), 4096.0 / cs) * 0.5 + 0.5;
                vec2 o = vec2(dx, dy) + vec2(0.2 + 0.6 * h1, 0.2 + 0.6 * h2) - f;
                float dd = dot(o, o);
                if (dd < best) best = dd, bh = h1, bo = o;
            }
        float r = 0.55 + 0.25 * bh;
        float t = sqrt(best) / r;
        float dome = sqrt(max(0.0, 1.0 - t * t));
        vec3 cn = normalize(vec3(-bo / r, max(dome, 0.2)));
        float lit = max(dot(cn, normalize(uSun.xyz)), 0.0);
        float crown = t < 1.0 ? mix(0.55, 1.15, lit) * (0.85 + 0.3 * bh) : 0.3;
        float fp = length(fwidth(vWorld)) / cs;
        float detail = 1.0 - smoothstep(0.3, 0.9, fp);
        float shade = mix(1.0, crown / 0.78, uCanopyMore.y * detail);
        shade *= 1.0 + 0.12 * vnoise(vWorld + vec2(5.0, 300.0), 128.0);
        c = mix(c, uCanopyCol.rgb * shade, wCanopy);
        nl = normalize(mix(nl, normalize(n + vec3(0.0, 0.0, 1.0)), wCanopy));
    }
    float wRock = smoothstep(0.45, 0.75, 1.0 - n.z) * (1.0 - wCanopy);  // steep
    c = mix(c, vec3(0.42, 0.40, 0.37), wRock);
    nl = normalize(mix(nl, n, wRock));
    // Lake and sea beds (under the water pass): sand at the shore, silt deeper.
    if (vHeight < vWater) {
        float depth = clamp((vWater - vHeight) / 30.0, 0.0, 1.0);
        c = mix(vec3(0.62, 0.58, 0.44), vec3(0.36, 0.34, 0.28), depth);
    }
    float diff = max(dot(nl, normalize(uSun.xyz)), 0.0);
    c *= 0.38 + 0.72 * diff;
    if (uParams.z > 0.5) c = c * 0.55 + 0.25;  // wireframe: lighter lines against the sky
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(c, uFogColor.rgb, f), 1.0);
}
