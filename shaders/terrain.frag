#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in float vHeight;
layout(location = 3) in float vForest;  // how wooded (hill country), 0..1
layout(location = 4) in float vWater;   // the water surface here
layout(location = 5) in vec2 vWorld;    // world position modulo 4096 m
layout(location = 6) in vec2 vCanopy;   // the canopy: woods' cover (the mesh's: coarse), its rise (0..1)
layout(location = 7) in vec3 vNodeUV;   // position across the node, its tile's layer
layout(location = 8) in float vMorph;
layout(location = 10) flat in float vMask;  // its tile has a grass mask (the road clearing: the gravel)
layout(location = 9) in float vBank;    // how high over the water nearby (m)   // how far into its morph to the coarser level (0..1)
// params: fog density, water level, wireframe, portal count. Portals: per
// tunnel mouth, (face centre - camera xy, crown - camera z, half width) and
// (direction into the tunnel, the vault's rise, its walls' height) and
// (the road's grade into it, its bank: rise per m to the left, -, -).
// ground: textures on (0 / 1), repeat near the camera (m), growing from (m), normal strength;
// groundMore: the grass texture's mean colour (rgb), the repeat's growth rate (doublings per doubling of distance).
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; vec4 uGround; vec4 uGroundMore; vec4 uWind; vec4 uWindMore; vec4 uGrassMul; vec4 uCamMod; vec4 uCanopyCol; vec4 uCanopyMore; vec4 uSurf[7]; vec4 uSurfMore; };
// uSurf: asphalt, gravel, rock, forest floor, concrete (board, flat, brushed): their textures' means (rgb), repeats (m; 0: off): road.frag; here the
// gravel by the roads, the rock on steep slopes and the woods' floor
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
layout(set = 2, binding = 5) uniform sampler2D uCanopyTex;   // the woods from above, tiling (view3d.cpp: makeCanopyTexture): colour multiplier, halved
layout(set = 2, binding = 9) uniform sampler2DArray uMask;    // level-0 tiles' grass masks (scatter.cpp): g, how clear of the roads (0.5 m texels)
layout(set = 2, binding = 6) uniform sampler2D uCanopyNrm;   // ... its normals (world: x, y up the tile)
layout(set = 2, binding = 10) uniform sampler2D uGravelDiff;  // the roads' gravel (road.frag's): colour, normals
layout(set = 2, binding = 11) uniform sampler2D uGravelNrm;
layout(set = 2, binding = 12) uniform sampler2D uRockDiff;    // rock on steep slopes: colour, normals (projected from the side)
layout(set = 2, binding = 13) uniform sampler2D uRockNrm;
layout(set = 2, binding = 14) uniform sampler2D uForestDiff;  // the woods' floor: colour, normals (the grass's repeat)
layout(set = 2, binding = 15) uniform sampler2D uForestNrm;
layout(location = 0) out vec4 frag;
layout(location = 1) out vec2 fragDist;  // how far (m): the water's reflections and refraction read it (view3d.cpp); the share of
                                          // the pixel the sky's light makes, times how much AO it takes (ssao.cpp)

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
// (an integer hash, not fract(sin()): far cheaper, and the same on every GPU; -1..1)
float hash(vec2 c, float period) {
    uvec2 u = uvec2(mod(c, period));
    uint h = u.x * 1597334673u ^ u.y * 3812015801u;
    h = (h ^ (h >> 16)) * 0x7feb352du;
    h = (h ^ (h >> 15)) * 0x846ca68bu;
    h ^= h >> 16;
    return float(h >> 8) * (2.0 / 16777215.0) - 1.0;
}
float vnoise(vec2 p, float cell) {
    vec2 q = p / cell, c = floor(q), f = q - c;
    vec2 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float period = 4096.0 / cell;
    float a = hash(c, period), b = hash(c + vec2(1, 0), period), d = hash(c + vec2(0, 1), period), e = hash(c + vec2(1, 1), period);
    return mix(mix(a, b, u.x), mix(d, e, u.x), u.y);
}
// The grass's share by the water (1 clear of it): it starts a varying
// height over the surface, 0.15 to 0.85 m in patches, so the bank shows
// dirt and sand between tongues of grass, not a cut along the waterline.
// (The same in terrain.frag and scatter.comp.)
float bank(float dh, vec2 w) {
    float n = 0.65 * vnoise(w + vec2(733.0, 191.0), 11.0) + 0.35 * vnoise(w + vec2(97.0, 613.0), 4.0);
    float reach = 0.5 + 0.35 * n;
    return smoothstep(0.4 * reach, reach + 0.2, dh);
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

// The sky's light (sky.cpp; 1 at the reference sun) and the fog toward the sun.
layout(set = 3, binding = 1) uniform SkyU { vec4 uSunCol; vec4 uAmbCol; vec4 uFogSun; mat4 uShadowM[3]; vec4 uShadowTexel; vec4 uShadowOn; vec4 uCloudSh; vec4 uJit;
                                       mat4 uHeadM[2]; vec4 uHeadPos[2]; vec4 uHeadF; vec4 uHeadR; vec4 uHeadCol; vec4 uHeadBeam; vec4 uHeadMap; vec4 uOthPos[6]; vec4 uOthDir[6]; };  // (the headlights: headlights.glsl)
// The sun's shadows (shadows.cpp: three cascades, camera-relative; texel
// sizes (m) and the fade's start; on, out to (m), filter width (uv), strength).
// The point is moved off its surface (along its normal and toward the sun) by
// a texel or so first, so a surface doesn't shadow itself.
layout(set = 2, binding = 7) uniform sampler2DArrayShadow uShadowMap;
// The clouds' shadow (sky.cpp): what of the sunlight gets through the
// cumulus over the point, from a map of it laid on the clouds' base round
// the camera (the sun's ray from the point up to the base finds its texel).
// uCloudSh: the base over the camera (m), strength (0: none), the camera from the map's middle (in its sizes).
layout(set = 2, binding = 8) uniform sampler2D uCloudShadow;
float cloudAt(vec3 rel) {
    if (uCloudSh.y <= 0.0 || rel.z > uCloudSh.x) return 1.0;
    vec3 L = normalize(uSun.xyz);
    vec2 q = (rel.xy + L.xy * ((uCloudSh.x - rel.z) / max(L.z, 0.03))) * (1.0 / 120000.0) + uCloudSh.zw;  // (the map: 120 km across)
    float edge = 1.0 - smoothstep(0.4, 0.5, max(abs(q.x), abs(q.y)));
    return mix(1.0, texture(uCloudShadow, q + 0.5).r, uCloudSh.y * edge);
}
float shadowMapAt(vec3 rel, vec3 n);
float shadowAt(vec3 rel, vec3 n) { return shadowMapAt(rel, n) * cloudAt(rel); }
float shadowMapAt(vec3 rel, vec3 n) {
    if (uShadowOn.x < 0.5) return 1.0;
    float d = length(rel);
    if (d >= uShadowOn.y) return 1.0;
    vec3 L = normalize(uSun.xyz);
    for (int k = 0; k < 3; ++k) {
        float tx = uShadowTexel[k];
        vec4 c = uShadowM[k] * vec4(rel + n * (1.5 * tx) + L * (0.5 * tx), 1.0);
        // (Inside its square and its depth too: from high up a near cascade hangs in the air, and
        // the ground in its square lies past its far side, which would read as all in shadow.)
        if (max(abs(c.x), abs(c.y)) < 0.98 && c.z < 1.0) {
            vec2 uv = vec2(0.5 + 0.5 * c.x, 0.5 - 0.5 * c.y);
            float o = 0.5 * uShadowOn.z;
            float s;
            if (uJit.x > 0.5) {  // (TAA blends it: one look, turned a pixel and a frame on, as far out as the four's)
                float a = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * uJit.y, vec2(0.06711056, 0.00583715))));
                s = 4.0 * texture(uShadowMap, vec4(uv + o * 1.4142 * vec2(cos(a), sin(a)), float(k), c.z));
            } else
                s = texture(uShadowMap, vec4(uv + vec2(-o, -o), float(k), c.z)) + texture(uShadowMap, vec4(uv + vec2(o, -o), float(k), c.z)) +
                    texture(uShadowMap, vec4(uv + vec2(-o, o), float(k), c.z)) + texture(uShadowMap, vec4(uv + vec2(o, o), float(k), c.z));
            s = mix(0.25 * s, 1.0, smoothstep(uShadowTexel.w, uShadowOn.y, d));
            return 1.0 - uShadowOn.w * (1.0 - s);
        }
    }
    return 1.0;
}
// The scene is drawn in linear light (HDR; exposed and tone-mapped after,
// post.cpp): colours worked out the old way, as display values, go over by
// their gamma. The fog colours are linear (sky.cpp), but the fog is mixed
// in as it always was, over display values (by gamma alone, so fully
// fogged is the sky's own linear colour at the horizon).
#include "headlights.glsl"
vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 toDisplay(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }
vec3 fogAt(vec3 rel) { return mix(uFogColor.rgb, uFogSun.rgb, pow(0.5 + 0.5 * dot(normalize(rel), normalize(uSun.xyz)), uFogSun.w)); }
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
    float dh = vBank;  // over the water nearby
    float clear = dh > 3.0 ? 1.0 : bank(dh, vWorld);  // (clear of the water's edge)
    // The bank under the grass: dirt and sand in patches, damp just over
    // the water (and on under it: the bed's shore).
    // (Sand more toward the water, dirt toward the grass; grit near by.)
    // (only by the water and under it: its noise is most of what the ground costs elsewhere)
    vec3 shoreCol = vec3(0.0);
    bool shore = dh < 3.0 || vHeight < vWater;
    if (shore) {
        float sandy = 0.7 * vnoise(vWorld + vec2(41.0, 977.0), 7.0) + 0.3 * vnoise(vWorld + vec2(503.0, 29.0), 2.0) + 0.7 * (1.0 - smoothstep(0.1, 1.2, dh)) - 0.35;
        float grit = dist < 70.0 ? (0.12 * vnoise(vWorld + vec2(7.0, 3.0), 0.6) + 0.08 * vnoise(vWorld + vec2(1.0, 9.0), 0.2)) * (1.0 - smoothstep(25.0, 70.0, dist)) : 0.0;
        shoreCol = mix(vec3(0.36, 0.29, 0.21), vec3(0.63, 0.57, 0.43), smoothstep(-0.2, 0.2, sandy)) * (0.95 + grit);
    }
    if (dh < 3.0) c = mix(shoreCol * mix(0.6, 1.0, smoothstep(0.0, 0.35, dh)), c, smoothstep(1.5, 3.0, dh));
    float wGrass = flat_ * (1.0 - smoothstep(300.0, 700.0, vHeight));
    float trees = vForest * (1.0 - smoothstep(1300.0, 1900.0, vHeight));
    float wWoods = trees * flat_;
    if ((wGrass > 0.0 || wWoods > 0.0) && clear > 0.0) {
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
            // The woods' floor (its own texture, at the grass's repeat): as much as the woods are of the two.
            float fw = uSurf[3].w > 0.0 ? wWoods / max(wGrass + wWoods, 1e-3) : 0.0;
            if (fw > 0.004) g = mix(g, groundSample(uForestDiff, sc, vec2(0.0)).rgb, fw);
            g *= mix(1.0, v, 0.6);
            // The normal map, fading out by 150 m (not sampled beyond).
            float nf = uGround.w * (1.0 - smoothstep(100.0, 150.0, dist));
            if (nf > 0.0) {
                vec3 tn = groundSample(uGrassNrm, sc, vec2(0.0)).xyz * 2.0 - 1.0;
                if (fw > 0.004) tn = mix(tn, groundSample(uForestNrm, sc, vec2(0.0)).xyz * 2.0 - 1.0, fw);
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
        float w = grassEdge(max(wGrass, wWoods), vWorld) * clear;
        c = mix(c, g * uGrassMul.rgb, w);
        nl = normalize(mix(n, gn, w));
    }
    // The canopy (past the trees): the woods seen from afar, a texture of
    // crowns from above (tiling every 128 crown sizes; anisotropic, so it keeps
    // its grain at a glancing angle, and averages to the slices' mean colour
    // only where a pixel covers many crowns), lit by its own normals (each
    // crown's sunny and shaded side), varied over stands so the repeat
    // doesn't show.
    vec2 wdx = dFdx(vWorld), wdy = dFdy(vWorld);  // (out here: the derivatives in uniform control)
    float wCanopy = 0.0;
    if (vCanopy.y > 0.0) {
        float cov = texture(uCover, vec3(vNodeUV.xy, floor(vNodeUV.z + 0.5))).r;  // (per pixel: the mesh is far coarser)
        float edge = smoothstep(0.25, 0.6, cov + 0.16 * vnoise(vWorld + vec2(91.0, 17.0), 32.0) + 0.08 * vnoise(vWorld, 8.0));
        wCanopy = edge * vCanopy.y;
    }
    if (wCanopy > 0.0) {
        float P = 4096.0 / max(1.0, floor(4096.0 / (128.0 * uCanopyMore.x) + 0.5));  // (divides 4096: no seam where vWorld wraps)
        vec2 uvc = vWorld / P, gx = wdx / P, gy = wdy / P;
        vec3 m = textureGrad(uCanopyTex, uvc, gx, gy).rgb * 2.0;
        m = mix(vec3(1.0), m, uCanopyMore.y);
        m *= 1.0 + 0.22 * vnoise(vWorld + vec2(5.0, 300.0), 128.0) + 0.16 * vnoise(vWorld + vec2(77.0, 9.0), 512.0);  // (its own 4 km period: each repeat of the tile differs)
        vec3 tn = textureGrad(uCanopyNrm, uvc, gx, gy).xyz * 2.0 - 1.0;
        vec3 cn = normalize(vec3(tn.xy * uCanopyMore.y + n.xy, max(tn.z, 0.05)));
        c = mix(c, uCanopyCol.rgb * m, wCanopy);
        nl = normalize(mix(nl, cn, wCanopy));
    }
    float wRock = smoothstep(0.45, 0.75, 1.0 - n.z) * (1.0 - wCanopy);  // steep
    vec3 rc = vec3(0.42, 0.40, 0.37), rn = n;
    if (wRock > 0.004 && uSurf[2].w > 0.0 && uGround.x > 0.5) {
        // Projected from the side (two axes, blended by the slope's facing: no
        // stretch down a cliff), its brightness varied at 8 times the repeat so it doesn't show.
        vec2 bw = pow(abs(n.xy), vec2(4.0));
        bw /= max(bw.x + bw.y, 1e-4);
        vec2 qx = vec2(vWorld.y * sign(n.x), -vHeight) / uSurf[2].w, qy = vec2(-vWorld.x * sign(n.y), -vHeight) / uSurf[2].w;
        rc = texture(uRockDiff, qx).rgb * bw.x + texture(uRockDiff, qy).rgb * bw.y;
        rc *= 0.8 + 0.4 * dot(texture(uRockDiff, vWorld / (uSurf[2].w * 8.0) + 0.43).rgb, vec3(0.333)) / max(dot(uSurf[2].rgb, vec3(0.333)), 1e-3) * 0.5;
        float nf = 1.0 - smoothstep(100.0, 150.0, dist);
        if (nf > 0.0) {
            vec2 tx = texture(uRockNrm, qx).xy * 2.0 - 1.0, ty = texture(uRockNrm, qy).xy * 2.0 - 1.0;
            vec3 Tx = normalize(vec3(0.0, sign(n.x), 0.0) - n * n.y * sign(n.x)), Ty = normalize(vec3(-sign(n.y), 0.0, 0.0) + n * n.x * sign(n.y));
            vec3 Bz = normalize(vec3(0.0, 0.0, 1.0) - n * n.z);
            rn = normalize(n + ((Tx * tx.x + Bz * tx.y) * bw.x + (Ty * ty.x + Bz * ty.y) * bw.y) * nf);
        }
    }
    c = mix(c, rc, wRock);
    nl = normalize(mix(nl, rn, wRock));
    // Gravel by the roads: the verges' own (their mesh's colour, road.frag),
    // over the ground they run into, fading to whatever the ground is where
    // the tufts start (the grass mask's road clearing, its edge broken up as
    // the grass's is). Level-0 tiles only: gone by where they morph to the next.
    if (vMask > 0.5) {
        float clr = texture(uMask, vec3(vNodeUV.xy, vNodeUV.z)).g;
        if (clr < 0.999) {
            float bn = 0.6 * vnoise(vWorld + vec2(211.0, 37.0), 3.0) + 0.4 * vnoise(vWorld + vec2(59.0, 401.0), 1.2);
            float wGravel = (1.0 - smoothstep(0.0, 1.0, clr * 1.3 - 0.15 + 0.3 * bn)) * (1.0 - vMorph);
            vec3 gc = vec3(128.0, 120.0, 104.0) / 255.0, gn = n;  // (the verges' colour: road.frag's, its texture over it)
            if (uSurf[1].w > 0.0 && uGround.x > 0.5) {
                vec2 q = vec2(vWorld.x, -vWorld.y) / uSurf[1].w;
                gc *= texture(uGravelDiff, q).rgb / max(uSurf[1].rgb, vec3(1e-3));
                float nf = 1.0 - smoothstep(40.0, 80.0, dist);
                if (nf > 0.0) {
                    vec2 tn = texture(uGravelNrm, q).xy * 2.0 - 1.0;
                    vec3 T = normalize(vec3(1.0, 0.0, 0.0) - n * n.x), B = cross(n, T);
                    gn = normalize(n + (T * tn.x + B * tn.y) * nf);
                }
            }
            c = mix(c, gc, wGravel);
            nl = normalize(mix(nl, gn, wGravel));
        }
    }
    // Lake, river and sea beds (under the water pass): the shore's dirt and
    // sand, wet, going over to silt deeper.
    if (vHeight < vWater) {
        float depth = clamp((vWater - vHeight) / 30.0, 0.0, 1.0);
        c = mix(shoreCol * 0.6, vec3(0.36, 0.34, 0.28), smoothstep(0.0, 0.4, depth));
    }
    float diff = max(dot(nl, normalize(uSun.xyz)), 0.0) * shadowAt(vRel, n);
    vec3 amb = 0.38 * uAmbCol.rgb, lit = amb + 0.72 * diff * uSunCol.rgb;
    vec3 hl = headlightAt(vRel, nl, n, 0.0), alb = toLinear(c);
    c *= lit;
    if (uParams.z > 0.5) c = c * 0.55 + 0.25;  // wireframe: lighter lines against the sky
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(toLinear(mix(c, toDisplay(fogAt(vRel)), f)) + alb * hl * (1.0 - f), 1.0);
    fragDist = vec2(length(vRel), dot(amb, vec3(0.2126, 0.7152, 0.0722)) / max(dot(lit, vec3(0.2126, 0.7152, 0.0722)), 1e-4) * (1.0 - f) * headShare(lit, hl));
}
