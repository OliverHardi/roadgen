#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec4 vCol;  // alpha: 1 less the grass in it (a dirt track's), drawn with the ground's grass texture
// (The terrain's fragment uniforms, of which roads use the sun, fog, ground texture and grass colour.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; vec4 uGround; vec4 uGroundMore;
                                             vec4 uWind; vec4 uWindMore; vec4 uGrassMul; vec4 uCamMod; vec4 uCanopyCol; vec4 uCanopyMore;
                                             vec4 uSurf[7]; vec4 uSurfMore; };
// (uSurf: asphalt, gravel, rock, forest floor, concrete (board-formed, flat, brushed): their colour maps' means, their repeats
// (m; 0: off); uSurfMore: the camera's height)
layout(set = 2, binding = 0) uniform sampler2D uGrassDiff;
layout(set = 2, binding = 1) uniform sampler2D uGrassPlain;
layout(set = 2, binding = 2) uniform sampler2D uGrassNrm;
layout(location = 0) out vec4 frag;
layout(location = 1) out vec2 fragDist;  // how far (m): the water's reflections and refraction read it (view3d.cpp); the share of
                                          // the pixel the sky's light makes, times how much AO it takes (ssao.cpp)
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
// A tunnel's insides (alpha 254; its lamps 253, view3d.cpp): how far in, 0 at a mouth, half 5 m in, nearly 1 by 20
// (uPortal: the mouths near the camera, terrain.frag's; a point by none of them: well in).
float tunnelIn(vec3 rel) {
    float in_ = 1.0;
    int np = int(uParams.w);
    for (int i = 0; i < np; ++i) {
        vec4 a = uPortal[3 * i], b = uPortal[3 * i + 1], g = uPortal[3 * i + 2];
        vec2 d = rel.xy - a.xy;
        float along = dot(d, b.xy), lat = abs(dot(d, vec2(-b.y, b.x)));
        if (along < -12.0 || along > 40.0 || lat > a.w + 3.0) continue;
        float road = a.z + g.x * along - b.z - b.w;  // (the road's level there)
        if (abs(rel.z - road) > 14.0) continue;
        float x = max(along, 0.0) / 5.0;
        in_ = min(in_, 1.0 - 1.0 / (1.0 + x * x));  // (the sky seen through the mouth: falling as the square of the way in)
    }
    return in_;
}
#ifdef CAR
layout(location = 2) in vec3 vNormal;  // (carmodel.vert: the model's smoothed normals)
layout(location = 4) in vec3 vMat;     // (... its material: kind, roughness, metalness; carrefl.frag adds the reflections)
#endif
#if !defined(CAR) && !defined(TRAFFIC)
// The road surfaces' materials (mesh.hpp; road.vert): their textures as
// detail over the mesh's colour (each over its mean: the colour stays the
// one chosen, on average), their normal maps fading out by 80 m.
layout(location = 2) in vec4 vMat;  // asphalt, gravel (0..1); in a blend band (w 1): how far across (z, 0..1)
layout(set = 2, binding = 9) uniform sampler2D uAsphaltDiff;
layout(set = 2, binding = 10) uniform sampler2D uAsphaltNrm;
layout(set = 2, binding = 11) uniform sampler2D uGravelDiff;
layout(set = 2, binding = 12) uniform sampler2D uGravelNrm;
layout(set = 2, binding = 13) uniform sampler2D uBoardDiff;  // the concretes (mesh.hpp): board-formed, flat, brushed
layout(set = 2, binding = 14) uniform sampler2D uBoardNrm;
layout(set = 2, binding = 15) uniform sampler2D uFlatDiff;
layout(set = 2, binding = 16) uniform sampler2D uFlatNrm;
layout(set = 2, binding = 17) uniform sampler2D uBrushDiff;
layout(set = 2, binding = 18) uniform sampler2D uBrushNrm;
#endif
#if defined(CAR) || defined(TRAFFIC)
layout(location = 3) in float vTunnel;  // (carmodel.vert, trafficmodel.vert: how far into a tunnel it is)
#define LIT_CAR
#endif
void main() {
#ifdef CAR
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;  // (two-sided: the far side of a face)
#else
    vec3 n = normalize(cross(dFdx(vRel), dFdy(vRel)));
    if (dot(n, vRel) > 0.0) n = -n;  // face the camera
#endif
    vec3 c = vCol.rgb;
#ifndef LIT_CAR
    // A blend band between two surfaces (mesh.hpp: bandedQuad): its colour
    // and material go linearly across it (z), so their rates along z (the
    // screen derivatives over z's, exact in a triangle) give the two sides;
    // the switch moved per pixel by the gravel's stones and a slower
    // variation, so the edge is ragged, not a straight fade (out to 100 m).
    vec2 mw = vMat.xy;
    {
        vec2 dz = vec2(dFdx(vMat.z), dFdy(vMat.z));
        vec3 dcx = dFdx(vCol.rgb), dcy = dFdy(vCol.rgb);
        vec2 dmx = dFdx(vMat.xy), dmy = dFdy(vMat.xy);
        float bd = length(vRel);
        if (vMat.w > 0.5 && bd < 100.0 && uSurf[1].w > 0.0) {
            bool ux = abs(dz.x) >= abs(dz.y);
            float d = ux ? dz.x : dz.y;
            if (abs(d) > 1e-4) {
                vec2 w = uCamMod.xy + vRel.xy, uv = vec2(w.x, -w.y);
                const vec3 Y = vec3(0.2126, 0.7152, 0.0722);
                float ml = max(dot(uSurf[1].rgb, Y), 1e-3);
                float hs = clamp(0.5 * dot(texture(uGravelDiff, uv / uSurf[1].w).rgb, Y) / ml, 0.0, 1.0);    // (the stones)
                float hl = clamp(0.5 * dot(texture(uGravelDiff, uv / (uSurf[1].w * 7.0) + 0.31).rgb, Y) / ml, 0.0, 1.0);  // (slower)
                float t = vMat.z, e = t + (0.55 * hs + 0.45 * hl - 0.5) * 1.1;
                float m = mix(smoothstep(0.4, 0.6, e), t, smoothstep(60.0, 100.0, bd));
                c += (ux ? dcx : dcy) / d * (m - t);
                mw += (ux ? dmx : dmy) / d * (m - t);
                c = clamp(c, 0.0, 1.0), mw = clamp(mw, 0.0, 1.0);
            }
        }
    }
    // Concrete (mesh.hpp: its type in z, not in a blend band), mapped along the face's main
    // axis (flat faces: one projection each), in the world's frame. (Its texture's gradients
    // taken here, in uniform control: the types sampled in branches.)
    int ct = vMat.w < 0.5 ? int(vMat.z * 3.0 + 0.5) : 0;
    vec3 cwp = vec3(uCamMod.xy + vRel.xy, uSurfMore.x + vRel.z), an = abs(n);
    vec2 cuv;
    vec3 cT, cB;
    if (an.z >= max(an.x, an.y)) cuv = vec2(cwp.x, -cwp.y), cT = vec3(1.0, 0.0, 0.0), cB = vec3(0.0, 1.0, 0.0);
    else if (an.x >= an.y) cuv = vec2(cwp.y * sign(n.x), -cwp.z), cT = vec3(0.0, sign(n.x), 0.0), cB = vec3(0.0, 0.0, 1.0);
    else cuv = vec2(-cwp.x * sign(n.y), -cwp.z), cT = vec3(-sign(n.y), 0.0, 0.0), cB = vec3(0.0, 0.0, 1.0);
    vec2 cdx = dFdx(cuv), cdy = dFdy(cuv);
    if (ct > 0 && uGround.x > 0.5 && uSurf[3 + ct].w > 0.0) {
        float rep = uSurf[3 + ct].w;
        vec2 q = cuv / rep, gx = cdx / rep, gy = cdy / rep;
        vec3 tc;
        vec2 tn;
        if (ct == 1) tc = textureGrad(uBoardDiff, q, gx, gy).rgb, tn = textureGrad(uBoardNrm, q, gx, gy).xy;
        else if (ct == 2) tc = textureGrad(uFlatDiff, q, gx, gy).rgb, tn = textureGrad(uFlatNrm, q, gx, gy).xy;
        else tc = textureGrad(uBrushDiff, q, gx, gy).rgb, tn = textureGrad(uBrushNrm, q, gx, gy).xy;
        c *= max(tc / max(uSurf[3 + ct].rgb, vec3(1e-3)), vec3(0.0));
        float nf = 1.0 - smoothstep(30.0, 60.0, length(vRel));
        if (nf > 0.0) {
            tn = tn * 2.0 - 1.0;
            vec3 T = normalize(cT - n * dot(cT, n)), Bt = normalize(cB - n * dot(cB, n));
            n = normalize(n + (T * tn.x + Bt * tn.y) * nf);
        }
    }
    if (mw.x + mw.y > 0.004 && uGround.x > 0.5) {
        vec2 w = uCamMod.xy + vRel.xy, uv = vec2(w.x, -w.y);
        float nf = 1.0 - smoothstep(40.0, 80.0, length(vRel));
        vec3 det = vec3(1.0);
        vec2 tn = vec2(0.0);
        if (mw.x > 0.004 && uSurf[0].w > 0.0) {
            vec2 q = uv / uSurf[0].w;
            det += mw.x * (texture(uAsphaltDiff, q).rgb / max(uSurf[0].rgb, vec3(1e-3)) - 1.0);
            if (nf > 0.0) tn += mw.x * (texture(uAsphaltNrm, q).xy * 2.0 - 1.0);
        }
        if (mw.y > 0.004 && uSurf[1].w > 0.0) {
            vec2 q = uv / uSurf[1].w;
            det += mw.y * (texture(uGravelDiff, q).rgb / max(uSurf[1].rgb, vec3(1e-3)) - 1.0);
            if (nf > 0.0) tn += mw.y * (texture(uGravelNrm, q).xy * 2.0 - 1.0);
        }
        c *= max(det, vec3(0.0));
        if (nf > 0.0 && n.z > 0.3) {  // (up-facing: the maps' frame is the world's, x east, y north)
            vec3 T = normalize(vec3(1.0, 0.0, 0.0) - n * n.x), B = cross(n, T);
            n = normalize(n + (T * tn.x + B * tn.y) * nf);
        }
    }
#endif
#ifdef LIT_CAR
    float g = 0.0, glow = max(vCol.a - 1.0, 0.0);  // (carmodel.vert, trafficmodel.vert: its lights)
#else
    float g = 1.0 - vCol.a;
    float tag = vCol.a * 255.0;
    bool tSurf = abs(tag - 254.0) < 0.5, tLamp = abs(tag - 253.0) < 0.5;
    if (tSurf || tLamp) g = 0.0;
#endif
    if (g > 0.009 && uGround.x > 0.5) {  // grass: the ground's texture (its near repeat), brightness varied as terrain.frag does
        vec2 w = uCamMod.xy + vRel.xy, uv = vec2(w.x, -w.y);
        vec3 t = texture(uGrassDiff, uv / uGround.y).rgb;
        float v = dot(texture(uGrassPlain, uv / (uGround.y * 64.0) + vec2(0.37, 0.71)).rgb, vec3(1.0)) / max(dot(uGroundMore.rgb, vec3(1.0)), 1e-3);
        c = mix(c, t * mix(1.0, v, 0.6) * uGrassMul.rgb, g);
    }
    float sunSh = shadowAt(vRel, n);
    float diff = max(dot(n, normalize(uSun.xyz)), 0.0) * sunSh;
    vec3 amb = 0.42 * uAmbCol.rgb;
#ifdef CAR
    // The cabin (carmodel.vert's kind 4): lit softly, the daylight through the
    // windows (no sun map: at this scale its edges are coarse; its occlusion baked, tools/cabin.py).
    bool cabin = vMat.x > 3.5;
    if (cabin) {
        sunSh = 1.0;
        diff = 0.22 * (0.35 + 0.65 * max(dot(n, normalize(uSun.xyz)), 0.0));
        amb *= 1.25;
    }
#endif
    vec3 tl = vec3(0.0);  // (a tunnel's lamps' light, linear)
#ifdef LIT_CAR
    bool tSurf = vTunnel > 0.0, tLamp = false;
#endif
    if (tSurf || tLamp) {
        // Inside: the sky's light and the sun's fade out past the mouth (the daylight reaching in), the lamps' instead:
        // warm, from the vault (floors and walls take it, the vault itself less).
#ifdef LIT_CAR
        float tin = vTunnel;
#else
        float tin = tunnelIn(vRel);
#endif
        amb *= mix(1.0, 0.02, tin), diff *= 1.0 - tin;
        tl = vec3(1.0, 0.86, 0.64) * 0.016 * (0.55 + 0.45 * max(n.z, 0.0) + 0.2 * (1.0 - abs(n.z)));
#ifdef LIT_CAR
        tl *= min(1.0, 3.0 * tin);
#endif
    }
    vec3 lit = amb + 0.68 * diff * uSunCol.rgb;
    vec3 hl = headlightAt(vRel, n, n, 0.0) + tl, alb = toLinear(c);
    c *= lit;
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(toLinear(mix(c, toDisplay(fogAt(vRel)), f)) + alb * hl * (1.0 - f), 1.0);
#ifdef LIT_CAR
    frag.rgb += alb * glow * (1.0 - f);
#endif
#ifdef CAR
    {  // the sun's highlight (the reflections of the rest: carrefl.frag); glass dark (what goes through it, absorbed)
        int kind = int(vMat.x + 0.5);
        float rough = kind == 2 || kind == 3 ? 0.04 : kind == 1 ? vMat.y : max(vMat.y, 0.35);
        if (kind == 2) frag.rgb *= 0.35;
        vec3 Ls = normalize(uSun.xyz), Vv = -normalize(vRel), H = normalize(Ls + Vv);
        float p = mix(3000.0, 24.0, sqrt(rough)), nl = max(dot(n, Ls), 0.0);
        float F = 0.05 + 0.95 * pow(1.0 - max(dot(Ls, H), 0.0), 5.0);
        float spec = pow(max(dot(n, H), 0.0), p) * (p + 8.0) / 25.13 * F * nl * sunSh * (1.0 - vTunnel) * (kind == 0 ? 0.3 : kind == 4 ? 0.12 : 1.0);
        frag.rgb += toLinear(uSunCol.rgb) * spec * (1.0 - f);
    }
#endif
#ifndef LIT_CAR
    if (tLamp) frag.rgb += alb * 5.0 * (1.0 - f);  // (its lamps glow)
#endif
    fragDist = vec2(length(vRel), dot(amb, vec3(0.2126, 0.7152, 0.0722)) / max(dot(lit, vec3(0.2126, 0.7152, 0.0722)), 1e-4) * (1.0 - f) * headShare(lit, hl));
}
