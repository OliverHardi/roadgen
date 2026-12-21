#version 450
// A tree: its model (bark textured, tinted to the slices' trunk, with its
// normal map in a tangent frame from the screen derivatives; leaf cards cut out of their
// texture) or, with SLICES, a slice plane showing the picture baked from the
// side it's seen from (colour and object-space normals, turned with the
// tree), fading as it turns edge on. Alpha to coverage (with MSAA) for the
// cut-outs, sharpened so the edge stays crisp up close. Wrapped diffuse,
// light through the leaves against the sun, fog as the terrain has it.
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) flat in vec4 vInfo;
layout(location = 4) in float vT;
#ifdef SLICES
layout(location = 5) flat in vec2 vTurn;
layout(location = 6) flat in vec2 vBill;  // billboard (1 / 0), cross-fade to the next picture
layout(location = 7) in vec2 vCrown;      // where on the crown: across the plane, up (its radii)
layout(set = 2, binding = 0) uniform sampler2DArray uAlb;  // 8 per variant, by direction
layout(set = 2, binding = 1) uniform sampler2DArray uNrm;
#else
layout(set = 2, binding = 0) uniform sampler2DArray uLeafTex;  // per variant
layout(set = 2, binding = 1) uniform sampler2DArray uBarkTex;  // per variant (white: none)
layout(set = 2, binding = 2) uniform sampler2DArray uBarkNrm;  // per variant, tangent space (flat: none)
layout(set = 2, binding = 3) uniform sampler2DArray uLeafNrm;  // per variant, tangent space (flat: none)
layout(location = 5) in vec3 vRound;  // leaves: out from the crown's centre
#endif
layout(set = 3, binding = 0) uniform F {
    vec4 uSun;
    vec4 uFogColor;
    vec4 uParams;  // fog density, wireframe, translucency, ambient
    vec4 uLeaf;    // leaf colour multiplier (rgb), brightness variation per tree
    vec4 uSlice;   // slices' brightness, edge fade (|cos|), leaf roundness (the crown's round normal blended in), normal maps' strength
    vec4 uBark[8]; // per variant (rgb)
};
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
float cutout(float a) {
    a = (a - 0.5) / max(fwidth(a), 1e-4) + 0.5;
    return clamp(a, 0.0, 1.0);
}

void main() {
    vec3 V = normalize(-vRel);
    vec3 c, n;
    float alpha, leafy;
#ifdef SLICES
    // Which side, and how edge on: by the horizontal angle (from above,
    // where every vertical plane is edge on in 3D, they all stay).
    vec2 N = normalize(vNormal.xy), Vh = V.xy;
    float lh = length(Vh);
    float f = lh > 1e-4 ? dot(N, Vh / lh) : 1.0;
    vec4 a;
    vec3 no;
    if (vBill.x > 0.5) {
        float l0 = vInfo.y * 8.0 + vInfo.x, l1 = vInfo.y * 8.0 + mod(vInfo.x + 1.0, 8.0);
        a = mix(texture(uAlb, vec3(vUV, l0)), texture(uAlb, vec3(vUV, l1)), vBill.y);
        no = mix(texture(uNrm, vec3(vUV, l0)).xyz, texture(uNrm, vec3(vUV, l1)).xyz, vBill.y) * 2.0 - 1.0;
        alpha = a.a;
    } else {
        int dir = int(vInfo.x) + (f >= 0.0 ? 0 : 4);
        vec2 uv = f >= 0.0 ? vUV : vec2(1.0 - vUV.x, vUV.y);
        float layer = vInfo.y * 8.0 + float(dir);
        a = texture(uAlb, vec3(uv, layer));
        no = texture(uNrm, vec3(uv, layer)).xyz * 2.0 - 1.0;
        alpha = a.a * smoothstep(0.4 * uSlice.y, uSlice.y, abs(f));
    }
    n = normalize(vec3(vTurn.x * no.x - vTurn.y * no.y, vTurn.y * no.x + vTurn.x * no.y, no.z));
    {  // the crown's round normal (an ellipsoid: across, up, and toward the eye by how far in), blended in, normalized
        vec3 Nw = normalize(vec3(vNormal.xy, 0.0)), Rw = vec3(-Nw.y, Nw.x, 0.0);
        vec3 face = f >= 0.0 || vBill.x > 0.5 ? Nw : -Nw;
        vec2 q = vCrown;
        float depth = sqrt(max(1.0 - dot(q, q), 0.0));
        vec3 rn = normalize(Rw * q.x + vec3(0.0, 0.0, q.y + 0.3 * length(q)) + face * depth);
        n = normalize(mix(n, rn, uSlice.z));
    }
    c = a.rgb * uLeaf.rgb * uSlice.x;
    leafy = 1.0;
#else
    if (vInfo.x > 0.5) {
        vec4 a = texture(uLeafTex, vec3(vUV, vInfo.y));
        alpha = a.a;
        c = a.rgb * uLeaf.rgb;
        leafy = 1.0;
        // The card's normal (toward the eye) with the leaves' normal map, then
        // the crown's round normal blended in (leafRound), normalized: the
        // detail and the crown's overall light both.
        vec3 N = normalize(gl_FrontFacing ? vNormal : -vNormal);
        vec3 dp1 = dFdx(vRel), dp2 = dFdy(vRel);
        vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float m = max(dot(T, T), dot(B, B));
        vec3 tn = texture(uLeafNrm, vec3(vUV, vInfo.y)).xyz * 2.0 - 1.0;
        tn.y = -tn.y;  // (OpenGL-style map, green up; our v runs down the image)
        tn.xy *= uSlice.w;  // (exaggerated: normalStrength)
        vec3 nd = m > 1e-12 ? normalize(mat3(T * inversesqrt(m), B * inversesqrt(m), N) * tn) : N;
        n = normalize(mix(nd, normalize(vRound), uSlice.z));
    } else {
        alpha = 1.0;
        c = texture(uBarkTex, vec3(vUV, vInfo.y)).rgb * uBark[int(vInfo.y)].rgb;
        leafy = 0.0;
        vec3 N = normalize(gl_FrontFacing ? vNormal : -vNormal);
        // Tangent frame from the derivatives of position and uv (no tangents in the mesh).
        vec3 dp1 = dFdx(vRel), dp2 = dFdy(vRel);
        vec2 du1 = dFdx(vUV), du2 = dFdy(vUV);
        vec3 p2 = cross(dp2, N), p1 = cross(N, dp1);
        vec3 T = p2 * du1.x + p1 * du2.x, B = p2 * du1.y + p1 * du2.y;
        float m = max(dot(T, T), dot(B, B));
        vec3 tn = texture(uBarkNrm, vec3(vUV, vInfo.y)).xyz * 2.0 - 1.0;
        tn.y = -tn.y;  // (OpenGL-style map, green up; our v runs down the image)
        tn.xy *= uSlice.w;  // (exaggerated: normalStrength)
        n = m > 1e-12 ? normalize(mat3(T * inversesqrt(m), B * inversesqrt(m), N) * tn) : N;
    }
#endif
#ifdef SOLID
    alpha = 1.0;  // (far: the leaf cards whole, their texture's colour spread over the clear parts; no discard)
#else
    alpha = cutout(alpha);
    if (alpha < 0.02) discard;
#endif
    c *= 1.0 + uLeaf.w * vInfo.z;
    vec3 L = normalize(uSun.xyz);
    float sh = shadowAt(vRel, n);
    float diff = max((dot(n, L) + 0.3) / 1.3, 0.0) * sh;
    float ao = mix(0.72, 1.0, smoothstep(0.0, 0.7, vT));
    vec3 amb = uParams.w * uAmbCol.rgb, lit = amb + 0.72 * diff * uSunCol.rgb;
    vec3 col = c * ao * lit;
    vec3 hl = headlightAt(vRel, n, n, 0.3), alb = toLinear(c * ao);
    col += c * vec3(1.0, 0.95, 0.6) * pow(max(dot(-V, L), 0.0), 4.0) * uParams.z * 0.6 * leafy * sh * uSunCol.rgb;
    if (uParams.y > 0.5) col = col * 0.55 + 0.25;
    float fg = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(toLinear(mix(col, toDisplay(fogAt(vRel)), fg)) + alb * hl * (1.0 - fg), alpha);
    // (Leaves half the AO: the crowns already darken inward, from their round normals.)
    fragDist = vec2(length(vRel), dot(amb, vec3(0.2126, 0.7152, 0.0722)) / max(dot(lit, vec3(0.2126, 0.7152, 0.0722)), 1e-4) * (1.0 - fg) * mix(1.0, 0.5, leafy) * headShare(lit, hl));
}
