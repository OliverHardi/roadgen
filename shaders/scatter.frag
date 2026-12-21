#version 450
// A scattered plant (grass tuft, flower): darker toward the root, wrapped diffuse (two-sided), light
// through the blades against the sun; fog as the terrain has it.
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vColor;
layout(location = 3) in float vT;
layout(location = 4) in vec3 vCrush;  // how crushed (0..1), the way it lies (unit, xy)
layout(set = 3, binding = 0) uniform F {
    vec4 uSun;
    vec4 uFogColor;
    vec4 uParams;  // fog density, wireframe, -, root shade (0..1)
    vec4 uLight;   // translucency, -, -, -
    vec4 uRoot;    // colour multiplier at the root (rgb), -
    vec4 uTip;     // ... and at the tip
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
void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n.xy = -n.xy;
    vec3 L = normalize(uSun.xyz), V = normalize(-vRel);
    vec3 c = vColor * mix(uRoot.rgb, uTip.rgb, vT);
    float ao = mix(1.0 - uParams.w, 1.0, smoothstep(0.0, 0.8, vT));
    // Crushed: lying flat (its normal up, from the vertex shader), one even
    // shade over it (the root-to-tip darkening at its mean, not brighter
    // than the grass round it), a faint grain: a little lighter seen along
    // the way it lies, darker against it.
    float cr = vCrush.x;
    if (cr > 0.0) {
        vec2 look = normalize(vRel.xy + vec2(1e-4, 0.0));
        float grain = dot(look, vCrush.yz);
        ao = mix(ao, 1.0 - 0.55 * uParams.w, cr);
        c = mix(c, vColor * mix(uRoot.rgb, uTip.rgb, 0.6), cr);
        c *= 1.0 + 0.06 * cr * grain;
    }
    float sh = shadowAt(vRel, n);
    float diff = max((dot(n, L) + 0.25) / 1.25, 0.0) * sh;
    vec3 amb = 0.38 * uAmbCol.rgb, lit = amb + 0.72 * diff * uSunCol.rgb;
    vec3 col = c * ao * lit;
    vec3 hl = headlightAt(vRel, n, n, 0.25), alb = toLinear(c * ao);
    col += c * vec3(1.0, 0.95, 0.55) * pow(max(dot(-V, L), 0.0), 3.0) * smoothstep(0.1, 0.9, vT) * uLight.x * sh * uSunCol.rgb * (1.0 - 0.7 * cr);
    if (uParams.y > 0.5) col = col * 0.55 + 0.25;
    float fg = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(toLinear(mix(col, toDisplay(fogAt(vRel)), fg)) + alb * hl * (1.0 - fg), 1.0);
    fragDist = vec2(length(vRel), dot(amb, vec3(0.2126, 0.7152, 0.0722)) / max(dot(lit, vec3(0.2126, 0.7152, 0.0722)), 1e-4) * (1.0 - fg) * headShare(lit, hl));
}
