#version 450
// The driven car's reflections (carmodel.hpp's materials), over its opaque
// pass (road.frag:CAR) in the see-through one, blended by how much is
// reflected (Fresnel): the screen where the ray meets something on it
// (ssr.glsl, as the water's), else the sky's cube. Paint: a clear coat over
// its colour (metalness tints it); glass and the lights' covers: smooth,
// dark under it (the light that goes through is taken as absorbed: the
// opaque pass draws them dark); the rest (trim, tyres): none (rough: the
// opaque pass's own light, and its sun highlight).
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec4 vCol;
layout(location = 2) in vec3 vNormal;
layout(location = 3) in float vTunnel;
layout(location = 4) in vec3 vMat;  // kind, roughness, metalness
layout(set = 2, binding = 0) uniform sampler2D uScene;      // the opaque pass's colour (linear)
layout(set = 2, binding = 1) uniform sampler2D uSceneDist;  // ... its distances (m)
layout(set = 2, binding = 2) uniform samplerCube uCube;     // the sky round the camera (linear)
layout(set = 3, binding = 0) uniform CarReflU {
    mat4 uViewProj;  // camera-relative, as the scene was drawn
    vec4 uFog;       // the fog colour (linear), its density
    vec4 uP;         // the cube ready, TAA on, screen reflections on, -
};
layout(location = 0) out vec4 frag;
#include "ssr.glsl"

vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }

void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n = -n;
    float dist = length(vRel);
    vec3 V = -vRel / dist;
    if (dot(n, V) < 0.0) n = normalize(n - V * (dot(n, V) - 0.01));  // (a smoothed normal turned from the eye: just facing it)
    float nv = clamp(dot(n, V), 0.0, 1.0);
    int kind = int(vMat.x + 0.5);
    float rough = vMat.y, metal = vMat.z;
    vec3 alb = toLinear(vCol.rgb);
    vec3 F0;
    float amount = 1.0;
    if (kind == 0) discard;  // (trim, tyres: rough, their sky's light is the opaque pass's own; its sun highlight there)
    // (the amounts under the physical: the sky's far brighter than the paint's own light, and a dark car would read silver)
    if (kind == 1) F0 = mix(vec3(0.04), alb, 0.25 * metal), amount = 0.4;  // paint: the clear coat, a little tinted by the metal flake under it
    else F0 = vec3(0.05), rough = min(rough, 0.04), amount = 0.8;         // glass, the lights' covers
    // (Schlick; a rough surface's edge brightens less)
    vec3 F = F0 + (1.0 - F0) * pow(1.0 - nv, 5.0) * (1.0 - rough) * (1.0 - rough);
    vec3 R = reflect(-V, n);
    // The sky (blurred with the roughness); under the horizon, the ground's dark (the screen has what's near).
    vec3 sky = uP.x > 0.5 ? textureLod(uCube, vec3(R.xy, max(R.z, 0.0)), 1.5 + 8.0 * rough).rgb : uFog.rgb;
    sky *= mix(0.12, 1.0, smoothstep(-0.25, 0.05, R.z));
    sky *= 1.0 - 0.97 * vTunnel;  // (no sky in a tunnel)
    vec3 refl = sky;
    if (uP.z > 0.5 && rough < 0.3) {
        vec4 hit = ssrTrace(vRel + n * 0.03, R, uViewProj, uP.y > 0.5, -1e9, false);
        refl = mix(sky, hit.rgb, hit.a * (1.0 - rough / 0.3));
    }
    float a = clamp(dot(F, vec3(1.0 / 3.0)) * amount, 0.0, 1.0);
    float fog = 1.0 - exp(-dist * uFog.w);
    frag = vec4(refl * F * amount / max(a, 1e-4), a * (1.0 - fog));
}
