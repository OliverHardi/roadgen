#version 450
// A traffic signal's lit lens (lamp.vert): a disc of light, fogged.
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vCol;
layout(location = 2) in vec2 vUV;
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; };
layout(location = 0) out vec4 frag;
layout(location = 1) out vec2 fragDist;  // how far; no sky light (no AO)
void main() {
    float r2 = dot(vUV, vUV);
    if (r2 > 1.0) discard;
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    // (A little brighter in the middle, as a lamp behind its lens is.)
    vec3 c = vCol * (1.15 - 0.3 * r2);
    frag = vec4(mix(c, uFogColor.rgb, f), 1.0);
    fragDist = vec2(length(vRel), 0.0);
}
