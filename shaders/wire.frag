#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in float vAlpha;
// (The start of the terrain's fragment uniforms: sun, fog.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; };
layout(location = 0) out vec4 frag;
void main() {
    vec3 c = vec3(0.16, 0.16, 0.17) * (0.6 + 0.4 * max(normalize(uSun.xyz).z, 0.0));
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(c, uFogColor.rgb, f), vAlpha * (1.0 - f));
}
