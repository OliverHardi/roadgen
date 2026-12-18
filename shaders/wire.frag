#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in float vAlpha;
// (The start of the terrain's fragment uniforms: sun, fog.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; };
layout(location = 0) out vec4 frag;
// The sky's light (sky.cpp; 1 at the reference sun) and the fog toward the sun.
layout(set = 3, binding = 1) uniform SkyU { vec4 uSunCol; vec4 uAmbCol; vec4 uFogSun; };
// The scene is drawn in linear light (HDR; exposed and tone-mapped after,
// post.cpp): colours worked out the old way, as display values, go over by
// their gamma. The fog colours are linear (sky.cpp), but the fog is mixed
// in as it always was, over display values (by gamma alone, so fully
// fogged is the sky's own linear colour at the horizon).
vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 toDisplay(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }
vec3 fogAt(vec3 rel) { return mix(uFogColor.rgb, uFogSun.rgb, pow(0.5 + 0.5 * dot(normalize(rel), normalize(uSun.xyz)), uFogSun.w)); }
void main() {
    vec3 c = vec3(0.16, 0.16, 0.17) * (0.6 * uAmbCol.rgb + 0.4 * max(normalize(uSun.xyz).z, 0.0) * uSunCol.rgb);
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(toLinear(mix(c, toDisplay(fogAt(vRel)), f)), vAlpha * (1.0 - f));
}
