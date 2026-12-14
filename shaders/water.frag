#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec2 vT;
layout(location = 2) flat in float vLayer;
layout(set = 2, binding = 0) uniform sampler2DArray uHeights;  // (height, forest, detail mask, water surface)
// (The terrain's block: only the sun, fog and params are used here.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; };
layout(location = 0) out vec4 frag;

const int B = 2;  // tile border (samples)
vec4 T(ivec2 t) { return texelFetch(uHeights, ivec3(clamp(t, ivec2(-B), ivec2(32 + B)) + B, int(vLayer)), 0); }

void main() {
    // The ground and the surface under this pixel (bilinear, as the terrain
    // interpolates them): the water's depth here.
    vec2 f = floor(vT), w = vT - f;
    ivec2 i = ivec2(f);
    vec4 g = mix(mix(T(i), T(i + ivec2(1, 0)), w.x), mix(T(i + ivec2(0, 1)), T(i + ivec2(1, 1)), w.x), w.y);
    float depth = g.a - g.r;
    if (depth <= 0.02) discard;  // dry: the water's mesh reaches past the banks
    if (g.g < -0.5) discard;     // filled over by a road's earthworks (view3d.cpp)
    // See-through: light fades with depth (Beer-Lambert), the colour deepens.
    float a = clamp(0.3 + 0.7 * (1.0 - exp(-depth / 3.0)), 0.0, 0.96);
    vec3 c = mix(vec3(0.24, 0.47, 0.55), vec3(0.08, 0.22, 0.40), clamp(depth / 40.0, 0.0, 1.0));
    float diff = max(normalize(uSun.xyz).z, 0.0);  // flat surface
    c *= 0.38 + 0.72 * diff;
    if (uParams.z > 0.5) { c = c * 0.55 + 0.25; a = 1.0; }  // wireframe: lighter lines
    float fog = 1.0 - exp(-length(vRel) * uParams.x);
    // (In the fog the water and the bed behind it both go to the fog colour.)
    frag = vec4(mix(c, uFogColor.rgb, fog), mix(a, 1.0, fog));
}
