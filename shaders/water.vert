#version 450
// Water over a CDLOD node: the terrain's nodes and tiles, a coarser grid, and
// the water surface's height (the tile's 4th channel) in place of the
// ground's. Drawn after the ground: where the surface is under the ground the
// depth test hides it, so the shoreline is wherever the two meet.
layout(location = 0) in vec2 aGrid;  // grid point (0..cells)
layout(set = 0, binding = 0) uniform sampler2DArray uHeights;  // (height, forest, detail mask, water surface)
layout(set = 1, binding = 0) uniform Frame {
    mat4 uViewProj;
    vec4 uCam;  // curvature (1 / 2R, scaled), 0, camera z, sea level
    vec4 uDetail;
};
layout(set = 1, binding = 1) uniform Node {
    vec4 uNode;   // origin - camera (xy), size, layer
    vec4 uMorph;  // morph start, end, grid offset (xy) within the node (water-mesh cells)
    vec4 uGrid;   // (the terrain's: mesh cells per node side; unused here)
};
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec2 vT;             // position in the tile's height samples (for the ground under each pixel)
layout(location = 2) flat out float vLayer;   // the tile
layout(location = 3) flat out float vSpacing; // m between height samples (the water's slope: rivers run down it)

const float N = 16.0;   // water mesh cells per node side
const float TN = 32.0;  // height samples (cells) per node side
const int B = 2;        // tile border (samples)

vec4 T(ivec2 t) { return texelFetch(uHeights, ivec3(clamp(t, ivec2(-B), ivec2(int(TN) + B)) + B, int(uNode.w)), 0); }
vec4 S(vec2 t, int stride) {
    vec2 f = floor(t / float(stride)) * float(stride), w = (t - f) / float(stride);
    ivec2 i = ivec2(f);
    vec4 a = T(i), b = T(i + ivec2(stride, 0)), c = T(i + ivec2(0, stride)), d = T(i + ivec2(stride, stride));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}

// The highest water surface over the samples around t (5x5, `step` apart):
// a vertex just past a river's bank keeps the river's level, so the mesh
// lies flat across the bank (the ground hides it there) instead of sloping
// down to the level outside (the sea's) over its last cell. The depth and
// "dry here" test in water.frag still use the samples themselves.
float Wmax(vec2 t, int step) {
    ivec2 c = ivec2(t);
    float w = -1e30;
    for (int y = -2; y <= 2; ++y)
        for (int x = -2; x <= 2; ++x) w = max(w, T(c + ivec2(x, y) * step).a);
    return w;
}

// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uCam.x)
void main() {
    vec2 g = aGrid + uMorph.zw;             // mesh point
    float sp = uNode.z / N;
    vec2 t = g * (TN / N);                  // in height samples (even)
    vec4 s0 = S(t, 1);
    float d = distance(vec3(uNode.xy + g * sp, s0.a), vec3(0.0, 0.0, uCam.z));
    float m = clamp((d - uMorph.x) / (uMorph.y - uMorph.x), 0.0, 1.0);
    // Odd points slide onto their even neighbour, as the terrain's do, so
    // water nodes of two levels meet without pinholes.
    vec2 odd = fract(g * 0.5) * 2.0;
    vec2 gc = g - odd;
    vec4 s1 = S(gc * (TN / N), 2 * int(TN / N));
    int st = int(TN / N);  // samples per mesh cell
    float w = mix(Wmax(t, st / 2 > 0 ? st / 2 : 1), Wmax(gc * (TN / N), st), m);
    vT = (g - odd * m) * (TN / N);
    vLayer = uNode.w;
    vSpacing = uNode.z / TN;
    vec2 rel = uNode.xy + (g - odd * m) * sp;
    vRel = vec3(rel, w - uCam.z - dot(rel, rel) * kCurve);
    gl_Position = uViewProj * vec4(vRel, 1.0);
}
