#version 450
// CDLOD terrain node: one grid mesh, one cell per height sample, heights
// from this node's tile. (The fragment shader takes its normal per pixel
// from the tile's slopes; this one's is for the morph.)
layout(location = 0) in vec2 aGrid;  // grid point (0..cells)
layout(set = 0, binding = 0) uniform sampler2DArray uHeights;  // (height, forest, detail mask, water surface)
layout(set = 0, binding = 1) uniform sampler2DArray uCover;    // the woods' cover for trees (0..1), the same samples
layout(set = 1, binding = 0) uniform Frame {
    mat4 uViewProj;
    vec4 uCam;     // curvature (1 / 2R, scaled), 0, camera z, sea level
    vec4 uDetail;  // camera xy mod 4096 m, -, -
    vec4 uCanopy;  // canopy shell: rises from, full by (m), height (m; 0: none), least woods cover
};
layout(set = 1, binding = 1) uniform Node {
    vec4 uNode;   // origin - camera (xy), size, layer
    vec4 uMorph;  // morph start, end, grid offset (xy) within the node
    vec4 uGrid;   // mesh cells per node side, whether its tile has a grass mask (level 0)
};
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out float vHeight;
layout(location = 3) out float vForest;
layout(location = 4) out float vWater;  // the water surface here (the sea, a lake, a river)
layout(location = 5) out vec2 vWorld;   // world position modulo 4096 m (for the ground textures: their repeat divides it)
layout(location = 6) out vec2 vCanopy;  // the canopy: its woods' cover, how far it has risen (0..1, by distance)
layout(location = 7) out vec3 vNodeUV;  // position across this node (0..1), its tile's layer (the fine cover, the slopes)
layout(location = 8) out float vMorph;
layout(location = 10) flat out float vMask;  // its tile has a grass mask (level 0: the road clearing, for the gravel)
layout(location = 9) out float vBank;   // how high over the water nearby (m; the bank's grass edge)  // how far into its morph (0..1)

const float TN = 32.0;  // height samples (cells) per node side

const int B = 2;        // tile border (samples): the stride-2 normals at a node's edge reach two out
vec4 T(ivec2 t) { return texelFetch(uHeights, ivec3(clamp(t, ivec2(-B), ivec2(int(TN) + B)) + B, int(uNode.w)), 0); }
// Bilinear over the samples `stride` apart (1: this tile's own; 2: the next
// coarser level's, which this node morphs into at its far edge).
vec4 S(vec2 t, int stride) {
    vec2 f = floor(t / float(stride)) * float(stride), w = (t - f) / float(stride);
    ivec2 i = ivec2(f);
    vec4 a = T(i), b = T(i + ivec2(stride, 0)), c = T(i + ivec2(0, stride)), d = T(i + ivec2(stride, stride));
    return mix(mix(a, b, w.x), mix(c, d, w.x), w.y);
}
float C(ivec2 t) { return texelFetch(uCover, ivec3(clamp(t, ivec2(-B), ivec2(int(TN) + B)) + B, int(uNode.w)), 0).r; }
float Cover(vec2 t, int stride) {
    vec2 f = floor(t / float(stride)) * float(stride), w = (t - f) / float(stride);
    ivec2 i = ivec2(f);
    return mix(mix(C(i), C(i + ivec2(stride, 0)), w.x), mix(C(i + ivec2(0, stride)), C(i + ivec2(stride, stride)), w.x), w.y);
}
vec3 normalAt(vec2 t, int stride, float spt) {
    float e = float(stride);
    return normalize(vec3(S(t - vec2(e, 0), stride).r - S(t + vec2(e, 0), stride).r,
                          S(t - vec2(0, e), stride).r - S(t + vec2(0, e), stride).r, 2.0 * e * spt));
}

// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uCam.x)
void main() {
    vMask = uGrid.y;
    float N = uGrid.x;               // mesh cells per node side
    vec2 g = aGrid + uMorph.zw;      // mesh point
    float sp = uNode.z / N, spt = uNode.z / TN;
    vec2 t = g * (TN / N);           // in height samples
    vec4 s0 = S(t, 1);
    float d = distance(vec3(uNode.xy + g * sp, s0.r), vec3(0.0, 0.0, uCam.z));
    float m = clamp((d - uMorph.x) / (uMorph.y - uMorph.x), 0.0, 1.0);
    // Odd mesh points slide onto their even neighbour: the next coarser
    // level's mesh, with its heights (its samples are every other one of ours).
    vec2 odd = fract(g * 0.5) * 2.0;
    vec2 gc = g - odd;
    vec2 gm = g - odd * m;
    vec4 s1 = S(gc * (TN / N), 2);
    float hm = mix(s0.r, s1.r, m);
    vec3 n = normalize(mix(normalAt(t, 1, spt), normalAt(gc * (TN / N), 2, spt), m));
    vForest = max(mix(s0.g, s1.g, m), 0.0);  // (negative: no water here, see water.frag)
    vWater = mix(s0.a, s1.a, m);
    vBank = mix(s0.b < -0.5 ? -s0.b - 1.0 : s0.r - s0.a, s1.b < -0.5 ? -s1.b - 1.0 : s1.r - s1.a, m);  // (see the tile build)
    vec2 rel = uNode.xy + gm * sp;
    // The canopy: past where the trees thin out, the woods rise into a shell
    // as tall as the trees (their own tops sink into it as they go).
    vCanopy = vec2(0.0);
    if (uCanopy.z > 0.0) {
        float rise = smoothstep(uCanopy.x, uCanopy.y, d);
        if (rise > 0.0) {
            float cov = mix(Cover(t, 1), Cover(gc * (TN / N), 2), m);
            float k = smoothstep(uCanopy.w, uCanopy.w + 0.35, cov);
            hm += uCanopy.z * k * rise;
            vCanopy = vec2(cov, rise);
        }
    }
    vNodeUV = vec3(gm / N, uNode.w);
    vMorph = m;
    vNormal = n;
    vHeight = hm;
    vRel = vec3(rel, hm - uCam.z - dot(rel, rel) * kCurve);
    vWorld = uDetail.xy + rel;  // (lake and sea beds too: the water is its own pass)
    gl_Position = uViewProj * vec4(vRel, 1.0);
}
