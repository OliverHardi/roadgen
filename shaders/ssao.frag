#version 450
// Ambient occlusion (ssao.hpp), at half the resolution: this pixel's point
// (the opaque pass's distance along its ray) and normal (from the nearer of
// its neighbours each way, so not across an edge), then a few points in the
// hemisphere over it (cosine-weighted, out to `radius`), each checked against
// what the screen has where it lands: blocked if that's in front of it, not
// counted if it's far in front (a trunk well before a field doesn't darken
// it). Turned a different way each pixel and frame, and blended with the
// frames before: the last result reprojected to where this frame sees the
// point, dropped where the distance it was found at doesn't match (something
// moved in front, or it came into view).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uDist;  // distance (m), the sky light's share times its AO
layout(set = 2, binding = 1) uniform sampler2D uHist;  // the last frame's result (AO, the distance it was found at)
layout(set = 3, binding = 0) uniform SsaoU {
    mat4 uViewProj;  // camera-relative, with the sub-pixel offset
    vec4 uF, uR, uU; // the camera: forward, right / fx, up / fy
    vec4 uP;         // radius (m), strength, distance it's faded out by (m), the frame (0: TAA off)
    vec4 uMore;      // the sub-pixel offset (NDC), samples, -
    mat4 uPrevVP;    // the last frame's view matrix (camera-relative, as it was)
    vec4 uDelta;     // where the camera is from where it was (m); w: how much of the frames before stays
};
layout(location = 0) out vec2 frag;  // AO, the distance it was found at (the upsampling compares them)

vec2 gSize;
ivec2 gLim;
vec3 pointAt(ivec2 t, float d) {
    vec2 uv = (vec2(t) + 0.5) / gSize;
    vec2 ndc = vec2(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0) - uMore.xy;
    return normalize(uF.xyz + ndc.x * uR.xyz + ndc.y * uU.xyz) * d;
}
float distAt(ivec2 t) { return texelFetch(uDist, clamp(t, ivec2(0), gLim), 0).r; }

void main() {
    gSize = vec2(textureSize(uDist, 0));
    gLim = textureSize(uDist, 0) - 1;
    ivec2 t = min(ivec2(gl_FragCoord.xy) * 2, gLim);
    vec2 c0 = texelFetch(uDist, t, 0).rg;
    float d = c0.r;
    if (c0.g <= 0.001 || d >= uP.z) { frag = vec2(1.0, d); return; }
    vec3 P = pointAt(t, d);
    // The normal: each way, toward the neighbour nearer in distance.
    float dl = distAt(t - ivec2(2, 0)), dr = distAt(t + ivec2(2, 0)), du = distAt(t - ivec2(0, 2)), dd = distAt(t + ivec2(0, 2));
    vec3 ex = abs(dl - d) < abs(dr - d) ? P - pointAt(t - ivec2(2, 0), dl) : pointAt(t + ivec2(2, 0), dr) - P;
    vec3 ey = abs(du - d) < abs(dd - d) ? P - pointAt(t - ivec2(0, 2), du) : pointAt(t + ivec2(0, 2), dd) - P;
    vec3 n = cross(ex, ey);
    n = dot(n, n) > 1e-12 ? normalize(n) : -normalize(P);
    if (dot(n, P) > 0.0) n = -n;  // (toward the eye)
    vec3 T = normalize(abs(n.z) < 0.9 ? cross(n, vec3(0.0, 0.0, 1.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
    vec3 B = cross(n, T);
    float jit = fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * uP.w, vec2(0.06711056, 0.00583715))));
    float R = uP.x, bias = 0.03 + 0.002 * d;
    int N = int(uMore.z);
    float occ = 0.0;
    for (int k = 0; k < 16; ++k) {
        if (k >= N) break;
        float xi = (float(k) + 0.5) / float(N);
        float a = (float(k) + jit) * 2.3999632 + jit * 6.2831853;
        vec3 dir = (T * cos(a) + B * sin(a)) * sqrt(xi) + n * sqrt(1.0 - xi);  // (cosine-weighted)
        float len = R * mix(0.15, 1.0, fract(xi * 5.0 + jit));
        vec3 S = P + dir * len + n * bias;
        vec4 c = uViewProj * vec4(S, 1.0);
        if (c.w < 0.1) continue;
        vec2 uv = vec2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
        if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) continue;
        float sd = textureLod(uDist, uv, 0.0).r, sq = length(S);
        float gap = sq - sd;
        if (gap > bias) occ += 1.0 - smoothstep(R, 3.0 * R, gap);
    }
    float fade = 1.0 - smoothstep(0.6 * uP.z, uP.z, d);
    float ao = 1.0 - uP.y * fade * occ / float(N);
    // The frames before, where the last frame saw this point.
    if (uDelta.w > 0.0) {
        vec3 Q = P + uDelta.xyz;  // (from where the camera was)
        vec4 pc = uPrevVP * vec4(Q, 1.0);
        if (pc.w > 0.1) {
            vec2 puv = vec2(0.5 + 0.5 * pc.x / pc.w, 0.5 - 0.5 * pc.y / pc.w);
            if (all(greaterThanEqual(puv, vec2(0.0))) && all(lessThanEqual(puv, vec2(1.0)))) {
                vec2 h = textureLod(uHist, puv, 0.0).rg;
                float q = length(Q);
                float keep = uDelta.w * (1.0 - smoothstep(0.02, 0.06, abs(h.g - q) / q));
                ao = mix(ao, h.r, keep);
            }
        }
    }
    frag = vec2(ao, d);
}
