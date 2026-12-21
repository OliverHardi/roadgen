// Temporal anti-aliasing's resolve, and upscale (taa.hpp), for taa.frag
// (which defines TAA_SCENE, TAA_DIST, TAA_HIST, TAA_MOTION, TAA_UBO: its bindings): at the window's size, this frame (drawn smaller,
// with a sub-pixel offset) blended with the frames before, reprojected by
// the camera's motion and the opaque pass's distances, clipped to this
// frame's colours round the pixel. Fifteen looks: five of this frame (a
// cross: its colours, and the nearest thing for the motion), five of the
// history (Catmull-Rom).
layout(set = 2, binding = TAA_SCENE) uniform sampler2D uScene;  // this frame (linear), the render size
layout(set = 2, binding = TAA_DIST) uniform sampler2D uDist;   // its distances (m; the sky 65000)
layout(set = 2, binding = TAA_HIST) uniform sampler2D uHist;   // the frames before (linear), the window's size
layout(set = 2, binding = TAA_PREVDIST) uniform sampler2D uPrevDist;  // last frame's distances (m), the window's size (what the history saw)
layout(set = 2, binding = TAA_MOTION) uniform sampler2D uMotion;  // things moving on their own: where they were (uv, from now; a: there's one), the render size
layout(set = 3, binding = TAA_UBO) uniform TaaU {
    vec4 uF, uR, uU;   // the camera: forward, right / fx, up / fy; uF.w, uR.w: this frame's offset (NDC)
    mat4 uPrevVP;      // last frame's camera-relative view matrix (unjittered)
    vec4 uDelta;       // where the camera was then, from now (m)
    vec4 uP;           // history kept (0: none), the clip's leeway (spreads), motion vectors (1: read uMotion)
    vec4 uSize;        // the render size, the window's
};

vec3 toYCoCg(vec3 c) { return vec3(0.25 * c.r + 0.5 * c.g + 0.25 * c.b, 0.5 * c.r - 0.5 * c.b, -0.25 * c.r + 0.5 * c.g - 0.25 * c.b); }
vec3 fromYCoCg(vec3 c) { return vec3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z); }
float taaLuma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

// The history, Catmull-Rom filtered (five bilinear looks).
vec3 history(vec2 uv) {
    vec2 size = uSize.zw;
    vec2 sp = uv * size, t1 = floor(sp - 0.5) + 0.5, f = sp - t1;
    vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f)), w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f)), w3 = f * f * (-0.5 + 0.5 * f);
    vec2 w12 = w1 + w2, t12 = (t1 + w2 / w12) / size, t0 = (t1 - 1.0) / size, t3 = (t1 + 2.0) / size;
    vec3 c = textureLod(uHist, vec2(t12.x, t0.y), 0.0).rgb * (w12.x * w0.y) + textureLod(uHist, vec2(t0.x, t12.y), 0.0).rgb * (w0.x * w12.y) +
             textureLod(uHist, t12, 0.0).rgb * (w12.x * w12.y) + textureLod(uHist, vec2(t3.x, t12.y), 0.0).rgb * (w3.x * w12.y) +
             textureLod(uHist, vec2(t12.x, t3.y), 0.0).rgb * (w12.x * w3.y);
    float ws = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(c / ws, vec3(0.0));
}

// The history pulled into the box round the mean (toward its middle, along the line to it).
vec3 clipBox(vec3 h, vec3 lo, vec3 hi) {
    vec3 c = 0.5 * (hi + lo), e = 0.5 * (hi - lo) + 1e-4, v = h - c;
    vec3 a = abs(v / e);
    float m = max(a.x, max(a.y, a.z));
    return m > 1.0 ? c + v / m : h;
}

// distOut: this pixel's distance, for the next frame's (uPrevDist).
vec3 taaResolve(vec2 ndc, out float distOut) {
    vec2 uvOut = vec2(0.5 + 0.5 * ndc.x, 0.5 - 0.5 * ndc.y);
    // This frame's samples, without the offset, sit at i + 0.5 - j (render pixels); the nearest to this window pixel.
    vec2 jpx = vec2(uF.w, -uR.w) * 0.5 * uSize.xy;
    vec2 q = uvOut * uSize.xy;
    ivec2 lim = ivec2(uSize.xy) - 1;
    ivec2 i = clamp(ivec2(floor(q + jpx)), ivec2(0), lim);
    vec2 dpx = q - (vec2(i) + 0.5 - jpx);
    // The cross round it: colours (mean, spread) and the nearest thing.
    const ivec2 offs[5] = ivec2[5](ivec2(0, 0), ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
    vec3 cur = vec3(0.0), m1 = vec3(0.0), m2 = vec3(0.0);
    for (int k = 0; k < 5; ++k) {
        vec3 c = texelFetch(uScene, clamp(i + offs[k], ivec2(0), lim), 0).rgb;
        if (k == 0) cur = c;
        vec3 y = toYCoCg(c);
        m1 += y, m2 += y * y;
    }
    // The nearest of the four render pixels round this window pixel (one gathered look: w, z / x, y as gather orders them).
    vec2 g0 = floor(q - 0.5);
    vec4 gd = textureGather(uDist, (g0 + 1.0) / uSize.xy, 0);
    float near = gd.w;
    ivec2 nearOff = ivec2(g0) - i;
    if (gd.z < near) near = gd.z, nearOff = ivec2(g0) + ivec2(1, 0) - i;
    if (gd.x < near) near = gd.x, nearOff = ivec2(g0) + ivec2(0, 1) - i;
    if (gd.y < near) near = gd.y, nearOff = ivec2(g0) + ivec2(1, 1) - i;
    distOut = near;
    m1 /= 5.0, m2 /= 5.0;
    vec3 sigma = sqrt(max(m2 - m1 * m1, vec3(0.0)));
    vec3 lo = m1 - uP.y * sigma, hi = m1 + uP.y * sigma;
    vec3 smooth_ = max(textureLod(uScene, uvOut, 0.0).rgb, vec3(0.0));  // (bilinear: where there's no history)
    if (uP.x <= 0.0) return smooth_;

    // Where the nearest point round here was last frame (its own ray), the motion carried to this pixel.
    vec2 sN = vec2(i + nearOff) + 0.5 - jpx;  // (its sample, without the offset; render pixels)
    vec2 uvN = sN / uSize.xy;
    vec2 ndcN = vec2(uvN.x * 2.0 - 1.0, 1.0 - uvN.y * 2.0);
    vec3 d = normalize(uF.xyz + ndcN.x * uR.xyz + ndcN.y * uU.xyz);
    vec4 c = uPrevVP * vec4(d * near + uDelta.xyz, 1.0);
    vec2 uvPrev = vec2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
    vec2 uv = uvOut + (uvPrev - uvN);
    bool behind = c.w <= 0.1, own = false;
    float keep = uP.x;
    // ... unless it moved on its own: its own motion.
    if (uP.z > 0.5) {
        vec4 mv = texelFetch(uMotion, clamp(i + nearOff, ivec2(0), lim), 0);
        if (mv.a > 0.5) uv = uvOut + mv.xy, behind = false, own = true;
    }
    if (behind || any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return smooth_;
    // Uncovered (something nearer stood there last frame, a car that's moved on): the history there is of that, not this.
    // (The farthest of the four round it: a still edge's jitter doesn't count.)
    if (!own) {
        vec4 pd = textureGather(uPrevDist, uv, 0);
        float was = max(max(pd.x, pd.y), max(pd.z, pd.w)), expect = length(d * near + uDelta.xyz);
        if (was < expect * 0.96 - 0.3) return smooth_;
    }

    vec3 h = fromYCoCg(clipBox(toYCoCg(history(uv)), lo, hi));
    // This frame's share: as much as its sample lands near this pixel's middle (in window pixels), weighted by brightness.
    vec2 dw = dpx * (uSize.zw / uSize.xy);
    float near_ = exp(-2.0 * dot(dw, dw));
    float wc = (1.0 - keep) * near_ / (1.0 + taaLuma(cur));
    float wh = keep / (1.0 + taaLuma(h));
    return (cur * wc + h * wh) / (wc + wh);
}
