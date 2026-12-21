// Screen-space reflections (water.frag, carrefl.frag): needs uScene (the
// opaque pass's colour, linear) and uSceneDist (its distances, m) declared
// before it. VP: the camera-relative view matrix; jit: TAA on (fewer steps);
// underZ: what the screen has below this height (camera-relative) along the ray
// isn't what it meets (the water's bed through it; -1e9: none); startOff: a
// crossing straight off the start is kept however far behind (rising out of
// the surface: a bank over the water).
// Where the screen sees what the reflected ray meets. Marched across the
// screen, not along the ray: the ray from here to far out (or to just short
// of the eye) projected and cut to the screen's edges, then even steps over
// that line in the picture (each step's distance along the ray from its 1/w,
// in step with the perspective), so no part of what it crosses is skipped
// more than another. A hit where it passes just behind what the opaque pass
// drew there, bisected to the pixel, kept if it met a surface there (near one
// side or the other: not passed behind the edge of something nearer, far from
// both), or rose into it straight off the water. Returns its colour, a = how much to
// trust it (0: the cube). (The steps closer together near the start; the same
// on every frame: the waves change the rays every frame, so TAA can't blend
// away steps that differ. With TAA fewer of them. If no crossing meets a
// surface, the first that went in not far behind: a tree's leaves, the ray
// on into the crown, not the sky through the gaps.)
vec4 ssrTrace(vec3 P, vec3 R, mat4 VP, bool jit, float underZ, bool startOff) {
    int kSteps = jit ? 28 : 40;
    vec4 c0 = VP * vec4(P, 1.0), dc = VP * vec4(R, 0.0);
    float tEnd = 2000.0;
    if (c0.w + dc.w * tEnd < 0.2) tEnd = (0.2 - c0.w) / dc.w;  // (toward the eye: stopped short of it)
    vec4 c1 = c0 + dc * tEnd;
    vec2 u0 = vec2(0.5 + 0.5 * c0.x / c0.w, 0.5 - 0.5 * c0.y / c0.w), u1 = vec2(0.5 + 0.5 * c1.x / c1.w, 0.5 - 0.5 * c1.y / c1.w);
    float k0 = 1.0 / c0.w, k1 = 1.0 / c1.w;
    // (Cut to the screen.)
    vec2 du = u1 - u0;
    vec2 sd2 = vec2(abs(du.x) > 1e-6 ? ((du.x > 0.0 ? 1.0 : 0.0) - u0.x) / du.x : 1.0, abs(du.y) > 1e-6 ? ((du.y > 0.0 ? 1.0 : 0.0) - u0.y) / du.y : 1.0);
    float sMax = clamp(min(sd2.x, sd2.y), 0.0, 1.0);
    vec2 px = vec2(textureSize(uSceneDist, 0));
    float lenPx = length(du * px) * sMax;
    if (lenPx < 2.0) return vec4(0.0);
    float s0 = min(2.0 / lenPx, 0.05) * sMax;  // (a couple of pixels off: not the water itself)
    const float jt = 0.5;
    vec2 fb = vec2(-1.0);  // (the first crossing turned down, if near enough: a tree's leaves, a way into it)
    float sPrev = 0.0, tPrev = 0.0;
    bool wasUnder = startOff;
    for (int i = 0; i < 40; ++i) {
        if (i >= kSteps) break;
        // (Closer together near the start, a pixel or so: what's close by, a bank right over the
        // water, takes little of the screen and is stepped over by even steps.)
        float q = (float(i) + jt) / float(kSteps);
        float sv = s0 + (sMax - s0) * q * sqrt(q);
        if (sv > sMax) break;
        float t = tEnd * sv * k1 / mix(k0, k1, sv);
        vec3 Q = P + R * t;
        vec2 uv = mix(u0, u1, sv);
        float sd = textureLod(uSceneDist, uv, 0.0).r, qd = length(Q);
        // (What the screen has there, under the water's surface: the bed seen through other water, not what the ray meets.)
        bool under = Q.z * (sd / qd) < underZ;
        if (qd > sd && sd < 60000.0 && !under) {
            // Crossed: bisected to the pixel, then kept only if it met a surface there (not passed
            // behind the edge of something nearer: then far from both sides).
            float a = sPrev, b = sv;
            for (int k = 0; k < 6; ++k) {
                float m = 0.5 * (a + b);
                float tm = tEnd * m * k1 / mix(k0, k1, m);
                if (length(P + R * tm) > textureLod(uSceneDist, mix(u0, u1, m), 0.0).r) b = m; else a = m;
            }
            uv = mix(u0, u1, b);
            float tb = tEnd * b * k1 / mix(k0, k1, b), qb = length(P + R * tb);
            float ta = tEnd * a * k1 / mix(k0, k1, a), qa = length(P + R * ta);
            float gap = min(qb - textureLod(uSceneDist, uv, 0.0).r, textureLod(uSceneDist, mix(u0, u1, a), 0.0).r - qa);
            if (wasUnder || gap < max(1.5, 0.05 * qb)) {  // (just off the water: into what rises from it, a bank)
                // (Faded only toward the edge it was heading for: how far on it had to go there.)
                float e = sMax < 1.0 ? smoothstep(0.0, 0.08, (sMax - b) * length(du)) : 1.0;
                return vec4(textureLod(uScene, uv, 0.0).rgb, e);
            }
            if (fb.x < 0.0 && gap < 0.25 * qb) fb = uv;
        }
        sPrev = sv, tPrev = t, wasUnder = under;
    }
    if (fb.x >= 0.0) return vec4(textureLod(uScene, fb, 0.0).rgb, 1.0);
    return vec4(0.0);
}

