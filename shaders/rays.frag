#version 450
// Light shafts (rays.hpp): half the resolution. Marches the view ray to
// what the pixel sees (or the shadows' reach), a step's start jittered
// every frame; adds the sunlight the haze scatters toward the eye where
// the sun reaches; blends with the frames before, reprojected (dropped
// where the distance stored there no longer matches: something moved in
// front, or was uncovered). The clouds' shadows: in the light near (with
// the shadow map's), and past the reach (to the edge of their map) the share
// of the haze they cover, which darkens the scene there (the fog has that
// haze's light already): the bands toward and away from a low sun.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uDist;   // the opaque pass's distances (m; the sky 65000)
layout(set = 2, binding = 1) uniform sampler2D uHist;   // the frames before: light (rgb), distance (a)
layout(set = 2, binding = 2) uniform sampler2DArrayShadow uShadowMap;
layout(set = 2, binding = 3) uniform sampler2D uCloudShadow;  // (sky.cpp)
layout(set = 2, binding = 4) uniform sampler2D uShadeHist;    // the frames before: the share in the clouds' shadow
layout(set = 3, binding = 0) uniform RaysU {
    vec4 uF, uR, uU;   // the camera: forward, right / fx, up / fy
    vec4 uSun;         // toward the sun; w: the haze's density (per m)
    vec4 uCol;         // the sunlight (linear); w: strength
    mat4 uPrevVP;      // last frame's camera-relative view matrix
    vec4 uDelta;       // where the camera was then, from now (m); w: the frame
    vec4 uP;           // steps, how far (the shadows' reach, m), forward scattering, history kept
    vec4 uMore;        // how much the clouds' shadows darken the haze past the reach, how far they're marched (m), the far air's haze (per m)
};
layout(set = 3, binding = 1) uniform ShU { mat4 uShadowM[3]; vec4 uShadowTexel; vec4 uShadowOn; vec4 uCloudSh; };
layout(location = 0) out vec4 frag;
layout(location = 1) out float fragShade;

// As the lit shaders' cloudAt (terrain.frag).
float cloudAt(vec3 rel) {
    if (uCloudSh.y <= 0.0 || rel.z > uCloudSh.x) return 1.0;
    vec3 L = normalize(uSun.xyz);
    vec2 q = (rel.xy + L.xy * ((uCloudSh.x - rel.z) / max(L.z, 0.03))) * (1.0 / 120000.0) + uCloudSh.zw;  // (the map: 120 km across)
    float edge = 1.0 - smoothstep(0.4, 0.5, max(abs(q.x), abs(q.y)));
    return mix(1.0, textureLod(uCloudShadow, q + 0.5, 0.0).r, uCloudSh.y * edge);
}

float lit(vec3 rel) {
    for (int k = 0; k < 3; ++k) {
        vec4 c = uShadowM[k] * vec4(rel, 1.0);
        if (max(abs(c.x), abs(c.y)) < 0.98 && c.z < 1.0)
            return texture(uShadowMap, vec4(0.5 + 0.5 * c.x, 0.5 - 0.5 * c.y, float(k), c.z));
    }
    return 1.0;
}

void main() {
    vec3 d = normalize(uF.xyz + vNdc.x * uR.xyz + vNdc.y * uU.xyz);
    // How far: the nearest of the four pixels under this one (not past a tree's edge).
    ivec2 q = ivec2(gl_FragCoord.xy) * 2, lim = textureSize(uDist, 0) - 1;
    float sd = min(min(texelFetch(uDist, min(q, lim), 0).r, texelFetch(uDist, min(q + ivec2(1, 0), lim), 0).r),
                   min(texelFetch(uDist, min(q + ivec2(0, 1), lim), 0).r, texelFetch(uDist, min(q + ivec2(1, 1), lim), 0).r));
    float D = min(sd, uP.y);
    // The march: steps closer together near the eye (t ~ a^2), the start jittered (interleaved gradient noise, moved each frame).
    float n = uP.x;
    vec2 g = gl_FragCoord.xy + 5.588238 * uDelta.w;
    float j = fract(52.9829189 * fract(dot(g, vec2(0.06711056, 0.00583715))));
    float sigma = uSun.w, sum = 0.0;
    for (int i = 0; i < 64; ++i) {
        if (float(i) >= n) break;
        float a = (float(i) + j) / n, t = D * a * a, dt = D * 2.0 * a / n;
        sum += lit(d * t) * cloudAt(d * t) * exp(-sigma * t) * dt;
    }
    // Past the reach: the share of the far air's light (its thin haze, out to the clouds' map) in the clouds' shadow.
    float shade = 0.0;
    float Df = min(sd, uMore.y);
    if (Df > D + 1.0 && uMore.x > 0.0 && uCloudSh.y > 0.0) {
        int M = int(uP.x);  // (as many as near)
        float r = Df / D;
        for (int i = 0; i < 64; ++i) {
            if (i >= M) break;
            float a0 = (float(i) + j) / float(M), t = D * pow(r, a0), dt = t * log(r) / float(M);
            shade += (1.0 - cloudAt(d * t)) * uMore.z * exp(-uMore.z * (t - D)) * dt;  // (the air's own thin haze out there)
        }
    }
    // The haze's phase function: Henyey-Greenstein (forward), with a little scattered every way
    // (little: the sky and the fog have the haze away from the sun already).
    float cs = dot(d, normalize(uSun.xyz)), k = uP.z;
    float hg = (1.0 - k * k) / (12.566371 * pow(1.0 + k * k - 2.0 * k * cs, 1.5));
    float phase = 0.95 * hg + 0.05 / 12.566371;
    vec3 cur = uCol.rgb * (uCol.w * sigma * phase * sum);
    // The frames before, where this pixel's point was then.
    vec3 P = d * D + uDelta.xyz;
    vec4 c = uPrevVP * vec4(P, 1.0);
    vec3 col = cur;
    float sh = shade;
    if (c.w > 0.1 && uP.w > 0.0) {
        vec2 hu = vec2(0.5 + 0.5 * c.x / c.w, 0.5 - 0.5 * c.y / c.w);
        if (all(greaterThan(hu, vec2(0.0))) && all(lessThan(hu, vec2(1.0)))) {
            vec4 h = textureLod(uHist, hu, 0.0);
            float e = min(length(P), uP.y);
            if (abs(h.a - e) < 0.08 * e + 1.0) col = mix(cur, h.rgb, uP.w), sh = mix(shade, textureLod(uShadeHist, hu, 0.0).r, uP.w);
        }
    }
    frag = vec4(col, D);
    fragShade = sh;
}
