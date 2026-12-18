#version 450
// The clouds (sky.cpp), at half the view's resolution into their own
// texture (the sky pass composes them): a heightfield of tops over a flat
// base (a tiling 2D noise: the cores rise higher, rounded tops, the bottom
// lifting toward the edge so the rim is round) eroded by a 3D billowed
// noise. The way in is found on the coarse shape alone (one look a step:
// exactly at the base, else a search of 6..20 jittered steps and a
// bisection), then 5 short steps in with the full density, each lit by one
// look toward the sun (self-shadowing; the silver lining by the phase) and
// the sky's ambient (darker underneath). Out: what they add (rgb) and how
// much of the sky behind still shows (a), both hazed with distance. Behind
// them a flat cirrus sheet (two looks); both layers follow the Earth's
// curvature, so they fall toward the horizon (and a little past 0 degrees).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uNoise;   // r: the shapes (2D)
layout(set = 2, binding = 1) uniform sampler3D uDetail;  // billowed 3D detail
layout(set = 3, binding = 0) uniform SkyU {
    vec4 uSunDir;
    vec4 uF, uR, uU;      // camera: forward, right / fx, up / fy
    vec4 uFog;            // fog away from the sun (linear); w: exposure
    vec4 uFogSun;         // toward it; w: how tightly
    vec4 uSunRad;         // the sun's radiance here; w: night
    vec4 uAmbRad;         // the sky's; w: radians a pixel
    vec4 uCloud;          // coverage, base and top over the camera (m), density
    vec4 uCloudMore;      // the noise's frame under the camera (m), its period (m), on
    vec4 uCirrus;         // amount, height over the camera (m), scale, the camera's height (m)
    vec4 uCirrusMore;     // its noise's frame under the camera (m), its period (m), the curvature (1 / 2R, scaled)
};
layout(location = 0) out vec4 frag;
#ifdef CUBE
// CUBE: a face of the sky's cube (sky.cpp: the water's reflections where the
// screen has nothing): the sky's radiance behind the clouds, to display, into
// the fog toward the horizon, as sky.frag and cloudover.frag have them.
layout(set = 2, binding = 2) uniform sampler2D uLut;
vec3 skyRad(vec3 d) {
    vec2 dh = d.xy, sh = uSunDir.xy;
    float ld = length(dh), ls = length(sh);
    float c = ld > 1e-5 && ls > 1e-5 ? dot(dh / ld, sh / ls) : 1.0;
    float az = acos(clamp(c, -1.0, 1.0)) / 3.14159265;
    float l = asin(clamp(d.z, -1.0, 1.0)) / (0.5 * 3.14159265);
    float v = 0.5 + 0.5 * sign(l) * sqrt(abs(l));
    return texture(uLut, vec2(az, v) * (63.0 / 64.0) + 0.5 / 64.0).rgb;
}
#elif !defined(SHADOW)
layout(location = 1) out vec2 fragDist;   // to the cumulus (m; far: none, the cirrus is past all the ground)
#endif

const float PI = 3.14159265;

float hg(float c, float g) {
    float g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(1.0 + g2 - 2.0 * g * c, 1.5));
}

// How far inside (> 0) a point is, by the shape n (0..1) at its column and h up the slab.
float shape(float n, float h, out float core) {
    core = (n - (1.0 - uCloud.x)) / 0.2;  // 0 at the edge, 1 a thick core
    if (core <= 0.0) return -1.0;
    float top = pow(min(core, 1.0), 0.65);
    float bot = 0.32 * (1.0 - smoothstep(0.0, 0.55, core));
    return min(top - h, h - bot);
}
float coarse(vec2 xy, float h, float lod) {  // (the detail at its mean)
    float core;
    return shape(0.72 * textureLod(uNoise, xy / uCloudMore.z, lod).r + 0.14, h, core);
}
float densityAt(vec2 xy, float h, float lod) {
    float wd = 0.28 * (1.0 - smoothstep(1.0, 3.5, lod));  // (the detail faded out far off, where it would only shimmer)
    vec3 dq = vec3(xy, h * (uCloud.z - uCloud.y)) / (uCloudMore.z / 8.0);
    float n = 0.72 * textureLod(uNoise, xy / uCloudMore.z, lod).r + (wd > 0.0 ? wd * textureLod(uDetail, dq, 0.0).r : 0.0) + (0.28 - wd) * 0.5;
    float core;
    float f = shape(n, h, core);
    return f > 0.0 ? clamp(f * 7.0, 0.0, 1.0) * min(core * 3.0, 1.0) : 0.0;
}

// The Earth's curvature: a ray's height over the camera's ground level at
// distance t is d.z t + (1 - d.z^2) t^2 / 2R (the surface falls away), and
// the distance at which it reaches a height H over the camera.
#define kCurve (uCirrusMore.w)  // (1 / 2R times the setting)
float heightAt(vec3 d, float t) { return d.z * t + (1.0 - d.z * d.z) * kCurve * t * t; }
float reach(vec3 d, float H) {  // (H > 0; the stable root)
    float a = (1.0 - d.z * d.z) * kCurve;
    return 2.0 * H / (d.z + sqrt(d.z * d.z + 4.0 * a * H));
}

// Cirrus: one flat sheet high up, fibrous streaks (along x) gathered
// into patches (two looks), thin and lit mostly forward (ice). Out: what
// it adds, how much shows through. (Before any branch: its mips by the
// screen's derivatives.)
vec4 cirrus(vec3 d, float cs) {
    if (uCirrus.x <= 0.0 || uCirrus.y <= 0.0) return vec4(0.0, 0.0, 0.0, 1.0);
    float t = min(reach(d, uCirrus.y), 400000.0);
    vec2 xy = uCirrusMore.xy + d.xy * t;  // (its own frame, wrapped at the patches' period, drifting faster)
    float P = uCirrusMore.z;
    float patches = texture(uNoise, xy / P + vec2(0.31, 0.77)).r;
    vec2 sn = texture(uNoise, vec2(xy.x / P, xy.y * 7.0 / P) + vec2(0.13, 0.52)).rg;  // (7 times longer than wide: tiles within the period)
    float streak = 0.6 * sn.r + 0.4 * sn.g;  // (the billowed one alone is scratchy)
    float c = clamp((0.55 * patches + 0.45 * streak - (1.0 - 0.6 * uCirrus.x)) * 3.5, 0.0, 1.0) * streak;
    float al = c * 0.6 * min(uCirrus.x * 2.0, 1.0);
    al *= smoothstep(-0.01, 0.03, d.z + 0.02);  // (not past the horizon's dip)
    vec3 S = uSunRad.rgb * (hg(cs, 0.8) * 0.7 + 0.05) + uAmbRad.rgb * 0.9;
    float haze = 1.0 - exp(-t / 90000.0);
    return vec4(S * al * (1.0 - haze), 1.0 - al * (1.0 - haze));
}

// Smooth value noise in [0, 1] (smoothstepped between hashed corners), cells of c m.
float hash2(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float valueNoise(vec2 x, float c) {
    vec2 q = x / c, i = floor(q), f = q - i;
    f = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash2(i), hash2(i + vec2(1, 0)), f.x), mix(hash2(i + vec2(0, 1)), hash2(i + vec2(1, 1)), f.x), f.y);
}
float startAt(vec2 xy, float foot) {  // (foot: a pixel's size there, m)
    float L = log2(max(foot * 2.0, 1.0)), l0 = floor(L);
    return mix(valueNoise(xy, exp2(l0)), valueNoise(xy, exp2(l0 + 1.0)), L - l0);
}

// The cumulus (as above): what they add, how much shows through.
vec4 cumulus(vec3 d, vec3 s, float cs, out float dist) {
    dist = 1e9;
    if (uCloudMore.w < 0.5 || uCloud.y <= 0.0) return vec4(0.0, 0.0, 0.0, 1.0);
    float thick = uCloud.z - uCloud.y;
    if (d.z < -0.05) return vec4(0.0, 0.0, 0.0, 1.0);
    float t0 = reach(d, uCloud.y), t1 = min(reach(d, uCloud.z), 160000.0);
    if (t0 >= t1) return vec4(0.0, 0.0, 0.0, 1.0);
    float lod0 = uAmbRad.w / max(d.z, 0.2) / (uCloudMore.z / 256.0);
    int N = clamp(int((t1 - t0) / 500.0), 6, 20);
    float dt = (t1 - t0) / float(N);
    // The search's start: smooth noise on the cloud base where the ray meets it
    // (in the clouds' own frame, drifting with them), its cells about a pixel's
    // footprint there (two sizes blended): the same spot of sky always starts
    // the same way, however the view turns, and neighbours alike (no speckle).
    float j = startAt(uCloudMore.xy + d.xy * t0, t0 * uAmbRad.w / max(d.z, 0.05));
    float hit = -1.0, prev = t0, best = -1e9, bestT = t0;
    if (coarse(uCloudMore.xy + d.xy * t0, 0.0, log2(max(t0 * lod0, 1.0))) >= 0.0) hit = t0;  // under a flat base: there
    for (int i = 0; i < N && hit < 0.0; ++i) {
        float t = t0 + (float(i) + j) * dt;
        float c = coarse(uCloudMore.xy + d.xy * t, (heightAt(d, t) - uCloud.y) / thick, log2(max(t * lod0, 1.0)));
        if (c > 0.0) hit = t;
        else prev = t;
        if (c > best) best = c, bestT = t;
    }
    if (hit < 0.0) {  // a near miss (a thin rim between two steps): shade from the closest look, so rims don't speckle
        if (best < -0.05) return vec4(0.0, 0.0, 0.0, 1.0);
        hit = prev = max(t0, bestT - 0.5 * dt);
    }
    if (hit > t0) {
        float a = prev, b = hit;
        for (int k = 0; k < 6; ++k) {  // (to a 64th of a step: where the march in starts hardly depends on the search's start)
            float m = 0.5 * (a + b);
            if (coarse(uCloudMore.xy + d.xy * m, (heightAt(d, m) - uCloud.y) / thick, log2(max(m * lod0, 1.0))) > 0.0) b = m; else a = m;
        }
        hit = a;  // (just outside: the detail may reach out past the coarse shape)
    }
    float ph = mix(hg(cs, 0.65), hg(cs, -0.2), 0.3);
    float sigma = 0.01 * uCloud.w;  // per m in a core
    float ds = max(110.0, hit * 0.004), T = 1.0;
    vec3 C = vec3(0.0);
    const float lightStep = 300.0;
    for (int i = 0; i < 5; ++i) {
        float t = hit + (float(i) + 0.5) * ds;
        vec2 xy = uCloudMore.xy + d.xy * t;
        float h = (heightAt(d, t) - uCloud.y) / thick;
        float lod = log2(max(t * lod0, 1.0));
        float den = densityAt(xy, h, lod);
        if (den <= 0.0) continue;
        float tl = exp(-max(coarse(xy + s.xy * lightStep, h + s.z * lightStep / thick, lod), 0.0) * 7.0 * sigma * lightStep * 1.5);
        tl *= mix(0.4, 1.0, clamp(h, 0.0, 1.0));  // (the rest of the cloud above)
        vec3 S = uSunRad.rgb * (tl * (ph + 0.05) + 0.015) + uAmbRad.rgb * mix(0.5, 1.2, clamp(h, 0.0, 1.0));
        float al = 1.0 - exp(-den * sigma * ds);
        C += T * al * S;
        T *= 1.0 - al;
    }
    float haze = 1.0 - exp(-hit / 38000.0);  // the air between
    if (T < 0.995) dist = hit;
    return vec4(C * (1.0 - haze), T * (1.0 - haze) + haze);
}

#ifdef SHADOW
// The cumulus' shadow (sky.cpp): a map laid on the clouds' base round the
// camera (120 km across); each texel the sunlight let through the slab along
// the sun's ray up from it (8 looks at the full density).
const float kShadowSize = 120000.0;
void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    vec2 xy = (uv - 0.5) * kShadowSize;
    vec3 s = normalize(uSunDir.xyz);
    float thick = uCloud.z - uCloud.y;
    if (uCloudMore.w < 0.5 || s.z < 0.02 || thick <= 0.0) { frag = vec4(1.0); return; }
    float len = min(thick / s.z, 12000.0), dt = len / 8.0;
    float lod = log2(max(1.0, (kShadowSize / 2048.0) / (uCloudMore.z / 256.0)));
    float sum = 0.0;
    for (int i = 0; i < 8; ++i) {
        float t = (float(i) + 0.5) * dt;
        sum += densityAt(uCloudMore.xy + xy + s.xy * t, t * s.z / thick, lod) * dt;
    }
    frag = vec4(exp(-sum * 0.01 * uCloud.w * 3.0));
}
#else
void main() {
    vec3 d = normalize(uF.xyz + vNdc.x * uR.xyz + vNdc.y * uU.xyz);
    float cs = dot(d, uSunDir.xyz);
    vec4 ci = cirrus(d, cs);
    float dist;
    vec4 cu = cumulus(d, uSunDir.xyz, cs, dist);
#ifdef CUBE
    float Rc = uCirrusMore.w > 0.0 ? 0.5 / uCirrusMore.w : 1e30;
    float rr = Rc / (Rc + max(uCirrus.w, 0.0));
    float dip = uCirrusMore.w > 0.0 ? -sqrt(max(0.0, 1.0 - rr * rr)) : 0.0;
    vec3 rad = skyRad(vec3(d.xy, max(d.z, dip))) * (cu.a * ci.a) + cu.rgb + cu.a * ci.rgb;
    vec3 col = rad * uFog.w;  // (linear, as the sky)
    vec3 fogc = mix(uFog.rgb, uFogSun.rgb, pow(0.5 + 0.5 * cs, uFogSun.w));
    frag = vec4(pow(mix(sqrt(fogc), sqrt(col), smoothstep(dip, dip + 0.045, d.z)), vec3(2.0)), 1.0);
#else
    frag = vec4(cu.rgb + cu.a * ci.rgb, cu.a * ci.a);  // (the cumulus in front)
    fragDist = vec2(dist, 0.0);
#endif
}
#endif
