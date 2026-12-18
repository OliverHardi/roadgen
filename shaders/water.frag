#version 450
// Water (water.hpp): the surface's waves (a tiling texture of slopes, three
// layers turned and drifting their own ways),
// reflections traced through the opaque pass's colour and distances (the
// screen) and the sky's cube where they leave it, the bed seen through it
// (the opaque pass's colour, shifted by the waves), fading over the depth of
// water the light crosses into the water's own colour, the sun's glint,
// foam at the shore. Slightly stylised: a clean colour ramp,
// foam in soft bands. Drawn after the opaque pass, over it: what's behind is
// read, not blended (in the fog, toward the fog colour).
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec2 vT;
layout(location = 2) flat in float vLayer;
layout(location = 3) flat in float vSpacing;  // m between height samples
layout(set = 2, binding = 0) uniform sampler2DArray uHeights;  // (height, forest, detail mask, water surface)
layout(set = 2, binding = 1) uniform sampler2D uWaves;         // slopes (rg about 0.5), foam (b), height (a)
layout(set = 2, binding = 2) uniform sampler2D uScene;         // the opaque pass's colour (linear)
layout(set = 2, binding = 3) uniform sampler2D uSceneDist;     // ... its distances (m)
layout(set = 2, binding = 4) uniform samplerCube uCube;        // the sky round the camera (linear)
layout(set = 2, binding = 5) uniform sampler2D uSsr;           // the reflections traced at half the resolution (premultiplied, weight; TRACE draws them)
// (The terrain's block: only the sun, fog and params are used here.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; };
layout(set = 3, binding = 2) uniform WaterU {
    mat4 uViewProj;
    vec4 uWave;     // size, strength, time (waves), river flow speed
    vec4 uShallow;  // the colour white light has after `clarity` m of water (rgb), clarity (m)
    vec4 uDeep;     // a tint on the light the water scatters back (rgb), foam
    vec4 uMore;     // screen reflections on, refraction, glint, the cube ready
    vec4 uCamMod;   // the camera's xy mod 4096 m, time (s), reflectivity (against Fresnel's)
    vec4 uExtra;    // murk (scattering per m), -, -, -
};
layout(location = 0) out vec4 frag;

const int B = 2;  // tile border (samples)
vec4 T(ivec2 t) { return texelFetch(uHeights, ivec3(clamp(t, ivec2(-B), ivec2(32 + B)) + B, int(vLayer)), 0); }

// The sky's light, the fog toward the sun, the sun's shadows (shadows.cpp).
layout(set = 3, binding = 1) uniform SkyU { vec4 uSunCol; vec4 uAmbCol; vec4 uFogSun; mat4 uShadowM[3]; vec4 uShadowTexel; vec4 uShadowOn; vec4 uCloudSh; vec4 uJit; };
layout(set = 2, binding = 7) uniform sampler2DArrayShadow uShadowMap;
// The clouds' shadow (sky.cpp): what of the sunlight gets through the
// cumulus over the point, from a map of it laid on the clouds' base round
// the camera (the sun's ray from the point up to the base finds its texel).
// uCloudSh: the base over the camera (m), strength (0: none), the camera from the map's middle (in its sizes).
layout(set = 2, binding = 8) uniform sampler2D uCloudShadow;
float cloudAt(vec3 rel) {
    if (uCloudSh.y <= 0.0 || rel.z > uCloudSh.x) return 1.0;
    vec3 L = normalize(uSun.xyz);
    vec2 q = (rel.xy + L.xy * ((uCloudSh.x - rel.z) / max(L.z, 0.03))) * (1.0 / 120000.0) + uCloudSh.zw;  // (the map: 120 km across)
    float edge = 1.0 - smoothstep(0.4, 0.5, max(abs(q.x), abs(q.y)));
    return mix(1.0, texture(uCloudShadow, q + 0.5).r, uCloudSh.y * edge);
}
float shadowMapAt(vec3 rel, vec3 n);
float shadowAt(vec3 rel, vec3 n) { return shadowMapAt(rel, n) * cloudAt(rel); }
float shadowMapAt(vec3 rel, vec3 n) {
    if (uShadowOn.x < 0.5) return 1.0;
    float d = length(rel);
    if (d >= uShadowOn.y) return 1.0;
    vec3 L = normalize(uSun.xyz);
    for (int k = 0; k < 3; ++k) {
        float tx = uShadowTexel[k];
        vec4 c = uShadowM[k] * vec4(rel + n * (1.5 * tx) + L * (0.5 * tx), 1.0);
        if (max(abs(c.x), abs(c.y)) < 0.98 && c.z < 1.0) {
            vec2 uv = vec2(0.5 + 0.5 * c.x, 0.5 - 0.5 * c.y);
            float o = 0.5 * uShadowOn.z;
            float s;
            if (uJit.x > 0.5) {  // (TAA blends it: one look, turned a pixel and a frame on, as far out as the four's)
                float a = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * uJit.y, vec2(0.06711056, 0.00583715))));
                s = 4.0 * texture(uShadowMap, vec4(uv + o * 1.4142 * vec2(cos(a), sin(a)), float(k), c.z));
            } else
                s = texture(uShadowMap, vec4(uv + vec2(-o, -o), float(k), c.z)) + texture(uShadowMap, vec4(uv + vec2(o, -o), float(k), c.z)) +
                    texture(uShadowMap, vec4(uv + vec2(-o, o), float(k), c.z)) + texture(uShadowMap, vec4(uv + vec2(o, o), float(k), c.z));
            s = mix(0.25 * s, 1.0, smoothstep(uShadowTexel.w, uShadowOn.y, d));
            return 1.0 - uShadowOn.w * (1.0 - s);
        }
    }
    return 1.0;
}
// The scene is drawn in linear light (HDR; exposed and tone-mapped after,
// post.cpp): colours worked out the old way, as display values, go over by
// their gamma. The fog colours are linear (sky.cpp), but the fog is mixed
// in as it always was, over display values (by gamma alone, so fully
// fogged is the sky's own linear colour at the horizon).
vec3 toLinear(vec3 c) { return pow(max(c, vec3(0.0)), vec3(2.2)); }
vec3 toDisplay(vec3 c) { return pow(max(c, vec3(0.0)), vec3(1.0 / 2.2)); }
vec3 fogAt(vec3 rel) { return mix(uFogColor.rgb, uFogSun.rgb, pow(0.5 + 0.5 * dot(normalize(rel), normalize(uSun.xyz)), uFogSun.w)); }

vec2 slope(vec2 p, float P) { return texture(uWaves, p / P).rg * 2.0 - 1.0; }

// The waves' slope at world point w (mod 4096 m): three layers (61, 23 and
// 8.7 m a tile at size 1), each turned its own way and drifting its own way:
// scales that don't divide each other and turned grids, so no repeat lines up.
vec2 turned(vec2 p, float P, float a, vec2 drift) {
    vec2 cs = vec2(cos(a), sin(a));
    vec2 q = vec2(cs.x * p.x - cs.y * p.y, cs.y * p.x + cs.x * p.y) + drift;
    vec2 g = slope(q, P);
    return vec2(cs.x * g.x + cs.y * g.y, -cs.y * g.x + cs.x * g.y);  // (back into the world's axes)
}
vec2 waves(vec2 w, float t) {
    float S = uWave.x;
    return 0.5 * turned(w, 61.0 * S, 0.0, vec2(0.9, 0.4) * t * 1.3) + 0.35 * turned(w, 23.0 * S, 0.65, vec2(-0.5, 0.8) * t * 0.9) +
           0.25 * turned(w, 8.7 * S, -1.07, vec2(0.3, -0.9) * t * 0.6);
}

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
vec4 trace(vec3 P, vec3 R) {
    bool jit = uJit.x > 0.5;
    int kSteps = jit ? 28 : 40;
    vec4 c0 = uViewProj * vec4(P, 1.0), dc = uViewProj * vec4(R, 0.0);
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
    bool wasUnder = true;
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
        bool under = Q.z * (sd / qd) < P.z - 0.3;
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

// A height sample's river flow (m/s), packed by the tile build: the
// direction in 1024ths of a turn, plus the speed / 4 as the fraction.
vec2 flowOf(float b) {
    if (b < 0.0) return vec2(0.0);  // (dry: the bank's height, see the tile build)
    float a = floor(b) * (6.2831853 / 1024.0);
    return vec2(cos(a), sin(a)) * fract(b) * 4.0;
}

void main() {
#ifdef TRACE
    // (No depth here: not where the opaque pass drew something in front. First: one look, where the
    // mesh is mostly under the ground or behind it.)
    if (textureLod(uSceneDist, gl_FragCoord.xy * 2.0 / vec2(textureSize(uSceneDist, 0)), 0.0).r < length(vRel) - 0.5) discard;
#endif
    // The ground and the surface under this pixel (bilinear, as the terrain
    // interpolates them): the water's depth here.
    vec2 f = floor(vT), wt = vT - f;
    ivec2 i = ivec2(f);
    vec4 g00 = T(i), g10 = T(i + ivec2(1, 0)), g01 = T(i + ivec2(0, 1)), g11 = T(i + ivec2(1, 1));
    vec4 g = mix(mix(g00, g10, wt.x), mix(g01, g11, wt.x), wt.y);
    float depth = g.a - g.r;
    if (depth <= 0.02) discard;  // dry: the water's mesh reaches past the banks
    if (g.g < -0.5) discard;     // filled over by a road's earthworks (view3d.cpp)
    float dist = length(vRel);
    vec3 V = -vRel / dist;
    vec3 L = normalize(uSun.xyz);
    if (uParams.z > 0.5) {  // wireframe: lighter lines
        frag = vec4(toLinear(vec3(0.24, 0.47, 0.55) * 0.55 + 0.25), 1.0);
        return;
    }

    // Waves, calmer with distance (and their texture's mips), none in a puddle.
    vec2 w = uCamMod.xy + vRel.xy;
    float t = uWave.z;
    float k = uWave.y * mix(1.0, 0.35, smoothstep(40.0, 900.0, dist)) * smoothstep(0.02, 0.4, depth);
    // On a river the waves ride the flow: two copies carried along it, each
    // for a few seconds before it snaps back, cross-faded so neither shows
    // its stretch or its snap (a flow map).
    vec2 flow = mix(mix(flowOf(g00.b), flowOf(g10.b), wt.x), mix(flowOf(g01.b), flowOf(g11.b), wt.x), wt.y) * uWave.w;
    vec2 s;
    if (dot(flow, flow) > 1e-4) {
        const float P = 3.0;  // s a cycle
        float p0 = fract(t / P), p1 = fract(t / P + 0.5);
        float x = 1.0 - abs(2.0 * p0 - 1.0);  // copy 0's weight: none where it snaps back
        s = mix(waves(w - flow * (p1 - 0.5) * P, t), waves(w - flow * (p0 - 0.5) * P, t), x);
        s *= 1.0 + 0.4 * (1.0 - abs(2.0 * x - 1.0));  // (made up for the blend's dip in contrast)
    } else
        s = waves(w, t);
    s *= k * 0.35;
    vec3 n = normalize(vec3(-s, 1.0));
    float nv = max(dot(n, V), 0.0);
    float sh = shadowAt(vRel, vec3(0.0, 0.0, 1.0));

    // Reflected: the screen where it can, else the sky's cube (the fog colour till it's made).
    vec3 R = reflect(-V, n);
    R.z = max(R.z, 0.01);
    R = normalize(R);
    vec3 sky = uMore.w > 0.5 ? textureLod(uCube, R, 1.0 + clamp(k, 0.0, 1.0)).rgb : fogAt(R * 1000.0);
    float F = 0.03 + 0.97 * pow(1.0 - nv, 5.0);  // Fresnel (Schlick, water's 0.02 at normal incidence; a touch more, for the style)
#ifdef TRACE
    // (Looking down it barely shows: not traced.)
    vec4 hit = F > 0.08 ? trace(vRel, R) : vec4(0.0);
    frag = vec4(hit.rgb * hit.a, hit.a);
    return;
    vec3 refl = sky;  // (unreached)
#else
    vec4 hit = uMore.x > 0.5 ? textureLod(uSsr, gl_FragCoord.xy / vec2(textureSize(uScene, 0)), 0.0) : vec4(0.0);
    vec3 refl = sky * (1.0 - hit.a) + hit.rgb;
#endif

    // Seen through: what's behind, shifted by the waves (not onto what's in front of the water).
    vec2 px = 1.0 / vec2(textureSize(uScene, 0));
    vec2 uv0 = gl_FragCoord.xy * px;
    vec2 off = s * uMore.y * 0.06 * min(depth, 2.0) / (1.0 + dist * 0.02);
    vec2 uv = uv0 + off;
    if (textureLod(uSceneDist, uv, 0.0).r < dist) uv = uv0;
    vec3 bed = textureLod(uScene, uv, 0.0).rgb;
    // The light down to the bed and back (depth, then depth / cos up to the eye), the water's own colour in its place.
    float path = depth * (1.0 + 1.0 / max(V.z, 0.3));
    // The water as a medium (single scattering): it absorbs each colour on its own (`shallow` the
    // colour white light has after `clarity` m) and scatters a little, alike for all (murk). Seen
    // through it: the bed's light, dimmed by both; and the light the water scatters back toward the
    // eye, its share of what's taken out (scattering over all of it), so whatever the water keeps
    // more of, it both shows more of the bed in and glows more in: one colour, from one setting.
    vec3 sa = -log(clamp(toLinear(uShallow.rgb), vec3(0.01), vec3(0.999))) / uShallow.w;
    vec3 st = sa + uExtra.x;
    vec3 T = exp(-st * path);
    // The light down into it: the sky's and the sun's (as a surface's, display values over by their
    // gamma), a little more looking down into it; tinted.
    vec3 light = toLinear((0.8 * uAmbCol.rgb + 0.7 * max(L.z, 0.0) * sh * uSunCol.rgb) * (0.85 + 0.3 * V.z)) * toLinear(uDeep.rgb);
    // Translucence: a wave's side turned to the eye shows more of the lit body (the waves have depth,
    // not a flat paint), and toward the sun, light through the crests.
    float facing = dot(n.xy, normalize(V.xy + vec2(1e-4)));
    light *= 0.8 + 0.45 * smoothstep(-0.15, 0.15, facing);
    float through = pow(clamp(dot(V, -normalize(L + n * 0.6)), 0.0, 1.0), 4.0) * smoothstep(0.0, 0.1, L.z) * sh;
    light += toLinear(uSunCol.rgb) * toLinear(uDeep.rgb) * through * 1.5;
    vec3 body = light * (uExtra.x / max(st, vec3(1e-5))) * (1.0 - T);
    vec3 under = bed * T + body;

    vec3 col = mix(under, refl, F * uCamMod.w);
    // The sun's glint: a sharp spot and a broad sheen.
    vec3 H = normalize(L + V);
    float nh = max(dot(n, H), 0.0);
    float gl = (pow(nh, 600.0) * 6.0 + pow(nh, 60.0) * 0.12) * uMore.z * sh * step(0.0, L.z);
    col += gl * toLinear(uSunCol.rgb) * (0.04 + 0.96 * pow(1.0 - max(dot(L, H), 0.0), 5.0)) * 8.0;

    // Foam: soft bands at the shore lapping in, and on fast water.
    float fn = texture(uWaves, w / (9.0 * uWave.x)).b;
    float lap = 0.5 + 0.5 * sin(depth * 9.0 - uCamMod.z * 1.6 + fn * 5.0);
    float shore = (1.0 - smoothstep(0.0, 0.7, depth)) * smoothstep(0.35, 0.75, fn * 0.6 + lap * 0.5);
    float foam = clamp(shore * uDeep.w, 0.0, 1.0) * (1.0 - smoothstep(150.0, 600.0, dist));
    vec3 foamCol = toLinear(vec3(0.92, 0.95, 0.96) * (0.7 * uAmbCol.rgb + 0.55 * max(L.z, 0.0) * sh * uSunCol.rgb));
    col = mix(col, foamCol, foam * 0.85);

    float fog = 1.0 - exp(-dist * uParams.x);
    frag = vec4(toLinear(mix(toDisplay(col), toDisplay(fogAt(vRel)), fog)), 1.0);
}
