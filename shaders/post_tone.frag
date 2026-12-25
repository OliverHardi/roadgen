#version 450
// The scene to the display (post.cpp): its bloom mixed in, exposed (the
// eye's, plus the compensation), the lens flare and the sun's glare added,
// tone-mapped by AgX (Troy Sobotka's; Benjamin Wrensch's fit
// of its base curve, and its looks), dithered into the 8-bit target.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uHdr;       // the scene, linear
layout(set = 2, binding = 1) uniform sampler2D uExposure;  // EV, target, mean, how much of the sun shows
layout(set = 2, binding = 2) uniform sampler2D uBloom;     // the bloom's levels summed (linear)
layout(set = 2, binding = 3) uniform sampler2D uFlare;     // ghosts and halo (exposed)
layout(set = 3, binding = 0) uniform PostU {
    vec4 uA;    // dt (s), adaptation, compensation (EV), auto
    vec4 uB;    // min EV, max EV, into bright (s), into dark (s)
    vec4 uC;    // snap, look (-1: no AgX), saturation, -
    vec4 uSun;  // the sun on screen: uv, its disc's radius (px), in front (1)
    vec4 uFx;   // bloom, lens flare, sun glare, the flare's threshold (exposed)
    vec4 uSunCol;  // the disc's radiance (rgb), its luminance
    vec4 uPan;     // Panini: its distance d (0: off), the crop's scale, the render's tan of half its fov across, up
};
layout(location = 0) out vec4 frag;

// AgX: into its working space (an inset of the primaries, so the brightest
// colours go toward white), a log2 encoding around mid-grey, its sigmoid.
const mat3 kAgx = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336,
                       0.0792237451477643, 0.0791661274605434, 0.879142973793104);
const mat3 kAgxInv = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417,
                          -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
const float kMinEv = -12.47393, kMaxEv = 4.026069;

vec3 agxCurve(vec3 x) {
    vec3 x2 = x * x, x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}
vec3 agxLook(vec3 v, float look, float sat) {
    vec3 slope = vec3(1.0), power = vec3(1.0);
    float s = 1.0;
    if (look > 1.5) {  // golden
        slope = vec3(1.0, 0.9, 0.5), power = vec3(0.8), s = 0.8;
    } else if (look > 0.5) {  // punchy
        power = vec3(1.35), s = 1.4;
    }
    v = pow(max(v * slope, vec3(0.0)), power);
    float luma = dot(v, vec3(0.2126, 0.7152, 0.0722));
    return luma + s * sat * (v - luma);
}

// The Panini projection (Sharpless et al. 2010; as Unity's): the point on
// the screen's plane (in tan units) to where the rectilinear render has it.
// The scene's projected onto a cylinder about the eye, then that seen from
// d behind its axis: straight ahead as it was, the sides squeezed (no
// stretching at a wide fov), verticals kept straight.
vec2 panini(vec2 v, float d) {
    float dist = 1.0 + d;
    float hyp2 = v.x * v.x + dist * dist;
    float isect = v.x * d;
    float cylMinusD = (-isect * v.x + dist * sqrt(hyp2 - isect * isect)) / hyp2;
    float cyl = cylMinusD + d;
    return v * (cyl / dist) / cylMinusD;
}

void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    vec2 sz = vec2(textureSize(uHdr, 0));
    vec3 c;
    if (uPan.x > 0.0) {
        vec2 ext = uPan.zw;
        vec2 src = panini(vNdc * ext * uPan.y, uPan.x) / ext;
        uv = vec2(0.5 + 0.5 * src.x, 0.5 - 0.5 * src.y);
        c = max(textureLod(uHdr, uv, 0.0).rgb, vec3(0.0));
    } else {
        c = max(texelFetch(uHdr, ivec2(uv * sz), 0).rgb, vec3(0.0));
    }
    vec4 ex = texelFetch(uExposure, ivec2(0), 0);
    // Bloom: the 7 levels' sum (each about as bright as the scene) mixed in.
    c = mix(c, textureLod(uBloom, uv, 0.0).rgb / 7.0, uFx.x);
    c *= exp2(ex.r + uA.z);
    c += textureLod(uFlare, uv, 0.0).rgb * uFx.y;
    // The sun's glare: a hot core round the disc, a wide glow, and a
    // starburst (6 long spokes, 6 short between), as much as the disc shows.
    float amp = ex.b * uFx.z * uSun.w;
    if (amp > 0.001) {
        vec2 dp = (uv - uSun.xy) * sz / sz.y;
        float d = length(dp), r = uSun.z / sz.y;
        float a = atan(dp.y, dp.x);
        float spokes = pow(abs(cos(a * 3.0)), 80.0) * exp(-d * 11.0) + 0.5 * pow(abs(cos(a * 3.0 + 0.5236)), 160.0) * exp(-d * 20.0);
        spokes *= smoothstep(r, 3.0 * r, d) * (0.85 + 0.15 * sin(a * 37.0));
        float g = 4.0 * exp(-d / (2.0 * r)) + 0.2 * exp(-d * 8.0) + 0.3 * spokes;
        c += amp * g * uSunCol.rgb / max(uSunCol.w, 1e-4);
    }
    vec3 d;
    if (uC.y >= 0.0) {
        vec3 a = kAgx * c;
        a = clamp(log2(max(a, vec3(1e-10))), kMinEv, kMaxEv);
        a = agxCurve((a - kMinEv) / (kMaxEv - kMinEv));
        a = agxLook(a, uC.y, uC.z);
        d = kAgxInv * a;  // (display-encoded already: about the display's gamma)
    } else {
        float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));
        d = pow(clamp(luma + uC.z * (c - luma), 0.0, 1.0), vec3(1.0 / 2.2));
    }
    // Dither: a triangular half-step of 8 bits (no bands in the sky).
    vec2 p = gl_FragCoord.xy;
    float r1 = fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453), r2 = fract(sin(dot(p, vec2(39.3468, 11.135))) * 24634.6345);
    d += (r1 + r2 - 1.0) / 255.0;
    frag = vec4(clamp(d, 0.0, 1.0), 1.0);
}
