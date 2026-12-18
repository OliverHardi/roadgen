#version 450
// Bloom (post.cpp). DOWN: a level from the one above (or the scene), 13
// taps (Jimenez's: four overlapping boxes and the middle one, no
// shimmering as things move); KARIS: the first step, each box weighted by
// 1 / (1 + its luminance), so a few very bright pixels (the sun's disc)
// don't flicker. Without DOWN: back up, a 3x3 tent of the level below,
// added onto this one (the pipeline blends it in).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uSrc;
layout(location = 0) out vec4 frag;

vec3 tap(vec2 uv) { return min(textureLod(uSrc, uv, 0.0).rgb, vec3(60000.0)); }
float luma(vec3 c) { return dot(c, vec3(0.2126, 0.7152, 0.0722)); }

void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    vec2 t = 1.0 / vec2(textureSize(uSrc, 0));
#ifdef DOWN
    vec3 a = tap(uv + t * vec2(-2, -2)), b = tap(uv + t * vec2(0, -2)), c = tap(uv + t * vec2(2, -2));
    vec3 d = tap(uv + t * vec2(-2, 0)), e = tap(uv), f = tap(uv + t * vec2(2, 0));
    vec3 g = tap(uv + t * vec2(-2, 2)), h = tap(uv + t * vec2(0, 2)), i = tap(uv + t * vec2(2, 2));
    vec3 j = tap(uv + t * vec2(-1, -1)), k = tap(uv + t * vec2(1, -1)), l = tap(uv + t * vec2(-1, 1)), m = tap(uv + t * vec2(1, 1));
    vec3 b0 = (j + k + l + m) * 0.25, b1 = (a + b + d + e) * 0.25, b2 = (b + c + e + f) * 0.25, b3 = (d + e + g + h) * 0.25, b4 = (e + f + h + i) * 0.25;
#ifdef KARIS
    float w0 = 0.5 / (1.0 + luma(b0)), w1 = 0.125 / (1.0 + luma(b1)), w2 = 0.125 / (1.0 + luma(b2)), w3 = 0.125 / (1.0 + luma(b3)),
          w4 = 0.125 / (1.0 + luma(b4));
    frag = vec4((b0 * w0 + b1 * w1 + b2 * w2 + b3 * w3 + b4 * w4) / (w0 + w1 + w2 + w3 + w4), 1.0);
#else
    frag = vec4(b0 * 0.5 + (b1 + b2 + b3 + b4) * 0.125, 1.0);
#endif
#else
    vec3 s = tap(uv) * 4.0 + (tap(uv + t * vec2(-1, 0)) + tap(uv + t * vec2(1, 0)) + tap(uv + t * vec2(0, -1)) + tap(uv + t * vec2(0, 1))) * 2.0 +
             tap(uv + t * vec2(-1, -1)) + tap(uv + t * vec2(1, -1)) + tap(uv + t * vec2(-1, 1)) + tap(uv + t * vec2(1, 1));
    frag = vec4(s / 16.0, 1.0);
#endif
}
