#version 450
// The eye's exposure (post.cpp), one texel: the metered mean log luminance
// (the meter's last mip), the exposure that would bring it to mid-grey (part
// of the way: adaptation), and last frame's exposure eased toward that,
// quickly when the scene got brighter, slowly when it got darker. And how
// much of the sun's disc shows: the scene's brightness over 25 points of
// it against the disc's own (trees, hills and clouds in front darken it).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uLum;   // weighted log2 luminance, weight
layout(set = 2, binding = 1) uniform sampler2D uPrev;  // last frame's: exposure (EV), target, mean, the sun shown
layout(set = 2, binding = 2) uniform sampler2D uHdr;   // the scene, linear
layout(set = 3, binding = 0) uniform PostU {
    vec4 uA;    // dt (s), adaptation, compensation (EV), auto
    vec4 uB;    // min EV, max EV, into bright (s), into dark (s)
    vec4 uC;    // snap, look (-1: no AgX), saturation, -
    vec4 uSun;  // the sun on screen: uv, its disc's radius (px), in front (1)
    vec4 uFx;   // bloom, lens flare, sun glare, the flare's threshold (exposed)
    vec4 uSunCol;  // the disc's radiance (rgb), its luminance
};
layout(location = 0) out vec4 frag;

void main() {
    vec2 m = textureLod(uLum, vec2(0.5), 7.0).rg;
    float mean = m.x / max(m.y, 1e-6);
    float target = uA.w > 0.5 ? clamp((log2(0.18) - mean) * uA.y, uB.x, uB.y) : 0.0;
    float prev = texelFetch(uPrev, ivec2(0), 0).r;
    if (uC.x > 0.5 || isnan(prev) || isinf(prev)) prev = target;
    // (Exposure going up: the scene got darker, the slow way.)
    float tau = target > prev ? uB.w : uB.z;
    float shown = 0.0;
    if (uSun.w > 0.5) {
        vec2 sz = vec2(textureSize(uHdr, 0));
        for (int j = -2; j <= 2; ++j)
            for (int i = -2; i <= 2; ++i) {
                vec2 px = uSun.xy * sz + vec2(i, j) * (0.4 * uSun.z);
                if (any(lessThan(px, vec2(0.0))) || any(greaterThanEqual(px, sz))) continue;  // (off the screen: not seen)
                float l = dot(texelFetch(uHdr, ivec2(px), 0).rgb, vec3(0.2126, 0.7152, 0.0722));
                shown += clamp(l / max(uSunCol.w, 1e-4), 0.0, 1.0);
            }
        shown /= 25.0;
    }
    frag = vec4(mix(prev, target, 1.0 - exp(-uA.x / tau)), target, shown, 1.0);
}
