#version 450
// Lens flare's ghosts and halo (post.cpp), from a blurred 32nd of the
// scene (soft ghosts), exposed: what's over the threshold, mirrored through the middle
// of the view (as a lens's elements reflect it) at several distances along
// the line through it, each ghost tinted and its colours a little apart;
// and a ring (the halo) at a fixed distance toward the middle. Fading
// toward the edges of the view, as a lens's are.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uSrc;       // the bloom's fifth level (linear, unexposed: soft)
layout(set = 2, binding = 1) uniform sampler2D uExposure;  // EV, ...
layout(set = 3, binding = 0) uniform PostU {
    vec4 uA;    // dt (s), adaptation, compensation (EV), auto
    vec4 uB;    // min EV, max EV, into bright (s), into dark (s)
    vec4 uC;    // snap, look (-1: no AgX), saturation, -
    vec4 uSun;  // the sun on screen: uv, its disc's radius (px), in front (1)
    vec4 uFx;   // bloom, lens flare, sun glare, the flare's threshold (exposed)
    vec4 uSunCol;  // the disc's radiance (rgb), its luminance
};
layout(location = 0) out vec4 frag;

float gain;
vec3 bright(vec2 uv) {
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0)))) return vec3(0.0);
    vec3 c = textureLod(uSrc, uv, 0.0).rgb * gain;
    return max(c - uFx.w, vec3(0.0));
}
vec3 fringed(vec2 uv, vec2 dir, float k) {  // (the colours apart along the line)
    return vec3(bright(uv + dir * k).r, bright(uv).g, bright(uv - dir * k).b);
}

void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    gain = exp2(texelFetch(uExposure, ivec2(0), 0).r + uA.z);
    vec2 aspect = vec2(textureSize(uSrc, 0)) / float(textureSize(uSrc, 0).y);
    vec2 m = vec2(1.0) - uv;   // mirrored through the middle
    vec2 g = (vec2(0.5) - m) * 0.42;  // from the mirrored point toward (and past) the middle
    vec3 c = vec3(0.0);
    const vec3 tint[5] = vec3[5](vec3(1.0, 0.85, 0.65), vec3(0.65, 0.88, 1.0), vec3(0.92, 0.75, 1.0), vec3(0.75, 1.0, 0.8), vec3(1.0, 0.95, 0.85));
    const float size[5] = float[5](1.0, 0.6, 0.35, 1.6, 0.8);
    for (int i = 0; i < 5; ++i) {
        vec2 q = m + g * float(i) * size[i];
        float fall = pow(max(0.0, 1.0 - length((vec2(0.5) - q) * aspect) / 0.9), 8.0);  // (dimmer off the middle)
        c += fringed(q, normalize(g + 1e-6), 0.003) * tint[i] * fall * (i == 0 ? 0.25 : 1.0);
    }
    // The halo: a ring toward the middle, round (the aspect undone).
    vec2 hv = normalize((vec2(0.5) - m) * aspect + 1e-6) / aspect * 0.42;
    float hw = pow(max(0.0, 1.0 - length((vec2(0.5) - fract(m + hv)) * aspect) / 0.75), 5.0);
    c += fringed(m + hv, normalize(hv), 0.003) * vec3(0.9, 0.95, 1.0) * hw * 0.06;  // (faint: a lens's, not a rainbow)
    frag = vec4(c * 0.08, 1.0);
}
