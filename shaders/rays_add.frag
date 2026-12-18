#version 450
// Light shafts onto the scene (rays.hpp): the half-size result upsampled
// by depth (each of the four nearest weighted by how near its distance is
// to this pixel's, so a tree against the bright sky gets none of it).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uDist;   // the opaque pass's distances
layout(set = 2, binding = 1) uniform sampler2D uRays;   // light (rgb), distance (a), half size
layout(set = 2, binding = 2) uniform sampler2D uShade;  // the share of the far haze in the clouds' shadow, half size
layout(set = 3, binding = 0) uniform RaysU {
    vec4 uF, uR, uU;   // the camera: forward, right / fx, up / fy
    vec4 uSun;         // toward the sun; w: the haze's density (per m)
    vec4 uCol;         // the sunlight (linear); w: strength
    mat4 uPrevVP;      // last frame's camera-relative view matrix
    vec4 uDelta;       // where the camera was then, from now (m); w: the frame
    vec4 uP;           // steps, how far (the shadows' reach, m), forward scattering, history kept
    vec4 uMore;        // how much the clouds' shadows darken the haze past the reach, how far they're marched (m), the far air's haze (per m)
};
layout(location = 0) out vec4 frag;

void main() {
    float D = min(texelFetch(uDist, ivec2(gl_FragCoord.xy), 0).r, uP.y);
    vec2 hp = gl_FragCoord.xy * 0.5 - 0.5;
    vec2 f = fract(hp);
    ivec2 i0 = ivec2(floor(hp)), lim = textureSize(uRays, 0) - 1;
    vec3 s = vec3(0.0);
    float ws = 0.0, sh = 0.0;
    for (int y = 0; y < 2; ++y)
        for (int x = 0; x < 2; ++x) {
            vec4 r = texelFetch(uRays, clamp(i0 + ivec2(x, y), ivec2(0), lim), 0);
            float b = (x == 1 ? f.x : 1.0 - f.x) * (y == 1 ? f.y : 1.0 - f.y);
            float w = b * exp(-abs(r.a - D) / (0.05 * D + 0.5)) + 1e-5 * b;
            s += r.rgb * w;
            sh += texelFetch(uShade, clamp(i0 + ivec2(x, y), ivec2(0), lim), 0).r * w;
            ws += w;
        }
    // Out: the light added, the scene times what the clouds leave (most toward the sun, where the haze is most of the light).
    vec3 d = normalize(uF.xyz + vNdc.x * uR.xyz + vNdc.y * uU.xyz);
    // (the haze's glow round the sun: Henyey-Greenstein g 0.5 over its peak)
    float toward = 0.15 + 0.85 * 0.125 / pow(1.25 - dot(d, normalize(uSun.xyz)), 1.5);
    frag = vec4(s / max(ws, 1e-6), 1.0 - clamp(uMore.x * toward * sh / max(ws, 1e-6), 0.0, 0.9));
}
