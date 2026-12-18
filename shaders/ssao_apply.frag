#version 450
// The opaque colour copied into the scene's target with the ambient
// occlusion (ssao.hpp): the half-size result
// upsampled by depth (each of the four nearest weighted by how near the
// distance it was found at is to this pixel's: no dark rim round a tree
// against a field far behind it; two gathered looks), then only the share of
// the pixel the sky's light makes darkened.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uDist;  // distance (m), the sky light's share times its AO
layout(set = 2, binding = 1) uniform sampler2D uAo;    // half size: AO, the distance it was found at
layout(set = 2, binding = 2) uniform sampler2D uColor; // the opaque colour
layout(location = 0) out vec4 frag;

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    vec4 col = texelFetch(uColor, p, 0);
    vec2 c = texelFetch(uDist, p, 0).rg;
    if (c.g <= 0.001) { frag = col; return; }
    vec2 hs = vec2(textureSize(uAo, 0));
    vec2 hp = gl_FragCoord.xy * 0.5 - 0.5;
    vec2 i0 = floor(hp), f = hp - i0;
    vec2 uv = (i0 + 1.0) / hs;  // (the corner the four share)
    vec4 a = textureGather(uAo, uv, 0), d = textureGather(uAo, uv, 1);  // (x: (0, 1), y: (1, 1), z: (1, 0), w: (0, 0))
    vec4 b = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
    vec4 e = abs(d - c.r);
    vec4 w = b * (1.0 - smoothstep(vec4(0.0), vec4(0.05 * c.r + 0.2), e));
    float ws = dot(w, vec4(1.0));
    float ao;
    if (ws > 1e-4) ao = dot(a, w) / ws;
    else {  // (none near: the nearest in distance)
        float m = min(min(e.x, e.y), min(e.z, e.w));
        ao = m == e.x ? a.x : m == e.y ? a.y : m == e.z ? a.z : a.w;
    }
    // (The share is of the colour as the lit shaders work it out, before it's made linear.)
    frag = vec4(col.rgb * pow(1.0 - c.g * (1.0 - ao), 2.2), col.a);
}
