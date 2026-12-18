#version 450
// The exposure meter (post.cpp): the scene's log2 luminance, weighted toward
// the middle of the view (where the eye looks), into a 128² texture whose
// mips then average it (weighted sum, weight: their ratio is the mean).
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uHdr;  // the scene, linear
layout(location = 0) out vec4 frag;

void main() {
    vec2 uv = vec2(0.5 + 0.5 * vNdc.x, 0.5 - 0.5 * vNdc.y);
    // (A texel here covers many pixels: four bilinear taps across it.)
    const float q = 0.25 / 128.0;
    vec3 c = texture(uHdr, uv + vec2(-q, -q)).rgb + texture(uHdr, uv + vec2(q, -q)).rgb + texture(uHdr, uv + vec2(-q, q)).rgb +
             texture(uHdr, uv + vec2(q, q)).rgb;
    float l = dot(c * 0.25, vec3(0.2126, 0.7152, 0.0722));
    float ll = clamp(log2(max(l, 1e-6)), -12.0, 8.0);  // (the sun's disc and black don't swing it)
    vec2 d = (uv - 0.5) * vec2(2.0, 2.4);
    float w = 0.2 + exp(-2.5 * dot(d, d));
    frag = vec4(ll * w, w, 0.0, 1.0);
}
