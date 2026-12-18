#version 450
// A tree into the shadow maps (shadows.cpp): depth only, its leaf cards (or,
// with SLICES, its slice pictures) cut out of their texture.
layout(location = 2) in vec2 vUV;
layout(location = 3) flat in vec4 vInfo;
#ifdef SLICES
layout(location = 6) flat in vec2 vBill;  // billboard (1 / 0), cross-fade to the next picture
layout(set = 2, binding = 0) uniform sampler2DArray uAlb;  // 8 per variant, by direction
#else
layout(set = 2, binding = 0) uniform sampler2DArray uLeafTex;  // per variant
#endif

void main() {
#ifdef SLICES
    if (texture(uAlb, vec3(vUV, vInfo.y * 8.0 + vInfo.x)).a < 0.5) discard;
#else
    if (vInfo.x > 0.5 && texture(uLeafTex, vec3(vUV, vInfo.y)).a < 0.5) discard;
#endif
}
