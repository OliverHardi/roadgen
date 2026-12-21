#version 450
// Temporal anti-aliasing's resolve (taa.hpp): taa_resolve.glsl.
layout(location = 0) in vec2 vNdc;
#define TAA_SCENE 0
#define TAA_DIST 1
#define TAA_HIST 2
#define TAA_MOTION 3
#define TAA_PREVDIST 4
#define TAA_UBO 0
#include "taa_resolve.glsl"
layout(location = 0) out vec4 frag;
layout(location = 1) out vec4 fragDist;  // (its distance: the next frame's uPrevDist)
void main() {
    float d;
    frag = vec4(taaResolve(vNdc, d), 1.0);
    fragDist = vec4(d);
}
