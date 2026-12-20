#version 450
// Temporal anti-aliasing's resolve on its own (taa.hpp: with MSAA; else
// post_tone.frag:TAA does it with the tone mapping): taa_resolve.glsl.
layout(location = 0) in vec2 vNdc;
#define TAA_SCENE 0
#define TAA_DIST 1
#define TAA_HIST 2
#define TAA_MOTION 3
#define TAA_UBO 0
#include "taa_resolve.glsl"
layout(location = 0) out vec4 frag;
void main() { frag = vec4(taaResolve(vNdc), 1.0); }
