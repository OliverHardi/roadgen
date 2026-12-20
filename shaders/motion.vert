#version 450
// Motion vectors for things that move on their own (the car; view3d.cpp:
// renderMotion), for TAA (taa_resolve.glsl): each vertex where it is now
// (from the camera now) and where it was last frame (from the camera then).
layout(location = 0) in vec3 aCur;
layout(location = 1) in vec3 aPrev;
layout(set = 1, binding = 0) uniform Motion {
    mat4 uViewProj;  // now, with the jitter (covering the pixels the scene's pass did)
    mat4 uFlat;      // now, without it
    mat4 uPrevFlat;  // last frame's, without it
};
layout(location = 0) out vec4 vCur;
layout(location = 1) out vec4 vPrev;
layout(location = 2) out vec3 vRel;
void main() {
    vRel = aCur;
    vCur = uFlat * vec4(aCur, 1.0);
    vPrev = uPrevFlat * vec4(aPrev, 1.0);
    gl_Position = uViewProj * vec4(aCur * 0.996, 1.0);
}
