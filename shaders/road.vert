#version 450
layout(location = 0) in vec3 aPos;   // relative to the mesh origin
layout(location = 1) in vec4 aCol;
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uFog; };
layout(set = 1, binding = 1) uniform Obj { vec4 uOffset; };  // mesh origin - camera
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec4 vCol;
// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uCam.x)
void main() {
    vRel = aPos + uOffset.xyz;
    vCol = aCol;
    // Further away the terrain mesh is coarser than the earthworks under the
    // road and can poke through between its samples. Pull roads toward the
    // camera along the view ray: same place on screen, slightly nearer depth.
    vRel.z -= dot(vRel.xy, vRel.xy) * kCurve;
#ifdef SHADOW
    gl_Position = uViewProj * vec4(vRel, 1.0);  // (into the shadow maps: where it is, or it would shadow itself)
#else
    gl_Position = uViewProj * vec4(vRel * 0.996, 1.0);
#endif
}
