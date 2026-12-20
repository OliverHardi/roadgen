#version 450
// Traffic (traffic.hpp): one car mesh drawn once a car, each placed by its
// instance (camera-relative position, heading, pitch) and painted its
// colour where the mesh says (alpha 1); lit by road.frag like the roads.
// The car's frame: x forward, y left, z up, from the ground under its middle.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;   // alpha: 1 painted (the instance's colour times this), 0 as it is
layout(location = 2) in vec4 iCur;   // camera-relative position (m), heading (rad; 0 east, counter-clockwise)
layout(location = 3) in vec4 iPrev;  // (last frame's: motion_traffic.vert)
layout(location = 4) in vec4 iPaint; // colour, pitch (rad, nose up)
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uFog; };
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec4 vCol;
#define kCurve (uCam.x)
vec3 place(vec3 p, vec3 at, float yaw, float pitch) {
    float cp = cos(pitch), sp = sin(pitch), c = cos(yaw), s = sin(yaw);
    vec3 q = vec3(p.x * cp - p.z * sp, p.y, p.x * sp + p.z * cp);
    return at + vec3(q.x * c - q.y * s, q.x * s + q.y * c, q.z);
}
void main() {
    vRel = place(aPos, iCur.xyz, iCur.w, iPaint.w);
    vCol = vec4(aCol.a > 0.5 ? aCol.rgb * iPaint.rgb : aCol.rgb, 1.0);
    vRel.z -= dot(vRel.xy, vRel.xy) * kCurve;
#ifdef SHADOW
    gl_Position = uViewProj * vec4(vRel, 1.0);
#else
    gl_Position = uViewProj * vec4(vRel * 0.996, 1.0);
#endif
}
