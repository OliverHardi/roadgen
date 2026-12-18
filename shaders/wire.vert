#version 450
// Power line wires: each segment a ribbon, widened across the view to at
// least half a pixel; how much of that the wire really covers becomes its
// opacity (a far wire fades instead of breaking into dashes).
layout(location = 0) in vec3 aPos;   // relative to the mesh origin
layout(location = 1) in vec3 aTan;   // along the wire
layout(location = 2) in vec2 aSide;  // side (-1 / 1), radius (m)
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uDetail; };  // uDetail.z: m a pixel covers per m of distance
layout(set = 1, binding = 1) uniform Obj { vec4 uOffset; };  // mesh origin - camera
layout(location = 0) out vec3 vRel;
layout(location = 1) out float vAlpha;
// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uCam.x)
void main() {
    vec3 rel = aPos + uOffset.xyz;
    float px = length(rel) * uDetail.z;
    float w = max(aSide.y, 0.5 * px);
    vAlpha = pow(aSide.y / w, 0.6);
    vec3 across = cross(aTan, rel);
    float l = length(across);
    across = l > 1e-6 ? across / l : vec3(0.0, 0.0, 1.0);
    vRel = rel + across * (aSide.x * w);
    vRel.z -= dot(vRel.xy, vRel.xy) * kCurve;
    gl_Position = uViewProj * vec4(vRel, 1.0);
}
