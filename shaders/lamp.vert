#version 450
// A traffic signal's lit lens (signals.hpp): a quad about its centre, there
// only while its signal shows its colour (else collapsed), kept a least size
// on screen far away (dimmed so it gives the same light).
layout(location = 0) in vec3 aPos;     // the lens's centre, from the mesh origin
layout(location = 1) in vec4 aRight;   // its right axis (horizontal; the face looks along (-y, x)); w: the corner (x127)
layout(location = 2) in vec4 aInfo;    // colour (0 red, 1 amber, 2 green), phase group, the junction's offset into the cycle (/256) (x255)
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uDetail; };
layout(set = 1, binding = 1) uniform Obj { vec4 uOffset; };  // mesh origin - camera
// The cycle: time into it (s), its length, major green, minor green; amber, all red, intensity, least size (px).
layout(set = 1, binding = 2) uniform Lamp { vec4 uCycle; vec4 uLamp; };
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vCol;   // linear light
layout(location = 2) out vec2 vUV;    // -1..1 across the lens
#define kCurve (uCam.x)
const float kLensR = 0.15;
void main() {
    vec3 c = aPos + uOffset.xyz;
    vec4 info = floor(aInfo * 255.0 + 0.5);
    int corner = int(floor(aRight.w * 127.0 + 0.5));
    // Which colour this lens's group shows now.
    float u = mod(uCycle.x + info.z / 256.0 * uCycle.y, uCycle.y);
    float g = uCycle.z;
    if (info.y > 0.5) { u -= uCycle.z + uLamp.x + uLamp.y; g = uCycle.w; }
    float shows = u >= 0.0 && u < g ? 2.0 : u >= g && u < g + uLamp.x ? 1.0 : 0.0;
    float d = length(c);
    if (abs(shows - info.x) > 0.5 || d > 4000.0) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); vRel = c; vCol = vec3(0.0); vUV = vec2(0.0); return; }
    vec3 r = normalize(vec3(aRight.xy, 0.0)), f = vec3(-r.y, r.x, 0.0);
    // Least size: uDetail.z is the metres a pixel covers per metre away.
    float rad = max(kLensR, 0.5 * uLamp.w * uDetail.z * d);
    vec3 cols[3] = vec3[3](vec3(1.0, 0.06, 0.02), vec3(1.0, 0.45, 0.02), vec3(0.05, 1.0, 0.55));
    // Seen from behind or the side: none (the head hides it), fading in over the edge of its face.
    float facing = smoothstep(0.0, 0.25, dot(f, -c) / max(d, 1e-3));
    vCol = cols[int(info.x)] * uLamp.z * facing * (kLensR * kLensR) / (rad * rad);
    vUV = vec2((corner & 1) != 0 ? 1.0 : -1.0, (corner & 2) != 0 ? 1.0 : -1.0);
    vRel = c + (r * vUV.x + vec3(0.0, 0.0, 1.0) * vUV.y) * rad;
    vRel += f * (rad - kLensR) * 0.5;  // (a grown lens stands clear of its housing)
    vRel.z -= dot(vRel.xy, vRel.xy) * kCurve;
    gl_Position = uViewProj * vec4(vRel * 0.996, 1.0);
}
