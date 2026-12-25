#version 450
// The driven car's model (carmodel.hpp): its body and four wheels, each
// vertex placed by its part's matrix (its frame to camera-relative world,
// now; MOTION: and last frame's, from the camera then). Lit by road.frag
// (CAR: its lights glowing while the headlights are on).
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;   // alpha: 0 a light
layout(location = 2) in float aPart; // 0 the body, 1..4 the wheels; its material over it (carmodel.hpp)
layout(location = 3) in vec3 aNormal; // the model's (smoothed), in its part's frame
#ifdef MOTION
layout(set = 1, binding = 0) uniform Motion { mat4 uViewProj; mat4 uFlat; mat4 uPrevFlat; vec4 uSun; };
#else
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uFog; };
#endif
layout(set = 1, binding = 1) uniform Parts { mat4 uCur[6]; mat4 uPrev[6]; vec4 uInfo; };  // (the body, wheels, steering wheel) uInfo: lights on (0..1), the curvature, how far into a tunnel (0..1), in the cockpit (1: the glass hidden)
#ifdef MOTION
layout(location = 0) out vec4 vCur;
layout(location = 1) out vec4 vPrev;
layout(location = 2) out vec3 vRel;
#else
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec4 vCol;
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vTunnel;
layout(location = 4) out vec3 vMat;  // kind (0 plain, 1 paint, 2 glass, 3 light), roughness, metalness
#endif
void main() {
    int pk = int(aPart + 0.5), k = pk & 7;
    vec3 cur = (uCur[k] * vec4(aPos, 1.0)).xyz;
    cur.z -= dot(cur.xy, cur.xy) * uInfo.y;
#ifdef MOTION
    vec3 prev = (uPrev[k] * vec4(aPos, 1.0)).xyz;
    prev.z -= dot(prev.xy, prev.xy) * uInfo.y;
    vRel = cur;
    vCur = uFlat * vec4(cur, 1.0);
    vPrev = uPrevFlat * vec4(prev, 1.0);
    gl_Position = uViewProj * vec4(cur * 0.996, 1.0);
#else
    vRel = cur;
    vNormal = mat3(uCur[k]) * aNormal;
    vTunnel = uInfo.z;
    vMat = vec3(float((pk >> 3) & 3) + ((pk & 32768) != 0 ? 4.0 : 0.0), float((pk >> 5) & 31) / 31.0, float((pk >> 10) & 31) / 31.0);  // (kind 4: the cabin's, interior.hpp)
    // (alpha for road.frag's CAR: 1 as it is, over 1 glowing by that much)
    vCol = vec4(aCol.rgb, aCol.a < 0.5 ? 1.0 + 4.0 * uInfo.x : 1.0);
#ifdef SHADOW
    gl_Position = uViewProj * vec4(vRel, 1.0);
#else
    gl_Position = uViewProj * vec4(vRel * 0.996, 1.0);
#endif
#endif
    if (uInfo.w > 0.5 && ((pk >> 3) & 3) == 2) gl_Position = vec4(0.0, 0.0, 2.0, 1.0);  // (the cockpit: the glass not drawn, nor its shadow: past the far side, clipped)
}
