#version 450
// Traffic (traffic.hpp): its kinds' models (carmodel.hpp's trafficMesh: near
// and far versions), drawn once a car, each placed by its instance
// (camera-relative position, heading, pitch, roll); lit by road.frag (CAR:
// the model's normals and materials). Its paint the car's colour where the
// mesh says (a shade of it); its lights glow at night or in a tunnel.
// SHADOW: the sun's depth; MOTION: motion.frag's vectors (now and last frame).
// The car's frame: x forward, y left, z up, from the ground under its middle.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;    // alpha: 0 a light
layout(location = 2) in float aPart;  // its material (carmodel.hpp), + 32768 repainted
layout(location = 3) in vec3 aNormal;
layout(location = 4) in vec4 iCur;    // camera-relative position (m), heading (rad; 0 east, counter-clockwise)
layout(location = 5) in vec4 iPrev;   // (last frame's, from the camera then)
layout(location = 6) in vec4 iPaint;  // colour, pitch (rad, nose up)
layout(location = 7) in vec4 iTilt;   // roll (rad, its left side up), last frame's roll, last frame's pitch; w: how far into a tunnel (0..1), + 2 its lights on
layout(location = 8) in vec4 iWheel;  // its wheels: turned (rad, as rolled), the fronts steered (rad, + left); last frame's
// (its kind's: drawn a kind at a time)
layout(set = 1, binding = 1) uniform Wheels { vec4 uWheel[4]; };  // the wheels' centres (its frame), radius
#ifdef MOTION
layout(set = 1, binding = 0) uniform Motion { mat4 uViewProj; mat4 uFlat; mat4 uPrevFlat; vec4 uSun; };
layout(location = 0) out vec4 vCur;
layout(location = 1) out vec4 vPrev;
layout(location = 2) out vec3 vRel;
#else
layout(set = 1, binding = 0) uniform Frame { mat4 uViewProj; vec4 uCam; vec4 uFog; };
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec4 vCol;   // (alpha, road.frag's CAR: 1, or over 1 a light glowing by that much)
layout(location = 2) out vec3 vNormal;
layout(location = 3) out float vTunnel;
layout(location = 4) out vec3 vMat;   // kind (0 plain, 1 paint, 2 glass, 3 light), roughness, metalness
#define kCurve (uCam.x)
#endif
mat3 frame(float yaw, float pitch, float roll) {
    float cr = cos(roll), sr = sin(roll), cp = cos(pitch), sp = sin(pitch), c = cos(yaw), s = sin(yaw);
    mat3 R = mat3(1, 0, 0, 0, cr, sr, 0, -sr, cr);
    mat3 P = mat3(cp, 0, sp, 0, 1, 0, -sp, 0, cp);
    mat3 Y = mat3(c, s, 0, -s, c, 0, 0, 0, 1);
    return Y * P * R;
}
// A wheel (part 1..4: front left, front right, rear left, rear right):
// rolled about its axle (y) by spin, a front one steered about z; else as is.
mat3 wheelTurn(int part, float spin, float steer) {
    float cs = cos(spin), ss = sin(spin);
    mat3 S = mat3(cs, 0, -ss, 0, 1, 0, ss, 0, cs);  // (top forward as it rolls on)
    if (part > 2) return S;
    float c = cos(steer), s = sin(steer);
    return mat3(c, s, 0, -s, c, 0, 0, 0, 1) * S;
}
void main() {
    int wp = int(aPart + 0.5) & 7;
    vec3 pos = aPos, nrm = aNormal;
#ifdef MOTION
    vec3 pPos = aPos;
#endif
    if (wp >= 1 && wp <= 4) {
        vec3 c = uWheel[wp - 1].xyz;
        mat3 W = wheelTurn(wp, iWheel.x, iWheel.y);
        pos = c + W * (aPos - c), nrm = W * aNormal;
#ifdef MOTION
        pPos = c + wheelTurn(wp, iWheel.z, iWheel.w) * (aPos - c);
#endif
    }
    mat3 M = frame(iCur.w, iPaint.w, iTilt.x);
    vec3 cur = iCur.xyz + M * pos;
#ifdef MOTION
    vec3 prev = iPrev.xyz + frame(iPrev.w, iTilt.z, iTilt.y) * pPos;
    vRel = cur;
    vCur = uFlat * vec4(cur, 1.0);
    vPrev = uPrevFlat * vec4(prev, 1.0);
    gl_Position = uViewProj * vec4(cur * 0.996, 1.0);
#else
    int pk = int(aPart + 0.5);
    bool on = iTilt.w >= 1.5, light = aCol.a < 0.5;
    vRel = cur;
    vRel.z -= dot(vRel.xy, vRel.xy) * kCurve;
    vNormal = M * nrm;
    vTunnel = iTilt.w - (on ? 2.0 : 0.0);
    vMat = vec3(float((pk >> 3) & 3), float((pk >> 5) & 31) / 31.0, float((pk >> 10) & 31) / 31.0);
    vCol = vec4((pk & 32768) != 0 ? min(iPaint.rgb * aCol.r * 2.0, vec3(1.0)) : aCol.rgb, light && on ? 5.0 : 1.0);
#ifdef SHADOW
    gl_Position = uViewProj * vec4(vRel, 1.0);
#else
    gl_Position = uViewProj * vec4(vRel * 0.996, 1.0);
#endif
#endif
}
