#version 450
// Traffic's motion vectors (traffic.vert's cars, now and last frame) for
// motion.frag.
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec4 aCol;
layout(location = 2) in vec4 iCur;
layout(location = 3) in vec4 iPrev;  // from the camera then
layout(location = 4) in vec4 iPaint;
layout(set = 1, binding = 0) uniform Motion { mat4 uViewProj; mat4 uFlat; mat4 uPrevFlat; };
layout(location = 0) out vec4 vCur;
layout(location = 1) out vec4 vPrev;
layout(location = 2) out vec3 vRel;
vec3 place(vec3 p, vec3 at, float yaw, float pitch) {
    float cp = cos(pitch), sp = sin(pitch), c = cos(yaw), s = sin(yaw);
    vec3 q = vec3(p.x * cp - p.z * sp, p.y, p.x * sp + p.z * cp);
    return at + vec3(q.x * c - q.y * s, q.x * s + q.y * c, q.z);
}
void main() {
    vec3 cur = place(aPos, iCur.xyz, iCur.w, iPaint.w), prev = place(aPos, iPrev.xyz, iPrev.w, iPaint.w);
    vRel = cur;
    vCur = uFlat * vec4(cur, 1.0);
    vPrev = uPrevFlat * vec4(prev, 1.0);
    gl_Position = uViewProj * vec4(cur * 0.996, 1.0);
}
