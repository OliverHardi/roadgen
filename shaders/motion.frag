#version 450
// Where this pixel's surface was on screen last frame, from where it is now
// (uv), where it's what the scene's pass drew there (its distance), else
// nothing (the camera's motion stands: what's in front is the world).
layout(location = 0) in vec4 vCur;
layout(location = 1) in vec4 vPrev;
layout(location = 2) in vec3 vRel;
layout(set = 2, binding = 0) uniform sampler2D uDist;  // the opaque pass's distances (m)
layout(location = 0) out vec4 frag;
void main() {
    float d = texelFetch(uDist, ivec2(gl_FragCoord.xy), 0).r, me = length(vRel);
    if (me > d * 1.01 + 0.05) discard;
    vec2 now = vec2(0.5 + 0.5 * vCur.x / vCur.w, 0.5 - 0.5 * vCur.y / vCur.w);
    vec2 then = vec2(0.5 + 0.5 * vPrev.x / vPrev.w, 0.5 - 0.5 * vPrev.y / vPrev.w);
    frag = vec4(then - now, 0.0, 1.0);
}
