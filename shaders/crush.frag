#version 450
// The crushed-grass texture (crush.hpp): r how hard it was pressed (over 1:
// stays flat a while), gb the way it was pushed (unit).
#ifdef FADE
// The last frame's, shifted by whole texels as the camera moved (what's new: nothing), faded.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uLast;
layout(set = 3, binding = 0) uniform U { vec4 uShift; };  // shift (texels, xy), fade this frame, 1: nothing last
layout(location = 0) out vec4 frag;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy) + ivec2(uShift.xy);
    vec4 c = vec4(0.0);
    if (uShift.w < 0.5 && all(greaterThanEqual(p, ivec2(0))) && all(lessThan(p, ivec2(1024)))) c = texelFetch(uLast, p, 0);
    c.r = max(c.r - uShift.z, 0.0);
    if (c.r <= 0.0) c = vec4(0.0);
    frag = c;
}
#else
// A footprint, blended over (its alpha: how much of the way there).
layout(location = 0) in vec4 vPush;
layout(location = 0) out vec4 frag;
void main() { frag = vec4(vPush.w, vPush.xy, vPush.z); }
#endif
