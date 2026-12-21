#version 450
// A footprint's triangle on the crushed-grass texture (crush.hpp): its
// corners in texels (row 0 at the top), the push, how hard, the full mark.
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec4 aPush;  // the way (unit, xy), how much this frame (0..1), the full mark
layout(location = 0) out vec4 vPush;
void main() {
    vPush = aPush;
    gl_Position = vec4(aPos.x * (2.0 / 1024.0) - 1.0, 1.0 - aPos.y * (2.0 / 1024.0), 0.0, 1.0);
}
