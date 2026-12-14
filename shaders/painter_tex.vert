#version 450
layout(location = 0) in vec2 aPos;
layout(location = 1) in vec2 aUV;
layout(set = 1, binding = 0) uniform U { vec2 uScale; };
layout(location = 0) out vec2 vUV;
void main() { gl_Position = vec4(aPos * uScale, 0.0, 1.0); vUV = aUV; }
