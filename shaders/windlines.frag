#version 450
// A wind line (windlines.vert): white in the scene's light, soft across its width.
layout(location = 0) in vec3 vCol;
layout(location = 1) in float vAlpha;
layout(location = 2) in float vAcross;
layout(location = 0) out vec4 frag;
void main() {
    float a = vAlpha * (1.0 - vAcross * vAcross);
    if (a < 0.002) discard;
    frag = vec4(pow(max(vCol * 0.95, vec3(0.0)), vec3(2.2)), a);  // (lit as the scene's surfaces are: display-referred, to linear)
}
