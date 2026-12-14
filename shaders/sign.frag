#version 450
// Road sign panels: the picture in front, grey metal behind, the outline
// cut from the picture's alpha (sharpened to about a pixel: with alpha to
// coverage a smooth edge; without, a hard one).
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec2 vUV;
layout(location = 2) in vec3 vNrm;
// (The start of the terrain's fragment uniforms: sun, fog.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; };
layout(set = 2, binding = 0) uniform sampler2D uAtlas;
layout(location = 0) out vec4 frag;
void main() {
    vec4 t = texture(uAtlas, vUV);
    float a = clamp((t.a - 0.5) / max(fwidth(t.a), 1e-4) + 0.5, 0.0, 1.0);
    if (a <= 0.0) discard;
    vec3 n = normalize(vNrm);
    bool front = dot(n, vRel) < 0.0;  // the camera on the side it faces
    if (!front) n = -n;
    float diff = max(dot(n, normalize(uSun.xyz)), 0.0);
    // The face is retroreflective sheeting: bright even out of the sun.
    vec3 c = front ? t.rgb * (0.78 + 0.3 * diff) : vec3(0.5, 0.51, 0.5) * (0.42 + 0.68 * diff);
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(c, uFogColor.rgb, f), a);
}
