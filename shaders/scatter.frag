#version 450
// A scattered plant (grass tuft, flower): darker toward the root, wrapped diffuse (two-sided), light
// through the blades against the sun; fog as the terrain has it.
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec3 vColor;
layout(location = 3) in float vT;
layout(set = 3, binding = 0) uniform F {
    vec4 uSun;
    vec4 uFogColor;
    vec4 uParams;  // fog density, wireframe, -, root shade (0..1)
    vec4 uLight;   // translucency, -, -, -
    vec4 uRoot;    // colour multiplier at the root (rgb), -
    vec4 uTip;     // ... and at the tip
};
layout(location = 0) out vec4 frag;

void main() {
    vec3 n = normalize(vNormal);
    if (!gl_FrontFacing) n.xy = -n.xy;
    vec3 L = normalize(uSun.xyz), V = normalize(-vRel);
    vec3 c = vColor * mix(uRoot.rgb, uTip.rgb, vT);
    float ao = mix(1.0 - uParams.w, 1.0, smoothstep(0.0, 0.8, vT));
    float diff = max((dot(n, L) + 0.25) / 1.25, 0.0);
    vec3 col = c * ao * (0.38 + 0.72 * diff);
    col += c * vec3(1.0, 0.95, 0.55) * pow(max(dot(-V, L), 0.0), 3.0) * smoothstep(0.1, 0.9, vT) * uLight.x;
    if (uParams.y > 0.5) col = col * 0.55 + 0.25;
    float fg = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(col, uFogColor.rgb, fg), 1.0);
}
