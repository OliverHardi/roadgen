#version 450
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec4 vCol;  // alpha: 1 less the grass in it (a dirt track's), drawn with the ground's grass texture
// (The terrain's fragment uniforms, of which roads use the sun, fog, ground texture and grass colour.)
layout(set = 3, binding = 0) uniform FragU { vec4 uSun; vec4 uFogColor; vec4 uParams; vec4 uPortal[48]; vec4 uGround; vec4 uGroundMore;
                                             vec4 uWind; vec4 uWindMore; vec4 uGrassMul; vec4 uCamMod; };
layout(set = 2, binding = 0) uniform sampler2D uGrassDiff;
layout(set = 2, binding = 1) uniform sampler2D uGrassPlain;
layout(set = 2, binding = 2) uniform sampler2D uGrassNrm;
layout(location = 0) out vec4 frag;
void main() {
    vec3 n = normalize(cross(dFdx(vRel), dFdy(vRel)));
    if (dot(n, vRel) > 0.0) n = -n;  // face the camera
    vec3 c = vCol.rgb;
    float g = 1.0 - vCol.a;
    if (g > 0.004 && uGround.x > 0.5) {  // grass: the ground's texture (its near repeat), brightness varied as terrain.frag does
        vec2 w = uCamMod.xy + vRel.xy, uv = vec2(w.x, -w.y);
        vec3 t = texture(uGrassDiff, uv / uGround.y).rgb;
        float v = dot(texture(uGrassPlain, uv / (uGround.y * 64.0) + vec2(0.37, 0.71)).rgb, vec3(1.0)) / max(dot(uGroundMore.rgb, vec3(1.0)), 1e-3);
        c = mix(c, t * mix(1.0, v, 0.6) * uGrassMul.rgb, g);
    }
    float diff = max(dot(n, normalize(uSun.xyz)), 0.0);
    c *= 0.42 + 0.68 * diff;
    float f = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(c, uFogColor.rgb, f), 1.0);
}
