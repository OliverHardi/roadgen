#version 450
// A tree: its model (bark in its colour; leaf cards cut out of their
// texture) or, with SLICES, a slice plane showing the picture baked from the
// side it's seen from (colour and object-space normals, turned with the
// tree), fading as it turns edge on. Alpha to coverage (with MSAA) for the
// cut-outs, sharpened so the edge stays crisp up close. Wrapped diffuse,
// light through the leaves against the sun, fog as the terrain has it.
layout(location = 0) in vec3 vRel;
layout(location = 1) in vec3 vNormal;
layout(location = 2) in vec2 vUV;
layout(location = 3) flat in vec4 vInfo;
layout(location = 4) in float vT;
#ifdef SLICES
layout(location = 5) flat in vec2 vTurn;
layout(location = 6) flat in vec2 vBill;  // billboard (1 / 0), cross-fade to the next picture
layout(set = 2, binding = 0) uniform sampler2DArray uAlb;  // 8 per variant, by direction
layout(set = 2, binding = 1) uniform sampler2DArray uNrm;
#else
layout(set = 2, binding = 0) uniform sampler2DArray uLeafTex;  // per variant
#endif
layout(set = 3, binding = 0) uniform F {
    vec4 uSun;
    vec4 uFogColor;
    vec4 uParams;  // fog density, wireframe, translucency, ambient
    vec4 uLeaf;    // leaf colour multiplier (rgb), brightness variation per tree
    vec4 uSlice;   // slices' brightness, edge fade (|cos|), -, -
    vec4 uBark[8]; // per variant (rgb)
};
layout(location = 0) out vec4 frag;

float cutout(float a) {
    a = (a - 0.5) / max(fwidth(a), 1e-4) + 0.5;
    return clamp(a, 0.0, 1.0);
}

void main() {
    vec3 V = normalize(-vRel);
    vec3 c, n;
    float alpha, leafy;
#ifdef SLICES
    // Which side, and how edge on: by the horizontal angle (from above,
    // where every vertical plane is edge on in 3D, they all stay).
    vec2 N = normalize(vNormal.xy), Vh = V.xy;
    float lh = length(Vh);
    float f = lh > 1e-4 ? dot(N, Vh / lh) : 1.0;
    vec4 a;
    vec3 no;
    if (vBill.x > 0.5) {
        float l0 = vInfo.y * 8.0 + vInfo.x, l1 = vInfo.y * 8.0 + mod(vInfo.x + 1.0, 8.0);
        a = mix(texture(uAlb, vec3(vUV, l0)), texture(uAlb, vec3(vUV, l1)), vBill.y);
        no = mix(texture(uNrm, vec3(vUV, l0)).xyz, texture(uNrm, vec3(vUV, l1)).xyz, vBill.y) * 2.0 - 1.0;
        alpha = a.a;
    } else {
        int dir = int(vInfo.x) + (f >= 0.0 ? 0 : 4);
        vec2 uv = f >= 0.0 ? vUV : vec2(1.0 - vUV.x, vUV.y);
        float layer = vInfo.y * 8.0 + float(dir);
        a = texture(uAlb, vec3(uv, layer));
        no = texture(uNrm, vec3(uv, layer)).xyz * 2.0 - 1.0;
        alpha = a.a * smoothstep(0.4 * uSlice.y, uSlice.y, abs(f));
    }
    n = normalize(vec3(vTurn.x * no.x - vTurn.y * no.y, vTurn.y * no.x + vTurn.x * no.y, no.z));
    c = a.rgb * uLeaf.rgb * uSlice.x;
    leafy = 1.0;
#else
    if (vInfo.x > 0.5) {
        vec4 a = texture(uLeafTex, vec3(vUV, vInfo.y));
        alpha = a.a;
        c = a.rgb * uLeaf.rgb;
        leafy = 1.0;
    } else {
        alpha = 1.0;
        c = uBark[int(vInfo.y)].rgb;
        leafy = 0.0;
    }
    n = normalize(vNormal);
    if (leafy < 0.5 && !gl_FrontFacing) n = -n;
#endif
#ifdef SOLID
    alpha = 1.0;  // (far: the leaf cards whole, their texture's colour spread over the clear parts; no discard)
#else
    alpha = cutout(alpha);
    if (alpha < 0.02) discard;
#endif
    c *= 1.0 + uLeaf.w * vInfo.z;
    vec3 L = normalize(uSun.xyz);
    float diff = max((dot(n, L) + 0.3) / 1.3, 0.0);
    float ao = mix(0.72, 1.0, smoothstep(0.0, 0.7, vT));
    vec3 col = c * ao * (uParams.w + 0.72 * diff);
    col += c * vec3(1.0, 0.95, 0.6) * pow(max(dot(-V, L), 0.0), 4.0) * uParams.z * 0.6 * leafy;
    if (uParams.y > 0.5) col = col * 0.55 + 0.25;
    float fg = 1.0 - exp(-length(vRel) * uParams.x);
    frag = vec4(mix(col, uFogColor.rgb, fg), alpha);
}
