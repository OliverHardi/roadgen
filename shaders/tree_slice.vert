#version 450
// A tree's slices (one instance per tree): crossing vertical planes through
// the trunk, made here from the vertex index (no vertex buffer). Plane k
// faces 45k degrees (four planes: every one; two: 0 and 90); its picture's
// frame (width, height, where the trunk is across it, the height at its
// centre) is the variant's. The fragment shader picks the picture by the
// side it's seen from.
struct Inst { vec4 p; vec4 q; };
layout(std430, set = 0, binding = 0) readonly buffer Insts { Inst insts[]; };
layout(set = 1, binding = 0) uniform G {
    mat4 uViewProj;
    vec4 uDraw;     // first instance, plane step (1: four planes, 2: two; 0: a billboard), time, sway
    vec4 uWind;
    vec4 uVar[8];   // per variant: crown centre, height
    vec4 uFrame[8]; // per variant: width, height (m), trunk across (0..1), height at the centre (m)
};
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;  // the plane's (facing its first picture's direction)
layout(location = 2) out vec2 vUV;
layout(location = 3) flat out vec4 vInfo;  // plane's direction index (0..3), variant, tint, turn (cos)
layout(location = 4) out float vT;
layout(location = 5) flat out vec2 vTurn;  // (cos, sin)
layout(location = 6) flat out vec2 vBill;  // billboard (1 / 0), its cross-fade to the next picture (0..1)

void main() {
    Inst b = insts[uint(uDraw.x) + uint(gl_InstanceIndex)];
    int var = int(b.q.z);
    const int corner[6] = int[6](0, 1, 2, 2, 1, 3);
    int c = corner[gl_VertexIndex % 6];
    vec2 uv = vec2(float(c & 1), (c >> 1) == 0 ? 1.0 : 0.0);  // (v 1 at the bottom)
    vec4 F = uFrame[var];
    vec2 cs = b.q.xy;
    int k;
    vec2 d;      // the plane's facing, in the tree's own frame
    float fade = 0.0;
    if (uDraw.y > 0.5) {
        k = (gl_VertexIndex / 6) * int(uDraw.y);
        float a = float(k) * 0.78539816;
        d = vec2(cos(a), sin(a));
    } else {
        // A billboard: turned to the camera (about the trunk); the pictures
        // either side of the view's direction (in the tree's frame), cross-faded.
        vec2 toCam = -b.p.xy;
        float l = length(toCam);
        vec2 w = l > 1e-3 ? toCam / l : vec2(1.0, 0.0);
        d = vec2(cs.x * w.x + cs.y * w.y, -cs.y * w.x + cs.x * w.y);
        float a = atan(d.y, d.x) / 0.78539816;
        if (a < 0.0) a += 8.0;
        k = int(floor(a)) % 8;
        fade = fract(a);
    }
    vec2 r = vec2(-d.y, d.x);  // the picture's right, seen from d
    float s = b.p.w;
    vec3 local = vec3(r * ((uv.x - F.z) * F.x), F.w + (0.5 - uv.y) * F.y);
    vec3 pos = vec3(cs.x * local.x - cs.y * local.y, cs.y * local.x + cs.x * local.y, local.z) * s;
    float H = uVar[var].w * s;
    float t = clamp(local.z / max(uVar[var].w, 0.01), 0.0, 1.0);
    float g = uWind.z * uDraw.w * H * 0.1 * (0.55 + 0.45 * sin(uDraw.z * uWind.w * 0.8 + b.q.w * 10.0));
    pos.xy += uWind.xy * g * t * t;
    pos += b.p.xyz;
    vRel = pos;
    vNormal = vec3(cs.x * d.x - cs.y * d.y, cs.y * d.x + cs.x * d.y, 0.0);
    vUV = uv;
    vInfo = vec4(float(k), float(var), b.q.w, 0.0);
    vT = t;
    vTurn = cs;
    vBill = vec2(uDraw.y > 0.5 ? 0.0 : 1.0, fade);
    gl_Position = uViewProj * vec4(pos, 1.0);
}
