#version 450
// One plant per instance (from scatter.comp, its list from uDraw.x): the
// type's mesh (at its level of detail) turned and scaled (footprint and height
// apart), set on the ground, its upper part pushed by the wind (more the
// higher up). All per-tuft work (turn, wind, colour) is done once in the
// compute pass; here only what each vertex needs. Normals lean toward the
// sky (a field shades as a soft surface, not as many little planes).
layout(location = 0) in vec3 aPos;     // the mesh (z up, base at 0, metres)
layout(location = 1) in vec3 aNormal;
layout(location = 2) in float aT;      // up the plant, 0..1
layout(location = 3) in float aPart;   // 0: the plant's colour, 1: petal, 2: centre
struct Inst { vec4 p; vec4 q; vec4 c; };  // see scatter.comp
layout(std430, set = 0, binding = 0) readonly buffer Insts { Inst insts[]; };
layout(set = 1, binding = 0) uniform G {
    mat4 uViewProj;
    vec4 uDraw;    // first instance, normals toward the sky, mesh height (m), -
    vec4 uPetal[4];  // petal colour palette (rgb)
    vec4 uCentre;    // centre colour (rgb)
    vec4 uPetalVar;  // petal brightness variation, the curvature (1 / 2R, scaled), -, -
};
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec3 vColor;
layout(location = 3) out float vT;
layout(location = 4) out vec3 vCrush;  // how crushed (0..1), the way it lies (unit, xy)

// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uPetalVar.y)
void main() {
    Inst b = insts[uint(uDraw.x) + uint(gl_InstanceIndex)];
    vec2 cs = b.q.xy;  // (cos, sin) * footprint scale
    float sh = b.p.w;
    vec3 pos = vec3(cs.x * aPos.x - cs.y * aPos.y, cs.y * aPos.x + cs.x * aPos.y, aPos.z * sh);
    vec3 n = vec3((cs.x * aNormal.x - cs.y * aNormal.y) / dot(cs, cs), (cs.y * aNormal.x + cs.x * aNormal.y) / dot(cs, cs), aNormal.z / sh);
    float bend = aT * aT;
    pos.xy += b.q.zw * bend;
    pos.z -= 0.5 * dot(b.q.zw, b.q.zw) / max(uDraw.z * sh, 0.01) * bend;
    pos += b.p.xyz;
    float cq = floor(b.c.w * 0.25), petal = b.c.w - 4.0 * cq, crushed = cq / 255.0;
    // (crushed: lying flat, it shades as the ground it covers)
    vNormal = normalize(mix(normalize(n), vec3(0.0, 0.0, 1.0), max(uDraw.y, crushed)));
    float pl = length(b.q.zw);
    vCrush = vec3(crushed, pl > 1e-4 ? b.q.zw / pl : vec2(0.0));
    if (aPart < 0.5) vColor = b.c.rgb;
    else if (aPart < 1.5) vColor = uPetal[int(petal)].rgb * (1.0 + uPetalVar.x * (2.0 * fract(petal) - 1.0));
    else vColor = uCentre.rgb;
    vT = aT;
    pos.z -= dot(pos.xy, pos.xy) * kCurve;
    vRel = pos;
    gl_Position = uViewProj * vec4(pos, 1.0);
}
