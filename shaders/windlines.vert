#version 450
// A wind line (windlines.cpp): a stroke sweeping along a short curve laid
// along the wind (a gentle wave across it, now and then a small loop). Over
// its life the stroke's head runs from the curve's start past its end, its
// tail `stroke` behind; the ribbon covers only that stretch, tapered like a
// brush mark at both ends, turned to face the eye, at least about a pixel
// wide (thinner: fainter instead), faint near the eye and far out.
struct Inst { vec4 start; vec4 along; vec4 more; };  // start (camera-relative), age share; along (m), seed; width, alpha, loop, stroke
layout(std430, set = 0, binding = 0) readonly buffer Insts { Inst insts[]; };
layout(set = 1, binding = 0) uniform U {
    mat4 uViewProj;
    vec4 uSun;   // the sun's light (lit shaders' scale)
    vec4 uAmb;   // the sky's
    vec4 uMisc;  // time (s), radians a pixel, segments, farthest (m)
};
layout(location = 0) out vec3 vCol;
layout(location = 1) out float vAlpha;
layout(location = 2) out float vAcross;  // -1 .. 1

vec3 pathAt(Inst I, float s, vec3 tn, vec3 e1, vec3 e2, float L) {
    float seed = I.along.w * 6.2831853;
    vec3 p = I.start.xyz + I.along.xyz * s;
    p += e2 * (0.06 * L * sin(6.2831853 * 0.8 * s + seed)) + e1 * (0.04 * L * sin(6.2831853 * 0.5 * s + 2.0 * seed));
    if (I.more.z > 0.5) {  // a small loop in the middle (its radius big enough that the path turns back on itself)
        float u = clamp((s - 0.45) / 0.2, 0.0, 1.0), th = 6.2831853 * u * u * (3.0 - 2.0 * u), r = 0.05 * L;
        p += -tn * (r * sin(th)) + e2 * (r * (1.0 - cos(th)));
    }
    return p;
}

void main() {
    Inst I = insts[gl_InstanceIndex];
    int seg = gl_VertexIndex / 6, c = gl_VertexIndex % 6;
    const int along[6] = int[6](0, 1, 0, 0, 1, 1), side[6] = int[6](0, 0, 1, 1, 0, 1);
    float n = uMisc.z;
    float k = (float(seg) + float(along[c])) / n;  // 0 .. 1 along the stroke, tail to head
    // The stroke: its head eased from the start to past the end over the life.
    float f = I.start.w, st = I.more.w;
    float head = mix(0.0, 1.0 + st, f * f * (3.0 - 2.0 * f) * 0.6 + 0.4 * f);
    float t0 = clamp(head - st, 0.0, 1.0), t1 = clamp(head, 0.0, 1.0);
    float s = mix(t0, t1, k);
    float L = length(I.along.xyz);
    vec3 tn = I.along.xyz / max(L, 1e-4);
    vec3 e1 = abs(tn.z) < 0.95 ? normalize(cross(tn, vec3(0.0, 0.0, 1.0))) : vec3(1.0, 0.0, 0.0);
    vec3 e2 = cross(e1, tn);
    float ds = max(t1 - t0, 1e-3) / n;
    vec3 p = pathAt(I, s, tn, e1, e2, L);
    vec3 tg = pathAt(I, s + 0.5 * ds, tn, e1, e2, L) - pathAt(I, s - 0.5 * ds, tn, e1, e2, L);
    vec3 acrossDir = cross(tg, p);  // (across the ribbon, facing the eye at the origin)
    float al = length(acrossDir);
    acrossDir = al > 1e-6 ? acrossDir / al : e1;
    // A brush mark: thickest a little toward the head, thin at both ends; as
    // much of it shows as the stroke's stretch is long (short at the ends of
    // its life: it draws in and lets go).
    float brush = pow(sin(3.14159265 * k), 0.7) * mix(0.6, 1.0, k);
    float shown = clamp((t1 - t0) / max(st, 1e-3), 0.0, 1.0);
    float d = length(p);
    float w = I.more.x * brush;
    float minW = 1.0 * uMisc.y * d;
    float a = I.more.y * shown * min(1.0, w / max(minW, 1e-5));
    w = max(w, minW * step(0.02, brush));
    a *= smoothstep(2.0, 6.0, d) * (1.0 - smoothstep(0.8 * uMisc.w, 1.3 * uMisc.w, d));
    float across = side[c] == 0 ? -1.0 : 1.0;
    p += acrossDir * (0.5 * w * across);
    vCol = 0.38 * uAmb.rgb + 0.72 * uSun.rgb;
    vAlpha = a;
    vAcross = across;
    gl_Position = uViewProj * vec4(p, 1.0);
}
