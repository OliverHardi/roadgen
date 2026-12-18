#version 450
// A tree's model (one instance per tree, from trees.comp's list for this
// variant): turned, scaled, swaying in the wind (more toward the top). The
// leaves' normals lean out from the crown's centre (a crown shades as a
// soft round mass, not as many little cards).
layout(location = 0) in vec3 aPos;     // z up, the trunk's foot at the origin (m)
layout(location = 1) in vec3 aNormal;
layout(location = 2) in vec2 aUV;
layout(location = 3) in float aPart;   // 0 bark, 1 leaves
layout(location = 4) in float aT;      // up the tree (0..1)
struct Inst { vec4 p; vec4 q; };
layout(std430, set = 0, binding = 0) readonly buffer Insts { Inst insts[]; };
layout(set = 1, binding = 0) uniform G {
    mat4 uViewProj;
    vec4 uDraw;     // first instance, leaf roundness, time, sway
    vec4 uWind;     // toward (xy), strength, speed
    vec4 uVar[8];   // per variant: crown centre (xyz), height
    vec4 uFrame[8]; // (the slices')
    vec4 uCurve;    // the Earth's curvature: 1 / 2R times the setting, -, -, -
};
layout(location = 0) out vec3 vRel;
layout(location = 1) out vec3 vNormal;
layout(location = 2) out vec2 vUV;
layout(location = 3) flat out vec4 vInfo;  // part, variant, tint, -
layout(location = 4) out float vT;
layout(location = 5) out vec3 vRound;  // leaves: out from the crown's centre (tree.frag blends it in by leafRound)

vec3 turn(vec3 v, vec2 cs) { return vec3(cs.x * v.x - cs.y * v.y, cs.y * v.x + cs.x * v.y, v.z); }

// The Earth's curvature: the ground falls away from the camera by d^2 / 2R (126 m at 40 km), times the Sky's curvature setting.
#define kCurve (uCurve.x)
void main() {
    Inst b = insts[uint(uDraw.x) + uint(gl_InstanceIndex)];
    int var = int(b.q.z);
    float s = b.p.w;
    vec3 pos = turn(aPos, b.q.xy) * s;
    vec3 n = turn(aNormal, b.q.xy);
    vRound = n;
    if (aPart > 0.5) {
        vec3 out_ = turn(aPos - uVar[var].xyz, b.q.xy);
        vRound = normalize(out_ + vec3(0.0, 0.0, 0.3 * length(out_)));
    }
    // Sway: the top moves (sway m per 10 m of tree) with the gusts.
    float H = uVar[var].w * s;
    float ph = b.q.w * 10.0;
    float g = uWind.z * uDraw.w * H * 0.1 * (0.55 + 0.45 * sin(uDraw.z * uWind.w * 0.8 + ph));
    pos.xy += uWind.xy * g * aT * aT;
    pos += b.p.xyz;
    pos.z -= dot(pos.xy, pos.xy) * kCurve;
    vRel = pos;
    vNormal = n;
    vUV = aUV;
    vInfo = vec4(aPart, float(var), b.q.w, 0.0);
    vT = aT;
    gl_Position = uViewProj * vec4(pos, 1.0);
}
