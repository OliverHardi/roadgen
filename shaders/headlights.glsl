// The headlights' light (headlights.cpp), for the lit shaders: included
// after the SkyU block (its uHead fields), uShadowMap (the lamps' maps are
// its first two layers while the sun's are off) and uJit.
//   uHeadM[i]: lamp i's map (camera-relative to clip); uHeadPos[i]: the lamp
//   (camera-relative); uHeadF: ahead (level), w the range; uHeadR: right, w
//   on; uHeadCol: linear colour times the intensity, w shadowed; uHeadBeam:
//   tan spread, tan cutoff (below level), tan kerb-side rise, the normal
//   offset (m per m away); uHeadMap: a lamp's map in the first layer (its
//   size, uv; lamp i's i times its height up), the filter's width (uv).
float headShadow(int i, vec3 rel, vec3 n, float ahead) {
    vec4 c = uHeadM[i] * vec4(rel + n * (uHeadBeam.w * ahead), 1.0);
    if (c.w <= 0.0) return 1.0;
    vec3 q = c.xyz / c.w;
    if (max(abs(q.x), abs(q.y)) > 0.99 || q.z >= 1.0) return 1.0;  // (out of its view: lit, as the beam has it)
    vec2 uv = (vec2(0.5 + 0.5 * q.x, 0.5 - 0.5 * q.y) + vec2(0.0, float(i))) * uHeadMap.xy;
    float o = 0.5 * uHeadMap.z;
    if (uJit.x > 0.5) {  // (TAA: one look, turned a pixel and a frame on, as the sun's)
        float a = 6.2831853 * fract(52.9829189 * fract(dot(gl_FragCoord.xy + 5.588238 * uJit.y, vec2(0.06711056, 0.00583715))));
        return texture(uShadowMap, vec4(uv + o * 1.4142 * vec2(cos(a), sin(a)), 0.0, q.z));
    }
    return 0.25 * (texture(uShadowMap, vec4(uv + vec2(-o, -o), 0.0, q.z)) + texture(uShadowMap, vec4(uv + vec2(o, -o), 0.0, q.z)) +
                   texture(uShadowMap, vec4(uv + vec2(-o, o), 0.0, q.z)) + texture(uShadowMap, vec4(uv + vec2(o, o), 0.0, q.z)));
}
// The light on a point (camera-relative) with shading normal nl and surface
// normal n (for the shadows' offset); wrap: light round the terminator (as the
// shader's sun has it: 0 hard, grass and leaves a little). Linear, to go on
// the surface's linear colour.
vec3 headlightAt(vec3 rel, vec3 nl, vec3 n, float wrap) {
    if (uHeadR.w < 0.5) return vec3(0.0);
    vec3 F = uHeadF.xyz, R = uHeadR.xyz, U = cross(R, F);
    float sum = 0.0;
    for (int i = 0; i < 2; ++i) {
        vec3 d = rel - uHeadPos[i].xyz;
        float z = dot(d, F);
        float dd = dot(d, d);
        if (z <= 0.05 || dd >= uHeadF.w * uHeadF.w) continue;
        float h = dot(d, R) / z, v = dot(d, U) / z;  // (the tangents across, up)
        // The low beam: a sharp top edge, raised toward the kerb (right), some spill over it (fading
        // over a few degrees, then a little out to 20: signs overhead, reflectors still catch it);
        // brightest just under it ahead (the hot spot); falling off to the sides and toward the bonnet.
        float edge = -uHeadBeam.y + uHeadBeam.z * smoothstep(0.0, 0.25, h);
        float over = max(v - edge, 0.0);
        float spill = (0.04 + 0.12 * exp(-over / 0.045)) * (1.0 - smoothstep(0.12, 0.36, over));
        float top = mix(spill, 1.0, 1.0 - smoothstep(edge - 0.006, edge + 0.006, v));
        float bottom = smoothstep(-0.47, -0.16, v);
        float sh = h / uHeadBeam.x, sv = (v - edge + 0.025) / 0.05;
        float pat = top * bottom * exp(-sh * sh) * (1.0 + 2.0 * exp(-6.0 * sh * sh - sv * sv));
        float dist = sqrt(dd);
        float lam = max((dot(nl, -d / dist) + wrap) / (1.0 + wrap), 0.0);
        float a = pat * lam / max(dd, 0.3) * (1.0 - smoothstep(0.66 * uHeadF.w, uHeadF.w, dist));
        if (a <= 0.0) continue;
        if (uHeadCol.w > 0.5) a *= headShadow(i, rel, n, z);
        sum += a;
    }
    // The nearest traffic's (one lamp a car, its front's middle; no shadows): a plainer low beam.
    for (int i = 0; i < 6; ++i) {
        float w = uOthPos[i].w;
        if (w <= 0.0) continue;
        vec3 d = rel - uOthPos[i].xyz, Fo = uOthDir[i].xyz;
        float z = dot(d, Fo), dd = dot(d, d);
        if (z <= 0.1 || dd >= 3600.0) continue;
        vec3 Ro = normalize(vec3(Fo.y, -Fo.x, 0.0) + vec3(1e-5, 0.0, 0.0)), Uo = cross(Ro, Fo);
        float h = dot(d, Ro) / z, v = dot(d, Uo) / z;
        float over = max(v + 0.02, 0.0);
        float top = mix((0.04 + 0.12 * exp(-over / 0.045)) * (1.0 - smoothstep(0.12, 0.36, over)), 1.0, 1.0 - smoothstep(-0.026, -0.014, v));
        float sh = h / 0.5;
        float pat = top * smoothstep(-0.47, -0.16, v) * exp(-sh * sh) * 1.6;
        float dist = sqrt(dd);
        float lam = max((dot(nl, -d / dist) + wrap) / (1.0 + wrap), 0.0);
        sum += w * pat * lam / max(dd, 0.3) * (1.0 - smoothstep(40.0, 60.0, dist));
    }
    return sum * uHeadCol.rgb;
}
// Retroreflective sheeting (signs): the light sent back the way it came, so
// bright from near the lamps (the eye, at the origin, is: a wide cone, as the
// chase camera's a few metres off them). A gain on headlightAt's.
float headRetro(vec3 rel) {
    if (uHeadR.w < 0.5) return 1.0;
    vec3 e = normalize(-rel);
    float g = 0.0;
    for (int i = 0; i < 2; ++i) g += smoothstep(0.978, 0.9998, dot(e, normalize(uHeadPos[i].xyz - rel)));  // (12 degrees to 1)
    return 1.0 + 6.0 * g;
}
// What of a pixel's light is the scene's own (lit, display values, as the
// shaders have it) with the headlights' (hl, linear) on it: the share the
// ambient occlusion's weight keeps (it darkens the sky's light only).
float headShare(vec3 lit, vec3 hl) {
    const vec3 Y = vec3(0.2126, 0.7152, 0.0722);
    float a = dot(pow(max(lit, vec3(0.0)), vec3(2.2)), Y), b = dot(hl, Y);
    return a / max(a + b, 1e-8);
}
