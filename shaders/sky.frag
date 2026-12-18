#version 450
// The sky (sky.cpp): the atmosphere's radiance from its table (azimuth from
// the sun, elevation), the sun's disc, stars at night (the clouds go over
// it and the scene alike: cloudover.frag); in linear light (times the
// exposure: post.cpp exposes and tone-maps the scene), and toward the
// horizon into the fog colour as the far ground has it.
layout(location = 0) in vec2 vNdc;
layout(set = 2, binding = 0) uniform sampler2D uLut;
layout(set = 3, binding = 0) uniform SkyU {
    vec4 uSunDir;
    vec4 uF, uR, uU;      // camera: forward, right / fx, up / fy
    vec4 uFog;            // fog away from the sun (linear); w: exposure
    vec4 uFogSun;         // toward it; w: how tightly
    vec4 uSunRad;         // the sun's radiance here; w: night
    vec4 uAmbRad;         // the sky's; w: radians a pixel
    vec4 uCloud;          // coverage, base and top over the camera (m), density
    vec4 uCloudMore;      // the noise's frame under the camera (m), its period (m), on
    vec4 uCirrus;         // amount, height over the camera (m), scale, the camera's height (m)
    vec4 uCirrusMore;     // its noise's frame under the camera (m), its period (m), the curvature (1 / 2R, scaled)
};
layout(location = 0) out vec4 frag;
layout(location = 1) out vec2 fragDist;  // how far (m): the water's reflections and refraction read it (view3d.cpp); the share of
                                          // the pixel the sky's light makes, times how much AO it takes (ssao.cpp)

const float PI = 3.14159265;

vec3 skyRad(vec3 d) {
    vec2 dh = d.xy, sh = uSunDir.xy;
    float ld = length(dh), ls = length(sh);
    float c = ld > 1e-5 && ls > 1e-5 ? dot(dh / ld, sh / ls) : 1.0;
    float az = acos(clamp(c, -1.0, 1.0)) / PI;
    float l = asin(clamp(d.z, -1.0, 1.0)) / (0.5 * PI);
    float v = 0.5 + 0.5 * sign(l) * sqrt(abs(l));
    return texture(uLut, vec2(az, v) * (63.0 / 64.0) + 0.5 / 64.0).rgb;
}

void main() {
    vec3 d = normalize(uF.xyz + vNdc.x * uR.xyz + vNdc.y * uU.xyz);
    vec3 s = uSunDir.xyz;
    float cs = dot(d, s);
    // The horizon's dip (the Earth's curvature): from h up it is acos(R / (R + h)) under the level.
    // (R here: 1 / 2k, the curvature's radius as set; none: no dip)
    float Rc = uCirrusMore.w > 0.0 ? 0.5 / uCirrusMore.w : 1e30;
    float rr = Rc / (Rc + max(uCirrus.w, 0.0));
    float dip = uCirrusMore.w > 0.0 ? -sqrt(max(0.0, 1.0 - rr * rr)) : 0.0;
    vec3 sky = skyRad(vec3(d.xy, max(d.z, dip)));
    vec3 back = sky + uSunRad.rgb * 60.0 * smoothstep(0.999976, 0.999989, cs);
    if (uSunRad.w > 0.0 && d.z > dip) {  // stars
        vec3 g = floor(d * 600.0);
        float h = fract(sin(dot(g, vec3(12.9898, 78.233, 37.719))) * 43758.5453);
        back += vec3(0.9, 0.95, 1.0) * step(0.9993, h) * (h - 0.9993) / 0.0007 * 0.25 * uSunRad.w;
    }
    vec3 rad = back;
    vec3 col = rad * uFog.w;  // (linear: exposed and tone-mapped after, post.cpp)
    // Toward the horizon (and under it, past the ground's end), into the fog colour as the far ground has it.
    vec3 fogc = mix(uFog.rgb, uFogSun.rgb, pow(0.5 + 0.5 * cs, uFogSun.w));
    col = pow(mix(sqrt(fogc), sqrt(col), smoothstep(dip, dip + 0.045, d.z)), vec3(2.0));  // (blended about as the display would)
    frag = vec4(col, 1.0);
    fragDist = vec2(65000.0, 0.0);  // (none: past everything)
}
